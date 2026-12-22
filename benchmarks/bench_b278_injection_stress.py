"""Factorial native B278 injections on fresh placements in the inspected overlap."""

from __future__ import annotations

import argparse
import json
from itertools import combinations, product
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from astropy.coordinates import SkyCoord

from benchmarks import _shared_sky_injection_truth as truth
from benchmarks.audit_b278_native_information import load_frames, sky_in_frame
from benchmarks.bench_b278_flux_recovery import (
    atlas,
    candidate_columns,
    digest_array,
    evaluate_arm,
    pixel_integral,
)
from benchmarks.bench_b278_shared_sky import (
    covariance,
    jacobian_scale,
    normalized,
    tile_samples,
)
from torchsky_harness.subject import identify_subject, sha256


def check_placements(centers, previous):
    """Require disjoint science, background-fit and background-evaluation rows."""
    half = previous["scene_half_side_arcsec"]
    if len(centers) != 4 or not all(
        len(center) == 2 and np.isfinite(center).all() for center in centers
    ):
        raise ValueError("expected four finite two-dimensional stress placements")
    held = np.asarray(centers)
    if np.any(abs(held) + half >= 22):
        raise ValueError("stress placement exceeds the validated common square")
    for a, b in combinations(held, 2):
        if np.max(abs(a - b)) <= 2 * half:
            raise ValueError("stress placements overlap")
    for role, width in (
        ("scene_centers", half),
        ("covariance_fit_centers", previous["background_half_side_arcsec"]),
        ("covariance_evaluation_centers", previous["background_half_side_arcsec"]),
    ):
        for a, b in product(held, previous[role]):
            if np.max(abs(a - b)) <= half + width:
                raise ValueError(f"stress placement overlaps {role}")


def component_response(exposure, stress, color, epoch):
    """VIRCAM derivatives of one reference-epoch sky, fixed by the injected prescription."""
    gain = np.ones(3)
    displacement = np.zeros((3, 2))
    if exposure >= 2:
        if color:
            gain = np.asarray(stress["vircam_component_gain"])
        if epoch:
            displacement = np.asarray(stress["vircam_epoch_displacement_arcsec"])
    return gain, displacement


def corrected_map(frame, coordinates, tangent, guide):
    terms = np.column_stack((np.ones(len(coordinates)), coordinates))
    return sky_in_frame(
        frame,
        coordinates + terms @ np.asarray(guide["registration_coefficients"]),
        tangent,
    )


def optical_terms(exposure, guide, stress, varied):
    core = np.asarray(guide["core_sigma_xy_pixel"])
    wing = np.asarray(guide["wing_sigma_xy_pixel"])
    fraction = guide["wing_fraction"]
    if varied:
        core = core * stress["core_scale_xy"][exposure]
        wing = wing * stress["wing_width_scale"][exposure]
        fraction = stress["wing_fraction"][exposure]
    return core, wing, fraction


def render_truth(
    samples, frames, tangent, center, protocol, calibration, stress, psf, epoch, order
):
    """Render independent integrated native truth with no solver dictionary."""
    scene = protocol["scene"]
    locations, _ = atlas(protocol)
    flux = scene["incident_flux"]
    count = 2 if epoch else 3
    result = np.empty((len(samples.xy), count))
    for e, frame in enumerate(frames):
        use = samples.exposure == e
        guide = calibration["frames"][frame.name]
        _, shift = component_response(e, stress, False, epoch)
        core, wing, fraction = optical_terms(e, guide, stress, psf)
        shape = [((0.0, 0.0), 0.0)] * 2 + [
            (tuple(scene["truth_diffuse_sigmas_arcsec"]), 0.43)
        ]
        objects = [
            truth.GaussianComponent(tuple(center + at + d), f, axes, angle)
            for at, d, f, (axes, angle) in zip(
                locations[:count],
                shift[:count],
                flux[:count],
                shape[:count],
                strict=True,
            )
        ]

        def forward(xy, exposure=frame, response=guide):
            return corrected_map(exposure, xy, tangent, response)

        operator = SimpleNamespace(
            forward_xy=forward, throughput=scene["normalized_camera_gain"][e // 2]
        )
        optics = truth.GaussianMixturePSF(
            (1 - fraction, fraction), (tuple(core), tuple(wing))
        )
        result[use] = truth.render_components(
            objects, operator, samples.native_xy[use], optics, order=order
        ).T
    return result


def with_color(injected, samples, stress):
    result = injected.copy()
    result[samples.camera == 1] *= stress["vircam_component_gain"]
    return result


def prescribed_columns(
    static,
    samples,
    frames,
    tangent,
    center,
    protocol,
    calibration,
    stress,
    color,
    epoch,
):
    """Change three response columns and retain the same reference amplitudes."""
    result = static.copy()
    locations, intrinsic = atlas(protocol)
    for e, frame in enumerate(frames):
        gain, shift = component_response(e, stress, color, epoch)
        if np.all(shift == 0) and np.all(gain == 1):
            continue
        guide = calibration["frames"][frame.name]
        use = samples.exposure == e
        native = corrected_map(frame, center + locations[:3] + shift, tangent, guide)
        core, wing, fraction = optical_terms(e, guide, stress, False)
        sky_width = intrinsic[:3, None] * jacobian_scale(frame, tangent, center)
        core_integral = pixel_integral(
            samples.native_xy[use], native, np.hypot(core, sky_width)
        )
        wing_integral = pixel_integral(
            samples.native_xy[use], native, np.hypot(wing, sky_width)
        )
        normal = protocol["scene"]["normalized_camera_gain"][e // 2]
        result[use, :3] = (
            gain * normal * ((1 - fraction) * core_integral + fraction * wing_integral)
        )
    return result


def run_patch(samples, frames, tangent, center, protocol, calibration, stress, cov):
    design = candidate_columns(
        samples, frames, tangent, center, protocol, calibration, "joint"
    )
    truth_columns = {}
    error = {}
    lower, upper = stress["diffuse_quadrature_orders"]
    for psf in (False, True):
        ref = render_truth(
            samples,
            frames,
            tangent,
            center,
            protocol,
            calibration,
            stress,
            psf,
            False,
            upper,
        )
        check = render_truth(
            samples,
            frames,
            tangent,
            center,
            protocol,
            calibration,
            stress,
            psf,
            False,
            lower,
        )
        moved = render_truth(
            samples,
            frames,
            tangent,
            center,
            protocol,
            calibration,
            stress,
            psf,
            True,
            2,
        )
        truth_columns[psf, False] = ref
        truth_columns[psf, True] = np.column_stack((moved, ref[:, 2]))
        error[psf] = ref - check
    wircam = samples.camera == 0
    for psf in (False, True):
        np.testing.assert_array_equal(
            truth_columns[psf, False][wircam], truth_columns[psf, True][wircam]
        )
        np.testing.assert_array_equal(
            truth_columns[psf, False][:, 2], truth_columns[psf, True][:, 2]
        )
    cases = []
    for psf, color, epoch in product((False, True), repeat=3):
        injected = truth_columns[psf, epoch]
        if color:
            injected = with_color(injected, samples, stress)
        integration_error = (
            with_color(error[psf], samples, stress) if color else error[psf]
        )
        np.testing.assert_array_equal(
            injected[wircam], truth_columns[psf, False][wircam]
        )
        known = prescribed_columns(
            design,
            samples,
            frames,
            tangent,
            center,
            protocol,
            calibration,
            stress,
            color,
            epoch,
        )
        np.testing.assert_array_equal(known[wircam], design[wircam])
        np.testing.assert_array_equal(known[:, 3:], design[:, 3:])
        results = {
            name: evaluate_arm(
                samples, columns, injected, cov, center, protocol, both, False
            )
            for name, columns, both in (
                ("wircam", design, False),
                ("joint_static", design, True),
                ("joint_prescribed", known, True),
            )
        }
        if (
            not color
            and not epoch
            and results["joint_static"] != results["joint_prescribed"]
        ):
            raise ValueError("zero color and shift must recover the static fit")
        cases.append(
            {
                "factors": {"psf": psf, "color": color, "epoch": epoch},
                "injected_native_sha256": digest_array(injected),
                "truth_quadrature_peak_difference": float(abs(integration_error).max()),
                "results": results,
            }
        )
    return {
        "center_east_north_arcsec": center.tolist(),
        "rows_by_exposure": np.bincount(samples.exposure, minlength=4).tolist(),
        "native_rows_sha256": digest_array(
            samples.native_xy, samples.xy, samples.exposure, samples.values
        ),
        "cases": cases,
    }


def read_json(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    spec = read_json(args.protocol)
    previous = read_json(spec["base_protocol"])
    prior = read_json(spec["base_scores"])
    optical = read_json(spec["calibration_scores"])
    geometry_path = previous["native_information_scores"]
    geometry = read_json(geometry_path)
    if (
        sha256(Path(spec["base_protocol"])) != prior["protocol_sha256"]
        or sha256(Path(spec["base_scores"])) != optical["frozen_scores_sha256"]
        or sha256(Path(geometry_path)) != prior["prior_information_sha256"]
    ):
        raise ValueError(
            "B278 science, covariance, calibration or geometry receipts differ"
        )
    check_placements(spec["placements_arcsec"], previous)
    frames, identities = load_frames(read_json(previous["native_information_protocol"]))
    if (
        identities != prior["input_sha256"]
        or identities != optical["observations_sha256"]
    ):
        raise ValueError("B278 native observations differ from the reference receipt")
    tangent = SkyCoord(
        *geometry["origin_icrs_deg"], unit="deg", frame="icrs"
    ).skyoffset_frame()
    for frame in frames[1:]:
        frame.correction = np.asarray(geometry["guides"][frame.name]["offset_arcsec"])
    calibration = optical["exterior_calibration"]
    patches = []
    for placement in spec["placements_arcsec"]:
        center = np.asarray(placement)
        samples = tile_samples(
            frames, tangent, center, previous["scene_half_side_arcsec"]
        )
        samples = normalized(
            samples,
            np.asarray(prior["calibration_planes"]),
            np.asarray(prior["calibration_mad_scales"]),
        )
        counts = np.bincount(samples.exposure, minlength=4)
        if np.any(counts < 1):
            raise ValueError(
                f"native observation missing at frozen site {placement}: {counts}"
            )
        cov = covariance(samples, prior["fit_covariance"])
        patches.append(
            run_patch(
                samples,
                frames,
                tangent,
                center,
                previous,
                calibration,
                spec["stress"],
                cov,
            )
        )
        print(f"Finished native rows at {placement} arcsec east, north", flush=True)
    paths = [
        args.protocol,
        Path(__file__),
        *(
            Path(spec[k])
            for k in ("base_protocol", "base_scores", "calibration_scores")
        ),
    ]
    result = {
        "incident_flux": previous["scene"]["incident_flux"],
        "files_sha256": {str(path): sha256(path) for path in paths},
        "observations_sha256": identities,
        "torchsky_subject": identify_subject(),
        "elapsed_seconds": perf_counter() - start,
        "patches": patches,
    }
    output = json.dumps(result, indent=2, allow_nan=False)
    with args.json_out.open("x") as handle:
        handle.write(output + "\n")


if __name__ == "__main__":
    main()
