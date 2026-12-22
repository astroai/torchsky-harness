"""Jointly calibrate a native PSF and registration and replay frozen B278 injections."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from astropy.coordinates import SkyCoord
from scipy.optimize import least_squares

from benchmarks import _b278_flexible_fit as flex
from benchmarks._b278_flexible_guides import build_guide_stamps
from benchmarks.audit_b278_native_information import load_frames
from benchmarks.bench_b278_flux_recovery import (
    candidate_columns,
    digest_array,
    evaluate_arm,
)
from benchmarks.bench_b278_injection_stress import (
    optical_terms,
    prescribed_columns,
    read_json,
    render_truth,
    with_color,
)
from benchmarks.bench_b278_shared_sky import covariance, normalized, tile_samples
from torchsky_harness.subject import identify_subject, sha256


def compose_registration(initial, residual):
    """Compose the frozen correction after a fitted tangent-plane correction."""
    f, q = np.asarray(initial), np.asarray(residual)
    return f + q @ (np.eye(2) + f[1:])


def initial_psfs(frames, archive):
    return {
        e: flex.PSF(
            np.asarray(archive["frames"][f.name]["core_sigma_xy_pixel"]),
            np.asarray(archive["frames"][f.name]["wing_sigma_xy_pixel"]),
            archive["frames"][f.name]["wing_fraction"],
        )
        for e, f in enumerate(frames)
    }


def exported_response(frames, archive, result):
    by_name = {}
    for e, frame in enumerate(frames):
        old = archive["frames"][frame.name]
        if e not in result.psfs:
            by_name[frame.name] = old
            continue
        p = result.psfs[e]
        by_name[frame.name] = {
            "core_sigma_xy_pixel": np.asarray(p.core_sigma_xy_pixel).tolist(),
            "wing_sigma_xy_pixel": np.asarray(p.wing_sigma_xy_pixel).tolist(),
            "wing_fraction": float(p.wing_fraction),
            "registration_coefficients": compose_registration(
                old["registration_coefficients"], result.registration_coefficients[e]
            ).tolist(),
            "residual_registration_coefficients": np.asarray(
                result.registration_coefficients[e]
            ).tolist(),
        }
    return {"frames": by_name}


def independent_stamp(pixel, center, core, wing, weight):
    """Pixel integrals computed with tensor-product Gauss–Legendre quadrature."""
    nodes, mass = np.polynomial.legendre.leggauss(12)
    offsets = pixel[:, :, None] - center[None, :, None] + nodes[None, None, :] / 2

    def integrated(sigma):
        axis = np.exp(-0.5 * (offsets / sigma[None, :, None]) ** 2)
        return ((axis @ (mass / 2)) / (np.sqrt(2 * np.pi) * sigma)).prod(axis=1)

    return (1 - weight) * integrated(core) + weight * integrated(wing)


def simulate_guides(stamps, frames, archive, stress, varied, options):
    """Matched optical control on the same exterior support with independent guide noise."""
    output = []
    for stamp in stamps:
        e = stamp.exposure
        star_seed = int(stamp.star_id)
        star_rng = np.random.default_rng([options["simulation_seed"], star_seed])
        tangent_offset = star_rng.normal(
            0, options["simulated_centroid_sigma_arcsec"], size=2
        )
        center = stamp.jacobian @ tangent_offset
        local_rng = np.random.default_rng([options["simulation_seed"], star_seed, e, 1])
        guide = archive["frames"][frames[e].name]
        core, wing, w = optical_terms(e, guide, stress, varied)
        signal = independent_stamp(stamp.pixel_xy, center, core, wing, w)
        amplitude = local_rng.uniform(*options["simulated_amplitude_range"])
        slope = local_rng.normal(0, 0.08, size=2)
        counts = (
            amplitude * signal
            + stamp.pixel_xy @ slope
            + local_rng.standard_normal(len(signal))
        )
        output.append(replace(stamp, counts=counts))
    return output


def guide_centroid(stamp, psf):
    def residual(offset):
        return flex.profile_stamp(stamp, psf, star_offset=offset).residual

    estimate = least_squares(residual, np.zeros(2), bounds=(-0.5, 0.5))
    if not estimate.success:
        raise RuntimeError(f"held guide centroid did not converge for {stamp.star_id}")
    return estimate.x


def holdout_scores(stamps, psfs, registration):
    """Infer each held star's position in W1 and predict its other native stamps."""
    origins = {s.star_id: guide_centroid(s, psfs[0]) for s in stamps if s.exposure == 0}
    rows = {}
    for stamp in stamps:
        e = stamp.exposure
        if e not in psfs:
            continue
        position = origins[stamp.star_id]
        profile = flex.profile_stamp(
            stamp,
            psfs[e],
            star_offset=position,
            registration_coefficients=registration[e],
        )
        local = guide_centroid(stamp, psfs[e])
        delta = local - position - np.r_[1, stamp.field_xy] @ registration[e]
        central = np.linalg.norm(stamp.pixel_xy, axis=1) <= 2
        rows.setdefault(e, []).append(
            {
                "core_rms": float(np.mean(profile.residual[central] ** 2) ** 0.5),
                "stamp_rms": float(np.mean(profile.residual**2) ** 0.5),
                "separation_arcsec": float(np.linalg.norm(delta)),
                "positive_flux": bool(profile.amplitude > 0),
            }
        )
    return {
        str(e): {
            "count": len(data),
            "core_rms_median": median(r["core_rms"] for r in data),
            "stamp_rms_median": median(r["stamp_rms"] for r in data),
            "centroid_p90_arcsec": float(
                np.quantile([r["separation_arcsec"] for r in data], 0.9)
            ),
            "positive_flux_count": sum(r["positive_flux"] for r in data),
        }
        for e, data in rows.items()
    }


def calibrate(train, held, frames, archive, psfs, both, affine, max_nfev):
    if not both:
        train = [s for s in train if s.exposure < 2]
        held = [s for s in held if s.exposure < 2]
        psfs = {e: psfs[e] for e in (0, 1)}
    fitted = flex.fit_flexible_psf(train, psfs, fit_affine=affine, max_nfev=max_nfev)
    if not fitted.success:
        raise RuntimeError(
            f"joint PSF and registration fit did not converge: {fitted.message}"
        )
    init_registration = {e: np.zeros((3, 2)) for e in psfs}
    return {
        "response": exported_response(frames, archive, fitted),
        "training_pixels": sum(len(stamp.counts) for stamp in train),
        "training_stamps": len(train),
        "objective_half_sse": float(fitted.cost),
        "function_evaluations": int(fitted.nfev),
        "held_frozen": holdout_scores(held, psfs, init_registration),
        "held_flexible": holdout_scores(
            held, fitted.psfs, fitted.registration_coefficients
        ),
    }


def all_calibrations(frames, tangent, archive, stress, spec):
    guide_data = build_guide_stamps(
        frames, tangent, archive, stars_per_fold=spec["stars_per_fold"]
    )
    psfs = initial_psfs(frames, archive)
    fit = {}
    for suffix, both in (("wircam", False), ("joint", True)):
        fit[f"real_{suffix}"] = calibrate(
            guide_data.train,
            guide_data.held,
            frames,
            archive,
            psfs,
            both,
            spec["fitted_affine"],
            spec["max_nfev"],
        )
        print(f"Fitted real exterior guides for {suffix}", flush=True)
    for varied in (False, True):
        train = simulate_guides(guide_data.train, frames, archive, stress, varied, spec)
        held = simulate_guides(guide_data.held, frames, archive, stress, varied, spec)
        group = "stress" if varied else "nominal"
        for suffix, both in (("wircam", False), ("joint", True)):
            fit[f"matched_{group}_{suffix}"] = calibrate(
                train,
                held,
                frames,
                archive,
                psfs,
                both,
                spec["fitted_affine"],
                spec["max_nfev"],
            )
        print(
            f"Fitted matched synthetic exterior guides for {group} optics", flush=True
        )
    return fit, guide_data.diagnostics


def frozen_injections(samples, frames, tangent, center, old_protocol, archive, stress):
    injections = {}
    for psf in (False, True):
        ref = render_truth(
            samples,
            frames,
            tangent,
            center,
            old_protocol,
            archive,
            stress,
            psf,
            False,
            stress["diffuse_quadrature_orders"][1],
        )
        moved = render_truth(
            samples,
            frames,
            tangent,
            center,
            old_protocol,
            archive,
            stress,
            psf,
            True,
            2,
        )
        injections[psf, False] = ref
        injections[psf, True] = np.column_stack((moved, ref[:, 2]))
    return injections


def evaluate_patch(
    samples,
    frames,
    tangent,
    center,
    old_protocol,
    archive,
    stress,
    cov,
    old_patch,
    fits,
):
    sample_hash = digest_array(
        samples.native_xy, samples.xy, samples.exposure, samples.values
    )
    if sample_hash != old_patch["native_rows_sha256"]:
        raise ValueError(f"frozen native rows changed at {center}")
    injected = frozen_injections(
        samples, frames, tangent, center, old_protocol, archive, stress
    )
    designs = {}
    for label, fitted in fits.items():
        designs[label] = candidate_columns(
            samples, frames, tangent, center, old_protocol, fitted["response"], "joint"
        )
    cases = []
    for psf, color, epoch in product((False, True), repeat=3):
        factors = {"psf": psf, "color": color, "epoch": epoch}
        old = next(c for c in old_patch["cases"] if c["factors"] == factors)
        truth = injected[psf, epoch]
        if color:
            truth = with_color(truth, samples, stress)
        if digest_array(truth) != old["injected_native_sha256"]:
            raise ValueError(f"frozen injected pixels changed at {center}, {factors}")
        levels = {
            "frozen_wircam": old["results"]["wircam"],
            "frozen_joint": old["results"]["joint_prescribed"],
        }
        group = "stress" if psf else "nominal"
        for mode in ("real", "matched"):
            for suffix, both in (("wircam", False), ("joint", True)):
                key = (
                    f"{mode}_{group}_{suffix}"
                    if mode == "matched"
                    else f"{mode}_{suffix}"
                )
                response = fits[key]["response"]
                columns = designs[key]
                if both:
                    columns = prescribed_columns(
                        columns,
                        samples,
                        frames,
                        tangent,
                        center,
                        old_protocol,
                        response,
                        stress,
                        color,
                        epoch,
                    )
                levels[f"{mode}_{suffix}"] = evaluate_arm(
                    samples, columns, truth, cov, center, old_protocol, both, False
                )
        cases.append(
            {
                "factors": factors,
                "injected_native_sha256": old["injected_native_sha256"],
                "arms": levels,
            }
        )
    return {
        "center_east_north_arcsec": center.tolist(),
        "native_rows_sha256": sample_hash,
        "cases": cases,
    }


def metrics(arm):
    blend, diffuse = (arm["injections"][k] for k in ("blend", "diffuse"))
    return np.array(
        [
            abs(blend["forced_flux_throughput"] - 1),
            abs(blend["incident_aperture_throughput"] - 1),
            abs(diffuse["incident_aperture_throughput"] - 1),
            blend["held_budget"]["w2"]["relative_l2_sum_vs_truth"],
            diffuse["held_budget"]["w2"]["relative_l2_sum_vs_truth"],
        ]
    )


def summarize(patches):
    names = [
        "blend_forced_error",
        "blend_aperture_error",
        "diffuse_aperture_error",
        "blend_w2_l2",
        "diffuse_w2_l2",
    ]
    group = []
    for psf, color, epoch in product((False, True), repeat=3):
        factors = {"psf": psf, "color": color, "epoch": epoch}
        arms = [
            next(c["arms"] for c in p["cases"] if c["factors"] == factors)
            for p in patches
        ]
        by_arm = {name: np.stack([metrics(a[name]) for a in arms]) for name in arms[0]}
        contrasts = {}
        for joint, baseline in (
            ("frozen_joint", "frozen_wircam"),
            ("real_joint", "real_wircam"),
            ("matched_joint", "matched_wircam"),
            ("real_joint", "frozen_joint"),
            ("matched_joint", "frozen_joint"),
        ):
            delta = by_arm[joint] - by_arm[baseline]
            contrasts[f"{joint}_vs_{baseline}"] = {
                name: {
                    "median_delta": float(np.median(col)),
                    "better_count": int((col < -1e-10).sum()),
                }
                for name, col in zip(names, delta.T, strict=True)
            }
        group.append(
            {
                "factors": factors,
                "median": {
                    name: dict(zip(names, np.median(row, axis=0).tolist(), strict=True))
                    for name, row in by_arm.items()
                },
                "paired": contrasts,
            }
        )
    return group


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    spec = read_json(args.protocol)
    factorial_path, scores_path = (
        Path(spec[k]) for k in ("factorial_protocol", "factorial_scores")
    )
    factorial, old_scores = read_json(factorial_path), read_json(scores_path)
    for path in (
        factorial_path,
        *(
            Path(factorial[key])
            for key in ("base_protocol", "base_scores", "calibration_scores")
        ),
    ):
        if sha256(path) != old_scores["files_sha256"][str(path)]:
            raise ValueError(f"frozen B278 source changed: {path}")
    protocol, priors, optical = (
        read_json(factorial[key])
        for key in ("base_protocol", "base_scores", "calibration_scores")
    )
    geometry_path = Path(protocol["native_information_scores"])
    if sha256(geometry_path) != priors["prior_information_sha256"]:
        raise ValueError("frozen geometry changed")
    geometry = read_json(geometry_path)
    frames, identities = load_frames(read_json(protocol["native_information_protocol"]))
    if identities != old_scores["observations_sha256"]:
        raise ValueError("frozen native data changed")
    tangent = SkyCoord(
        *geometry["origin_icrs_deg"], unit="deg", frame="icrs"
    ).skyoffset_frame()
    for frame in frames[1:]:
        frame.correction = np.asarray(geometry["guides"][frame.name]["offset_arcsec"])
    archive = optical["exterior_calibration"]
    stress = factorial["stress"]
    fits, diagnostics = all_calibrations(frames, tangent, archive, stress, spec)
    patches = []
    for old_patch in old_scores["patches"]:
        center = np.asarray(old_patch["center_east_north_arcsec"])
        samples = tile_samples(
            frames, tangent, center, protocol["scene_half_side_arcsec"]
        )
        samples = normalized(
            samples,
            np.asarray(priors["calibration_planes"]),
            np.asarray(priors["calibration_mad_scales"]),
        )
        cov = covariance(samples, priors["fit_covariance"])
        patches.append(
            evaluate_patch(
                samples,
                frames,
                tangent,
                center,
                protocol,
                archive,
                stress,
                cov,
                old_patch,
                fits,
            )
        )
        print(f"Replayed frozen placement {center.tolist()}", flush=True)
    result = {
        "torchsky_subject": identify_subject(),
        "elapsed_seconds": perf_counter() - start,
        "protocol_sha256": sha256(args.protocol),
        "source_sha256": sha256(Path(__file__)),
        "frozen_score_sha256": sha256(scores_path),
        "observations_sha256": identities,
        "guide_selection": diagnostics,
        "calibration": fits,
        "statistics": summarize(patches),
        "patches": patches,
    }
    output = json.dumps(result, indent=2, allow_nan=False)
    with args.json_out.open("x") as handle:
        handle.write(output + "\n")


if __name__ == "__main__":
    main()
