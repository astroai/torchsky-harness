"""Attribute B278 injection losses and replay exterior-calibrated native operators."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from astropy.coordinates import SkyCoord
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.special import ndtr

from benchmarks import _b278_joint_scene as gls
from benchmarks.audit_b278_native_information import load_frames, sky_in_frame
from benchmarks.bench_b278_shared_sky import (
    covariance,
    injection_columns,
    jacobian_scale,
    normalized,
    plane,
    scene_columns,
    tile_samples,
)
from torchsky_harness.subject import sha256


def atlas(protocol):
    p = protocol["scene"]
    grid = np.arange(-3.6, 3.61, 0.9)
    ax, ay = np.meshgrid(grid, grid)
    xy = np.vstack(
        (
            p["pair_positions_arcsec"],
            [p["diffuse_center_arcsec"]],
            np.column_stack((ax.ravel(), ay.ravel())),
        )
    )
    sigma = np.r_[[0.0, 0.0, p["fit_diffuse_sigma_arcsec"]], np.full(ax.size, 0.12)]
    return xy, sigma


def pixel_integral(pixel_xy, centers, sigma_xy):
    """Analytically integrate each axis-aligned normalized Gaussian over native pixels."""
    d = -abs(pixel_xy[:, None, :] - centers[None, :, :])
    return (ndtr((d + 0.5) / sigma_xy) - ndtr((d - 0.5) / sigma_xy)).prod(axis=2)


def candidate_columns(samples, frames, tangent, center, protocol, calibration, variant):
    if variant == "archive":
        return scene_columns(samples, frames, tangent, center, protocol)
    at, intrinsic = atlas(protocol)
    p = protocol["scene"]
    use_shift = variant in {"registration", "joint"}
    use_psf = variant in {"psf", "joint"}
    matrix = np.zeros((len(samples.xy), len(at)))
    for e, frame in enumerate(frames):
        rows = samples.exposure == e
        response = calibration["frames"][frame.name]
        source = center + at
        if use_shift:
            registration = np.asarray(response["registration_coefficients"])
            source = (
                source + np.column_stack((np.ones(len(source)), source)) @ registration
            )
        positions = sky_in_frame(frame, source, tangent)
        area_scale = jacobian_scale(frame, tangent, center)
        if use_psf:
            core = np.asarray(response["core_sigma_xy_pixel"])
            wing = np.asarray(response["wing_sigma_xy_pixel"])
            wing_fraction = response["wing_fraction"]
        else:
            nominal = area_scale * p["fit_fwhm_arcsec"][e // 2] / np.sqrt(8 * np.log(2))
            core = np.repeat(nominal, 2)
            wing = np.hypot(core, 1.25 * area_scale)
            wing_fraction = p["fit_wing_fraction"]
        source_sig = intrinsic[:, None] * area_scale
        a = pixel_integral(
            samples.native_xy[rows], positions, np.hypot(core, source_sig)
        )
        b = pixel_integral(
            samples.native_xy[rows], positions, np.hypot(wing, source_sig)
        )
        matrix[rows] = p["normalized_camera_gain"][e // 2] * (
            (1 - wing_fraction) * a + wing_fraction * b
        )
    return matrix


def optics_atlas_apertures(protocol):
    """Incident soft apertures defined before projection into a detector."""
    locations, sigmas = atlas(protocol)
    identity = np.eye(2)
    model_var = sigmas[:, None, None] ** 2 * identity
    p = protocol["scene"]
    true_locations = np.asarray(
        [*p["pair_positions_arcsec"], p["diffuse_center_arcsec"]]
    )
    true_var = np.zeros((3, 2, 2))
    angle = 0.43
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    true_var[2] = (
        rotation
        @ np.diag(np.asarray(p["truth_diffuse_sigmas_arcsec"]) ** 2)
        @ rotation.T
    )

    def integrate(xy, var, position, scale):
        width = var + scale**2 * identity
        d = xy - position
        quad = np.einsum("ni,nij,nj->n", d, np.linalg.inv(width), d)
        return scale**2 / np.sqrt(np.linalg.det(width)) * np.exp(-0.5 * quad)

    def weights(xy, cov):
        blend_center = true_locations[:2].mean(0)
        diffuse_center = true_locations[2]
        narrow, broad = 0.85, 1.7
        return np.stack(
            (
                integrate(xy, cov, blend_center, 0.8),
                integrate(xy, cov, diffuse_center, narrow)
                - (narrow / broad) ** 2 * integrate(xy, cov, diffuse_center, broad),
            )
        )

    return weights(locations, model_var), weights(true_locations, true_var)


def signed_projection(reference, terms):
    scale = reference @ reference
    if scale <= 0:
        raise ValueError("injection has no power on retained pixels")
    fractions = {
        name: float(reference @ predicted / scale) for name, predicted in terms.items()
    }
    reconstructed = np.sum(list(terms.values()), axis=0)
    return {
        "aligned_fraction": fractions,
        "relative_l2_sum_vs_truth": float(
            np.linalg.norm(reconstructed - reference) / np.sqrt(scale)
        ),
    }


def restriction_controls(x, nuisance, values, added, cov, base, forced):
    """Freeze matched baseline coefficients, or release the named nonnegative bound."""
    atlas = np.ones(x.shape[1], dtype=bool)
    atlas[forced] = False
    frozen_bkg = nuisance @ base.nuisance
    frozen_sky = x[:, atlas] @ base.sky[atlas]
    tests = {}
    # Preserve the original positive solve for all columns except the explicitly
    # signed templates, whose amplitudes join the unconstrained nuisance block.
    expanded = np.column_stack((nuisance, x[:, forced]))
    signed_base = gls.fit_shared_scene(x[:, atlas], expanded, values, cov)
    signed_injected = gls.fit_shared_scene(x[:, atlas], expanded, values + added, cov)
    tests["forced_signed"] = (
        signed_injected.nuisance[-len(forced) :] - signed_base.nuisance[-len(forced) :]
    )
    fit = gls.fit_shared_scene(x, None, values + added - frozen_bkg, cov)
    tests["planes_fixed_to_baseline"] = fit.sky[forced] - base.sky[forced]
    fit = gls.fit_shared_scene(x[:, forced], nuisance, values + added - frozen_sky, cov)
    tests["other_sky_fixed_to_baseline"] = fit.sky - base.sky[forced]
    exact = gls.fit_shared_scene(
        x[:, forced], None, values + added - frozen_sky - frozen_bkg, cov
    )
    tests["other_sky_and_planes_fixed_to_baseline"] = exact.sky - base.sky[forced]
    out = {arm: coeff.tolist() for arm, coeff in tests.items()}
    out["forced_signed_baseline_level"] = signed_base.nuisance[-len(forced) :].tolist()
    out["forced_signed_injected_level"] = signed_injected.nuisance[
        -len(forced) :
    ].tolist()
    return out


def retained_norms(x, nuisance, factor, forced, active):
    selected = np.ones(x.shape[1], dtype=bool)
    selected[forced] = False
    whitened = solve_triangular(factor, x[:, forced], lower=True)
    out = {}
    for label, columns in (
        ("planes", nuisance),
        (
            "planes_and_active_other_sky",
            np.column_stack((nuisance, x[:, selected & active])),
        ),
    ):
        block = solve_triangular(factor, columns, lower=True)
        compensated = whitened - block @ np.linalg.lstsq(block, whitened, rcond=None)[0]
        out[label] = (
            np.linalg.norm(compensated, axis=0) / np.linalg.norm(whitened, axis=0)
        ).tolist()
    return out


def evaluate_arm(
    samples, x, injected, covariance_full, center, protocol, both, diagnostic
):
    e, y = samples.exposure, samples.values
    t = (e % 2 == 0) if both else (e == 0)
    targets = {"w2": e == 1}
    if both:
        targets["v2"] = e == 3
    local = plane((samples.xy - center) * 5)
    nuisance = np.column_stack(
        [local * (e == item)[:, None] for item in ((0, 2) if both else (0,))]
    )
    cov = covariance_full[np.ix_(t, t)]
    factor = cholesky(cov, lower=True)

    def whiten(values):
        return solve_triangular(factor, values, lower=True)

    xt, nt = x[t], nuisance[t]
    base = gls.fit_shared_scene(xt, nt, y[t], cov)
    conditioning = {
        name: cho_solve((factor, True), covariance_full[np.ix_(t, mask)]).T
        for name, mask in targets.items()
    }
    model_weights, true_weights = optics_atlas_apertures(protocol)
    flux = np.asarray(protocol["scene"]["incident_flux"])
    real = {}
    for name, mask in targets.items():
        err = y[mask] - x[mask] @ base.sky - conditioning[name] @ base.residual
        real[name] = {
            "pixels": int(mask.sum()),
            "conditional_rms": float(np.mean(err**2) ** 0.5),
        }
    results = {}
    for row, name in enumerate(("blend", "diffuse")):
        forced = np.array([0, 1] if name == "blend" else [2])
        added = injected[:, forced].sum(1)
        fitted = gls.fit_shared_scene(xt, nt, y[t] + added[t], cov)
        dsky = fitted.sky - base.sky
        dplane = fitted.nuisance - base.nuisance
        dres = fitted.residual - base.residual
        terms = {
            "forced_pair": x[:, :2] @ dsky[:2],
            "diffuse_template": x[:, 2] * dsky[2],
            "other_atlas": x[:, 3:] @ dsky[3:],
        }
        trained = {key: value[t] for key, value in terms.items()}
        trained["local_planes"] = nt @ dplane
        trained["unexplained_residual"] = dres
        train_budget = signed_projection(
            whiten(added[t]), {k: whiten(v) for k, v in trained.items()}
        )
        held = {}
        for target, mask in targets.items():
            prediction = {k: v[mask] for k, v in terms.items()}
            sky = np.sum(list(prediction.values()), axis=0)
            prediction["conditional_residual"] = conditioning[target] @ dres
            budget = signed_projection(added[mask], prediction)
            held[target] = {
                "pixels": int(mask.sum()),
                "sky_relative_l2": float(
                    np.linalg.norm(added[mask] - sky) / np.linalg.norm(added[mask])
                ),
                **budget,
            }
        contribution = model_weights[row] * dsky
        aperture_truth = float(true_weights[row, forced] @ flux[forced])
        record = {
            "forced_flux_base": base.sky[forced].tolist(),
            "forced_flux_injected": fitted.sky[forced].tolist(),
            "forced_flux_delta": dsky[forced].tolist(),
            "forced_flux_throughput": float(dsky[forced].sum() / flux[forced].sum()),
            "incident_aperture_throughput": float(contribution.sum() / aperture_truth),
            "incident_aperture_by_component": {
                "forced_pair": float(contribution[:2].sum() / aperture_truth),
                "diffuse_template": float(contribution[2] / aperture_truth),
                "other_atlas": float(contribution[3:].sum() / aperture_truth),
            },
            "train_whitened_budget": train_budget,
            "held_budget": held,
        }
        if diagnostic:
            record["controls"] = restriction_controls(
                xt, nt, y[t], added[t], cov, base, forced
            )
            record["retained_whitened_column_norm"] = retained_norms(
                xt, nt, factor, forced, (base.sky + fitted.sky) > 1e-8
            )
            record["objective_half_gradient_forced"] = {
                "base": (
                    -xt[:, forced].T @ cho_solve((factor, True), base.residual)
                ).tolist(),
                "injected": (
                    -xt[:, forced].T @ cho_solve((factor, True), fitted.residual)
                ).tolist(),
            }
        results[name] = record
    return {"real_held": real, "injections": results}


def digest_array(*arrays):
    h = hashlib.sha256()
    for array in arrays:
        arr = np.ascontiguousarray(array)
        h.update(repr((arr.shape, arr.dtype.str)).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def verify_original(results, expected):
    for name, label in (("wircam", "wircam_only_shared"), ("joint", "both_shared")):
        found = results[name]
        old = expected["results"][label]
        for kind, key, shift in (
            ("blend", "pair_total_fractional_error", 1),
            ("diffuse", "diffuse_template_throughput", 0),
        ):
            np.testing.assert_allclose(
                found["injections"][kind]["forced_flux_throughput"],
                old["injections"][kind][key] + shift,
                atol=1e-8,
                rtol=0,
            )
        np.testing.assert_allclose(
            found["real_held"]["w2"]["conditional_rms"],
            old["real_held"]["w2"]["conditional"]["rms"],
            atol=1e-8,
            rtol=0,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--archive-only", action="store_true")
    args = parser.parse_args()
    started = perf_counter()
    run_protocol = json.loads(args.protocol.read_text())
    old_protocol_path = Path(run_protocol["frozen_protocol"])
    old_score_path = Path(run_protocol["frozen_scores"])
    protocol = json.loads(old_protocol_path.read_text())
    old = json.loads(old_score_path.read_text())
    if sha256(old_protocol_path) != old["protocol_sha256"]:
        raise ValueError("archived science score refers to a different protocol")
    prior = Path(protocol["native_information_scores"])
    if sha256(prior) != old["prior_information_sha256"]:
        raise ValueError("archived registration differs from the frozen science score")
    geometry = json.loads(prior.read_text())
    frames, identities = load_frames(
        json.loads(Path(protocol["native_information_protocol"]).read_text())
    )
    if old["input_sha256"] != identities:
        raise ValueError("fresh native samples differ from the archived inputs")
    tangent = SkyCoord(
        *geometry["origin_icrs_deg"], unit="deg", frame="icrs"
    ).skyoffset_frame()
    for frame in frames[1:]:
        frame.correction = np.asarray(geometry["guides"][frame.name]["offset_arcsec"])
    frozen = []
    for boundary, expected in zip(
        protocol["scene_centers"], old["scene_validation"], strict=True
    ):
        center = np.asarray(boundary)
        samples = tile_samples(
            frames, tangent, center, protocol["scene_half_side_arcsec"]
        )
        samples = normalized(
            samples,
            np.asarray(old["calibration_planes"]),
            np.asarray(old["calibration_mad_scales"]),
        )
        draws = injection_columns(samples, frames, tangent, center, protocol, order=56)
        # Keep even the covariance coordinates fixed across every response arm.
        matrix = covariance(samples, old["fit_covariance"])
        frozen.append((boundary, expected, center, samples, draws, matrix))
    variants = ("archive",)
    calibration = None
    if not args.archive_only:
        from benchmarks._b278_exterior_calibration import calibrate_exterior

        calibration = calibrate_exterior(frames, tangent, protocol | run_protocol)
        variants = ("archive", "registration", "psf", "joint")
    patches = []
    for boundary, expected, center, samples, draws, matrix in frozen:
        results = {}
        for variant in variants:
            design = candidate_columns(
                samples, frames, tangent, center, protocol, calibration, variant
            )
            results[variant] = {
                arm: evaluate_arm(
                    samples,
                    design,
                    draws,
                    matrix,
                    center,
                    protocol,
                    both,
                    variant in {"archive", "joint"},
                )
                for arm, both in (("wircam", False), ("joint", True))
            }
        verify_original(results["archive"], expected)
        patches.append(
            {
                "center_east_north_arcsec": boundary,
                "frozen_native_samples_sha256": digest_array(
                    samples.native_xy, samples.xy, samples.exposure, samples.values
                ),
                "frozen_injected_native_columns_sha256": digest_array(draws),
                "rows_by_exposure": np.bincount(samples.exposure).tolist(),
                "results": results,
            }
        )
    result = {
        "elapsed_seconds": perf_counter() - started,
        "frozen_replay_verified": True,
        "protocol_sha256": sha256(args.protocol),
        "source_sha256": sha256(Path(__file__)),
        "frozen_scores_sha256": sha256(old_score_path),
        "observations_sha256": identities,
        "exterior_calibration": calibration,
        "patches": patches,
    }
    output = json.dumps(result, indent=2, allow_nan=False)
    with args.json_out.open("x") as stream:
        stream.write(output + "\n")


if __name__ == "__main__":
    main()
