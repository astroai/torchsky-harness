"""Validate a shared residual covariance and fit a conditional B278 incident sky."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from astropy.coordinates import SkyCoord
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from benchmarks import _b278_joint_scene as gls
from benchmarks import _b278_shared_residual as gp
from benchmarks import _shared_sky_injection_truth as truth
from benchmarks._b278_patch_information import integrate_gaussian
from benchmarks.audit_b278_anchor_support import inside_mask
from benchmarks.audit_b278_native_information import (
    load_frames,
    sky_in_frame,
    tangent_positions,
)
from torchsky_harness.subject import sha256


@dataclass
class Samples:
    xy: np.ndarray
    native_xy: np.ndarray
    camera: np.ndarray
    exposure: np.ndarray
    values: np.ndarray

    def take(self, selection):
        return Samples(*(array[selection] for array in vars(self).values()))


def stack(samples):
    return Samples(
        *(
            np.concatenate(items)
            for items in zip(*(vars(s).values() for s in samples), strict=True)
        )
    )


def verify_tile_roles(protocol):
    """Reject overlapping calibration, evaluation, and scene experiment tiles."""
    background = protocol["background_half_side_arcsec"]
    scene = protocol["scene_half_side_arcsec"]
    groups = (
        (protocol["covariance_fit_centers"], background),
        (protocol["covariance_evaluation_centers"], background),
        (protocol["scene_centers"], scene),
    )
    tiles = [
        (np.asarray(c, dtype=float), extent)
        for centers, extent in groups
        for c in centers
    ]
    for i, (a, width) in enumerate(tiles):
        for b, other_width in tiles[:i]:
            if np.max(abs(a - b)) <= width + other_width:
                raise ValueError("B278 warm-up and held sky tiles touch or overlap")


def tile_samples(frames, tangent, center, half_side):
    corners = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]]) * half_side + center
    parts = []
    for e, f in enumerate(frames):
        mapped = sky_in_frame(f, corners, tangent)
        lo = np.maximum(0, np.floor(mapped.min(0)).astype(int) - 2)
        hi = np.minimum(f.live.shape[::-1], np.ceil(mapped.max(0)).astype(int) + 3)
        x, y = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]))
        native_xy = np.column_stack((x.ravel(), y.ravel()))
        xy = tangent_positions(f, native_xy, tangent)
        use = np.max(abs(xy - center), axis=1) <= half_side
        for peer in frames:
            q = sky_in_frame(peer, xy, tangent)
            use &= inside_mask(peer.wcs, peer.live, peer.wcs.pixel_to_world(*q.T))
        native_xy = native_xy[use]
        parts.append(
            Samples(
                xy[use],
                native_xy,
                np.full(use.sum(), e // 2),
                np.full(use.sum(), e),
                f.image[tuple(native_xy[:, ::-1].T)].astype(float),
            )
        )
    return stack(parts)


def selected_background(tile, peak_tree, protocol, rng):
    # The W1/V1 source mask and native quality masks are frozen for W2/V2.
    distances = peak_tree.query(tile.xy)[0]
    selections = []
    number = protocol["background_pixels_per_tile_exposure"]
    for e in range(4):
        supported = np.flatnonzero(
            (tile.exposure == e) & (distances > protocol["source_guard_arcsec"])
        )
        if len(supported) < number:
            raise ValueError(f"exposure {e} has too few eligible background rows")
        selections.append(np.sort(rng.choice(supported, number, replace=False)))
    return tile.take(np.concatenate(selections))


def fit_exterior_levels(calibration):
    """Robust training-only plane and MAD scale per exposure in stored count units."""
    levels, scales = [], []
    for e in range(4):
        chosen = calibration.exposure == e
        xy, y = calibration.xy[chosen], calibration.values[chosen]
        target = y - np.median(y)
        design = plane(xy)
        pars = np.linalg.lstsq(design, target, rcond=None)[0]
        for _ in range(30):
            residual = target - design @ pars
            scale = 1.4826 * np.median(abs(residual - np.median(residual)))
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("invalid training background scale")
            weights = np.sqrt(
                np.minimum(
                    1, (1.345 * scale) / np.maximum(abs(residual), np.finfo(float).tiny)
                )
            )
            updated = np.linalg.lstsq(
                design * weights[:, None], target * weights, rcond=None
            )[0]
            if np.linalg.norm(updated - pars) <= 1e-8 * scale:
                pars = updated
                break
            pars = updated
        levels.append(pars + [np.median(y), 0, 0])
        scales.append(scale)
    return np.asarray(levels), np.asarray(scales)


def plane(xy):
    return np.column_stack((np.ones(len(xy)), xy / 20))


def normalized(samples, levels, scales):
    values = samples.values - (plane(samples.xy) * levels[samples.exposure]).sum(1)
    return Samples(
        samples.xy,
        samples.native_xy,
        samples.camera,
        samples.exposure,
        values / scales[samples.exposure],
    )


def covariance(samples, fit):
    return gp.shared_covariance(
        samples.xy,
        samples.camera,
        samples.exposure,
        samples.xy,
        samples.camera,
        samples.exposure,
        fit,
        diagonal_noise=True,
    )


def restrictions(full, exposure):
    return {
        "diagonal": np.diag(np.diag(full)),
        "per_exposure": full * (exposure[:, None] == exposure[None, :]),
        "shared": full,
    }


def prediction_terms(matrix, train, held):
    return (
        matrix[np.ix_(train, train)],
        matrix[np.ix_(held, train)],
        matrix[np.ix_(held, held)],
    )


def prediction_score(error, covariance_held):
    factor = cholesky(covariance_held, lower=True)
    z = solve_triangular(factor, error, lower=True)
    point_z = error / np.sqrt(np.diag(covariance_held))
    return {
        "pixels": len(error),
        "lpd_per_pixel": float(
            -0.5 * np.mean(z**2 + 2 * np.log(np.diag(factor)) + np.log(2 * np.pi))
        ),
        "whitened_rms": float(np.mean(z**2) ** 0.5),
        "whitened_mean": float(z.mean()),
        "marginal_95_fraction": float(np.mean(abs(point_z) <= 1.96)),
        "rms": float(np.mean(error**2) ** 0.5),
    }


def cross_validated_scale(tiles):
    """Estimate a conditional variance scale using calibration tiles only."""
    rows = []
    for i, held_tile in enumerate(tiles):
        train = stack([tile for j, tile in enumerate(tiles) if i != j])
        levels, scales = fit_exterior_levels(train)
        fit_data = normalized(train, levels, scales)
        fit = gp.fit_shared_covariance(
            fit_data.xy, fit_data.camera, fit_data.exposure, fit_data.values
        )
        tile = normalized(held_tile, levels, scales)
        train_rows = tile.exposure % 2 == 0
        tt, ht, hh = prediction_terms(covariance(tile, fit), train_rows, ~train_rows)
        predicted, conditional = gls.conditional_prediction(
            tile.values[train_rows], tt, ht, hh
        )
        score = prediction_score(tile.values[~train_rows] - predicted, conditional)
        rows.append(
            {
                "calibration_tile": i,
                "rows": score["pixels"],
                "mean_squared_whitened_residual": score["whitened_rms"] ** 2,
                "covariance_fit_converged": fit["fit_metrics"]["converged"],
            }
        )
    scale = sum(row["rows"] * row["mean_squared_whitened_residual"] for row in rows)
    scale /= sum(row["rows"] for row in rows)
    return {"multiplier": float(scale), "leave_one_tile_out": rows}


def evaluate_covariance(samples, fit, camera_only_fit, cv_scale):
    matrices = restrictions(covariance(samples, fit), samples.exposure)
    matrices["camera_only_shared"] = covariance(samples, camera_only_fit)
    matrices["shared_cv_scale"] = matrices["shared"] * cv_scale
    e = samples.exposure
    results = {}
    for label, tr, te in (
        ("wircam", e == 0, e == 1),
        ("vircam", e == 2, e == 3),
        ("joint", e % 2 == 0, e % 2 == 1),
        ("wircam_target_both_training", e % 2 == 0, e == 1),
    ):
        results[label] = {}
        for arm, matrix in matrices.items():
            tt, ht, hh = prediction_terms(matrix, tr, te)
            predicted, conditional = gls.conditional_prediction(
                samples.values[tr], tt, ht, hh
            )
            results[label][arm] = prediction_score(
                samples.values[te] - predicted, conditional
            )
            results[label][arm]["marginal"] = prediction_score(samples.values[te], hh)
    return results


def texture_injection(samples, fit, camera_only_fit, cv_scale, rng, draws):
    """Independent Matérn-3/2 shared texture plus white noise on the real rows."""
    d = cdist(samples.xy, samples.xy)
    q = np.sqrt(3) * d / 0.47
    gain = np.where(samples.camera == 0, 1.0, 0.8)
    k_true = 0.6 * gain[:, None] * gain[None, :] * (1 + q) * np.exp(-q)
    k_true += np.eye(len(d)) * 0.24
    perturb = cholesky(k_true, lower=True) @ rng.standard_normal((len(d), draws))
    tr, te = samples.exposure % 2 == 0, samples.exposure % 2 == 1
    # Linearity makes the base-subtracted conditional interpolant identical to
    # conditioning directly on injected increments. This is a covariance check.
    scores = {}
    matrices = restrictions(covariance(samples, fit), samples.exposure)
    matrices["camera_only_shared"] = covariance(samples, camera_only_fit)
    matrices["shared_cv_scale"] = matrices["shared"] * cv_scale
    matrices["truth_oracle"] = k_true
    for arm, matrix in matrices.items():
        tt, ht, hh = prediction_terms(matrix, tr, te)
        _, conditional = gls.conditional_prediction(np.zeros(tr.sum()), tt, ht, hh)
        predicted = ht @ cho_solve((cholesky(tt, lower=True), True), perturb[tr])
        sd = np.sqrt(np.diag(conditional))[:, None]
        raw = perturb[te] - predicted
        factor = cholesky(conditional, lower=True)
        standardized = solve_triangular(factor, raw, lower=True)
        per_draw_coverage = (abs(raw) <= 1.96 * sd).mean(axis=0)
        scores[arm] = {
            "draws": draws,
            "held_pixels_per_draw": int(te.sum()),
            "rms": float(np.mean(raw**2) ** 0.5),
            "marginal_95_fraction": float(per_draw_coverage.mean()),
            "marginal_95_fraction_mc_se": float(
                per_draw_coverage.std(ddof=1) / np.sqrt(draws)
            ),
            "whitened_rms": float(np.mean(standardized**2) ** 0.5),
        }
    return scores


def jacobian_scale(frame, tangent, center):
    h = 0.01
    offsets = np.vstack((np.eye(2) * h, -np.eye(2) * h))
    support = sky_in_frame(frame, center + offsets, tangent)
    return np.sqrt(abs(np.linalg.det((support[:2] - support[2:]) / (2 * h))))


def scene_columns(samples, frames, tangent, center, protocol):
    p = protocol["scene"]
    grid = np.arange(-3.6, 3.61, 0.9)
    ax, ay = np.meshgrid(grid, grid)
    atlas = np.column_stack((ax.ravel(), ay.ravel()))
    local = np.vstack((p["pair_positions_arcsec"], [p["diffuse_center_arcsec"]], atlas))
    sigma = np.r_[[0.0, 0.0, p["fit_diffuse_sigma_arcsec"]], np.full(len(atlas), 0.12)]
    scene = np.zeros((len(samples.xy), len(local)))
    for e, frame in enumerate(frames):
        use = samples.exposure == e
        optical = p["fit_fwhm_arcsec"][e // 2] / np.sqrt(8 * np.log(2))
        scale = jacobian_scale(frame, tangent, center)
        positions = sky_in_frame(frame, center + local, tangent)
        core = integrate_gaussian(
            samples.native_xy[use], positions, scale * np.sqrt(optical**2 + sigma**2)
        )
        wing = integrate_gaussian(
            samples.native_xy[use],
            positions,
            scale * np.sqrt(optical**2 + sigma**2 + 1.25**2),
        )
        wm = p["fit_wing_fraction"]
        scene[use] = p["normalized_camera_gain"][e // 2] * ((1 - wm) * core + wm * wing)
    return scene


def injection_columns(samples, frames, tangent, center, protocol, order):
    p = protocol["scene"]
    source_params = [
        (p["pair_positions_arcsec"][0], (0.0, 0.0), 0.0),
        (p["pair_positions_arcsec"][1], (0.0, 0.0), 0.0),
        (p["diffuse_center_arcsec"], tuple(p["truth_diffuse_sigmas_arcsec"]), 0.43),
    ]
    components = [
        truth.GaussianComponent(tuple(center + q), float(f), sig, ang)
        for (q, sig, ang), f in zip(source_params, p["incident_flux"], strict=True)
    ]
    result = np.zeros((len(samples.xy), len(source_params)))
    for e, frame in enumerate(frames):
        use = samples.exposure == e
        c = e // 2
        scale = jacobian_scale(frame, tangent, center)
        width = p["truth_core_sigma_arcsec"][c] * scale
        optics = truth.GaussianMixturePSF(
            (1 - p["truth_wing_fraction"][c], p["truth_wing_fraction"][c]),
            ((width * 1.05, width * 0.96), (scale * 1.47, scale * 1.24)),
        )

        def forward(xy, exposure=frame):
            return sky_in_frame(exposure, xy, tangent)

        operator = SimpleNamespace(
            forward_xy=forward, throughput=p["normalized_camera_gain"][c]
        )
        result[use] = truth.render_components(
            components, operator, samples.native_xy[use], optics, order=order
        ).T
    return result


def arms(samples, fit):
    e = samples.exposure
    c = restrictions(covariance(samples, fit), e)
    train = e % 2 == 0
    return {
        "wircam_only_shared": (e == 0, c["shared"]),
        "both_diagonal": (train, c["diagonal"]),
        "both_per_exposure": (train, c["per_exposure"]),
        "both_shared": (train, c["shared"]),
        "both_separate_camera_skies": (train, c["shared"]),
    }


def evaluate_scene(samples, frames, tangent, center, fit, protocol):
    x = scene_columns(samples, frames, tangent, center, protocol)
    injected = injection_columns(samples, frames, tangent, center, protocol, order=56)
    check = injection_columns(samples, frames, tangent, center, protocol, order=40)
    local = plane((samples.xy - center) * 5)
    e = samples.exposure
    nuisance = np.column_stack([local * (e == item)[:, None] for item in (0, 2)])
    results = {}
    truth_flux = np.asarray(protocol["scene"]["incident_flux"])
    for label, (train, matrix) in arms(samples, fit).items():
        if label == "both_separate_camera_skies":
            design = np.column_stack((x * (e < 2)[:, None], x * (e >= 2)[:, None]))
        else:
            design = x
        cov_tt = matrix[np.ix_(train, train)]
        use_nuisance = (
            nuisance[train, :3] if label == "wircam_only_shared" else nuisance[train]
        )
        differences, base = {}, None
        for case, added in (
            ("base", np.zeros(len(e))),
            ("blend", injected[:, :2].sum(1)),
            ("diffuse", injected[:, 2]),
        ):
            y = samples.values + added
            solution = gls.fit_shared_scene(
                design[train], use_nuisance, y[train], cov_tt
            )
            if solution.status != "optimal":
                raise RuntimeError(f"{label} {case} did not fit: {solution.status}")
            held_records = {}
            for held_name, held in (("w2", e == 1), ("v2", e == 3)):
                if held_name == "v2" and label == "wircam_only_shared":
                    continue
                _, ht, hh = prediction_terms(matrix, train, held)
                effect, conditional = gls.conditional_prediction(
                    solution.residual, cov_tt, ht, hh
                )
                sky_prediction = design[held] @ solution.sky
                if case == "base":
                    held_records[held_name] = (
                        sky_prediction,
                        sky_prediction + effect,
                        prediction_score(
                            y[held] - sky_prediction - effect, conditional
                        ),
                        prediction_score(y[held] - sky_prediction, hh),
                    )
                else:
                    baseline = base[1][held_name]
                    target = added[held]
                    den = np.linalg.norm(target)
                    held_records[held_name] = {
                        "pixels": int(held.sum()),
                        "sky_relative_error": float(
                            np.linalg.norm(sky_prediction - baseline[0] - target) / den
                        ),
                        "conditional_relative_error": float(
                            np.linalg.norm(
                                sky_prediction + effect - baseline[1] - target
                            )
                            / den
                        ),
                    }
            if case == "base":
                base = (solution.sky, held_records)
                continue
            delta = solution.sky[:3] - base[0][:3]
            differences[case] = {
                "forced_incident_difference": delta.tolist(),
                "held_native_increment": held_records,
            }
            if case == "blend":
                differences[case]["pair_total_fractional_error"] = float(
                    delta[:2].sum() / truth_flux[:2].sum() - 1
                )
                differences[case]["pair_ratio_fractional_error"] = (
                    float(delta[1] / delta[0] / (truth_flux[1] / truth_flux[0]) - 1)
                    if min(delta[:2]) > 0
                    else None
                )
            else:
                differences[case]["diffuse_template_throughput"] = float(
                    delta[2] / truth_flux[2]
                )
        results[label] = {
            "injections": differences,
            "real_held": {
                target: {"conditional": record[2], "sky_only": record[3]}
                for target, record in base[1].items()
            },
        }
    return {
        "center_east_north_arcsec": np.asarray(center).tolist(),
        "truth_order_40_to_56_peak_difference": float(abs(injected - check).max()),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    protocol = json.loads(args.protocol.read_text())
    verify_tile_roles(protocol)
    prior_protocol = Path(protocol["native_information_protocol"])
    prior_scores = Path(protocol["native_information_scores"])
    baseline = json.loads(prior_scores.read_text())
    if baseline["protocol_sha256"] != sha256(prior_protocol):
        raise ValueError("prior B278 input protocol differs from the frozen score")
    frames, input_hashes = load_frames(json.loads(prior_protocol.read_text()))
    if baseline["input_sha256"] != input_hashes:
        raise ValueError(
            "B278 inputs differ from the previous native information audit"
        )
    tangent = SkyCoord(
        *baseline["origin_icrs_deg"], unit="deg", frame="icrs"
    ).skyoffset_frame()
    for frame in frames[1:]:
        frame.correction = np.array(baseline["guides"][frame.name]["offset_arcsec"])
    rng = np.random.default_rng(protocol["seed"])
    peak_tree = cKDTree(
        np.vstack(
            [tangent_positions(frame, frame.peaks, tangent) for frame in frames[::2]]
        )
    )

    def get_background(center):
        tile = tile_samples(
            frames, tangent, center, protocol["background_half_side_arcsec"]
        )
        return selected_background(tile, peak_tree, protocol, rng)

    training_tiles = [get_background(c) for c in protocol["covariance_fit_centers"]]
    raw = stack(training_tiles)
    levels, scales = fit_exterior_levels(raw)
    samples = normalized(raw, levels, scales)
    fitted = gp.fit_shared_covariance(
        samples.xy, samples.camera, samples.exposure, samples.values
    )
    camera_only_fit = gp.fit_shared_covariance(
        samples.xy,
        samples.camera,
        samples.exposure,
        samples.values,
        include_common=False,
    )
    variance_scale = cross_validated_scale(training_tiles)
    scale = variance_scale["multiplier"]
    validation = []
    for center in protocol["covariance_evaluation_centers"]:
        tile = normalized(get_background(center), levels, scales)
        validation.append(
            {
                "center_east_north_arcsec": center,
                "real_repeats": evaluate_covariance(
                    tile, fitted, camera_only_fit, scale
                ),
                "injected_texture": texture_injection(
                    tile, fitted, camera_only_fit, scale, rng, protocol["texture_draws"]
                ),
            }
        )
    science = []
    for center in protocol["scene_centers"]:
        tile = tile_samples(frames, tangent, center, protocol["scene_half_side_arcsec"])
        science.append(
            evaluate_scene(
                normalized(tile, levels, scales),
                frames,
                tangent,
                np.array(center),
                fitted,
                protocol,
            )
        )
    result = {
        "scope": "2015 development repeats; conditional normalized response, frozen guide geometry",
        "input_sha256": input_hashes,
        "prior_information_sha256": sha256(prior_scores),
        "protocol_sha256": sha256(args.protocol),
        "source_sha256": sha256(Path(__file__)),
        "elapsed_seconds": perf_counter() - started,
        "covariance_calibration_pixels": len(samples.xy),
        "calibration_planes": levels.tolist(),
        "calibration_mad_scales": scales.tolist(),
        "fit_covariance": fitted,
        "fit_camera_only_covariance": camera_only_fit,
        "cross_validated_variance_scale": variance_scale,
        "covariance_validation": validation,
        "scene_validation": science,
    }
    serialized = json.dumps(result, indent=2, allow_nan=False)
    with args.json_out.open("x") as out:
        out.write(serialized + "\n")


if __name__ == "__main__":
    main()
