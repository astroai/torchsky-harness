"""Attribute flux error on the frozen monochromatic Lyot ADI injections."""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from benchmarks.bench_psf_direct_imaging import (
    CONTRASTS,
    RANK,
    SIZE,
    match,
    nominal_psf,
    optics,
    peaks,
    rotating_field,
    torch_klip,
    write_json,
)
from torchsky_harness.subject import identify_subject, sha256

DEFAULT_ARCHIVE = Path(__file__).parent / "scorecards/20261205_psf_direct_imaging"
FRESH_SEED = 921031
FRESH_FIELDS = 8


def svd_residual(data, refs):
    """Independent KLIP residual using right singular vectors of each library."""
    centered = data - data.mean(axis=-1, keepdims=True)
    result = []
    for science, reference in zip(centered, refs, strict=True):
        _, _, right = np.linalg.svd(centered[reference], full_matrices=False)
        basis = right[:RANK]
        result.append(science - (science @ basis.T) @ basis)
    return np.stack(result)


def flux_attribution(blank, injected, contrast, models, refs):
    """Compare matched amplitudes in units of the incident injection contrast.

    Models are the exact-position zero-OPD model, the realized model, and
    optionally the zero-OPD model at the archived blind detection coordinate.
    Use the same injected-cube tangent for every matched filter, including the
    blank projection, so the measured contrast error decomposes additively.
    """
    blank_residual = svd_residual(blank, refs)
    injected_residual = svd_residual(injected, refs)
    actual_response = (injected_residual - blank_residual) / contrast
    residual, tangent, _ = torch_klip(injected, models, refs)
    np.testing.assert_allclose(residual, injected_residual, atol=1e-12, rtol=1e-10)
    stellar = match(blank_residual / contrast, tangent)[1]
    paired = match(actual_response, tangent)[1]
    total = match(residual / contrast, tangent)[1]
    np.testing.assert_allclose(total, stellar + paired, atol=1e-10, rtol=0)

    nominal, realized = paired[:2]
    response_error = np.linalg.norm(tangent[:2] - actual_response, axis=(1, 2))
    response_error /= np.linalg.norm(actual_response)
    result = {
        "exact_position_paired_nominal_error": float(nominal - 1),
        "exact_position_paired_realized_error": float(realized - 1),
        "exact_position_optical_mismatch_contribution": float(nominal - realized),
        "nominal_tangent_relative_l2_error": float(response_error[0]),
        "realized_tangent_relative_l2_error": float(response_error[1]),
    }
    if len(models) == 3:
        result.update(
            blind_fractional_flux_error=float(total[2] - 1),
            stellar_residual_contribution=float(stellar[2]),
            grid_position_contribution=float(paired[2] - nominal),
        )
    return result


def nominal_scores(science, templates, refs):
    residual, tangent, _ = torch_klip(science, templates, refs)
    return match(residual, tangent)


def refine_detection(science, start, optical, rotation, mask, refs):
    """Return the grid and refined position/flux within one grid step per axis."""

    def measure(position):
        template = nominal_psf(optical, position[None], rotation)[..., mask]
        score, flux = nominal_scores(science, template, refs)
        return float(score[0]), float(flux[0])

    initial_score, initial_flux = measure(start)
    if initial_score <= 0:
        return start, initial_flux, start, initial_flux

    def objective(position):
        score, _ = measure(position)
        # Signed score for a nonnegative fitted companion. For positive
        # scores its square is the profiled reduction in squared residuals.
        return -max(0.0, score) / initial_score

    bounds = list(zip(start - 1, start + 1, strict=True))
    fit = minimize(
        objective,
        start,
        method="Powell",
        bounds=bounds,
        options={"xtol": 1e-4, "ftol": 1e-7, "maxiter": 30},
    )
    if not fit.success:
        raise RuntimeError(f"local companion fit failed: {fit.message}")
    if fit.fun >= -1:
        return start, initial_flux, start, initial_flux
    return start, initial_flux, fit.x, measure(fit.x)[1]


def measure_refinement(result, position, contrast):
    start, initial_flux, fitted, refined_flux = result
    return {
        "grid_xy_px": start.tolist(),
        "refined_xy_px": fitted.tolist(),
        "grid_centroid_error_px": float(np.linalg.norm(start - position)),
        "refined_centroid_error_px": float(np.linalg.norm(fitted - position)),
        "grid_fractional_flux_error": initial_flux / contrast - 1,
        "refined_fractional_flux_error": refined_flux / contrast - 1,
    }


def summarize_refinement(rows):
    if not rows:
        return None
    output = {}
    for stage in ("grid", "refined"):
        offset = np.array([row[f"{stage}_centroid_error_px"] for row in rows])
        flux = np.array([row[f"{stage}_fractional_flux_error"] for row in rows])
        output[stage] = {
            "centroid_rmse_px": float(np.sqrt(np.mean(offset**2))),
            "median_fractional_flux_error": float(np.median(flux)),
            "median_absolute_fractional_flux_error": float(np.median(np.abs(flux))),
        }
    output["centroid_improved_count"] = sum(
        row["refined_centroid_error_px"] < row["grid_centroid_error_px"] for row in rows
    )
    output["absolute_flux_error_improved_count"] = sum(
        abs(row["refined_fractional_flux_error"])
        < abs(row["grid_fractional_flux_error"])
        for row in rows
    )
    return output


def fresh_refinement(archived, optical, rotation, mask, refs, radius, pixels):
    protocol, split, reference = (
        archived[name] for name in ("protocol", "split", "reference")
    )
    inner, outer = protocol["search_region_radius_px"]
    search_mask = (radius >= inner) & (radius <= outer)
    y, x = np.meshgrid(pixels, pixels, indexing="ij")
    candidates = np.column_stack((x[search_mask], y[search_mask])).astype(float)
    if len(candidates) != protocol["search_grid_points"]:
        raise ValueError("fresh field search grid differs from the archive")
    neighbors = cdist(candidates, candidates) <= protocol["nms_radius_px"]
    templates = nominal_psf(optical, candidates, rotation)[..., mask]
    normalization = np.stack(
        [
            nominal_scores(
                rotating_field(optical, rotation, seed)[0][:, mask], templates, refs
            )[0]
            for seed in split["normalization"]
        ]
    )
    center, scale = normalization.mean(0), normalization.std(0, ddof=1)
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("archived candidate normalization is degenerate")
    cutoff = reference["thresholds"]["torchsky"]

    trials = []
    for i, root in enumerate(np.random.SeedSequence(FRESH_SEED).spawn(FRESH_FIELDS)):
        scene_seed, position_seed = map(int, root.generate_state(2))
        rng = np.random.default_rng(position_seed)
        separation = rng.uniform(*((6.0, 8.5), (9.0, 13.0))[i % 2])
        angle = rng.uniform(-np.pi, np.pi)
        position = separation * np.array([np.cos(angle), np.sin(angle)])
        contrast = CONTRASTS[-1]
        blank, planet, _ = rotating_field(optical, rotation, scene_seed, position)
        science = (blank + contrast * planet)[:, mask]
        scores, _ = nominal_scores(science, templates, refs)
        detection_indices = peaks(neighbors, (scores - center) / scale, cutoff)
        refinements = {
            idx: refine_detection(
                science, candidates[idx], optical, rotation, mask, refs
            )
            for idx in detection_indices
        }
        # Apply the archived match rule only after fitting all blind detections.
        recovered = next(
            (
                idx
                for idx in detection_indices
                if np.linalg.norm(candidates[idx] - position)
                <= reference["match_radius_px"]
            ),
            None,
        )
        trials.append(
            {
                "scene_seed": scene_seed,
                "position_seed": position_seed,
                "position_xy_px": position.tolist(),
                "contrast": contrast,
                "detection_count": len(detection_indices),
                "refinement": None
                if recovered is None
                else measure_refinement(refinements[recovered], position, contrast),
            }
        )
    recovered = [row["refinement"] for row in trials if row["refinement"] is not None]
    return {
        "seed": FRESH_SEED,
        "detected_count": len(recovered),
        "injected_count": len(trials),
        "reused_threshold": cutoff,
        "metrics": summarize_refinement(recovered),
        "trials": trials,
    }


def summarize(rows, metrics):
    return {
        metric: {
            "median": float(np.median(values)),
            "median_abs": float(np.median(np.abs(values))),
            "max_abs": float(np.max(np.abs(values))),
        }
        for metric in metrics
        if (values := [row[metric] for row in rows if metric in row])
    }


def run(archive, output):
    subject = identify_subject()
    record = subject["install_record"]
    if not record or record["import_path"] != subject["import_path"]:
        raise RuntimeError("the harness requires an explicitly installed subject")
    paths = {
        name: archive / f"{name}.json"
        for name in ("input", "split", "protocol", "execution", "reference", "torchsky")
    }
    archived = {name: json.loads(path.read_text()) for name, path in paths.items()}
    generator = Path(nominal_psf.__code__.co_filename)
    if sha256(generator) != archived["input"]["generator_sha256"]:
        raise ValueError("the synthetic ADI generator differs from the archived run")
    protocol = archived["protocol"]
    if protocol["kl_rank"] != RANK or protocol["image_size_px"] != SIZE:
        raise ValueError("the frozen ADI protocol does not match the replay reduction")
    rotation = np.deg2rad(protocol["rotation_deg"])
    refs = tuple(np.array(row) for row in protocol["reference_frame_indices"])
    inner, outer = protocol["analysis_region_radius_px"]
    pixels = np.arange(SIZE) - SIZE // 2
    radius = np.hypot(pixels[:, None], pixels)
    mask = (radius >= inner) & (radius <= outer)
    optical = optics()
    execution = archived["execution"]
    detections = {
        row["id"]: row for row in execution["methods"]["torchsky"]["recovered_rows"]
    }
    results = []
    for truth, seed in zip(
        execution["characterization"], archived["split"]["evaluation"], strict=True
    ):
        field_id = truth["id"]
        position = np.array(truth["position_xy_px"])
        contrast = truth["incident_flux_ratio"]
        blank, planet, _ = rotating_field(optical, rotation, seed, position)
        np.testing.assert_allclose(
            planet.sum(axis=(-1, -2)).mean(),
            truth["optical_throughput"],
            atol=1e-12,
            rtol=0,
        )
        blank, planet = blank[:, mask], planet[:, mask]
        models = [nominal_psf(optical, position[None], rotation)[0][:, mask], planet]
        detection = detections.get(field_id)
        if detection:
            grid = position + detection["centroid_error_xy_px"]
            np.testing.assert_allclose(grid, grid.round(), atol=1e-12, rtol=0)
            models.append(nominal_psf(optical, grid[None], rotation)[0][:, mask])
        science = blank + contrast * planet
        measured = flux_attribution(blank, science, contrast, np.stack(models), refs)
        candidates = archived["torchsky"]["rows"][field_id]["detections"]
        refinements = {
            (float(x), float(y)): refine_detection(
                science, np.array([x, y], dtype=float), optical, rotation, mask, refs
            )
            for x, y, _ in candidates
        }
        refinement = None
        if detection:
            np.testing.assert_allclose(
                measured["blind_fractional_flux_error"],
                detection["incident_contrast_fractional_error"],
                atol=1e-10,
                rtol=0,
            )
            refinement = measure_refinement(
                refinements[tuple(grid.round())], position, contrast
            )
        results.append(
            {
                "id": field_id,
                "contrast": contrast,
                "position_xy_px": position.tolist(),
                "blind_detected": detection is not None,
                "blind_candidate_count": len(candidates),
                "refinement": refinement,
                **measured,
            }
        )
    fresh = fresh_refinement(archived, optical, rotation, mask, refs, radius, pixels)
    if identify_subject() != subject:
        raise RuntimeError("the installed subject changed during replay")
    exact_metrics = (
        "exact_position_paired_nominal_error",
        "exact_position_paired_realized_error",
        "exact_position_optical_mismatch_contribution",
        "nominal_tangent_relative_l2_error",
        "realized_tangent_relative_l2_error",
    )
    grid_metrics = (
        "blind_fractional_flux_error",
        "stellar_residual_contribution",
        "grid_position_contribution",
        *exact_metrics,
    )
    card = {
        "scope": "Paired synthetic contrast replay using the injected position, realized field, and corresponding blank cube as diagnostics. Blind detections and thresholds are inherited from the archive.",
        "units": "Contrast errors, contributions and L2 ratios are dimensionless fractions.",
        "replay_input_sha256": {name: sha256(path) for name, path in paths.items()},
        "replay_generator_sha256": sha256(generator),
        "diagnostic_sha256": sha256(Path(__file__)),
        "subject": subject,
        "dependencies": {name: version(name) for name in ("numpy", "scipy", "torch")},
        "detected_count": len(detections),
        "injected_count": len(results),
        "refinement": {
            "scope": "A science-only positive profiled fit within one grid step of each blind candidate using the original zero-OPD template and KLIP tangent. Candidate acceptance and evaluation matches use the original grid fit.",
            "archived_metrics": summarize_refinement(
                [row["refinement"] for row in results if row["blind_detected"]]
            ),
            "fresh_bright_stratum": fresh,
        },
        "detected_metrics": summarize(
            [row for row in results if row["blind_detected"]], grid_metrics
        ),
        "by_contrast": {
            str(contrast): {
                "count": len(rows),
                "metrics": summarize(rows, exact_metrics),
            }
            for contrast in sorted({row["contrast"] for row in results})
            if (rows := [row for row in results if row["contrast"] == contrast])
        },
        "trials": results,
    }
    write_json(output, card)
    return card


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.archive, args.output)


if __name__ == "__main__":
    main()
