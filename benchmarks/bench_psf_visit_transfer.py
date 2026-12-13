"""Fit visit-conditioned F277W PSFs on disjoint guide patches."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

from astropy.wcs import WCS
import numpy as np
from scipy.ndimage import uniform_filter
from scipy.optimize import minimize
import torch

from benchmarks.bench_psf_lmc_spatial import _check_patches, _pool
from benchmarks.bench_psf_m92_halo import (
    HALO_CAP,
    HALO_RADIUS,
    _core_stamp,
    halo_search,
)
from benchmarks.bench_psf_m92_wings import (
    LibraryResponse,
    _fit,
    _load_table,
    _response_tables,
)
from benchmarks.bench_psf_native_transfer import (
    MAX_RELATIVE_CHANGE,
    MODE_COUNT,
    _design,
    _held_score,
    fit_flux,
    learn,
)
from benchmarks.smoke_psf_lmc_dithers import (
    _select_training_centers,
    prepare_lmc_fields,
)
from benchmarks.stage_psf_m92_injections import _reference
from benchmarks.stage_psf_sextans_native import MANIFEST, PHASES
from torchsky_harness.subject import identify_subject, sha256

PATCH_COUNT = 36
GUIDE_STRIDE = 3
GUIDE_FOLDS = 3
ADAPTATION_FRACTIONS = (0.25, 0.5, 1.0)
MARGIN = 42
SHIFT_LIMIT = 1.5


def split_indices(count):
    guides = list(range(0, count, GUIDE_STRIDE))
    tests = [i for i in range(count) if i % GUIDE_STRIDE]
    return guides, tests


def freeze(ingestion, manifest=MANIFEST):
    report = json.loads(ingestion.read_bytes())
    if report["manifest_sha256"] != sha256(manifest):
        raise ValueError("expected the frozen visit manifest")
    a = report["records"][0]["cutout"]
    bundle = ingestion.parent / Path(a["path"]).name
    if sha256(bundle) != a["sha256"]:
        raise ValueError("visit reference cutout digest disagrees")
    record = report["records"][0]["native_pixels"]
    origin = np.asarray(record["bounds_xyxy_zero_based_half_open"][:2])
    anchor_wcs = WCS(record["native_wcs_header"], fix=False).celestial
    with np.load(bundle, allow_pickle=False) as arrays:
        science, err, valid = arrays["SCI"], arrays["ERR"], arrays["valid"]
        valid = valid & (err > 0)
        # Restrict selection to a common inscribed square in the first native
        # footprint. This also keeps widely separated stars away from the edges.
        center = np.asarray(
            report["records"][0]["native_pixels"]["box_center_xy_zero_based"]
        )
        center -= origin
        y, x = np.indices(science.shape)
        valid &= (np.abs(x - center[0]) <= 320) & (np.abs(y - center[1]) <= 320)
    y, x = np.nonzero(valid)
    sky = anchor_wcs.all_pix2world(np.column_stack((x, y)) + origin, 0)
    for row in report["records"]:
        native = row["native_pixels"]
        cutout = ingestion.parent / Path(row["cutout"]["path"]).name
        if sha256(cutout) != row["cutout"]["sha256"]:
            raise ValueError("native support-map digest disagrees")
        wcs = WCS(native["native_wcs_header"], fix=False).celestial
        offset = np.asarray(native["bounds_xyxy_zero_based_half_open"][:2])
        coords = np.rint(wcs.all_world2pix(sky, 0, tolerance=1e-8) - offset).astype(int)
        with np.load(cutout, allow_pickle=False) as arrays:
            mask = arrays["valid"]
        # Require a majority of usable central pixels in all exposures.
        # The support masks may include flagged science pixels. Held SCI
        # values play no role in the contrast ranking.
        usable_fraction = uniform_filter(mask.astype(float), size=11, mode="constant")
        u, v = coords.T
        inside = (
            (u >= MARGIN)
            & (u < mask.shape[1] - MARGIN)
            & (v >= MARGIN)
            & (v < mask.shape[0] - MARGIN)
        )
        keep = np.zeros(len(x), dtype=bool)
        keep[inside] = usable_fraction[v[inside], u[inside]] >= 0.5
        valid[y[~keep], x[~keep]] = False
    centers = _select_training_centers(
        (science, err.astype(float) ** 2, valid), PATCH_COUNT, MARGIN
    )
    records, _, fields, held = _prepare(ingestion, centers)
    lower = torch.zeros(2, dtype=torch.float64)
    _check_patches(fields, held, None, lower, lower + 2047)
    guides, tests = split_indices(PATCH_COUNT)
    return {
        "ingestion_sha256": sha256(ingestion),
        "centers_xy": [xy.tolist() for xy in centers],
        "guides": guides,
        "evaluation": tests,
        "product_uris": [r["archive_uri"] for r in records],
        "max_affine_validation_pixel": max(max(error) for _, error in held),
    }


def _prepare(ingestion, centers):
    return prepare_lmc_fields(
        ingestion,
        phases=PHASES,
        patch_count=len(centers),
        detector_coordinates=True,
        centers_xy=centers,
        stamp_radius=HALO_RADIUS,
    )


def _project(value, weight):
    average = np.average(value, weights=weight)
    return (value - average) * np.sqrt(weight)


def alignment_patch(stamp, transform, locations, flux):
    xy = stamp.pixel_xy[stamp.valid_mask]
    weight = stamp.variance[stamp.valid_mask].numpy() ** -1
    target = _project(stamp.data[stamp.valid_mask].numpy(), weight)
    return xy, transform(locations), flux, target, weight


def calibrate_alignment(rows, library):
    """Fit common shift and gain in pristine guide tiles only."""
    if not rows:
        raise ValueError("at least one guide scene is required")
    target_norm = sum(float(target @ target) for _, _, _, target, _ in rows)

    def profiled(shift):
        total, cross = 0.0, 0.0
        for xy, source, flux, target, weight in rows:
            centers = source + xy.new_tensor(shift)
            pixels = library.pixel_fractions(xy[:, None], centers).numpy() @ flux
            prediction = _project(pixels, weight)
            total += float(prediction @ prediction)
            cross += float(prediction @ target)
        gain = max(cross, 0) / total if total else 0.0
        return target_norm - gain * cross, gain

    def objective(shift):
        return profiled(shift)[0] / max(target_norm, 1.0)

    result = minimize(
        objective,
        np.zeros(2),
        method="Powell",
        bounds=[(-SHIFT_LIMIT, SHIFT_LIMIT)] * 2,
        options={"xtol": 1e-6, "ftol": 1e-10, "maxiter": 40},
    )
    chi2, gain = profiled(result.x)
    hits_boundary = bool(np.max(np.abs(result.x)) >= SHIFT_LIMIT - 1e-3)
    if (
        not result.success
        or not np.isfinite(chi2)
        or not np.isfinite(gain)
        or gain <= 0
    ):
        raise ValueError("common guide alignment did not converge to a finite solution")
    return {
        "shift_xy_px": result.x.tolist(),
        "gain": gain,
        "at_shift_bound": hits_boundary,
        "chi2": chi2,
        "initial_chi2": profiled(np.zeros(2))[0],
        "guides": len(rows),
    }


def calibrated(stamp, mapping, correction):
    gain = correction["gain"]
    shift = stamp.data.new_tensor(correction["shift_xy_px"])
    updated = replace(stamp, data=stamp.data / gain, variance=stamp.variance / gain**2)
    return updated, lambda xy: mapping(xy) + shift


def _load_prior(path, library_path):
    data = json.loads(path.read_bytes())
    if data["library_sha256"] != sha256(library_path) or data["modes"] != MODE_COUNT:
        raise ValueError("the frozen spatial prior must match this PSF library")
    prior = np.asarray(data["results"]["spatial_5_exposures"]["weights"], dtype=float)
    if (
        prior.shape != (MODE_COUNT * 3,)
        or not np.isfinite(prior).all()
        or np.abs(prior).sum() > MAX_RELATIVE_CHANGE + 1e-9
    ):
        raise ValueError("the frozen spatial prior is invalid")
    return prior


def summarize_injections(patches):
    """Compare laws at identical patch, mask and injected-component IDs."""
    rows = [row for patch in patches for row in patch["rows"] if row["was_injected"]]
    groups = {}
    for row in rows:
        key = (row["model"], row["primary_core_mask_radius_pixel"], row["source_role"])
        group = groups.setdefault(key, {})
        index = row["patch_index"]
        if index in group:
            raise ValueError("duplicate injection in one scored group")
        group[index] = row["paired_fractional_error"]
    report = []
    for (name, radius, role), rows in sorted(groups.items()):
        control = groups["library", radius, role]
        if control.keys() != rows.keys():
            raise ValueError("forced results must use identical patch membership")
        signed = np.array(list(rows.values()))
        error = np.abs(signed)
        difference = error - np.abs([control[index] for index in rows])
        report.append(
            {
                "model": name,
                "mask_radius_pixel": radius,
                "role": role,
                "pairs": len(rows),
                "median_absolute_fractional_error": float(np.median(error)),
                "median_signed_fractional_error": float(np.median(signed)),
                "median_paired_absolute_error_change": float(np.median(difference)),
                "patches_improved_over_library": int((difference < 0).sum()),
            }
        )
    return report


def _candidate_weights(groups, prior, cold, adapted):
    shared, _ = learn(groups, MODE_COUNT)
    candidates = {"library": np.empty(0), "frozen_transfer": prior}
    for fraction in ADAPTATION_FRACTIONS[:-1]:
        candidates[f"frozen_transfer_{fraction:g}"] = fraction * prior
    for name, start, finish in (
        ("stationary_visit", np.zeros_like(shared), shared),
        ("visit_only", np.zeros_like(cold), cold),
        ("transfer_plus_visit", prior, adapted),
    ):
        for fraction in ADAPTATION_FRACTIONS:
            candidates[f"{name}_{fraction:g}"] = (
                1 - fraction
            ) * start + fraction * finish
    return candidates


def _select_guide_candidate(scores):
    """Minimize held guide chi-square while guarding raw and typical-patch error."""
    control = scores["library"]
    guide_order = sorted(control)
    raw_baseline = sum(control[i]["ss_ujy2"] for i in guide_order)
    baseline_chi2 = np.array([control[i]["chi2"] for i in guide_order])
    results = {}
    for name, guide_scores in scores.items():
        if guide_scores.keys() != control.keys() or any(
            guide_scores[i]["pixels"] != control[i]["pixels"] for i in guide_order
        ):
            raise ValueError("guide candidates must predict the same reserved pixels")
        rows = [guide_scores[i] for i in guide_order]
        pooled = _pool(rows)
        raw_squares = sum(row["ss_ujy2"] for row in rows)
        median_change = float(
            np.median(
                (np.array([row["chi2"] for row in rows]) - baseline_chi2)
                / np.array([row["pixels"] for row in rows])
            )
        )
        results[name] = {
            **pooled,
            "median_paired_chi2_per_pixel_change": median_change,
            "eligible": bool(raw_squares <= raw_baseline and median_change <= 0),
            "patches": guide_scores,
        }
    choice = min(
        (name for name in results if results[name]["eligible"]),
        key=lambda name: results[name]["whitened_rms"],
    )
    return choice, results


def _select_companion_candidate(cases):
    """Rank patch-balanced photometry, guarding paired error at each mask and truth."""
    scores = {}
    for truth, patches in cases.items():
        for summary in summarize_injections(patches):
            if summary["role"] == "companion":
                scores.setdefault(summary["model"], []).append(
                    {"truth": truth, **summary}
                )

    # Each companion contributes once per mask and truth. Pair against the
    # library within each of these strata before sharing risk across strata.
    def strata(rows):
        return {(row["truth"], row["mask_radius_pixel"]) for row in rows}

    control_strata = strata(scores["library"])
    results = {}
    for name, summaries in scores.items():
        if strata(summaries) != control_strata:
            raise ValueError(
                "companion candidates must cover the same mask and truth strata"
            )
        results[name] = {
            "mean_stratum_median_absolute_fractional_error": float(
                np.mean([row["median_absolute_fractional_error"] for row in summaries])
            ),
            "eligible": all(
                row["median_paired_absolute_error_change"] <= 0 for row in summaries
            ),
            "strata": summaries,
        }
    choice = min(
        (name for name in results if results[name]["eligible"]),
        key=lambda name: (
            results[name]["mean_stratum_median_absolute_fractional_error"],
            name != "library",
        ),
    )
    return {"selected": choice, "candidates": results}


def _cross_validate_guides(
    guides, held, designs, scenes, library, prior, alignment_rows, *, optics=None
):
    from benchmarks._psf_visit_injections import jittered_reference, score_injections

    if len(guides) < GUIDE_FOLDS:
        raise ValueError("at least three usable guide patches are required")
    scores, folds = {}, []
    truth = (
        {}
        if optics is None
        else {"nominal": optics, "jitter_x": jittered_reference(optics, 1)}
    )
    cases = {name: [] for name in truth}
    ordinal = {index: i for i, index in enumerate(guides)}
    for fold in range(GUIDE_FOLDS):
        validation = guides[fold::GUIDE_FOLDS]
        training = [i for i in guides if i not in validation]
        alignment = calibrate_alignment([alignment_rows[i] for i in training], library)
        train = [
            [*designs[i], _guide_design(held, scenes, library, alignment, i)]
            for i in training
        ]
        cold, _ = learn(train, len(prior))
        adapted, _ = learn(train, len(prior), prior=prior)
        candidates = _candidate_weights(train, prior, cold, adapted)
        for i in validation:
            validation_design = _guide_design(
                held, scenes, library, alignment, i, score_only=True
            )
            for name, weights in candidates.items():
                flux, _ = fit_flux(designs[i], weights)
                prediction = _held_score(validation_design, weights, flux)
                scores.setdefault(name, {})[i] = prediction
            for name, reference in truth.items():
                stamp, transform = calibrated(*held[i][0][0], alignment)
                case = score_injections(
                    stamp,
                    transform,
                    scenes[i],
                    library,
                    reference,
                    candidates,
                    i,
                    injection_index=ordinal[i],
                )
                cases[name].append(
                    {
                        "protocol": case["protocol"],
                        "rows": [row for row in case["rows"] if row["was_injected"]],
                    }
                )
        folds.append(
            {"train": training, "validation": validation, "registration": alignment}
        )
    choice, results = _select_guide_candidate(scores)
    result = {"selected": choice, "folds": folds, "candidates": results}
    if cases:
        result["companion_selection"] = {
            **_select_companion_candidate(cases),
            "injections": cases,
        }
    return result


def _guide_design(held, scenes, library, alignment, index, *, score_only=False):
    stamp, transform = calibrated(*held[index][0][0], alignment)
    return _design(
        _core_stamp(stamp) if score_only else stamp, transform, scenes[index], library
    )


def measure(
    ingestion,
    geometry,
    library_path,
    optics_path,
    prior_path,
    *,
    select_guides=False,
    select_companions=False,
):
    from benchmarks._psf_visit_injections import jittered_reference, score_injections

    frozen = json.loads(geometry.read_bytes())
    if frozen["ingestion_sha256"] != sha256(ingestion):
        raise ValueError("visit split was frozen against a different ingestion")
    records, _, fields, held = _prepare(ingestion, frozen["centers_xy"])
    products = [r["archive_uri"] for r in records]
    guides, tests = split_indices(len(fields))
    if (
        frozen["product_uris"] != products
        or frozen["guides"] != guides
        or frozen["evaluation"] != tests
    ):
        raise ValueError("the geometry does not preserve the predeclared visit split")
    library = LibraryResponse(_response_tables(_load_table(library_path))[0])
    optics_model, optics_sampling, optics_identity = _reference(optics_path)
    optics = (optics_model, optics_sampling)
    prior = _load_prior(prior_path, library_path)
    designs, shared_scenes = [], []
    for index, field in enumerate(fields):
        fit_exposures = field.exposures(library)
        scene = _fit(fit_exposures, halo_search(field.search_xy), HALO_CAP)
        locations = scene.positions_xy
        d = (
            [
                _design(e.stamp, e.reference_to_detector, locations, library)
                for e in fit_exposures
            ]
            if len(locations)
            else []
        )
        designs.append(d)
        shared_scenes.append(locations)
        print(f"native scene {index}: {len(locations)} sources", flush=True)
    alignment, alignment_rows = [], []
    usable_guides = [i for i in guides if designs[i]]
    for exposure in range(2):
        rows = {}
        for i in usable_guides:
            stamp, transform = held[i][0][exposure]
            flux, _ = fit_flux(designs[i], np.empty(0))
            rows[i] = alignment_patch(stamp, transform, shared_scenes[i], flux)
        alignment_rows.append(rows)
        alignment.append(calibrate_alignment(list(rows.values()), library))
    local_groups = [
        [*designs[i], _guide_design(held, shared_scenes, library, alignment[0], i)]
        for i in usable_guides
    ]
    cold, cold_trace = learn(local_groups, len(prior))
    adapted, adapted_trace = learn(local_groups, len(prior), prior=prior)
    coeffs = {
        "library": np.empty(0),
        "frozen_transfer": prior,
        "visit_only": cold,
        "transfer_plus_visit": adapted,
    }
    guide_selection = None
    if select_guides or select_companions:
        guide_selection = _cross_validate_guides(
            usable_guides,
            held,
            designs,
            shared_scenes,
            library,
            prior,
            alignment_rows[0],
            optics=optics if select_companions else None,
        )
        candidates = _candidate_weights(local_groups, prior, cold, adapted)
        coeffs["guide_selected"] = candidates[guide_selection["selected"]]
        if select_companions:
            coeffs["companion_selected"] = candidates[
                guide_selection["companion_selection"]["selected"]
            ]
    score = {name: [] for name in coeffs}
    injections = []
    jitter_injections = []
    evaluation_jitter = jittered_reference(optics, 0) if select_companions else None
    for injection_index, i in enumerate(tests):
        stamp, transform = calibrated(*held[i][0][1], alignment[1])
        positions = shared_scenes[i]
        case = score_injections(
            stamp,
            transform,
            positions,
            library,
            optics,
            coeffs,
            i,
            injection_index=injection_index,
        )
        injections.append(case)
        if evaluation_jitter is not None:
            jitter_injections.append(
                score_injections(
                    stamp,
                    transform,
                    positions,
                    library,
                    evaluation_jitter,
                    coeffs,
                    i,
                    injection_index=injection_index,
                )
            )
        target = _design(_core_stamp(stamp), transform, positions, library)
        for name, weights in coeffs.items():
            flux = fit_flux(designs[i], weights)[0] if designs[i] else np.empty(0)
            score[name].append(_held_score(target, weights, flux))
    return {
        "scope": (
            "Disjoint guide patches calibrate the common registration "
            "and gain of dithers 3 and 4 against 1 and 2. Guide pixels from "
            "dithers 1–3 train the PSF coefficients. Dither 4 evaluation patches "
            "supply prediction residuals and injection backgrounds."
        ),
        "subject": identify_subject(),
        "optical_identity": optics_identity,
        "input_sha256": {
            name: sha256(file)
            for name, file in (
                ("ingestion", ingestion),
                ("geometry", geometry),
                ("library", library_path),
                ("prior", prior_path),
            )
        },
        "training": products[:2],
        "guide_shape_exposure": products[2],
        "evaluation": products[3],
        "guides": guides,
        "score_patches": tests,
        "sources_by_patch": [len(xy) for xy in shared_scenes],
        "guide_registration": alignment,
        **({"guide_selection": guide_selection} if guide_selection is not None else {}),
        "coefficient_training_history": {
            "visit_only": cold_trace,
            "transfer_plus_visit": adapted_trace,
        },
        "weights": {name: weights.tolist() for name, weights in coeffs.items()},
        "scores": {
            name: {"pooled": _pool(rows), "patches": rows}
            for name, rows in score.items()
        },
        "injections": injections,
        "injection_summary": summarize_injections(injections),
        **(
            {
                "jitter_injections": jitter_injections,
                "jitter_injection_summary": summarize_injections(jitter_injections),
                "injection_truth": {
                    "guide_jitter_axis": "x",
                    "evaluation_jitter_axis": "y",
                    "jitter_offset_pixel": 1 / optics_sampling,
                },
            }
            if select_companions
            else {}
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ingestion", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--geometry-only", action="store_true")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--select-guides", action="store_true")
    parser.add_argument("--select-companions", action="store_true")
    for name in ("geometry", "library", "optics", "prior"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if args.geometry_only:
        result = freeze(args.ingestion, args.manifest)
    else:
        if not all((args.geometry, args.library, args.optics, args.prior)):
            parser.error("provide geometry, library, optics and prior to run the fit")
        result = measure(
            args.ingestion,
            args.geometry,
            args.library,
            args.optics,
            args.prior,
            select_guides=args.select_guides,
            select_companions=args.select_companions,
        )
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
