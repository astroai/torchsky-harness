"""Score frozen unknown-count source catalogs on common crowded fields.

The evaluator owns source positions, fluxes, and the independent PSF profile.
Reference rows give the stratum and independent block for each field. Catalogs
include every field, with an empty list when the method returns no sources.
An explicit null flux_sigma represents an unavailable marginal covariance.
"""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import re

import numpy as np
from scipy.optimize import linear_sum_assignment

from .score_psf_science import HASH_KEYS, _name, _number, _read


CASE = "crowded_field"
TRACK = "blind_source_search"
METRIC_DOMAINS = {
    "completeness": "truth sources",
    "false_sources_per_field": "search fields",
    "false_companions_per_single_field": "single-star fields",
    "fainter_pair_star_completeness": "two-source fields with unequal truth fluxes",
    "centroid_x_bias_px": "matched sources",
    "centroid_y_bias_px": "matched sources",
    "centroid_radial_mean_px": "matched sources",
    "centroid_radial_rmse_px": "matched sources",
    "flux_fractional_bias": "matched sources",
    "flux_fractional_rmse": "matched sources",
    "flux_68_interval_coverage": "matched sources with a reported marginal flux sigma",
}


def _object(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _xy(sources):
    positions = []
    for source in sources:
        source = _object(source, "source")
        positions.append([_number(source, "x_px"), _number(source, "y_px")])
    return np.asarray(positions, dtype=float).reshape(-1, 2)


def match_sources(truth_sources, fitted_sources, radius):
    """Return paired truth and detection indices ordered by truth index.

    Maximize the number of one-to-one matches separated by at most radius
    pixels, then minimize their total Euclidean separation. The inputs are
    ordered sequences of dictionaries with x_px and y_px coordinates.
    """
    radius = _number({"match_radius_px": radius}, "match_radius_px")
    if radius <= 0:
        raise ValueError("match_radius_px must be positive")
    truth, fitted = _xy(truth_sources), _xy(fitted_sources)
    n_truth, n_fitted = len(truth), len(fitted)
    if not n_truth or not n_fitted:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty.copy()

    transposed = n_truth > n_fitted
    rows, columns = (fitted, truth) if transposed else (truth, fitted)
    n_rows, n_columns = len(rows), len(columns)
    with np.errstate(over="ignore"):
        dx = rows[:, None, 0] - columns[None, :, 0]
        dy = rows[:, None, 1] - columns[None, :, 1]
        distances = np.hypot(dx, dy)
    eligible = distances <= radius
    costs = np.full((n_rows, n_columns + n_rows), np.inf)
    np.divide(distances, radius, out=costs[:, :n_columns], where=eligible)
    # One unmatched row costs more than every eligible match combined, so
    # dropping a match can never make a shorter assignment win.
    row_ids = np.arange(n_rows)
    costs[row_ids, n_columns + row_ids] = n_rows + 1
    row_ids, column_ids = linear_sum_assignment(costs)
    real = column_ids < n_columns
    r, c = row_ids[real], column_ids[real]
    if transposed:
        order = np.argsort(c)
        return c[order], r[order]
    return r, c


def _sources(row, *, reference):
    sources = _object(row, "field row").get("sources")
    if not isinstance(sources, list):
        raise ValueError("each field must supply a sources list")
    for source in sources:
        flux = _number(_object(source, "source"), "flux")
        if reference:
            if flux <= 0:
                raise ValueError("reference flux must be positive")
        else:
            if "flux_sigma" not in source:
                raise ValueError(
                    "each detection must supply flux_sigma or explicit null"
                )
            if source["flux_sigma"] is not None and _number(source, "flux_sigma") <= 0:
                raise ValueError("flux_sigma must be positive or null")
    return sources


def _statistics(truth, fitted, radius):
    matched_truth, matched_fitted = match_sources(truth, fitted, radius)
    n_matched = len(matched_truth)
    spurious = len(fitted) - n_matched
    single = len(truth) == 1
    unequal_pair = len(truth) == 2 and truth[0]["flux"] != truth[1]["flux"]
    found_fainter = 0
    if unequal_pair:
        fainter = int(truth[1]["flux"] < truth[0]["flux"])
        found_fainter = int(fainter in matched_truth)
    x_errors, y_errors, radial_errors, flux_errors = [], [], [], []
    intervals, covered = 0, 0
    for i, j in zip(matched_truth, matched_fitted, strict=True):
        a, b = truth[i], fitted[j]
        dx = float(b["x_px"]) - float(a["x_px"])
        dy = float(b["y_px"]) - float(a["y_px"])
        df = float(b["flux"]) - float(a["flux"])
        x_errors.append(dx)
        y_errors.append(dy)
        radial_errors.append(math.hypot(dx, dy))
        flux_errors.append(df / a["flux"])
        if b["flux_sigma"] is not None:
            intervals += 1
            covered += abs(df) <= b["flux_sigma"]
    return np.array(
        [
            (n_matched, len(truth)),
            (spurious, 1),
            (spurious if single else 0, single),
            (found_fainter, unequal_pair),
            (sum(x_errors), n_matched),
            (sum(y_errors), n_matched),
            (sum(radial_errors), n_matched),
            (sum(r * r for r in radial_errors), n_matched),
            (sum(flux_errors), n_matched),
            (sum(e * e for e in flux_errors), n_matched),
            (covered, intervals),
        ],
        dtype=float,
    )


def _estimate(key, stats):
    numerator, denominator = stats
    if not denominator:
        return None
    estimate = float(numerator / denominator)
    return math.sqrt(estimate) if "_rmse" in key else estimate


def _comparison(key, totals, deleted, blocks):
    left, right = (_estimate(key, stats) for stats in totals)
    delta = None if left is None or right is None else left - right
    report = {
        "torchsky": left,
        "peer": right,
        "difference": delta,
        "denominator": {
            "meaning": METRIC_DOMAINS[key],
            "torchsky": int(totals[0, 1]),
            "peer": int(totals[1, 1]),
        },
        "paired_cluster_jackknife_95": None,
    }
    if delta is None:
        report["unavailable_reason"] = (
            "one or both methods have zero observations in this metric's denominator"
        )
        report["interval_reason"] = "paired difference unavailable"
    elif blocks < 3:
        report["interval_reason"] = "fewer than three independent field blocks"
    elif np.any(deleted[:, :, 1] == 0):
        report["interval_reason"] = (
            "deleting a block leaves a method with no observations"
        )
    else:
        values = np.array([_estimate(key, a) - _estimate(key, b) for a, b in deleted])
        error = math.sqrt((blocks - 1) / blocks * np.sum((values - values.mean()) ** 2))
        report["paired_cluster_jackknife_95"] = [
            delta - 1.96 * error,
            delta + 1.96 * error,
        ]
    return report


def _counts(stats):
    matched, truth = stats["completeness"]
    spurious, _ = stats["false_sources_per_field"]
    false_companions, _ = stats["false_companions_per_single_field"]
    fainter_found, fainter_truth = stats["fainter_pair_star_completeness"]
    covered, intervals = stats["flux_68_interval_coverage"]
    counts = {
        "detections": matched + spurious,
        "matched": matched,
        "missed": truth - matched,
        "spurious": spurious,
        "false_companions": false_companions,
        "missed_fainter_pair_stars": fainter_truth - fainter_found,
        "flux_68_intervals": intervals,
        "flux_68_intervals_covering_truth": covered,
        "flux_covariance_exclusions": matched - intervals,
    }
    return {key: int(count) for key, count in counts.items()}


def _summary(block_stats, budget):
    by_block = np.stack(list(block_stats.values()))
    totals = by_block.sum(axis=0)
    deleted = totals - by_block
    metrics = {
        key: _comparison(key, totals[:, i], deleted[:, :, i], len(by_block))
        for i, key in enumerate(METRIC_DOMAINS)
    }
    left, right = (
        _counts(dict(zip(METRIC_DOMAINS, row, strict=True))) for row in totals
    )
    return {
        "rows": metrics["false_sources_per_field"]["denominator"]["torchsky"],
        "truth_sources": metrics["completeness"]["denominator"]["torchsky"],
        "independent_blocks": len(by_block),
        "counts": {
            "torchsky": left,
            "peer": right,
            "difference": {key: left[key] - right[key] for key in left},
        },
        "metrics": metrics,
        "false_source_point_estimate_within_budget": {
            method: metrics["false_sources_per_field"][method] <= budget
            for method in ("torchsky", "peer")
        },
    }


def _profile(data):
    profile = _object(data.get("encircled_energy"), "encircled_energy")
    vectors = []
    for name in ("radii_px", "values"):
        values = profile.get(name)
        if not isinstance(values, list) or not values:
            raise ValueError(f"encircled_energy {name} must be a nonempty list")
        vectors.append(np.array([_number({name: value}, name) for value in values]))
    radii, values = vectors
    if radii.shape != values.shape or radii[0] < 0 or np.any(radii[1:] <= radii[:-1]):
        raise ValueError(
            "encircled_energy requires one value per increasing aperture radius"
        )
    return radii, values


def _physical_profile(values):
    return {
        "nondecreasing": bool(np.all(values[1:] >= values[:-1])),
        "within_unit_interval": bool(np.all((values >= 0) & (values <= 1))),
    }


def _energy(reference, subject, comparator):
    radii, truth = _profile(reference)
    if not all(_physical_profile(truth).values()):
        raise ValueError(
            "reference encircled energy must be nondecreasing and in [0, 1]"
        )
    curves = {"reference": truth.tolist()}
    residuals, checks, errors = {}, {}, {}
    for name, data in (("torchsky", subject), ("peer", comparator)):
        grid, values = _profile(data)
        if not np.array_equal(grid, radii):
            raise ValueError(
                f"{name} encircled_energy aperture radii differ from reference"
            )
        residual = values - truth
        curves[name] = values.tolist()
        residuals[name] = residual.tolist()
        checks[name] = _physical_profile(values)
        errors[name] = {
            "bias": float(np.mean(residual)),
            "rmse": float(np.sqrt(np.mean(residual**2))),
            "max_absolute_error": float(np.max(np.abs(residual))),
        }
    return {
        "radii_px": radii.tolist(),
        "values": curves,
        "residual_vs_reference": residuals,
        "difference": [
            a - b for a, b in zip(curves["torchsky"], curves["peer"], strict=True)
        ],
        "error_summary": {
            **errors,
            "difference": {
                key: errors["torchsky"][key] - errors["peer"][key]
                for key in errors["peer"]
            },
        },
        "physical_profile": checks,
        "interval_reason": "one profile per method, with nested apertures",
    }


def _product(data, identity, reference, rows, name):
    if _name(data, "tool") != name:
        raise ValueError(f"expected product from {name}")
    for key in ("case", "track", *HASH_KEYS):
        if data.get(key) != reference[key]:
            raise ValueError(f"{name} {key} differs from reference")
    if _object(data.get("rows"), f"{name} rows").keys() != rows.keys():
        raise ValueError(f"{name} field IDs differ from the complete blind set")
    identity.update(
        {
            key: _name(data, key)
            for key in (
                "tool",
                "version",
                "source",
                "source_initialization",
                "source_count_prior",
            )
        }
    )
    if identity["source_initialization"] != "pixels":
        raise ValueError(f"{name} must initialize sources from pixels")
    if identity["source_count_prior"] != "unknown":
        raise ValueError(f"{name} must search with unknown source count")
    threshold = _number(data, "threshold")
    expected = _number(
        _object(reference.get("thresholds"), "reference thresholds"), name
    )
    if threshold < 0 or threshold != expected:
        raise ValueError(f"{name} threshold must equal its nonnegative frozen value")
    identity["threshold"] = threshold


def score_catalogs(
    reference_path: Path, subject_path: Path, peer_path: Path, peer: str
) -> dict:
    """Score a matched subject and peer against a frozen evaluator catalog."""
    if not isinstance(peer, str) or not peer.strip() or peer == "torchsky":
        raise ValueError("a named external peer is required")
    reference, ref_file = _read(reference_path)
    subject, sub_file = _read(subject_path)
    comparator, comp_file = _read(peer_path)
    if reference.get("case") != CASE or reference.get("track") != TRACK:
        raise ValueError(f"expected {CASE}/{TRACK} reference")
    for key in HASH_KEYS:
        if re.fullmatch(r"[0-9a-f]{64}", _name(reference, key)) is None:
            raise ValueError(f"{key} must be a lower-case SHA256 digest")
    radius = _number(reference, "match_radius_px")
    budget = _number(reference, "false_sources_per_field_limit")
    if radius <= 0 or budget < 0:
        raise ValueError("invalid match radius or false-source budget")
    rows = _object(reference.get("rows"), "reference rows")
    if not rows or not all(key.strip() for key in rows):
        raise ValueError("nonempty reference field IDs required")
    _product(subject, sub_file, reference, rows, "torchsky")
    _product(comparator, comp_file, reference, rows, peer)

    overall, strata = {}, defaultdict(dict)
    for field_id, row in sorted(rows.items()):
        truth = _sources(row, reference=True)
        stratum, block = _name(row, "stratum"), _name(row, "block")
        if (stratum == "blank") != (not truth):
            raise ValueError(
                "blank controls must have stratum 'blank' and no truth sources"
            )
        if stratum == "asymmetric_single" and len(truth) != 1:
            raise ValueError(
                "asymmetric_single controls must have exactly one truth source"
            )
        stats = np.stack(
            [
                _statistics(
                    truth, _sources(data["rows"][field_id], reference=False), radius
                )
                for data in (subject, comparator)
            ]
        )
        for group in (overall, strata[stratum]):
            if block in group:
                group[block] += stats
            else:
                group[block] = stats.copy()
    if not {"blank", "asymmetric_single"} <= strata.keys():
        raise ValueError(
            "blind search requires blank and asymmetric_single control strata"
        )

    report = {
        "schema_version": 1,
        "case": CASE,
        "track": TRACK,
        **{key: reference[key] for key in HASH_KEYS},
        "reference": ref_file,
        "subject": sub_file,
        "comparator": comp_file,
        "detection_rule": {
            "match_radius_px": radius,
            "false_sources_per_field_limit": budget,
            "thresholds": {
                "torchsky": sub_file["threshold"],
                peer: comp_file["threshold"],
            },
            "assignment": "maximum cardinality, then minimum total Euclidean distance",
        },
        "overall": _summary(overall, budget),
        "strata": {
            name: _summary(group, budget) for name, group in sorted(strata.items())
        },
        "encircled_energy": _energy(reference, subject, comparator),
        "measurement_notes": {
            "matched_source_metrics": "each method's own matches, with fitted minus truth errors",
            "false_companions": "all unmatched detections in fields with one truth source",
            "flux_68_interval_coverage": (
                "conditional on a match and reported marginal flux sigma; "
                "coverage uses fitted flux plus or minus one sigma and does not propagate PSF uncertainty"
            ),
            "paired_cluster_jackknife_95": (
                "normal approximation from paired delete-one-block estimates; "
                "zero estimated spread can occur on small samples and does not certify the false-source budget"
            ),
        },
    }
    json.dumps(report, allow_nan=False)
    return report
