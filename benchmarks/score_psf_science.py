"""Score blind exports from torchsky and one specialist on identical measurements.

All three JSON objects contain case, input_sha256, split_sha256, protocol_sha256
and a rows object keyed by the complete set of blind observation IDs. The hashes
identify frozen input measurements, membership and experiment settings. The
evaluator keeps reference rows private until predictions are frozen. Reference
rows add block (independent field/visit/sequence) and stratum (a predeclared
condition such as flux bin, separation bin or telemetry tier). Product headers
add tool, version and source (import path, executable or versioned artifact).
No package is run or installed by this scorer.

Case-specific row fields, in addition to those headers:

* weak_lensing: g1, g2 (true applied or measured ensemble shear).
* surface_brightness_fluctuations: fluctuation_flux in common incident flux
  units per independent field, with strictly positive reference amplitudes.
* extragalactic: flux in common positive-reference units, east_mas, north_mas,
  half_light_radius_arcsec, e1, e2. Use the same tangent-plane and ellipticity
  convention and compare each registered galaxy/band/visit on the frozen set.
* crowded_field: flux_ratio (secondary / primary), separation_px, x_px, y_px
  (primary centroid). Reference also supplies isolated_calibrators (count).
  Score photometry at every reference position. On the zero_isolation track,
  both exports declare source_initialization="pixels", source_count_prior,
  psf_fit and psf_prior.
  The torchsky fit must use the joint field. Reference positions stay with
  the evaluator for cross-identification after fitting.
* adaptive_optics: strehl, ee_core, ee_halo (annular energy outside core),
  flux (extracted flux in common units). Apertures and spectra are frozen.
* trails: flux, x_px, y_px (mid-exposure), vx_px_s, vy_px_s.
* direct_imaging and low_photon_video: truth sources_xy_px=[[x,y], ...];
  product detections=[[x,y,score], ...] for each complete search field, including
  blank fields. Reference header specifies match_radius_px, fp_per_field_limit
  and thresholds={tool: value} chosen on development data. A larger score is
  more significant. Video rows also have amplitude, a forced variable-source
  flux amplitude for injected variables (reference null on control fields).
  Each video row declares target_e_per_frame in the reference, the preassigned
  injection budget in source electrons per target per frame, shared by injections
  in that field and its matched blank controls. Separate mixed budgets into
  independently searched fields so their false positives are counted once.

The scorecard includes paired subject-minus-peer differences, metrics per
stratum and 95% normal-approximation intervals from a paired delete-one-block
jackknife when identifiable. A scored comparison is evidence, not a SOTA gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree


CASES = {
    "weak_lensing",
    "surface_brightness_fluctuations",
    "extragalactic",
    "crowded_field",
    "adaptive_optics",
    "direct_imaging",
    "trails",
    "low_photon_video",
}
SEARCH = {"direct_imaging", "low_photon_video"}
HASH_KEYS = ("input_sha256", "split_sha256", "protocol_sha256")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _read(path):
    raw = Path(path).read_bytes()
    data = json.loads(raw, object_pairs_hook=_unique_object)
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return data, {
        "path": str(Path(path).resolve()),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _name(record, key):
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a nonempty string")
    return value


def _number(record, key):
    value = record.get(key)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{key} must be a finite number")
    return float(value)


def _positions(record, key, width):
    rows = record.get(key)
    if not isinstance(rows, list):
        raise ValueError(f"{key} must be a list")
    if any(not isinstance(row, list) or len(row) != width for row in rows):
        raise ValueError(f"{key} must have {width} columns")
    for row in rows:
        for value in row:
            _number({"coordinate_or_score": value}, "coordinate_or_score")
    return np.asarray(rows, dtype=float).reshape(-1, width)


def _detections(truth, product, radius, threshold):
    targets = _positions(truth, "sources_xy_px", 2)
    candidates = _positions(product, "detections", 3)
    measured = candidates[candidates[:, 2] >= threshold, :2]
    found = 0
    if len(targets) and len(measured):
        # One-to-one, maximum-cardinality matches within the predeclared radius.
        # A duplicate or unmatched detection remains a false positive.
        neighbours = cKDTree(measured).query_ball_point(targets, radius)
        indices = [j for hits in neighbours for j in hits]
        offsets = np.cumsum([0, *(len(hits) for hits in neighbours)])
        graph = csr_matrix(
            (np.ones(len(indices), bool), indices, offsets),
            shape=(len(targets), len(measured)),
        )
        found = int(np.sum(maximum_bipartite_matching(graph, perm_type="column") >= 0))
    return {
        "completeness": (found, len(targets)),
        "false_positives_per_field": (len(measured) - found, 1),
    }


def _relative_error(truth, product, key):
    target = _number(truth, key)
    if target <= 0:
        raise ValueError(f"reference {key} must be positive for fractional bias")
    return (_number(product, key) - target) / target


def _row_metrics(case, truth, prediction, ref, peer):
    """Per-observation additive numerators and denominators."""

    def error(key):
        return _number(prediction, key) - _number(truth, key)

    if case in SEARCH:
        metrics = _detections(
            truth, prediction, ref["match_radius_px"], ref["thresholds"][peer]
        )
        if case == "low_photon_video":
            if "amplitude" not in truth:
                raise ValueError("video controls must explicitly set amplitude to null")
            metrics["amplitude_fractional_bias"] = (
                (0, 0)
                if truth["amplitude"] is None
                else (_relative_error(truth, prediction, "amplitude"), 1)
            )
        return metrics
    if case == "adaptive_optics":
        for key in ("strehl", "ee_core", "ee_halo"):
            if not 0 <= _number(truth, key) <= 1:
                raise ValueError(f"invalid reference {key}")
        if truth["ee_core"] + truth["ee_halo"] > 1 + 1e-12:
            raise ValueError("reference core and annular energy exceeds one")
        return {
            **{
                f"{key}_mean_abs_error": (abs(error(key)), 1)
                for key in ("strehl", "ee_core", "ee_halo")
            },
            "flux_fractional_bias": (_relative_error(truth, prediction, "flux"), 1),
        }
    if case == "surface_brightness_fluctuations":
        fractional = _relative_error(truth, prediction, "fluctuation_flux")
        return {
            "fluctuation_flux_fractional_bias": (fractional, 1),
            "fluctuation_flux_fractional_rmse": (fractional**2, 1),
            "fluctuation_flux_mean_absolute_fractional_error": (abs(fractional), 1),
        }
    if case == "extragalactic":
        dx, dy = error("east_mas"), error("north_mas")
        flux_error = _relative_error(truth, prediction, "flux")
        radius_error = _relative_error(truth, prediction, "half_light_radius_arcsec")
        return {
            "flux_fractional_bias": (flux_error, 1),
            "flux_fractional_rmse": (flux_error * flux_error, 1),
            "east_bias_mas": (dx, 1),
            "north_bias_mas": (dy, 1),
            "centroid_rmse_mas": (dx * dx + dy * dy, 1),
            "half_light_radius_fractional_bias": (radius_error, 1),
            "half_light_radius_fractional_rmse": (radius_error * radius_error, 1),
            "ellipticity_rmse": (error("e1") ** 2 + error("e2") ** 2, 1),
        }
    dx, dy = error("x_px"), error("y_px")
    metrics = {"centroid_rmse_px": (dx * dx + dy * dy, 1)}
    if case == "crowded_field":
        if _number(truth, "separation_px") < 0:
            raise ValueError("negative reference separation")
        metrics.update(
            {
                "flux_ratio_fractional_bias": (
                    _relative_error(truth, prediction, "flux_ratio"),
                    1,
                ),
                "separation_bias_px": (error("separation_px"), 1),
            }
        )
    else:
        dvx, dvy = error("vx_px_s"), error("vy_px_s")
        metrics.update(
            {
                "rate_rmse_px_s": (dvx * dvx + dvy * dvy, 1),
                "flux_fractional_bias": (_relative_error(truth, prediction, "flux"), 1),
            }
        )
    return metrics


def _statistics(case, truths, predictions, reference, peer):
    if case == "weak_lensing":
        applied = [[_number(row, "g1"), _number(row, "g2"), 1.0] for row in truths]
        measured = [[_number(row, "g1"), _number(row, "g2")] for row in predictions]
        return np.array(applied), np.array(measured)
    metrics = [
        _row_metrics(case, t, p, reference, peer)
        for t, p in zip(truths, predictions, strict=True)
    ]
    return {
        key: np.array([row[key] for row in metrics], dtype=float) for key in metrics[0]
    }


def _summary(stats, mask):
    if isinstance(stats, tuple):
        applied, measured = stats
        response, _, rank, _ = np.linalg.lstsq(
            applied[mask], measured[mask], rcond=None
        )
        keys = ("m1", "m2", "c1", "c2", "g1_to_g2", "g2_to_g1")
        if rank < 3:
            return dict.fromkeys(keys)
        return dict(
            zip(
                keys,
                map(
                    float,
                    (
                        response[0, 0] - 1,
                        response[1, 1] - 1,
                        *response[2],
                        response[0, 1],
                        response[1, 0],
                    ),
                ),
                strict=True,
            )
        )
    result = {}
    for key, values in stats.items():
        numerator, denominator = values[mask].sum(axis=0)
        value = float(numerator / denominator) if denominator else None
        if value is not None and (key.endswith("_rmse") or "_rmse_" in key):
            value = math.sqrt(value)
        result[key] = value
    return result


def _paired(case, subject, peer, blocks, mask, reference):
    left, right = _summary(subject, mask), _summary(peer, mask)
    groups = np.unique(blocks[mask])
    jackknife = []
    if len(groups) >= 3:
        for group in groups:
            keep = mask & (blocks != group)
            jackknife.append((_summary(subject, keep), _summary(peer, keep)))
    metrics = {}
    for key, value in left.items():
        delta = None if value is None or right[key] is None else value - right[key]
        interval = None
        if (
            delta is not None
            and jackknife
            and all(a[key] is not None and b[key] is not None for a, b in jackknife)
        ):
            estimates = np.array([a[key] - b[key] for a, b in jackknife])
            error = math.sqrt(
                (len(groups) - 1)
                / len(groups)
                * np.sum((estimates - estimates.mean()) ** 2)
            )
            interval = [delta - 1.96 * error, delta + 1.96 * error]
        metric = {
            "torchsky": value,
            "peer": right[key],
            "difference": delta,
            "paired_cluster_jackknife_95": interval,
        }
        if delta is None:
            metric["unavailable_reason"] = (
                "reference lacks events, injected variables, or independent shears"
            )
        if interval is None:
            metric["interval_reason"] = (
                "requires at least three independent blocks with identifiable delete-one estimates"
            )
        metrics[key] = metric
    report = {
        "rows": int(mask.sum()),
        "independent_blocks": len(groups),
        "metrics": metrics,
    }
    if case in SEARCH:
        limit = reference["fp_per_field_limit"]
        report["false_positive_budget_met"] = {
            "torchsky": left["false_positives_per_field"] <= limit,
            "peer": right["false_positives_per_field"] <= limit,
        }
    return report


def score_files(reference: Path, subject: Path, comparator: Path, peer: str) -> dict:
    """Score already-run exports. Incomplete pairing raises ValueError."""
    ref, ref_file = _read(reference)
    ts, ts_file = _read(subject)
    other, peer_file = _read(comparator)
    case = _name(ref, "case")
    if (
        case not in CASES
        or not isinstance(peer, str)
        or peer == "torchsky"
        or not peer.strip()
    ):
        raise ValueError("unknown science case or invalid external peer")
    for key in HASH_KEYS:
        value = _name(ref, key)
        if not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError(f"{key} must be a lower-case SHA256 digest")
    rows = ref.get("rows")
    if not isinstance(rows, dict) or not rows or not all(key.strip() for key in rows):
        raise ValueError("nonempty reference row IDs required")
    for data, identity, name in ((ts, ts_file, "torchsky"), (other, peer_file, peer)):
        if _name(data, "tool") != name:
            raise ValueError(f"expected product from {name}")
        for key in ("case", *HASH_KEYS):
            if data.get(key) != ref[key]:
                raise ValueError(f"{name} {key} differs from reference")
        if not isinstance(data.get("rows"), dict) or data["rows"].keys() != rows.keys():
            raise ValueError(f"{name} row IDs differ from the complete blind set")
        identity.update(
            {key: _name(data, key) for key in ("tool", "version", "source")}
        )
    if case in SEARCH:
        if (
            _number(ref, "match_radius_px") <= 0
            or _number(ref, "fp_per_field_limit") < 0
        ):
            raise ValueError("invalid detection match radius or false-positive budget")
        thresholds = ref.get("thresholds")
        if not isinstance(thresholds, dict):
            raise ValueError("freeze per-method detection thresholds in the reference")
        for name in ("torchsky", peer):
            _number(thresholds, name)
    ids = sorted(rows)
    records = [[data["rows"][key] for key in ids] for data in (ref, ts, other)]
    if not all(isinstance(row, dict) for group in records for row in group):
        raise ValueError("measurement rows must be objects")
    truths, predictions, comparison = records
    if case in SEARCH and not any(t.get("sources_xy_px") == [] for t in truths):
        raise ValueError("blind searches require blank control fields")
    blocks = np.array([_name(t, "block") for t in truths])
    strata = np.array([_name(t, "stratum") for t in truths])
    left = _statistics(case, truths, predictions, ref, "torchsky")
    right = _statistics(case, truths, comparison, ref, peer)

    def compare(mask):
        return _paired(case, left, right, blocks, mask, ref)

    report = {
        "schema_version": 1,
        "case": case,
        **{key: ref[key] for key in HASH_KEYS},
        "reference": ref_file,
        "subject": ts_file,
        "comparator": peer_file,
        "overall": compare(np.ones(len(ids), dtype=bool)),
        "strata": {str(s): compare(strata == s) for s in np.unique(strata)},
    }
    if any(m["difference"] is None for m in report["overall"]["metrics"].values()):
        raise ValueError(
            "overall reference cannot identify all required science metrics"
        )
    if case in SEARCH:
        report["detection_rule"] = {
            key: ref[key]
            for key in ("match_radius_px", "fp_per_field_limit", "thresholds")
        }
    if case == "crowded_field":
        counts = [row.get("isolated_calibrators") for row in truths]
        if any(type(count) is not int or count < 0 for count in counts):
            raise ValueError(
                "reference isolated_calibrators must be nonnegative integers"
            )
        zero = np.array(counts) == 0
        if ref.get("track") == "zero_isolation":
            if not zero.all():
                raise ValueError(
                    "zero_isolation requires zero isolated calibrators in every field"
                )
            calibration = {}
            for product in (ts, other):
                fit = {
                    key: _name(product, key)
                    for key in (
                        "source_initialization",
                        "source_count_prior",
                        "psf_fit",
                        "psf_prior",
                    )
                }
                if fit["source_initialization"] != "pixels":
                    raise ValueError(
                        "zero_isolation requires source initialization from pixels"
                    )
                calibration[product["tool"]] = fit
            if (
                calibration["torchsky"]["source_count_prior"]
                != calibration[peer]["source_count_prior"]
            ):
                raise ValueError(
                    "zero_isolation requires the same source-count information for both methods"
                )
            if calibration["torchsky"]["psf_fit"] != "joint_field":
                raise ValueError(
                    "zero_isolation requires a torchsky PSF learned from the joint field"
                )
            report["psf_calibration"] = calibration
        report["zero_isolated_calibrators"] = (
            compare(zero)
            if zero.any()
            else {"unavailable_reason": "no field with zero isolated calibrators"}
        )
    if case == "low_photon_video":
        budgets = np.array([_number(row, "target_e_per_frame") for row in truths])
        if np.any(budgets <= 0):
            raise ValueError("video target_e_per_frame must be positive")
        faint = budgets < 1
        report["subelectron_per_frame"] = (
            compare(faint)
            if faint.any()
            else {
                "unavailable_reason": "no field searched below one source electron per target per frame"
            }
        )
    # Overflow in derived metrics is a failed run, even for Python API callers.
    json.dumps(report, allow_nan=False)
    return report


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("reference", "subject", "comparator", "json-out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--peer", required=True)
    args = parser.parse_args()
    report = score_files(args.reference, args.subject, args.comparator, args.peer)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
