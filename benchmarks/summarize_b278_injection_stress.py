"""Summarize matched patch scores from the B278 injection stress factorial."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median
from typing import NamedTuple


FACTORS = ("psf", "color", "epoch")
CONDITIONS = tuple(product((False, True), repeat=len(FACTORS)))
ARMS = ("wircam", "joint_static", "joint_prescribed")
INJECTIONS = ("blend", "diffuse")
TOLERANCE = 1e-10


class InjectionScore(NamedTuple):
    forced_flux: float
    incident_aperture: float
    w2_relative_l2: float
    forced_flux_delta: tuple[float, ...]


def finite_number(value, label):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return value


def numeric_vector(values, length, label):
    if not isinstance(values, list) or len(values) != length:
        raise ValueError(f"{label} must contain {length} numbers")
    return tuple(finite_number(value, label) for value in values)


def read_patch(patch):
    center = numeric_vector(
        patch["center_east_north_arcsec"], 2, "center_east_north_arcsec"
    )
    by_condition = {}
    w2_pixels = set()
    for case in patch["cases"]:
        factors = case["factors"]
        if set(factors) != set(FACTORS) or any(
            type(factors[name]) is not bool for name in FACTORS
        ):
            raise ValueError(f"patch {center} must specify three Boolean factors")
        condition = tuple(factors[name] for name in FACTORS)
        if condition in by_condition:
            raise ValueError(f"patch {center} repeats condition {factors}")
        results = case["results"]
        if set(results) != set(ARMS):
            raise ValueError(
                f"patch {center}, condition {factors} must have all three arms"
            )
        arm_scores = {}
        for arm in ARMS:
            injections = results[arm]["injections"]
            if set(injections) != set(INJECTIONS):
                raise ValueError(
                    f"patch {center}, condition {factors}, {arm} is incomplete"
                )
            scores = {}
            for kind in INJECTIONS:
                score = injections[kind]
                w2 = score["held_budget"]["w2"]
                pixels = w2["pixels"]
                if type(pixels) is not int or pixels <= 0:
                    raise ValueError(
                        f"patch {center} must have positive W2 pixel counts"
                    )
                w2_pixels.add(pixels)
                relative_l2 = finite_number(
                    w2["relative_l2_sum_vs_truth"], "W2 relative L2"
                )
                if relative_l2 < 0:
                    raise ValueError(f"patch {center} has negative W2 relative L2")
                scores[kind] = InjectionScore(
                    finite_number(
                        score["forced_flux_throughput"], "forced flux throughput"
                    ),
                    finite_number(
                        score["incident_aperture_throughput"],
                        "incident aperture throughput",
                    ),
                    relative_l2,
                    numeric_vector(
                        score["forced_flux_delta"],
                        2 if kind == "blend" else 1,
                        "forced_flux_delta",
                    ),
                )
            arm_scores[arm] = scores
        by_condition[condition] = arm_scores
    if set(by_condition) != set(CONDITIONS):
        raise ValueError(f"patch {center} must have all eight factorial conditions")
    if len(w2_pixels) != 1:
        raise ValueError(
            f"patch {center} has unmatched W2 pixel counts: {sorted(w2_pixels)}"
        )
    return center, w2_pixels.pop(), by_condition


def throughput_summary(values):
    return {
        "median_throughput": median(values),
        "median_signed_fractional_error": median(value - 1 for value in values),
        "median_absolute_fractional_error": median(abs(value - 1) for value in values),
    }


def injection_summary(rows, kind, truth_ratio):
    result = {
        "forced_flux": throughput_summary([row.forced_flux for row in rows]),
        "incident_aperture": throughput_summary(
            [row.incident_aperture for row in rows]
        ),
        "median_w2_relative_l2": median(row.w2_relative_l2 for row in rows),
    }
    if kind == "diffuse":
        result["zero_forced_increment_count"] = sum(
            abs(row.forced_flux) < TOLERANCE for row in rows
        )
    else:
        ratios = [
            secondary / primary
            for primary, secondary in (row.forced_flux_delta for row in rows)
            if primary > 0 and secondary > 0
        ]
        errors = [ratio / truth_ratio - 1 for ratio in ratios]
        result["forced_flux_ratio"] = {
            "positive_window_patch_count": len(ratios),
            "nonpositive_window_patch_count": len(rows) - len(ratios),
            "median_ratio": median(ratios) if ratios else None,
            "median_signed_fractional_error": median(errors) if errors else None,
            "median_absolute_fractional_error": median(map(abs, errors))
            if errors
            else None,
        }
    return result


def paired_errors(joint, wircam):
    pairs = list(zip(joint, wircam, strict=True))
    changes = {
        "forced_flux_absolute_fractional_error": [
            abs(candidate.forced_flux - 1) - abs(baseline.forced_flux - 1)
            for candidate, baseline in pairs
        ],
        "incident_aperture_absolute_fractional_error": [
            abs(candidate.incident_aperture - 1) - abs(baseline.incident_aperture - 1)
            for candidate, baseline in pairs
        ],
        "w2_relative_l2": [
            candidate.w2_relative_l2 - baseline.w2_relative_l2
            for candidate, baseline in pairs
        ],
    }
    return {
        metric: {
            "wins": sum(delta < -TOLERANCE for delta in deltas),
            "ties": sum(abs(delta) <= TOLERANCE for delta in deltas),
            "losses": sum(delta > TOLERANCE for delta in deltas),
            "median_change": median(deltas),
        }
        for metric, deltas in changes.items()
    }


def summarize(scores):
    primary, secondary, diffuse = numeric_vector(
        scores["incident_flux"], 3, "incident_flux"
    )
    if min(primary, secondary, diffuse) <= 0:
        raise ValueError("incident fluxes must be positive")
    truth_ratio = secondary / primary
    patches = [read_patch(patch) for patch in scores["patches"]]
    if not patches or len({center for center, _, _ in patches}) != len(patches):
        raise ValueError("factorial must contain distinct patches")

    conditions = []
    for condition in CONDITIONS:
        rows = {
            arm: {
                kind: [
                    by_condition[condition][arm][kind] for _, _, by_condition in patches
                ]
                for kind in INJECTIONS
            }
            for arm in ARMS
        }
        conditions.append(
            {
                "factors": dict(zip(FACTORS, condition, strict=True)),
                "arms": {
                    arm: {
                        kind: injection_summary(rows[arm][kind], kind, truth_ratio)
                        for kind in INJECTIONS
                    }
                    for arm in ARMS
                },
                "paired_vs_wircam": {
                    arm: {
                        kind: paired_errors(rows[arm][kind], rows["wircam"][kind])
                        for kind in INJECTIONS
                    }
                    for arm in ARMS[1:]
                },
            }
        )

    return {
        "patch_count": len(patches),
        "patches": [
            {"center_east_north_arcsec": list(center), "w2_pixels": pixels}
            for center, pixels, _ in patches
        ],
        "incident_flux": scores["incident_flux"],
        "truth_secondary_to_primary_flux_ratio": truth_ratio,
        "absolute_tie_tolerance": TOLERANCE,
        "conditions": conditions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()

    scores = args.scores.read_bytes()
    report = summarize(json.loads(scores))
    report["scores_sha256"] = hashlib.sha256(scores).hexdigest()
    report["source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    serialized = json.dumps(report, indent=2, allow_nan=False)
    with args.json_out.open("x") as output:
        output.write(serialized + "\n")


if __name__ == "__main__":
    main()
