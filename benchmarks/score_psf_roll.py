"""Compare fixed and 90-degree roll observing regimes on paired blind scenes."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import json
import math

import numpy as np
from scipy.stats import binomtest

from .score_psf_blind_catalog import (
    CASE,
    METRIC_DOMAINS,
    TRACK,
    _counts,
    _estimate,
    _statistics,
    match_sources,
    score_catalogs,
)
from .score_psf_science import _number, _read


ARMS = ("fixed", "roll90")
METHODS = ("torchsky", "photutils_epsf")
FAINT_STRATA = ("close_faint", "wide_faint")
BRIGHT_STRATA = ("close_bright", "wide_bright")
DITHER_METRIC = "mean_fifth_dither_rms_e"
RECOVERY_GROUPS = (
    "all",
    "pair_primary",
    "bright_pair_secondary",
    "faint_pair_secondary",
)


def _load_arm(root, arm, protocol, protocol_sha256):
    paths = tuple(root / arm / f"{name}.json" for name in ("reference", *METHODS))
    scores = score_catalogs(*paths, METHODS[1])
    records = {}
    for name, path, key in zip(
        ("reference", *METHODS),
        paths,
        ("reference", "subject", "comparator"),
        strict=True,
    ):
        records[name], identity = _read(path)
        if identity["sha256"] != scores[key]["sha256"]:
            raise ValueError(f"{arm}/{name} changed during scoring")
        if records[name].get("arm", arm) != arm:
            raise ValueError(f"{arm}/{name} has the wrong arm")
    reference = records["reference"]
    if reference.get("arm") != arm:
        raise ValueError(f"reference must declare arm {arm}")
    if reference["protocol_sha256"] != protocol_sha256:
        raise ValueError(f"{arm} does not match the shared frozen protocol")
    thresholds = protocol.get("thresholds")
    expected = thresholds.get(arm) if isinstance(thresholds, dict) else None
    if not isinstance(expected, dict) or any(
        _number(expected, tool) != scores["detection_rule"]["thresholds"][tool]
        for tool in METHODS
    ):
        raise ValueError(f"{arm} thresholds differ from the shared frozen protocol")
    return records, scores


def _interval(difference, leave_one_out):
    if difference is None:
        return None, "paired difference unavailable"
    if len(leave_one_out) < 3:
        return None, "fewer than three independent field blocks"
    if any(value is None for value in leave_one_out):
        return None, "deleting a block leaves a method with no observations"
    values = np.asarray(leave_one_out)
    blocks = len(values)
    error = math.sqrt((blocks - 1) / blocks * np.sum((values - values.mean()) ** 2))
    return [difference - 1.96 * error, difference + 1.96 * error], None


def _metric(key, domain, totals, by_block):
    fixed, roll90 = (_estimate(key, stats) for stats in totals)
    difference = None if fixed is None or roll90 is None else roll90 - fixed
    leave_one_out = []
    relevant = by_block[np.any(by_block[:, :, 1] > 0, axis=1)]
    for left, right in totals - relevant:
        a, b = _estimate(key, left), _estimate(key, right)
        leave_one_out.append(None if a is None or b is None else b - a)
    interval, reason = _interval(difference, leave_one_out)
    result = {
        "fixed": fixed,
        "roll90": roll90,
        "difference": difference,
        "denominator": {
            "meaning": domain,
            "fixed": int(totals[0, 1]),
            "roll90": int(totals[1, 1]),
        },
        "paired_cluster_jackknife_95": interval,
    }
    if reason:
        result["interval_reason"] = reason
    return result


def _recovery(blocks, discordances):
    # Columns are neither, gain, loss, both, encoded by the two matched flags.
    by_block = np.asarray(list(blocks.values()), dtype=int).reshape(-1, 4)
    totals = by_block.sum(axis=0)
    neither, gains, losses, both = map(int, totals)
    truth_sources = int(totals.sum())
    recovered = {"fixed": both + losses, "roll90": both + gains}
    difference = (gains - losses) / truth_sources if truth_sources else None
    leave_one_out = [
        int(row[1] - row[2]) / int(row.sum()) if row.sum() else None
        for row in totals - by_block
    ]
    interval, reason = _interval(difference, leave_one_out)
    result = {
        "truth_sources": truth_sources,
        "independent_blocks": len(by_block),
        "recovered": recovered,
        "gains": gains,
        "losses": losses,
        "both_recovered": both,
        "neither_recovered": neither,
        "completeness": {
            arm: count / truth_sources if truth_sources else None
            for arm, count in recovered.items()
        },
        "difference": difference,
        "paired_cluster_jackknife_95": interval,
        "exact_paired_p": None,
        "discordances": discordances,
    }
    if reason:
        result["interval_reason"] = reason
    if not truth_sources:
        result["exact_paired_reason"] = "no eligible truth sources"
    elif np.any(by_block.sum(axis=1) > 1):
        result["exact_paired_reason"] = (
            "more than one eligible truth source per independent block"
        )
    else:
        # Exact two-sided McNemar test, conditional on the discordant pairs.
        result["exact_paired_p"] = (
            float(binomtest(gains, gains + losses).pvalue) if gains + losses else 1.0
        )
    return result


def _truth_groups(truth, stratum):
    groups = {"all": range(len(truth))}
    if stratum in (*FAINT_STRATA, *BRIGHT_STRATA):
        if len(truth) != 2 or truth[0]["flux"] == truth[1]["flux"]:
            raise ValueError(
                f"{stratum} requires two sources with unequal truth fluxes"
            )
        primary = int(truth[1]["flux"] > truth[0]["flux"])
        secondary = (
            "faint_pair_secondary"
            if stratum in FAINT_STRATA
            else "bright_pair_secondary"
        )
        groups.update(pair_primary=(primary,))
        groups[secondary] = (1 - primary,)
    return groups


def _nearest(truth_source, detections, assigned):
    if not detections:
        return None
    distances = [
        math.hypot(s["x_px"] - truth_source["x_px"], s["y_px"] - truth_source["y_px"])
        for s in detections
    ]
    nearest = min(range(len(distances)), key=distances.__getitem__)
    return {
        "distance_px": distances[nearest],
        "assigned_truth_index": assigned.get(nearest),
    }


def _field_products(field, tool, products, truth, radius):
    detections, assignments, metrics = {}, {}, []
    for arm in ARMS:
        row = products[arm][tool]["rows"][field]
        fitted = row["sources"]
        dither = _number(row, "fifth_dither_rms_e")
        if dither < 0:
            raise ValueError(
                f"{arm}/{tool}/{field} fifth_dither_rms_e must be nonnegative"
            )
        detections[arm] = fitted
        matched, selected = match_sources(truth, fitted, radius)
        assignments[arm] = dict(zip(selected.tolist(), matched.tolist(), strict=True))
        metrics.append(np.vstack((_statistics(truth, fitted, radius), [dither, 1])))
    return detections, assignments, np.stack(metrics)


def _method_fields(tool, products, rows, radius):
    records = []
    for field, reference in sorted(rows.items()):
        truth = reference["sources"]
        detections, assignments, stats = _field_products(
            field, tool, products, truth, radius
        )
        recovery = {}
        for group, indices in _truth_groups(truth, reference["stratum"]).items():
            codes = np.zeros(4, dtype=int)
            discordances = []
            for index in indices:
                in_fixed = index in assignments["fixed"].values()
                in_rolled = index in assignments["roll90"].values()
                codes[2 * in_fixed + in_rolled] += 1
                if in_fixed != in_rolled:
                    discordances.append(
                        {
                            "field_id": field,
                            "truth_index": index,
                            "stratum": reference["stratum"],
                            "recovered_only_in": "roll90" if in_rolled else "fixed",
                            "nearest_detection": {
                                arm: _nearest(
                                    truth[index], detections[arm], assignments[arm]
                                )
                                for arm in ARMS
                            },
                        }
                    )
            if codes.sum():
                recovery[group] = (codes, discordances)
        records.append((reference["stratum"], reference["block"], stats, recovery))
    return records


def _summarize(records):
    field_blocks = defaultdict(list)
    recovery_blocks, discordances = defaultdict(dict), defaultdict(list)
    for _, block, metrics, groups in records:
        field_blocks[block].append(metrics)
        for group, (codes, details) in groups.items():
            counts = recovery_blocks[group]
            counts[block] = counts.get(block, np.zeros(4, dtype=int)) + codes
            discordances[group].extend(details)
    by_block = np.stack([np.sum(fields, axis=0) for fields in field_blocks.values()])
    totals = by_block.sum(axis=0)
    domains = {**METRIC_DOMAINS, DITHER_METRIC: "search fields"}
    counts = {
        arm: _counts(dict(zip(domains, stats, strict=True)))
        for arm, stats in zip(ARMS, totals, strict=True)
    }
    counts["difference"] = {
        key: counts["roll90"][key] - counts["fixed"][key] for key in counts["fixed"]
    }
    return {
        "rows": len(records),
        "independent_blocks": len(by_block),
        "counts": counts,
        "metrics": {
            key: _metric(key, domain, totals[:, i], by_block[:, :, i])
            for i, (key, domain) in enumerate(domains.items())
        },
        "recovery": {
            group: _recovery(recovery_blocks[group], discordances[group])
            for group in RECOVERY_GROUPS
        },
    }


def score_rolls(root: Path) -> dict:
    """Score roll90 minus fixed against common evaluator-only truth."""
    root = Path(root)
    protocol, protocol_id = _read(root / "protocol.json")
    if (
        protocol.get("case") != CASE
        or protocol.get("track") != TRACK
        or protocol.get("phase") != "eval"
    ):
        raise ValueError("roll study requires a frozen evaluation protocol")
    fields = protocol.get("fields")
    if type(fields) is not int or fields < 1:
        raise ValueError("protocol fields must be a positive count")
    products, scores = {}, {}
    for arm in ARMS:
        products[arm], scores[arm] = _load_arm(
            root, arm, protocol, protocol_id["sha256"]
        )
    fixed, rolled = (products[arm]["reference"] for arm in ARMS)
    if fixed["rows"] != rolled["rows"]:
        raise ValueError(
            "roll arms must have the same truth rows, IDs, strata, and blocks"
        )
    rows = fixed["rows"]
    if len(rows) != fields:
        raise ValueError("roll arms must have the frozen field count")
    for key in (
        "split_sha256",
        "match_radius_px",
        "false_sources_per_field_limit",
        "encircled_energy",
    ):
        if fixed[key] != rolled[key]:
            raise ValueError(f"roll arms have different {key}")
    if not set(FAINT_STRATA) <= {row["stratum"] for row in rows.values()}:
        raise ValueError("roll study requires both frozen faint-secondary strata")

    methods = {}
    budget, radius = fixed["false_sources_per_field_limit"], fixed["match_radius_px"]
    for tool, key in zip(METHODS, ("subject", "comparator"), strict=True):
        if any(
            scores["fixed"][key][field] != scores["roll90"][key][field]
            for field in ("version", "source")
        ):
            raise ValueError(f"{tool} identity differs between roll arms")
        records = _method_fields(tool, products, rows, radius)
        by_stratum = defaultdict(list)
        for record in records:
            by_stratum[record[0]].append(record)
        overall = _summarize(records)
        strata = {name: _summarize(group) for name, group in sorted(by_stratum.items())}
        operating_point = {}
        budget_checks = {}
        for arm in ARMS:
            rate = overall["metrics"]["false_sources_per_field"][arm]
            rates = {
                "all_fields": rate,
                **{
                    control: strata[control]["metrics"]["false_sources_per_field"][arm]
                    for control in ("blank", "asymmetric_single")
                },
            }
            budget_checks[arm] = {
                "observed_false_sources_per_field": rates,
                "all_observed_rates_within_budget": all(
                    value <= budget for value in rates.values()
                ),
            }
            operating_point[arm] = {
                "threshold": scores[arm]["detection_rule"]["thresholds"][tool],
                "false_sources_per_field": rate,
                "false_source_point_estimate_within_budget": rate <= budget,
            }
        methods[tool] = {
            "version": scores["fixed"][key]["version"],
            "source": scores["fixed"][key]["source"],
            "primary_endpoint": overall["recovery"]["faint_pair_secondary"],
            "operating_point": operating_point,
            "budget_checks": budget_checks,
            "overall": overall,
            "strata": strata,
        }

    report = {
        "schema_version": 1,
        "case": CASE,
        "track": TRACK,
        "phase": "eval",
        "protocol": protocol_id,
        "split_sha256": fixed["split_sha256"],
        "fields": fields,
        "match_radius_px": radius,
        "false_sources_per_field_limit": budget,
        "primary_endpoint": {
            "measure": "pooled fainter-secondary source completeness",
            "strata": list(FAINT_STRATA),
            "difference": "roll90 minus fixed at each arm's frozen threshold",
        },
        "arms": {
            arm: {
                key: scores[arm][key]
                for key in ("input_sha256", "reference", "subject", "comparator")
            }
            for arm in ARMS
        },
        "methods": methods,
        "measurement_notes": {
            "paired_cluster_jackknife_95": "normal approximation with independent field blocks",
            "exact_paired_p": "two-sided exact McNemar test for one eligible source per independent block; assumes exchangeability within a pair under the null",
            "matched_source_metrics": "each arm's own matched sources; interval coverage also requires a marginal flux sigma",
            "mean_fifth_dither_rms_e": "mean of per-field fifth-dither pixel RMS residuals, in electrons",
            "false_source_budget": "the budget comparison uses observed point estimates",
        },
    }
    json.dumps(report, allow_nan=False)
    return report
