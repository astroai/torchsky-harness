"""Aggregate paired PSF ablations on distinct full-focal-plane MegaCam exposures."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

CCD_IDS = tuple(f"ccd{i:02d}" for i in range(40))
SHAPE_FIELDS = (
    "fractional_T_error",
    "e1_error",
    "e2_error",
    "adaptive_radial_fourth_error",
)
COMPANION_CHANNELS = tuple(f"{axis}_{px}px" for axis in "xy" for px in (1, 2, 3))
ENDPOINTS = {"shape": SHAPE_FIELDS, "forced_companions": COMPANION_CHANNELS}


def _rms(values):
    return math.hypot(*values) / math.sqrt(len(values))


def _is_rms(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _check_counts(section, total_key):
    counts = section.get("by_ccd", {})
    valid = {
        ccd: n
        for ccd, n in counts.items()
        if type(n) is int and n >= 0 and ccd in CCD_IDS
    }
    issues = []
    if missing := [ccd for ccd in CCD_IDS if not valid.get(ccd)]:
        issues.append(f"no valid positive support on {', '.join(missing)}")
    if extras := sorted(counts.keys() - set(CCD_IDS)):
        issues.append(f"unexpected CCDs: {', '.join(extras)}")
    total = section.get(total_key)
    if type(total) is not int or total != sum(valid.values()):
        issues.append(f"{total_key} does not match the summed CCD counts")
    return {"total": total, "by_ccd": valid}, issues


def _arm_summary(rms_by_ccd, *, median_signed_error=None):
    rms = [rms_by_ccd[ccd] for ccd in CCD_IDS]
    summary = {"equal_ccd_rms": _rms(rms), "worst_ccd_rms": max(rms)}
    if type(median_signed_error) in (int, float) and math.isfinite(median_signed_error):
        summary["median_signed_error"] = median_signed_error
    return summary


def _shape(report, methods):
    section = report.get("paired_measurable_support", {})
    support, issues = _check_counts(section, "star_count")
    channels = {field: {} for field in SHAPE_FIELDS}
    method_issues = {}
    if tuple(report.get("shape_fields", ())) != SHAPE_FIELDS:
        issues.append("missing or unexpected adaptive-moment field order")
    counts = support["by_ccd"]
    if "excluded_ids" in section:
        excluded_ids = support["excluded_ids"] = section["excluded_ids"]
        if type(report.get("evaluation_stars")) is int and (
            sum(counts.values()) + len(excluded_ids) != report["evaluation_stars"]
        ):
            issues.append(
                "common and excluded shape counts do not account for all evaluation stars"
            )
    expected_ids = None
    if "reserved_stars" in report and "excluded_ids" in section:
        reserved = {row["id"]: row["ccd"] for row in report["reserved_stars"]}
        exclusions = set(section["excluded_ids"])
        if (
            len(reserved) != len(report["reserved_stars"])
            or exclusions - reserved.keys()
        ):
            issues.append("invalid reserved or excluded star IDs")
        expected_ids = reserved.keys() - exclusions
        if Counter(reserved[key] for key in expected_ids) != Counter(counts):
            issues.append("CCD counts disagree with the common reserved star IDs")

    for method in methods:
        arm = section.get("metrics", {}).get(method)
        if arm is None:
            method_issues[method] = "missing shape arm"
            continue
        if "star_residuals" in arm:
            ids = set(arm["star_residuals"])
            if expected_ids is None:
                expected_ids = ids
            if ids != expected_ids or len(ids) != support["total"]:
                method_issues[method] = "shape support disagrees with common star IDs"
                continue
        by_ccd = arm.get("by_ccd", {})
        rms_by_ccd = {ccd: row.get("rms") for ccd, row in by_ccd.items()}
        if (
            arm.get("full_focal_plane_complete") is not True
            or by_ccd.keys() != set(CCD_IDS)
            or any(
                counts.get(ccd, 0) <= 0
                or row.get("scored") != counts[ccd]
                or row.get("failed") != []
                for ccd, row in by_ccd.items()
            )
            or any(
                not isinstance(rms, list)
                or len(rms) != len(SHAPE_FIELDS)
                or not all(map(_is_rms, rms))
                for rms in rms_by_ccd.values()
            )
        ):
            method_issues[method] = (
                "lacks valid shape RMS on common support across all CCDs"
            )
            continue
        for index, field in enumerate(SHAPE_FIELDS):
            channels[field][method] = _arm_summary(
                {ccd: rms[index] for ccd, rms in rms_by_ccd.items()}
            )
    return {
        "support": support,
        "issues": issues,
        "method_issues": method_issues,
        "rms": channels,
    }


def _companions(report, methods):
    section = report.get("forced_companions", {})
    support, issues = _check_counts(section, "stars")
    support["minimum_aperture_snr"] = section.get("minimum_aperture_snr")
    if support["minimum_aperture_snr"] != 100:
        issues.append("expected the common aperture SNR threshold of 100")
    if section.get("full_focal_plane_complete") is not True:
        issues.append("incomplete full-focal-plane companion support")
    channels = {channel: {} for channel in COMPANION_CHANNELS}
    channel_issues = {channel: {} for channel in COMPANION_CHANNELS}
    method_issues = {}
    for method in methods:
        arm = section.get("metrics", {}).get(method)
        if arm is None:
            method_issues[method] = "missing forced-companion arm"
            continue
        for channel in COMPANION_CHANNELS:
            values = arm.get(channel, {})
            by_ccd = values.get("ccd_rms", {})
            if by_ccd.keys() != set(CCD_IDS) or not all(map(_is_rms, by_ccd.values())):
                channel_issues[channel][method] = "lacks valid RMS on all CCDs"
                continue
            channels[channel][method] = _arm_summary(
                by_ccd, median_signed_error=values.get("median_signed_error")
            )
    return {
        "support": support,
        "issues": issues,
        "method_issues": method_issues,
        "channel_issues": channel_issues,
        "rms": channels,
    }


def _channel_ready(exposure, family, channel, methods):
    endpoint = exposure[family]
    return not endpoint["issues"] and endpoint["rms"][channel].keys() >= set(methods)


def _paired_rms(reference, treatment):
    return {
        "reference_rms": reference,
        "treatment_rms": treatment,
        "delta_rms": treatment - reference,
    }


def _paired_channel(exposures, blocks, family, channel, reference, treatment, methods):
    by_exposure = {}
    for name, exposure in exposures.items():
        if _channel_ready(exposure, family, channel, (reference, treatment)):
            measures = exposure[family]["rms"][channel]
            by_exposure[name] = {
                **_paired_rms(
                    measures[reference]["equal_ccd_rms"],
                    measures[treatment]["equal_ccd_rms"],
                ),
                "coverage": "all_required_methods"
                if _channel_ready(exposure, family, channel, methods)
                else "pair_only",
            }
        else:
            by_exposure[name] = None

    missing = [name for name, pair in by_exposure.items() if pair is None]
    if missing:
        return {
            "coverage": "incomplete_pair",
            "per_exposure": by_exposure,
            "pooled": None,
            "missing_exposures": missing,
            "uncertainty": {"reason": "incomplete paired exposure coverage"},
        }

    reference_rms = [pair["reference_rms"] for pair in by_exposure.values()]
    treatment_rms = [pair["treatment_rms"] for pair in by_exposure.values()]
    pooled = _paired_rms(_rms(reference_rms), _rms(treatment_rms))
    deltas = [pair["delta_rms"] for pair in by_exposure.values()]
    block_ids = sorted(set(blocks.values()))
    uncertainty = {
        "reason": "at least two blocks are required for delete-one sensitivity"
    }
    if len(block_ids) >= 2:
        leave_one_out = {
            block: _rms(
                [
                    pair["treatment_rms"]
                    for name, pair in by_exposure.items()
                    if blocks[name] != block
                ]
            )
            - _rms(
                [
                    pair["reference_rms"]
                    for name, pair in by_exposure.items()
                    if blocks[name] != block
                ]
            )
            for block in block_ids
        }
        deltas_loo = list(leave_one_out.values())
        uncertainty = {
            "delete_one_block_delta_rms": leave_one_out,
            "delete_one_block_range": [min(deltas_loo), max(deltas_loo)],
        }
        if len(block_ids) >= 3:
            uncertainty["jackknife_standard_error"] = math.sqrt(
                len(deltas_loo) - 1
            ) * statistics.pstdev(deltas_loo)
        else:
            uncertainty["jackknife_unavailable_reason"] = (
                "at least three blocks are required"
            )
    return {
        "coverage": "pair_only"
        if any(pair["coverage"] == "pair_only" for pair in by_exposure.values())
        else "all_required_methods",
        "per_exposure": by_exposure,
        "pooled": pooled,
        "exposure_directions": {
            "treatment_lower_rms": sum(delta < 0 for delta in deltas),
            "tied_rms": sum(delta == 0 for delta in deltas),
            "treatment_higher_rms": sum(delta > 0 for delta in deltas),
        },
        "missing_exposures": [],
        "uncertainty": uncertainty,
    }


def score(report_paths, contrasts, *, required_methods=(), blocks=()):
    """Score ``(exposure_id, path)`` reports and ``(label, reference, treatment)`` contrasts."""
    report_paths, contrasts = list(report_paths), list(contrasts)
    if not report_paths or not contrasts:
        raise ValueError("at least one report and one planned contrast are required")
    if len({label for label, _, _ in contrasts}) != len(contrasts):
        raise ValueError("contrast labels must be unique")
    methods = set(required_methods)
    for label, reference, treatment in contrasts:
        if not all((label, reference, treatment)) or reference == treatment:
            raise ValueError("each contrast needs a label and two distinct arms")
        methods.update((reference, treatment))

    reports, sources, image_hashes, protocols = {}, {}, set(), {}
    for name, path in report_paths:
        if not name or name in reports:
            raise ValueError(f"missing or duplicate exposure ID {name!r}")
        raw = Path(path).read_bytes()
        report = json.loads(raw)
        inputs = report.get("inputs", {})
        digest = str(inputs.get("image_sha256", "")).lower()
        if not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError(f"{name}: missing or invalid image SHA-256")
        if digest in image_hashes:
            raise ValueError(f"{name}: duplicate exposure image SHA-256 {digest}")
        image_hashes.add(digest)
        reports[name] = report
        ablation = report.get("ablation", {})
        protocols[name] = {
            key: ablation[key]
            for key in ("arms", "peers", "sky_support")
            if key in ablation
        }
        methods.update(ablation.get("arms", {}))
        methods.update(ablation.get("peers", ()))
        sources[name] = {
            "report_path": str(path),
            "report_sha256": hashlib.sha256(raw).hexdigest(),
            "inputs": inputs,
            "subject": report.get("subject"),
            "versions": report.get("versions"),
            "runtime": report.get("runtime"),
            "calibration": report.get("calibration", {}),
            "calibration_stars": report.get("calibration_stars"),
            "evaluation_stars": report.get("evaluation_stars"),
            "failed_methods": report.get("failed_methods", {}),
            "training_sky_anchors_by_ccd": ablation.get("training_sky_anchors_by_ccd"),
        }
        for section in ("paired_measurable_support", "forced_companions"):
            methods.update(report.get(section, {}).get("metrics", {}))
    protocol = protocols[report_paths[0][0]]
    if mismatched := [name for name, item in protocols.items() if item != protocol]:
        raise ValueError(
            f"ablation protocols disagree for exposures {', '.join(mismatched)}"
        )
    block_assignments = list(blocks)
    blocks = (
        dict(block_assignments)
        if block_assignments
        else {name: name for name in reports}
    )
    if block_assignments and (
        len(blocks) != len(block_assignments)
        or blocks.keys() != reports.keys()
        or not all(blocks.values())
    ):
        raise ValueError(
            "block assignments must give exactly one block for every exposure"
        )
    methods = sorted(methods)
    exposures = {
        name: {
            **sources[name],
            "shape": _shape(report, methods),
            "forced_companions": _companions(report, methods),
        }
        for name, report in reports.items()
    }
    pooled = {}
    for family, channels in ENDPOINTS.items():
        pooled[family] = {
            channel: {
                method: _rms(
                    [
                        exposure[family]["rms"][channel][method]["equal_ccd_rms"]
                        for exposure in exposures.values()
                    ]
                )
                if all(
                    _channel_ready(e, family, channel, (method,))
                    for e in exposures.values()
                )
                else None
                for method in methods
            }
            for channel in channels
        }

    return {
        "coverage_complete": all(
            value is not None
            for family in pooled.values()
            for channel in family.values()
            for value in channel.values()
        ),
        "methods": methods,
        "ccd_ids": list(CCD_IDS),
        "ablation_protocol": protocol,
        "weighting": "Equal weight per CCD within each exposure, then equal weight per exposure in mean squared error before taking the root.",
        "delta_convention": "Treatment RMS minus reference RMS. Negative favors treatment on the named metric.",
        "pair_only_coverage": "Both contrasted methods have common support on every CCD. One or more other required methods lack coverage.",
        "uncertainty_scope": "The jackknife drops whole blocks of paired exposures and assumes independence between blocks. The delete-one range measures sensitivity to the observed blocks. Distinct image hashes alone cannot establish independence.",
        "block_assignment": "explicit"
        if block_assignments
        else "assumed one block per exposure",
        "blocks_by_exposure": blocks,
        "exposures": exposures,
        "pooled_equal_exposure_rms": pooled,
        "contrasts": {
            label: {
                "reference": reference,
                "treatment": treatment,
                **{
                    family: {
                        channel: _paired_channel(
                            exposures,
                            blocks,
                            family,
                            channel,
                            reference,
                            treatment,
                            methods,
                        )
                        for channel in channels
                    }
                    for family, channels in ENDPOINTS.items()
                },
            }
            for label, reference, treatment in contrasts
        },
    }


def _assignment_arg(value):
    name, separator, assigned = value.partition("=")
    if not all((name, separator, assigned)):
        raise argparse.ArgumentTypeError("expected EXPOSURE_ID=VALUE")
    return name, assigned


def _contrast_arg(value):
    label, equals, pair = value.partition("=")
    reference, colon, treatment = pair.partition(":")
    if not all((label, equals, reference, colon, treatment)) or ":" in treatment:
        raise argparse.ArgumentTypeError("expected LABEL=REFERENCE:TREATMENT")
    return label, reference, treatment


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--report",
        action="append",
        type=_assignment_arg,
        required=True,
        metavar="EXPOSURE_ID=REPORT_PATH",
    )
    cli.add_argument(
        "--block",
        action="append",
        type=_assignment_arg,
        default=[],
        metavar="EXPOSURE_ID=BLOCK",
        help="group exposures with shared observing conditions into one jackknife block",
    )
    cli.add_argument(
        "--contrast",
        action="append",
        type=_contrast_arg,
        required=True,
        metavar="LABEL=REFERENCE:TREATMENT",
    )
    cli.add_argument(
        "--require-method",
        action="append",
        default=[],
        help="require an arm or peer even if absent from the reports and contrasts",
    )
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args(argv)
    try:
        result = score(
            args.report,
            args.contrast,
            required_methods=args.require_method,
            blocks=args.block,
        )
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except (ValueError, OSError) as exc:
        cli.error(str(exc))
    return 0 if result["coverage_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
