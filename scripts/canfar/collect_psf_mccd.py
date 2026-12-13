"""Recover a checksummed full-plane MegaCam result from a CANFAR session log."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import re
from statistics import median


def recover(log, marker="MCCD"):
    label = re.escape(marker)
    statuses = re.findall(rf"^{label}_EXIT (\d+)$", log, re.MULTILINE)
    digests = re.findall(
        rf"^{label}_SCORE_SHA256 ([0-9a-f]{{64}})\b", log, re.MULTILINE
    )
    encoded = re.findall(
        rf"^{label}_SCORE_BASE64 ([A-Za-z0-9+/]+={{0,2}})$", log, re.MULTILINE
    )
    if statuses != ["0"] or len(digests) != 1 or not encoded:
        raise ValueError(f"CANFAR log has no complete successful {marker} result")
    compressed = base64.b64decode("".join(encoded), validate=True)
    raw = gzip.decompress(compressed)
    if hashlib.sha256(raw).hexdigest() != digests[0]:
        raise ValueError(f"CANFAR {marker} score digest mismatch")
    return json.loads(raw), compressed, digests[0]


def summarize(result, session, digest):
    expected = {f"ccd{i:02d}" for i in range(40)}
    methods = result["metrics"]
    train, reserved = result["training_ids"], result["reserved_ids"]
    if (
        set(result["detectors"]) != expected
        or set(methods) != {"mccd", "torchsky"}
        or len(set(train)) != len(train)
        or len(set(reserved)) != len(reserved)
        or set(train).intersection(reserved)
    ):
        raise ValueError("MCCD run does not cover the declared independent full mosaic")
    support = set(reserved)
    for metric in methods.values():
        by_ccd = metric["by_ccd"]
        if set(by_ccd) != expected or any(
            ccd["scored"] + len(ccd["failed"]) == 0 for ccd in by_ccd.values()
        ):
            raise ValueError("missing CCD metrics")
        accounted = set(metric["star_residuals"])
        failed = [row["star_id"] for ccd in by_ccd.values() for row in ccd["failed"]]
        if (
            sum(ccd["scored"] for ccd in by_ccd.values()) != len(accounted)
            or len(set(failed)) != len(failed)
            or accounted.intersection(failed)
            or accounted | set(failed) != set(reserved)
        ):
            raise ValueError("unaccounted or duplicate held stars")
        support.intersection_update(accounted)
    common = result.get("paired_measurable_support", {})
    if common:
        paired = common["metrics"]
        if (
            common["star_count"] != len(support)
            or common["excluded_ids"] != sorted(set(reserved) - support)
            or paired.keys() != methods.keys()
            or any(
                metric["star_residuals"]
                != {star: methods[name]["star_residuals"][star] for star in support}
                for name, metric in paired.items()
            )
        ):
            raise ValueError(
                "MCCD paired support disagrees with the per-method results"
            )
    else:
        paired = methods if len(support) == len(reserved) else {}
    for metric in paired.values():
        size_error = [errors[0] for errors in metric["star_residuals"].values()]
        metric["median_signed_fractional_size_error"] = median(size_error)
        metric["median_absolute_fractional_size_error"] = median(map(abs, size_error))
    for metric in (*methods.values(), *paired.values()):
        metric.pop("star_residuals", None)
    del result["training_ids"], result["reserved_ids"]
    return {
        "session": session,
        "score_sha256": digest,
        "execution": "CANFAR scratch",
        "calibration_stars": len(train),
        "reserved_stars": len(reserved),
        "shape_fields": ["fractional_T", "e1", "e2", "rho4"],
        **result,
    }


def summarize_mosaic(result, session, digest):
    expected = {f"ccd{i:02d}" for i in range(40)}
    train = set(result["training_ids"])
    reserved = {row["id"] for row in result["reserved_stars"]}
    paired = result["paired_measurable_support"]
    measured = reserved - set(paired["excluded_ids"])
    full_metrics = result["metrics"]
    if (
        set(result["detectors"]) != expected
        or set(paired["by_ccd"]) != expected
        or sum(paired["by_ccd"].values()) != len(measured)
        or min(paired["by_ccd"].values()) == 0
        or len(train) != result["calibration_stars"]
        or len(reserved) != result["evaluation_stars"]
        or reserved.intersection(train)
        or result["failed_methods"]
        or len(measured) != paired["star_count"]
        or paired["metrics"].keys() != full_metrics.keys()
        or any(
            set(metric["star_residuals"]) != measured
            for metric in paired["metrics"].values()
        )
    ):
        raise ValueError("incomplete paired MegaCam coverage")
    for metric in (*full_metrics.values(), *paired["metrics"].values()):
        metric.pop("star_residuals")
    del result["training_ids"], result["reserved_stars"]
    return {
        "session": session,
        "score_sha256": digest,
        "execution": "CANFAR scratch",
        **result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, help="raw CANFAR API log saved locally")
    parser.add_argument("--session", required=True)
    parser.add_argument("--out", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--mosaic-accuracy", action="store_true")
    modes.add_argument("--mosaic-ablation", action="store_true")
    parser.add_argument(
        "--partial",
        action="store_true",
        help="checkpoint each finished ablation exposure while the batch is running",
    )
    parser.add_argument(
        "--checkpoints",
        type=Path,
        help="recover earlier exposure reports from this session's checkpoint directory",
    )
    args = parser.parse_args()
    if args.partial and not args.mosaic_ablation:
        parser.error("--partial requires --mosaic-ablation")
    if args.checkpoints is not None and (args.partial or not args.mosaic_ablation):
        parser.error("--checkpoints requires final --mosaic-ablation collection")
    if args.log is None:
        from canfar.sessions import Session

        with Session() as client:
            logs = client.logs(args.session, errors="raise")
        log = (logs or {}).get(args.session, "")
    else:
        log = args.log.read_text()
    if args.mosaic_ablation:
        if args.partial:
            print(
                json.dumps(
                    {
                        "verified_exposures": checkpoint_ablation(
                            log, args.session, args.out
                        )
                    }
                )
            )
        else:
            collect_ablation(log, args.session, args.out, checkpoints=args.checkpoints)
        return
    full, compressed, digest = recover(
        log, "MOSAIC" if args.mosaic_accuracy else "MCCD"
    )
    summary = summarize_mosaic if args.mosaic_accuracy else summarize
    compact = summary(full, args.session, digest)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "shapes.json.gz").write_bytes(compressed)
    (args.out / "summary.json").write_text(
        json.dumps(compact, indent=2, allow_nan=False) + "\n"
    )


def collect_ablation(log, session, out, *, checkpoints=None):
    full, compressed, digest = recover(log, "MEGACAM_BATCH")
    if (
        checkpoints is not None
        and (checkpoints / "session.txt").read_text().strip() != session
    ):
        raise ValueError("checkpoint belongs to another CANFAR session")
    available = {}
    reports = {}
    for exposure, state in full["exposures"].items():
        if not re.fullmatch(r"[0-9]{7}", exposure):
            raise ValueError("invalid MegaCam exposure identifier in the batch")
        if state["status"] != "scored":
            continue
        label = f"MEGACAM_{exposure}"
        filename = f"{exposure}.json.gz"
        checkpoint = checkpoints / filename if checkpoints is not None else None
        if f"{label}_SCORE_SHA256 " in log and f"{label}_EXIT 0" in log:
            _, packed, checksum = recover(log, label)
        elif checkpoint is not None and checkpoint.is_file():
            packed = checkpoint.read_bytes()
            checksum = hashlib.sha256(gzip.decompress(packed)).hexdigest()
        else:
            available[exposure] = {"status": "missing_log_output"}
            continue
        expected = (
            (full.get("paired_results") or {})
            .get("exposures", {})
            .get(exposure, {})
            .get("report_sha256")
        )
        if expected is not None and checksum != expected:
            raise ValueError(
                f"exposure {exposure} digest disagrees with the paired score"
            )
        reports[filename] = packed
        available[exposure] = {"file": filename, "score_sha256": checksum}
    out.mkdir(parents=True, exist_ok=False)
    (out / "batch.json.gz").write_bytes(compressed)
    for filename, report in reports.items():
        (out / filename).write_bytes(report)
    compact = {
        "session": session,
        "score_sha256": digest,
        "available_exposure_reports": available,
        **full,
    }
    (out / "summary.json").write_text(
        json.dumps(compact, indent=2, allow_nan=False) + "\n"
    )


def checkpoint_ablation(log, session, out):
    """Keep complete exposure reports even before the batch emits a summary."""
    markers = re.findall(r"^MEGACAM_([0-9]{7})_EXIT 0$", log, re.MULTILINE)
    if not markers:
        return []
    reports = {exposure: recover(log, f"MEGACAM_{exposure}") for exposure in markers}
    out.mkdir(parents=True, exist_ok=True)
    owner = out / "session.txt"
    if owner.exists():
        if owner.read_text().strip() != session:
            raise ValueError("checkpoint belongs to another CANFAR session")
    else:
        with owner.open("x") as stream:
            stream.write(session + "\n")
    for exposure, (_, packed, digest) in reports.items():
        path = out / f"{exposure}.json.gz"
        if path.exists():
            if hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest() != digest:
                raise ValueError(f"conflicting CANFAR checkpoint for {exposure}")
        else:
            with path.open("xb") as stream:
                stream.write(packed)
    return sorted(path.stem.removesuffix(".json") for path in out.glob("*.json.gz"))


if __name__ == "__main__":
    main()
