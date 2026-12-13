"""Verify a completed DECam session and recompute coverage from individual CCDs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re

from benchmarks.bench_psf_decam_multiband import ARMS, CHIPS, VISITS, _aggregate
from scripts.canfar.collect_psf_mccd import recover
from scripts.canfar.submit_psf_decam import MANIFEST, ROOT
from torchsky_harness.subject import sha256


def _matches(recorded, computed):
    # Linux and macOS reductions can round the last bits differently.
    if isinstance(computed, dict):
        return recorded.keys() == computed.keys() and all(
            _matches(recorded[k], v) for k, v in computed.items()
        )
    if isinstance(computed, float):
        return math.isclose(recorded, computed, rel_tol=1e-12)
    return recorded == computed


def verify(result, manifest_hash, device):
    if (
        result["manifest_sha256"] != manifest_hash
        or result["device"] != device
        or result["visits"] != {str(key): band for key, band in VISITS.items()}
        or result["expected_chips"] != list(CHIPS)
        or result["failed_visits"]
        or result["complete"] is not True
    ):
        raise ValueError("incomplete or mismatched DECam campaign")
    expected = {(v, c) for v in VISITS for c in CHIPS}
    if set(result["ccd"]) != {f"{v}/{c}" for v, c in expected}:
        raise ValueError("missing or unexpected detector-visit")
    rows = {(v, c): result["ccd"][f"{v}/{c}"] for v, c in expected}
    metrics = {
        "aperture_fractional_rms",
        "aperture_median_fractional_bias",
        "free_sky_aperture_fractional_rms",
        "relative_pixel_rms",
        "median_absolute_aperture_error",
    }
    for key, row in rows.items():
        if (
            row.get("failures")
            or row.get("held", 0) <= 0
            or row.get("training", 0) < 6
            or set(row.get("metrics", {})) != set(ARMS)
            or any(
                set(values) != metrics or not all(map(math.isfinite, values.values()))
                for values in row["metrics"].values()
            )
        ):
            raise ValueError(f"invalid matched science results for {key}")
    # JSON converts exposure keys to strings and detector tuples to lists.
    recalculated = json.loads(json.dumps(_aggregate(rows), allow_nan=False))
    if not _matches(result["coverage"], recalculated):
        raise ValueError("coverage or pooled statistics disagree with the CCD scores")
    training = sum(row["training"] for row in rows.values())
    for name in ARMS:
        if name.startswith("torchsky_"):
            model = result["joint"][name]
            if (
                model["training"] != training
                or model["held"] != recalculated["overall"]["held"]
            ):
                raise ValueError(f"{name} used different calibration or held counts")
    repeats = result["r_repeat"]
    distance = result["minimum_split_distance_arcsec"]
    if (
        not math.isfinite(distance)
        or distance < 1
        or not 2
        <= repeats["pairs"]
        <= min(
            recalculated["by_exposure"][str(v)]["held"]
            for v in VISITS
            if VISITS[v] == "r"
        )
        or set(repeats["methods"]) != set(ARMS)
        or any(
            set(values) != {"median_offset_mag", "rms_mag", "median_abs_mag"}
            or not all(map(math.isfinite, values.values()))
            for values in repeats["methods"].values()
        )
    ):
        raise ValueError("invalid sky split or repeated-star photometry")
    return recalculated


def collect(log_path, receipt, destination):
    log = log_path.read_text()
    # The scratch launcher prints its hash before redirecting the worker
    # stream. A recovered worker-only log lives under the receipt's unique ID.
    hashes = re.findall(r"^DECAM_PAYLOAD_SHA256 ([0-9a-f]{64})$", log, re.MULTILINE)
    if hashes:
        if hashes != [receipt["payload_sha256"]]:
            raise ValueError("CANFAR payload mismatch")
    elif log_path.parent.name != Path(receipt["summary_directory"]).name:
        raise ValueError("need the CANFAR log or the receipt's checkpoint directory")
    result, compressed, digest = recover(log, marker="DECAM")
    coverage = verify(
        result, sha256(ROOT / MANIFEST), "cuda" if receipt["requested_gpus"] else "cpu"
    )
    report = dict(
        session=receipt["session"],
        payload_sha256=receipt["payload_sha256"],
        score_sha256=digest,
        coverage=coverage,
        r_repeat=result["r_repeat"],
        minimum_split_distance_arcsec=result["minimum_split_distance_arcsec"],
    )
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "score.json.gz").write_bytes(compressed)
    (destination / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    collect(args.log, json.loads(args.receipt.read_text()), args.out)
