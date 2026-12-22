"""Verify and stage native F277W NRCBLONG visit calibration."""

from __future__ import annotations

import argparse
from functools import cache
from importlib.metadata import version
import json
from pathlib import Path

from benchmarks.stage_psf_lmc_native import _file_identity, _verify_product
from torchsky_harness.subject import sha256

MANIFEST = (
    Path(__file__).resolve().parents[1]
    / "campaigns/continuous_sky/protocol/in/psf_sextans_a_f277w_inputs.json"
)
PHASES = ("fit", "fit", "calibration", "evaluation")


def stage(inputs, refs, out, *, manifest_path=MANIFEST):
    manifest = json.loads(manifest_path.read_bytes())
    out.mkdir(parents=True, exist_ok=False)
    reference_identity = cache(_file_identity)
    records = []
    for phase, pinned in zip(PHASES, manifest["calibrated_products"], strict=True):
        uri = pinned["archive_uri"]
        item = {"archive_uri": uri, "phase": phase, "filter": manifest["filter"]}
        _verify_product(
            inputs / uri.rsplit("/", 1)[-1],
            item,
            manifest,
            refs,
            reference_identity,
            out,
            expected=pinned,
        )
        if item["status"] != "verified":
            raise ValueError(f"incomplete native calibration evidence for {uri}")
        records.append(item)
    report = {
        "scope": f"Verified native F277W dithers of {manifest['target']} from program {manifest['program']}",
        "manifest_sha256": sha256(manifest_path),
        "box": manifest["box"],
        "records": records,
        "versions": {name: version(name) for name in ("astropy", "numpy", "torchfits")},
    }
    with (out / "ingestion.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--ref-dir", type=Path, action="append", required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    stage(args.input_dir, args.ref_dir, args.out, manifest_path=args.manifest)


if __name__ == "__main__":
    main()
