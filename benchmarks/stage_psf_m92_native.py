"""Verify and cut out the frozen common M92 NIRCam F277W footprint."""

from __future__ import annotations

import argparse
from functools import cache
from importlib.metadata import version
import json
from pathlib import Path

from astropy.wcs import NoConvergence

from benchmarks.stage_psf_lmc_native import _file_identity, _verify_product
from torchsky_harness.subject import sha256

MANIFEST = (
    Path(__file__).resolve().parents[1]
    / "campaigns/continuous_sky/protocol/in/psf_m92_f277w_inputs.json"
)
PHASES = ("fit", "fit", "evaluation")


def stage(input_dir: Path, ref_dirs: list[Path], output_dir: Path) -> dict:
    manifest = json.loads(MANIFEST.read_bytes())
    footprint = manifest["footprint"]
    pilot = {
        "box": footprint["box"],
        "detector": manifest["detector"],
        "pupil": manifest["pupil"],
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    reference_identity = cache(_file_identity)
    records = []
    for phase, expected in zip(PHASES, manifest["nominal_dithers"], strict=True):
        uri = expected["archive_uri"]
        path = input_dir / uri.rsplit("/", 1)[-1]
        record = {"archive_uri": uri, "phase": phase, "filter": manifest["filter"]}
        records.append(record)
        if not path.is_file():
            record["status"] = "product_missing"
            continue
        try:
            _verify_product(
                path,
                record,
                pilot,
                ref_dirs,
                reference_identity,
                output_dir,
                expected=expected,
            )
            native = record["native_pixels"]
            x0, y0, x1, y1 = native["bounds_xyxy_zero_based_half_open"]
            height, width = native["detector_shape_yx"]
            clearance = min(x0, y0, width - x1, height - y1)
            if clearance < footprint["minimum_crop_detector_edge_clearance_px"]:
                raise ValueError(
                    "M92 native cutout violates the frozen detector-edge clearance"
                )
            record["native_pixels"]["detector_edge_clearance_px"] = clearance
        except (KeyError, NoConvergence, OSError, RuntimeError, ValueError) as error:
            record.update(status="invalid", reason=str(error))

    report = {
        "scope": "Native M92 F277W pixels in the frozen common NRCBLONG footprint",
        "manifest_sha256": sha256(MANIFEST),
        "box": footprint["box"],
        "footprint": footprint,
        "records": records,
        "verified_exposure_count": sum(row["status"] == "verified" for row in records),
        "versions": {name: version(name) for name in ("astropy", "numpy", "torchfits")},
    }
    (output_dir / "ingestion.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--ref-dir", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = stage(args.input_dir, args.ref_dir, args.out)
    return int(report["verified_exposure_count"] != len(PHASES))


if __name__ == "__main__":
    raise SystemExit(main())
