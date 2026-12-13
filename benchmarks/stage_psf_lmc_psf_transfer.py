"""Merge the two frozen registered LMC F277W dither-pair bundles."""

from __future__ import annotations

import argparse
from hashlib import sha256 as digest
import json
from pathlib import Path
import tarfile

from benchmarks.bench_psf_lmc_spatial import PRODUCTS
from benchmarks.stage_psf_lmc_native import PILOT, _registration
from torchsky_harness.subject import sha256

FIT = PRODUCTS[:3]
A = tuple(f"jw01476003004_04101_0000{i}_nrcblong_cal.fits" for i in (1, 2))
B = tuple(f"jw04447001004_04101_0000{i}_nrcblong_cal.fits" for i in (1, 2))
CALIBRATION = (*FIT, A[0], B[0])
WITHHELD = (A[1], B[1])
ARCHIVE_ROOT = "lmc-native"


def _member(archive, basename):
    name = f"{ARCHIVE_ROOT}/{basename}"
    matches = [entry for entry in archive.getmembers() if entry.name == name]
    if len(matches) != 1 or not matches[0].isfile():
        raise ValueError(f"expected one regular archive member {name}")
    with archive.extractfile(matches[0]) as stream:
        return stream.read()


def _load(archive_path, pair, pilot, registration, corrections):
    digest_archive = sha256(archive_path)
    checksum_file = archive_path.with_name("SHA256SUMS")
    checksums = {
        name.lstrip("*"): checksum
        for checksum, name in (
            line.split(maxsplit=1)
            for line in checksum_file.read_text().splitlines()
            if line
        )
    }
    if checksums.get(archive_path.name) != digest_archive:
        raise ValueError(f"archive disagrees with frozen SHA256SUMS: {archive_path}")
    with tarfile.open(archive_path, "r:gz") as archive:
        raw = _member(archive, "ingestion.json")
        report = json.loads(raw)
        if (
            report["manifest_sha256"] != sha256(PILOT)
            or report["parent_split_sha256"] != pilot["parent_sha256"]
            or report["box"] != pilot["box"]
        ):
            raise ValueError(
                f"input bundle disagrees with the frozen pilot: {archive_path}"
            )
        actual = dict(report["registration"])
        actual["source"] = {k: actual["source"][k] for k in ("bytes", "sha256")}
        expected = {
            **registration,
            "source": {k: registration["source"][k] for k in ("bytes", "sha256")},
        }
        if actual != expected:
            raise ValueError(
                f"input bundle registration is incompatible: {archive_path}"
            )
        rows = {}
        for product, row in zip((*FIT, *pair), report["records"], strict=True):
            phase = "fit" if product in FIT else "development"
            if (
                row["archive_uri"] != pilot["product_uri_prefix"] + product
                or row["phase"] != phase
                or row["status"] != "verified"
                or row["filter"] != "F277W"
                or row["registration"] != corrections[product]
            ):
                raise ValueError(f"unverified or incompatible native product {product}")
            name = product.replace("_cal.fits", "_native.npz")
            pixels = _member(archive, name)
            identity = row["cutout"]
            if (
                Path(identity["path"]).name != name
                or len(pixels) != identity["bytes"]
                or digest(pixels).hexdigest() != identity["sha256"]
            ):
                raise ValueError(f"native cutout checksum mismatch for {product}")
            rows[product] = (row, pixels)
    return (
        rows,
        report,
        raw,
        {
            "archive_path": str(archive_path.resolve()),
            "archive_sha256": digest_archive,
            "archive_checksum_manifest_sha256": sha256(checksum_file),
            "ingestion_sha256": digest(raw).hexdigest(),
        },
    )


def _compare_duplicate(product, left, right):
    """Check byte identity and ignore only the original local staging paths."""
    left_record, left_pixels = left
    right_record, right_pixels = right
    if left_pixels != right_pixels:
        raise ValueError(f"duplicate cutout bytes differ for {product}")

    def metadata(row):
        return {
            **row,
            **{
                key: {name: value for name, value in row[key].items() if name != "path"}
                for key in ("file", "cutout")
            },
        }

    if metadata(left_record) != metadata(right_record):
        raise ValueError(f"duplicate native product metadata differ for {product}")


def stage(source_a: Path, source_b: Path, output_dir: Path) -> dict:
    pilot = json.loads(PILOT.read_bytes())
    phases = {
        name: ("fit" if name in FIT else "development", "F277W")
        for name in (*CALIBRATION, *WITHHELD)
    }
    registration, corrections = _registration(
        PILOT.with_name("register_xcorr.json"), phases, pilot
    )
    a, report_a, raw_a, provenance_a = _load(
        source_a, A, pilot, registration, corrections
    )
    b, report_b, raw_b, provenance_b = _load(
        source_b, B, pilot, registration, corrections
    )
    for product in FIT:
        _compare_duplicate(product, a[product], b[product])
    rows = {**b, **a}
    native = output_dir / ARCHIVE_ROOT
    output_dir.mkdir(parents=True, exist_ok=False)
    native.mkdir()
    provenance = native / "source-reports"
    provenance.mkdir()
    for key, raw in (("01476", raw_a), ("04447", raw_b)):
        (provenance / f"{key}-ingestion.json").write_bytes(raw)
    archives = pilot["product_uri_prefix"]
    selected = (*CALIBRATION, *WITHHELD)
    report = {
        **report_a,
        "scope": "Registered LMC F277W response transfer within one detector and sky field",
        "selected_exposure_count": len(selected),
        "verified_exposure_count": len(selected),
        "records": [rows[product][0] for product in selected],
        "transfer_protocol": {
            "calibration": [archives + product for product in CALIBRATION],
            "withheld": [archives + product for product in WITHHELD],
            "source_bundles": {"01476": provenance_a, "04447": provenance_b},
            "source_versions": {
                "01476": report_a["versions"],
                "04447": report_b["versions"],
            },
            "duplicate_cutouts_verified": {
                archives + product: rows[product][0]["cutout"]["sha256"]
                for product in FIT
            },
            "stage_source_sha256": sha256(Path(__file__)),
        },
    }
    for product in selected:
        name = product.replace("_cal.fits", "_native.npz")
        (native / name).write_bytes(rows[product][1])
    (native / "ingestion.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    paths = sorted(path for path in native.rglob("*") if path.is_file())
    (native / "SHA256SUMS").write_text(
        "".join(f"{sha256(path)}  {path.relative_to(native)}\n" for path in paths)
    )
    archive_path = output_dir / f"{ARCHIVE_ROOT}.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        archive.add(native, arcname=ARCHIVE_ROOT)
    (output_dir / "SHA256SUMS").write_text(
        f"{sha256(archive_path)}  {archive_path.name}\n"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-a", type=Path, required=True, help="Frozen 01476 pair bundle"
    )
    parser.add_argument(
        "--source-b", type=Path, required=True, help="Frozen 04447 pair bundle"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    stage(args.source_a, args.source_b, args.out)


if __name__ == "__main__":
    main()
