"""Verify native DECam image, DQ and weight mosaics by physical CCD number."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import torchfits

PRODUCTS = {"image", "dqmask", "wtmap"}
RETRIEVE = "https://astroarchive.noirlab.edu/api/retrieve"
NATIVE_SHAPES_YX = {(4094, 2046), (4096, 2048)}


def download_product(meta, directory):
    digest = meta["md5"]
    filename = meta["filename"]
    if not re.fullmatch(r"[0-9a-f]{32}", digest) or not re.fullmatch(
        r"c4d_[a-zA-Z0-9_]+\.fits\.fz", filename
    ):
        raise ValueError(f"invalid DECam product identity {meta}")
    path = directory / filename
    staged = path.with_suffix(".part")

    def verify(candidate):
        with candidate.open("rb") as stream:
            actual = hashlib.file_digest(stream, "md5").hexdigest()
        if actual != digest or candidate.stat().st_size != meta["bytes"]:
            raise ValueError(f"archive size or checksum mismatch for {filename}")

    if path.exists():
        verify(path)
        return path

    try:
        with (
            urlopen(f"{RETRIEVE}/{digest}/", timeout=120) as response,
            staged.open("wb") as out,
        ):
            while block := response.read(8 << 20):
                out.write(block)
        verify(staged)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
    return path


def inspect_product(path, exposure_id, expected_ccds):
    detectors = {}
    with torchfits.open(str(path)) as hdus:
        main = hdus[0].header
        if int(main["EXPNUM"]) != exposure_id:
            raise ValueError(f"{path.name} is not exposure {exposure_id}")
        for index, hdu in enumerate(hdus):
            header = hdu.header
            if "CCDNUM" not in header:
                continue
            chip = int(header["CCDNUM"])
            if chip in detectors:
                raise ValueError(f"{path.name} repeats CCD {chip}")
            shape = tuple(
                int(header.get(f"ZNAXIS{i}", header.get(f"NAXIS{i}", 0)))
                for i in (2, 1)
            )
            if shape not in NATIVE_SHAPES_YX:
                raise ValueError(
                    f"{path.name} CCD {chip} has unexpected native shape {shape}"
                )
            detectors[chip] = {
                "hdu": index,
                "shape_yx": shape,
                "detector": str(header["DETPOS"]).strip(),
            }
        if set(detectors) != expected_ccds:
            raise ValueError(
                f"{path.name} CCD roster differs. Missing {sorted(expected_ccds - detectors.keys())}, "
                f"unexpected {sorted(detectors.keys() - expected_ccds)}."
            )
        return {"file": path.name, "ccd": detectors, "proc_version": main.get("PLVER")}


def stage_visit(visit, directory, expected_ccds):
    if set(visit["products"]) != PRODUCTS:
        raise ValueError("need the calibrated science, DQ mask and weight map")
    exposure_id = visit["exposure_id"]
    checked = {}
    for product, meta in visit["products"].items():
        path = download_product(meta, directory)
        checked[product] = inspect_product(path, exposure_id, expected_ccds)
        print(exposure_id, product, len(checked[product]["ccd"]), flush=True)
    for chip in expected_ccds:
        grids = {
            (row["ccd"][chip]["detector"], row["ccd"][chip]["shape_yx"])
            for row in checked.values()
        }
        if len(grids) != 1:
            raise ValueError(f"exposure {exposure_id} products disagree on CCD {chip}")
    return {
        "exposure_id": exposure_id,
        "night": visit["night"],
        "filter": visit["filter"],
        "products": checked,
    }


def read_native_window(directory, checked_visit, ccd, bounds_xyxy):
    """Read one DQ-weighted native window using a verified physical CCD map."""
    import torch
    from torchsky.map.operators.epsf import NativePixelStamp

    x0, y0, x1, y1 = bounds_xyxy
    products = checked_visit["products"]
    height, width = products["image"]["ccd"][ccd]["shape_yx"]
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f"window must be inside native CCD {ccd}")

    def read(product):
        source = products[product]
        index = source["ccd"][ccd]["hdu"]
        return torchfits.read_subset(
            str(directory / source["file"]), index, x0, y0, x1, y1
        )

    data = read("image").to(torch.float32)
    variance = read("wtmap").to(data.dtype).reciprocal()
    mask = (
        (read("dqmask") == 0)
        & torch.isfinite(data)
        & torch.isfinite(variance)
        & (variance > 0)
    )
    y, x = torch.meshgrid(
        torch.arange(y0, y1, dtype=data.dtype),
        torch.arange(x0, x1, dtype=data.dtype),
        indexing="ij",
    )
    return NativePixelStamp(data, variance, torch.stack((x, y), dim=-1), mask)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = args.manifest.read_bytes()
    if source.startswith(b"\x1f\x8b"):
        source = gzip.decompress(source)
    manifest = json.loads(source)
    args.cache.mkdir(parents=True, exist_ok=True)
    expected = set(range(1, 63)) - {int(chip) for chip in manifest["excluded_ccds"]}
    visits = []
    for visit in manifest["visits"]:
        with TemporaryDirectory(prefix="decam-", dir=args.cache) as temporary:
            visits.append(stage_visit(visit, Path(temporary), expected))
    args.out.write_text(
        json.dumps(
            {
                "field": manifest["field"],
                "expected_ccds": sorted(expected),
                "visits": visits,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
