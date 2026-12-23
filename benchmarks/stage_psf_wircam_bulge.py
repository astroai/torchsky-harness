"""Stage matched public CFHT WIRCam bulge exposures and verify their provenance."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from hashlib import md5, sha256
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

import torchfits


MANIFEST = (
    Path(__file__).resolve().parents[1]
    / "campaigns/continuous_sky/protocol/in/psf_wircam_bulge_20261213.json"
)
IDS = (
    *range(1801935, 1801940),
    *range(1801941, 1801946),
    *range(1801947, 1801952),
    *range(1801977, 1801982),
)
DETECTORS = ("HAWAII-2RG-#77", "HAWAII-2RG-#52", "HAWAII-2RG-#54", "HAWAII-2RG-#60")
ARCHIVE = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/data/pub/CFHT/"
SKY_SUBTRACTED = {"s": "no", "p": "yes"}
_BLOCK_BYTES = 8 << 20


def _manifest_pairs() -> list[dict]:
    pairs = json.loads(MANIFEST.read_bytes())["pairs"]
    if tuple(pair["odometer"] for pair in pairs) != IDS:
        raise ValueError("WIRCam manifest does not contain the frozen exposure roster")
    previous_mjd = 57147.0
    for pair in pairs:
        odometer = pair["odometer"]
        mjd = pair["mjd_utc_start"]
        if not previous_mjd < mjd < 57148.0:
            raise ValueError(f"invalid WIRCam chronology for {odometer}: {mjd!r}")
        previous_mjd = mjd
        products = pair["products"]
        if products.keys() != SKY_SUBTRACTED.keys():
            raise ValueError(
                f"{odometer} requires exactly one s product and one p product"
            )
        for role, metadata in products.items():
            basename = f"{odometer}{role}.fits.fz"
            if (
                metadata["url"] != ARCHIVE + basename
                or metadata["uri"] != f"cadc:CFHT/{basename}"
            ):
                raise ValueError(f"invalid CADC location for {basename}")
            if (
                type(metadata["bytes"]) is not int
                or metadata["bytes"] <= 0
                or re.fullmatch(r"[0-9a-f]{32}", metadata["md5"]) is None
                or re.fullmatch(r"[0-9a-f]{64}", metadata["sha256"]) is None
            ):
                raise ValueError(f"invalid archive identity for {basename}")
    return pairs


def _verify_product(path: Path, metadata: dict) -> None:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing regular WIRCam product: {path}")
    if path.stat().st_size != metadata["bytes"]:
        raise ValueError(f"wrong size for {path}")
    archive_md5 = md5(usedforsecurity=False)
    local_sha256 = sha256()
    with path.open("rb") as stream:
        while block := stream.read(_BLOCK_BYTES):
            archive_md5.update(block)
            local_sha256.update(block)
    if (
        archive_md5.hexdigest() != metadata["md5"]
        or local_sha256.hexdigest() != metadata["sha256"]
    ):
        raise ValueError(f"checksum mismatch for {path}")


class _ArchiveRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # HEAD can succeed directly even when GET points to a CANFAR mirror.
        # The temporary download URL is never recorded in the manifest.
        target = urlsplit(newurl)
        if target.scheme != "https" or target.netloc not in {
            "ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca",
            "ws-uv.canfar.net",
            "ws-cadc.canfar.net",
        }:
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _download_product(path: Path, metadata: dict) -> None:
    temporary = None
    remaining = metadata["bytes"]
    try:
        with NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as out:
            temporary = Path(out.name)
            with build_opener(_ArchiveRedirects()).open(
                metadata["url"], timeout=60
            ) as response:
                while block := response.read(min(_BLOCK_BYTES, remaining + 1)):
                    remaining -= len(block)
                    if remaining < 0:
                        raise ValueError(f"wrong download size for {path}")
                    out.write(block)
        _verify_product(temporary, metadata)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _inspect_product(path: Path, odometer: int, mjd: float, role: str) -> None:
    with torchfits.open(str(path)) as hdus:
        primary = hdus[0].header
        expected = {
            "EXPNUM": odometer,
            "MJD-OBS": mjd,
            "DATE-OBS": "2015-05-05",
            "EXPTIME": 15.0,
            "INSTRUME": "WIRCam",
            "TELESCOP": "CFHT 3.6m",
            "OBJECT": "OGLE-2008-BLG-270",
            "FILTER": "H",
        }
        for key, value in expected.items():
            if primary.get(key) != value:
                raise ValueError(
                    f"{path.name} has {key}={primary.get(key)!r}, expected {value!r}"
                )
        detector_headers = [hdus[index].header for index in range(1, len(hdus))]
        detector_names = tuple(header.get("EXTNAME") for header in detector_headers)
        if detector_names != DETECTORS:
            raise ValueError(
                f"{path.name} has an unexpected detector roster: {detector_names}"
            )
        for detector, header in zip(DETECTORS, detector_headers, strict=True):
            if (header.get("ZNAXIS"), header.get("ZNAXIS1"), header.get("ZNAXIS2")) != (
                2,
                2048,
                2048,
            ):
                raise ValueError(f"{path.name} {detector} has unexpected dimensions")
            if header.get("SKYSUBTR") != SKY_SUBTRACTED[role]:
                raise ValueError(
                    f"{path.name} {detector} has the wrong sky-subtraction state"
                )


def _stage_pairs(root: Path, *, download: bool) -> list[tuple[int, Path, Path]]:
    pairs = _manifest_pairs()
    if download:
        root.mkdir(parents=True, exist_ok=True)
    paths = []
    for pair in pairs:
        odometer = pair["odometer"]
        s_path = root / f"{odometer}s.fits.fz"
        p_path = root / f"{odometer}p.fits.fz"
        for role, path in (("s", s_path), ("p", p_path)):
            metadata = pair["products"][role]
            try:
                _verify_product(path, metadata)
            except ValueError:
                if not download:
                    raise
                _download_product(path, metadata)
        paths.append((odometer, s_path, p_path))
    for (odometer, s_path, p_path), pair in zip(paths, pairs, strict=True):
        mjd = pair["mjd_utc_start"]
        _inspect_product(s_path, odometer, mjd, "s")
        _inspect_product(p_path, odometer, mjd, "p")
    return paths


def verified_pairs(root: Path) -> list[tuple[int, Path, Path]]:
    """Return the complete chronological (odometer, sky-on, sky-subtracted) roster."""
    return _stage_pairs(root, download=False)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", required=True, type=Path, help="local product directory"
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="fetch missing or corrupt products from public CADC",
    )
    args = parser.parse_args(argv)
    try:
        pairs = _stage_pairs(args.root, download=args.download)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Verified {len(pairs)} WIRCam exposure pairs in {args.root}")


if __name__ == "__main__":
    main()
