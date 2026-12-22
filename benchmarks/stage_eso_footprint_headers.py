"""Stage public ESO Header Display cards for the detector footprint audit."""

from __future__ import annotations

import argparse
import json
import re
from html.parser import HTMLParser
from pathlib import Path

from torchsky_harness.subject import sha256

OBSERVATION_KEYS = {
    "ARCFILE",
    "DATE-OBS",
    "MJD-OBS",
    "MJD-END",
    "EXPTIME",
    "FILTER",
    "OBJECT",
    "INSTRUME",
    "TELESCOP",
    "PRODCATG",
    "PROCSOFT",
    "FLUXCAL",
    "BUNIT",
    "HIERARCH ESO OBS ID",
    "HIERARCH ESO OBS PROG ID",
    "HIERARCH ESO TPL START",
}
DETECTOR_KEYS = {
    "EXTNAME",
    "PHOTZP",
    "PHOTZPER",
    "GAIN",
    "SATURATE",
    "BUNIT",
    "HIERARCH ESO DET CHIP NO",
    "HIERARCH ESO DET CHIP LIVE",
}
WCS_PREFIXES = (
    "NAXIS",
    "ZNAXIS",
    "CTYPE",
    "CUNIT",
    "CRVAL",
    "CRPIX",
    "CDELT",
    "CROTA",
    "CD",
    "PC",
    "PV",
    "PS",
    "WCSAXES",
    "RADESYS",
    "RADECSYS",
    "EQUINOX",
    "LONPOLE",
    "LATPOLE",
    "A_",
    "B_",
    "AP_",
    "BP_",
    "LTV",
    "LTM",
)
QUOTED = re.compile(r"^'((?:[^']|'')*)'")


class HeaderText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks = []
        self.active = False

    def handle_starttag(self, tag, attrs):
        if tag == "pre":
            self.active = True
            self.blocks.append([])

    def handle_endtag(self, tag):
        if tag == "pre":
            self.active = False

    def handle_data(self, data):
        if self.active:
            self.blocks[-1].append(data)


def scalar(card):
    value = card.lstrip()
    matched = QUOTED.match(value)
    if matched:
        return matched[1].replace("''", "'").strip()
    token = value.partition("/")[0].strip()
    if token in {"T", "F"}:
        return token == "T"
    if not token:
        return None
    try:
        return int(token)
    except ValueError:
        return float(token.replace("D", "E"))


def selected_header(cards, *, primary):
    header = {}
    for card in cards:
        key, equals, value = card.partition("=")
        key = key.strip()
        if not equals:
            continue
        want = key in OBSERVATION_KEYS or re.fullmatch(r"PROV\d+", key)
        if not primary:
            want = want or key in DETECTOR_KEYS or key.startswith(WCS_PREFIXES)
        if want:
            header[key] = scalar(value)
    return header


def read_archive_view(path: Path):
    html = HeaderText()
    html.feed(path.read_text(encoding="utf-8"))
    cards = next(
        (
            "".join(block).strip().splitlines()
            for block in html.blocks
            if "".join(block).lstrip().startswith("SIMPLE")
        ),
        None,
    )
    if not cards:
        raise ValueError(f"{path.name}: missing ESO FITS header block")
    hdus = [[]]
    for line in cards:
        card = line.strip()
        if card == "END":
            hdus.append([])
        else:
            hdus[-1].append(card)
    if hdus[-1] or len(hdus) < 3:
        raise ValueError(f"{path.name}: incomplete FITS header list")
    primary = selected_header(hdus[0], primary=True)
    detectors = []
    for hdu, block in enumerate(hdus[1:-1], start=1):
        if scalar(block[0].partition("=")[2]) != "IMAGE":
            continue
        header = selected_header(block, primary=False)
        detectors.append(
            {
                "hdu": hdu,
                "detector_id": header.get("EXTNAME", str(hdu)),
                "header": header,
            }
        )
    if not detectors:
        raise ValueError(f"{path.name}: no image extensions")
    expected = {f"DET1.CHIP{i}" for i in range(1, 17)}
    names = {entry["detector_id"] for entry in detectors}
    return {
        "frame_id": path.stem,
        "archive_header_sha256": sha256(path),
        "primary": primary,
        "missing_vircam_image_extensions": sorted(expected - names),
        "detectors": detectors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headers-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(args.headers_dir.glob("*.html"))
    if not paths:
        raise ValueError(f"no cached ESO headers in {args.headers_dir}")
    result = {"frames": [read_archive_view(path) for path in paths]}
    with args.output.open("x") as out:
        json.dump(result, out, separators=(",", ":"), allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
