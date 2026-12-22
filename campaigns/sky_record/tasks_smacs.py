"""Everyday tasks on nine full JWST exposures (SMACS 0723, NIRCam long-wave module b, F277W), written with the record.

The same tasks with torchsky's current functions are in ``tasks_smacs_today.py``.  Both write their timings and numbers
to a JSON file, and ``tasks_smacs_today.py`` compares the fluxes.

usage: tasks_smacs.py CAL_DIR EPSF_FILE OUT.pt THREADS"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torchfits
from torchsky.experimental.record import (
    Exposure,
    Response,
    gather,
)
from torchsky.experimental.render import PSFModes
from torchsky.map import plan

BAND, PITCH = "F277W", 0.032


def open_nircam(path: Path, response: Response, band: str = BAND) -> Exposure:
    """A calibrated NIRCam exposure without its background; the noise is each pixel's read noise and a blank pixel's
    photon noise."""
    data, flags, photons, reads = (
        torchfits.read(str(path), hdu=i) for i in (1, 3, 5, 6)
    )
    keep = (
        ((flags.long() & 1) == 0)
        & torch.isfinite(data)
        & torch.isfinite(photons)
        & (reads > 0)
    )
    data, noise = data.float(), reads.float() + photons.float()[keep].median()
    return Exposure(
        data - data[keep].median(),
        noise,
        dict(torchfits.read_header(str(path), 1)),
        response,
        band,
        keep,
    )


def nircam_blur(table: str) -> Response:
    """The library point-spread table (4 samples per pixel, pixel included), the mean over the detector."""
    return Response(
        PSFModes(
            torchfits.read(table).float().mean(0, keepdim=True),
            oversample=4,
            pixel_integrated=True,
        )
    )


def main(folder: str, table: str, out: str, threads: str) -> None:
    torch.set_num_threads(int(threads))
    seconds: dict[str, float] = {}

    def clock(name: str, since: float) -> None:
        seconds[name] = round(time.time() - since, 2)
        print(f"{name}: {seconds[name]} s", flush=True)

    t = time.time()
    paths = sorted(Path(folder).glob("jw02736001001_02101_*_nrcblong_cal.fits"))
    exposures = [open_nircam(p, nircam_blur(table)) for p in paths]
    target = plan(exposures, pixel_scale_arcsec=PITCH)
    clock("read", t)

    t = time.time()
    record = gather(exposures, target)
    clock("gather", t)
    t = time.time()
    image, variance = record.coadd(BAND, 0.064)
    clock("coadd", t)
    t = time.time()
    found = record.detect(BAND, 10.0)
    clock("detect", t)
    t = time.time()
    fluxes = record.measure(BAND, found["ra_deg"], found["dec_deg"])
    clock(f"joint fluxes of all {fluxes.flux.numel()}", t)
    torch.save(
        {
            "record": record,
            "image": image,
            "variance": variance,
            "found": found,
            "seconds": seconds,
        },
        out,
    )
    Path(out).with_suffix(".json").write_text(json.dumps(seconds, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
