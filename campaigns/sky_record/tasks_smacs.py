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

sys.path.insert(0, str(Path(__file__).parent))
from sky_record import Exposure, Grid, Response, gather, interpolate
from torchsky.wcs import WCS

BAND, PIXEL, PITCH = "F277W", 0.0629, 0.032


def open_nircam(path: Path, response: Response) -> Exposure:
    """A calibrated NIRCam exposure: background removed, noise from the read and flat-field terms of a blank pixel."""
    data, variance, readout, flags = (torchfits.read(str(path), hdu=i) for i in (1, 6, 5, 3))
    keep = ((flags.long() & 1) == 0) & torch.isfinite(data) & (variance > 0) & torch.isfinite(readout)
    data, noise = data.float(), variance.float() + readout.float()[keep].median()
    return Exposure(data - data[keep].median(), noise, dict(torchfits.read_header(str(path), 1)), response, BAND, keep)


def on_grid(table: torch.Tensor) -> Response:
    """The library point-spread table (4 samples per pixel, pixel included) read on the grid."""
    o = torch.arange(-24, 25) * PITCH / PIXEL
    y, x = torch.meshgrid(o, o, indexing="ij")
    return Response(interpolate(table, 50 + 4 * x, 50 + 4 * y)[None] * (PITCH / PIXEL) ** 2)


def main(folder: str, table: str, out: str, threads: str) -> None:
    torch.set_num_threads(int(threads))
    seconds: dict[str, float] = {}

    def clock(name: str, since: float) -> None:
        seconds[name] = round(time.time() - since, 2)
        print(f"{name}: {seconds[name]} s", flush=True)

    t = time.time()
    response = on_grid(torchfits.read(table).float().mean(0))
    paths = sorted(Path(folder).glob("jw02736001001_02101_*_nrcblong_cal.fits"))
    exposures = [open_nircam(p, response) for p in paths]
    clock("read", t)

    wcs = WCS(exposures[0].wcs)
    centre = [float(v) for v in wcs.pixel_to_world(*(torch.tensor([1023.5], dtype=torch.float64) for _ in range(2)))]
    grid = Grid.like(wcs, *centre, PITCH, (4352, 4352))

    t = time.time()
    record = gather(exposures, grid)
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
    torch.save({"record": record, "image": image, "variance": variance, "found": found, "seconds": seconds}, out)
    Path(out).with_suffix(".json").write_text(json.dumps(seconds, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
