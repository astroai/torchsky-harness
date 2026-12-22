"""JWST's NIRCam: where its public exposures and blur tables are, and how to open one exposure."""

from __future__ import annotations

import math
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import torch
import torchfits
from filters import FILTERS, is_long
from torch.nn import functional as F
from torchsky.experimental.record import Exposure, Response
from torchsky.experimental.render import PSFModes

TABLES = "https://www.stsci.edu/~jayander/JWST1PASS/LIB/PSFs/STDPSFs/NIRCam"
ARCHIVES = (
    "https://stpubdata.s3.us-east-1.amazonaws.com/jwst/public/{program}/{visit}/{name}",
    "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/{name}",
)
BLOCK = 64  # pixels; the background of an exposure is the tenth percentile of the medians of such blocks


def fetch(url: str, path: Path) -> None:
    part = path.with_name(path.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "python-client"})
    with urllib.request.urlopen(request, timeout=120) as answer, part.open("wb") as out:
        while chunk := answer.read(1 << 22):
            out.write(chunk)
        size = answer.headers.get("Content-Length")
    if size is not None and part.stat().st_size != int(size):
        raise OSError(f"{path.name}: got {part.stat().st_size} of {size} bytes")
    part.rename(path)


def exposure_file(name: str, folder: Path) -> Path:
    """The path of a public exposure, downloaded if it is not there."""
    path = folder / name
    errors = []
    for archive in ARCHIVES * 2:
        if path.exists():
            return path
        try:
            fetch(archive.format(program=name[:7], visit=name[:13], name=name), path)
        except OSError as error:
            errors.append(str(error))
    if path.exists():
        return path
    raise OSError(f"{name}: {'; '.join(errors)}")


def blur(band: str, detector: str, folder: Path) -> Response:
    """The public blur table of a filter, the mean over the detector.

    A filter without a table takes that of the nearest one, scaled by the wavelength."""
    pivot, _, near = FILTERS[band]
    if is_long(band):
        name, place = f"STDPSF_{detector.replace('LONG', 'L')}_{near}.fits", "LWC"
    else:
        name, place = f"STDPSF_{detector}_{near}.fits", f"SWC/{near}"
    path = folder / name
    if not path.exists():
        fetch(f"{TABLES}/{place}/{name}", path)
    table = torchfits.read(str(path)).float().mean(0, keepdim=True)
    wider = pivot / FILTERS[near][0]
    if wider != 1.0:
        n = table.shape[-1]
        o = torch.linspace(-1, 1, n) / wider
        grid = torch.stack(torch.meshgrid(o, o, indexing="ij")[::-1], -1)[None]
        table = F.grid_sample(
            table[None], grid, mode="bicubic", align_corners=True, padding_mode="zeros"
        )[0]
    return Response(PSFModes(table, oversample=4, pixel_integrated=True))


@dataclass(frozen=True)
class Opened:
    """An exposure above its background, and the variance that a unit of light adds to a value."""

    exposure: Exposure
    light: float
    level: float
    start: float


def open_exposure(path: Path, band: str, response: Response) -> Opened:
    """A calibrated exposure. Its variance is that of a blank pixel: the light's share is left to the caller."""
    data, flags, photons, reads = (
        torchfits.read(str(path), hdu=i) for i in (1, 3, 5, 6)
    )
    data, photons, reads = data.float(), photons.float(), reads.float()
    keep = ((flags.long() & 1) == 0) & (reads > 0)
    for m in (data, photons, reads):
        keep &= torch.isfinite(m)
    some = data[keep][::17]
    bright = keep & (data > torch.quantile(some, 0.9)) & (data > 0)
    light = float((photons[bright] / data[bright]).median())
    blocks = (
        torch.where(keep, data, math.nan)
        .unfold(0, BLOCK, BLOCK)
        .unfold(1, BLOCK, BLOCK)
        .flatten(2)
    )
    full = torch.isfinite(blocks).float().mean(-1) > 0.5
    level = float(torch.quantile(blocks.nanmedian(-1).values[full], 0.1))
    variance = reads + light * max(level, 0.0)
    header = dict(torchfits.read_header(str(path), 1))
    start = float(torchfits.read_header(str(path), 0)["EXPSTART"])
    exposure = Exposure(
        torch.where(keep, data - level, 0.0),
        variance,
        header,
        response,
        band,
        keep,
        start,
    )
    return Opened(exposure, light, level, start)
