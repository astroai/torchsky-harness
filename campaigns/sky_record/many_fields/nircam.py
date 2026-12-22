"""JWST's NIRCam: where its public exposures and blur tables are, and how to open one exposure."""

from __future__ import annotations

from pathlib import Path

import torch
import torchfits
from archive import Opened, background, fetch_first, read_table
from filters import FILTERS, is_long
from torch.nn import functional as F
from torchsky.experimental.record import Exposure, Response
from torchsky.experimental.render import PSFModes

TABLES = "https://www.stsci.edu/~jayander/JWST1PASS/LIB/PSFs/STDPSFs/NIRCam"
ARCHIVES = (
    "https://stpubdata.s3.us-east-1.amazonaws.com/jwst/public/{program}/{visit}/{name}",
    "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/{name}",
)
# The nearest filter with a public blur table, for those that have none.
NEAREST = {
    "F150W2": "F150W",
    "F162M": "F150W",
    "F164N": "F150W",
    "F187N": "F182M",
    "F300M": "F277W",
    "F322W2": "F277W",
    "F323N": "F356W",
    "F335M": "F356W",
    "F405N": "F410M",
    "F430M": "F410M",
    "F460M": "F480M",
    "F466N": "F480M",
    "F470N": "F480M",
}


def exposure_file(name: str, folder: Path) -> Path:
    """The path of a public exposure, downloaded if it is not there."""
    urls = [a.format(program=name[:7], visit=name[:13], name=name) for a in ARCHIVES]
    return fetch_first(urls, folder / name)


def blur(band: str, detector: str, folder: Path) -> Response:
    """The public blur table of a filter, the mean over the detector.

    A filter without a table takes that of the nearest one, scaled by the wavelength."""
    near = NEAREST.get(band, band)
    if is_long(band):
        name, place = f"STDPSF_{detector.replace('LONG', 'L')}_{near}.fits", "LWC"
    else:
        name, place = f"STDPSF_{detector}_{near}.fits", f"SWC/{near}"
    table = read_table(f"{TABLES}/{place}/{name}", folder / name)
    wider = FILTERS[band][0] / FILTERS[near][0]
    if wider != 1.0:
        o = torch.linspace(-1, 1, table.shape[-1]) / wider
        grid = torch.stack(torch.meshgrid(o, o, indexing="ij")[::-1], -1)[None]
        table = F.grid_sample(
            table[None], grid, mode="bicubic", align_corners=True, padding_mode="zeros"
        )[0]
    return Response(PSFModes(table, oversample=4, pixel_integrated=True))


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
    level = background(data, keep)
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
