"""Does the record say the same as the pixels?  Differences of chi-square between a fitted sky and changed copies of it.

Nine JWST exposures (SMACS 0723, F277W), a box of 49 arcseconds.  The sky is the positive deconvolution of the record.
The copies differ from it by what a fit must be able to see: a 1% ripple of all fluxes, 200 faint new points, a shift.
Each pixel's variance holds 3% of the fitted sky as model error, as in every fit of this campaign.

usage: exactness.py CAL_DIR EPSF_FILE OUT.json THREADS"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
import torchfits

sys.path.insert(0, str(Path(__file__).parent))
from tasks_smacs import BAND, PITCH, nircam_blur, open_nircam
from torchsky.experimental.record import Positive, gather, infer, predict
from torchsky.map import Target
from torchsky.wcs import WCS

N, MODEL_ERROR = 1536, 0.03


def blur(image: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    return F.conv2d(
        image[None, None], kernel[None, None].flip(2, 3), padding=kernel.shape[-1] // 2
    )[0, 0]


def main(folder: str, table: str, out: str, threads: str) -> None:
    torch.set_num_threads(int(threads))
    paths = sorted(Path(folder).glob("jw02736001001_02101_*_nrcblong_cal.fits"))
    first = dict(torchfits.read_header(str(paths[0]), 1))
    middle = torch.tensor([1023.5], dtype=torch.float64)
    ra, dec = (float(v) for v in WCS(first).pixel_to_world(middle, middle))
    cards = {
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CRVAL1": ra,
        "CRVAL2": dec,
        "NAXIS": 2,
        "NAXIS1": N,
        "NAXIS2": N,
    }
    target = Target(
        cards
        | {
            "CRPIX1": (N + 1) / 2,
            "CRPIX2": (N + 1) / 2,
            "CDELT1": -PITCH / 3600,
            "CDELT2": PITCH / 3600,
        }
    )
    exposures = [open_nircam(p, nircam_blur(table)) for p in paths]
    sky = infer(gather(exposures, target), Positive(20))
    near = []
    for i, e in enumerate(exposures):
        model = predict(sky, e)
        noise = e.variance + (MODEL_ERROR * torch.nan_to_num(model)) ** 2
        exposures[i] = replace(e, variance=noise)
        v, u = torch.meshgrid(
            *(torch.arange(n, dtype=torch.float64) for n in e.data.shape), indexing="ij"
        )
        x, y = target.wcs.world_to_pixel(
            *WCS(e.wcs).pixel_to_world(u.reshape(-1), v.reshape(-1))
        )
        inside = (x > 8) & (x < N - 9) & (y > 8) & (y < N - 9)
        near.append(inside.view(e.data.shape) & e.keep)
    record = gather(exposures, target)
    s, k = sky.mean[0, 0], record.kernel[0, 0]

    # the copies equal the fitted sky near the border, so only pixels inside the box can tell them apart
    o = torch.arange(N).float()
    edge = torch.minimum(o, N - 1 - o).sub(40).div(40).clamp(0, 1)
    inside = edge[:, None] * edge
    g = torch.Generator().manual_seed(1)
    ripple = F.interpolate(
        torch.randn(1, 1, N // 16, N // 16, generator=g), size=(N, N), mode="bicubic"
    )[0, 0]
    points = torch.zeros(N, N)
    points[
        torch.randint(100, N - 100, (200,), generator=g),
        torch.randint(100, N - 100, (200,), generator=g),
    ] = 1.0
    shift = 0.02 * (torch.roll(s, 1, 0) - s)
    changes = {
        "1% ripple of all fluxes": 0.01 * blur(ripple * inside, k) * s,
        "200 new points": blur(points, k),
        "everything moved by 0.6 milliarcseconds": shift * inside,
    }
    skies = {"fitted sky": sky} | {
        n: replace(sky, mean=(s + c)[None, None]) for n, c in changes.items()
    }

    pixels = dict.fromkeys(skies, 0.0)
    since = time.time()
    for e, q in zip(exposures, near, strict=True):
        d, w = e.data[q].double(), 1 / e.variance[q].double()
        for n, trial in skies.items():
            pixels[n] += float((w * (d - predict(trial, e)[q]) ** 2).sum())
    seconds_pixels = (time.time() - since) / len(skies)
    double = lambda r: replace(r, data=r.data.double(), weight=r.weight.double())  # noqa: E731
    plain, about = double(record), double(gather(exposures, target, sky=sky))
    trials = {n: replace(v, mean=v.mean.double()) for n, v in skies.items()}
    since = time.time()
    maps = {n: float(plain.chi2(v)) for n, v in trials.items()}
    seconds_maps = (time.time() - since) / len(skies)
    again = {n: float(about.chi2(v)) for n, v in trials.items()}
    result: dict[str, object] = {
        "seconds for one chi-square, pixels": round(seconds_pixels, 2),
        "seconds for one chi-square, record": round(seconds_maps, 4),
        "error of reading a point source": round(record.read_error(BAND), 5),
    }
    base = "fitted sky"
    for n in changes:
        result[n] = {
            "pixels": round(pixels[n] - pixels[base], 1),
            "record": round(maps[n] - maps[base], 1),
            "record gathered about the fitted sky": round(again[n] - again[base], 1),
        }
    Path(out).write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
