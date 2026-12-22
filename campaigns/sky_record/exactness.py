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
from sky_record import Grid, Positive, convolve, gather, infer, interpolate
from tasks_smacs import PITCH, on_grid, open_nircam
from torchsky.wcs import WCS

N, MODEL_ERROR = 1536, 0.03


def main(folder: str, table: str, out: str, threads: str) -> None:
    torch.set_num_threads(int(threads))
    response = on_grid(torchfits.read(table).float().mean(0))
    paths = sorted(Path(folder).glob("jw02736001001_02101_*_nrcblong_cal.fits"))
    exposures = [open_nircam(p, response) for p in paths]
    wcs = WCS(exposures[0].wcs)
    centre = [float(v) for v in wcs.pixel_to_world(*(torch.tensor([1023.5], dtype=torch.float64) for _ in range(2)))]
    grid = Grid.like(wcs, *centre, PITCH, (N, N))
    sky = infer(gather(exposures, grid), Positive(20))
    places = []
    for i, e in enumerate(exposures):
        v, u = torch.nonzero(e.keep, as_tuple=True)
        x, y = e.on(grid, u, v)
        variance = e.variance.clone()
        variance[v, u] += (MODEL_ERROR * interpolate(sky.mean[0], x, y)[0]) ** 2
        exposures[i] = replace(e, variance=variance)
        places.append((v, u, x, y))
    record = gather(exposures, grid)
    s, k = sky.mean[0, 0], record.kernel[0, 0]

    # the copies equal the fitted sky near the border, so only pixels inside the box can tell them apart
    o = torch.arange(N).float()
    edge = torch.minimum(o, N - 1 - o).sub(40).div(40).clamp(0, 1)
    inside = edge[:, None] * edge
    g = torch.Generator().manual_seed(1)
    ripple = F.interpolate(torch.randn(1, 1, N // 16, N // 16, generator=g), size=(N, N), mode="bicubic")[0, 0]
    points = torch.zeros(N, N)
    points[torch.randint(100, N - 100, (200,), generator=g), torch.randint(100, N - 100, (200,), generator=g)] = 1.0
    shift = 0.02 * (torch.roll(s, 1, 0) - s)
    changes = {
        "1% ripple of all fluxes": 0.01 * convolve(ripple * inside, k) * s,
        "200 new points": convolve(points, k),
        "everything moved by 0.6 milliarcseconds": shift * inside,
    }
    skies = {"fitted sky": sky} | {n: replace(sky, mean=(s + c)[None, None]) for n, c in changes.items()}

    pixels = dict.fromkeys(skies, 0.0)
    seconds_pixels = 0.0
    for e, (v, u, x, y) in zip(exposures, places, strict=True):
        near = (x > 8) & (x < N - 9) & (y > 8) & (y < N - 9)
        x, y, d, w = x[near], y[near], e.data[v, u][near].double(), 1 / e.variance[v, u][near].double()
        since = time.time()
        for n, trial in skies.items():
            pixels[n] += float((w * (d - interpolate(trial.mean[0], x, y)[0]) ** 2).sum())
        seconds_pixels += (time.time() - since) / len(skies)
    double = lambda r: replace(r, data=r.data.double(), weight=r.weight.double())  # noqa: E731
    first, second = double(record), double(gather(exposures, grid, sky=sky))
    trials = {n: replace(v, mean=v.mean.double()) for n, v in skies.items()}
    since = time.time()
    maps = {n: float(first.chi2(v)) for n, v in trials.items()}
    seconds_maps = (time.time() - since) / len(skies)
    again = {n: float(second.chi2(v)) for n, v in trials.items()}
    result: dict[str, object] = {
        "seconds for one chi-square, pixels": round(seconds_pixels, 2),
        "seconds for one chi-square, record": round(seconds_maps, 4),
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
