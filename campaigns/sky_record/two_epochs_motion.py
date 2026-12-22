"""What moved in a year: the change of each compact source, split into a change of flux and a shift.

A small shift of a point source changes the image by minus the shift times the gradient of the kernel.  So the difference
of two records that ``two_epochs.py`` saved gives the motion of every source by one small linear fit.  The pointing of
both epochs is solved on all sources of the field, so a motion is relative to them, which are nearly all galaxies.

usage: two_epochs_motion.py F277W.json F356W.json OUT.json
The records are read from the .pt files next to the tables."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from sky_record import Record
from torch import Tensor

HALF = 12  # cells around each source
CORE = 4.5  # radius of the fit, cells


def shifted(kernel: Tensor, dx: Tensor, dy: Tensor) -> Tensor:
    """The kernel moved by (dx, dy) cells, one image per source."""
    n = kernel.shape[-1]
    fy, fx = torch.fft.fftfreq(n)[:, None], torch.fft.rfftfreq(n)[None]
    phase = torch.exp(-2j * math.pi * (fx * dx[:, None, None] + fy * dy[:, None, None]))
    return torch.fft.irfft2(torch.fft.rfft2(kernel) * phase, s=(n, n))


def solve(design: Tensor, weight: Tensor, value: Tensor) -> tuple[Tensor, Tensor]:
    """Weighted least squares for every source: the coefficients and their covariance."""
    a, root = design * weight.sqrt()[..., None], weight.sqrt()
    covariance = torch.linalg.pinv(a.mT @ a)
    return (covariance @ (a.mT @ (value * root)[..., None]))[..., 0], covariance


def motions(records: dict[str, Record], change: Record, band: str, ra: Tensor, dec: Tensor) -> dict[str, Tensor]:
    """Flux, point-likeness and shift (milliarcsec, new minus old) of the sources at (ra, dec)."""
    old, new = records.values()
    d, w, kernel = (old + new)[band]
    dc, wc, _ = change[band]
    kernel, middle, size = kernel.double(), kernel.shape[-1] // 2, d.shape[0]
    x, y = change.grid.pixel(ra, dec)
    cx, cy = (v.round().long().clamp(HALF + 8, size - HALF - 9) for v in (x, y))
    o = torch.arange(-HALF, HALF + 1)
    core = (torch.hypot(o[:, None].double(), o[None].double()) < CORE).flatten()
    at = (cy[:, None, None] + o[:, None], cx[:, None, None] + o[None])
    weight, weight_c = (v[at].double().flatten(1)[:, core] for v in (w, wc))
    mean = d[at].double().flatten(1)[:, core] / weight.clamp(min=1e-30)
    diff = dc[at].double().flatten(1)[:, core] / weight_c.clamp(min=1e-30)

    def model(dx: Tensor, dy: Tensor) -> Tensor:
        cut = slice(middle - HALF, middle + HALF + 1)
        return shifted(kernel, dx, dy)[:, cut, cut].flatten(1)[:, core]

    dx, dy = (x - cx).double(), (y - cy).double()
    for _ in range(8):  # position, flux and a flat level in the mean image
        point = model(dx, dy)
        gx, gy = model(dx + 0.5, dy) - model(dx - 0.5, dy), model(dx, dy + 0.5) - model(dx, dy - 0.5)
        fit, _ = solve(torch.stack([point, gx, gy, torch.ones_like(point)], -1), weight, mean)
        flux = torch.where(fit[:, 0].abs() > 1e-9, fit[:, 0], 1e-9)
        dx, dy = dx + (fit[:, 1] / flux).clamp(-0.5, 0.5), dy + (fit[:, 2] / flux).clamp(-0.5, 0.5)
    left = mean - fit[:, :1] * point - fit[:, 3:]
    part, covariance = solve(torch.stack([point, gx, gy], -1), weight_c, diff)
    mas = change.grid.pitch_arcsec * 1e3
    return {
        "nJy": flux * change.grid.pitch_arcsec**2 * 1e15 * (math.pi / 180 / 3600) ** 2,
        "point": 1 - (weight * left**2).sum(1) / (weight * mean**2).sum(1),
        "dx": part[:, 1] / flux * mas,
        "dy": part[:, 2] / flux * mas,
        "error": covariance[:, 1, 1].sqrt() / flux.abs() * mas,
        "seen": (weight.min(1).values > 0) & (weight_c.min(1).values > 0),
        "inside": (x - cx).abs().lt(1) & (y - cy).abs().lt(1),
    }


def main(first: str, second: str, out: str) -> None:
    saved = [torch.load(Path(p).with_suffix(".pt"), weights_only=False) for p in (first, second)]
    bands = [json.loads(Path(p).read_text())["band"] for p in (first, second)]
    old, new = saved[0]["records"].values()
    found = (old + new).detect(bands[0], 60.0)
    ra, dec = found["ra_deg"].double(), found["dec_deg"].double()
    a, b = (motions(s["records"], s["change"], band, ra, dec) for s, band in zip(saved, bands, strict=True))
    good = torch.ones_like(ra, dtype=torch.bool)
    for m in (a, b):
        good &= m["seen"] & m["inside"] & (m["nJy"] > 10) & (m["error"] < 2)
    dx, dy = (torch.stack([a[k], b[k]]).mean(0) for k in ("dx", "dy"))
    middle = [float(v[good].median()) for v in (dx, dy)]
    spread = [1.4826 * float((v[good] - m).abs().median()) for v, m in zip((dx, dy), middle, strict=True)]
    grid = saved[0]["grid"]
    x, y = grid.pixel(ra, dec)
    cell = grid.pitch_arcsec * 1e3
    ra1, dec1 = grid.world(x + (dx - middle[0]) / cell, y + (dy - middle[1]) / cell)
    east, north = (ra1 - ra) * torch.cos(torch.deg2rad(dec)) * 3.6e6, (dec1 - dec) * 3.6e6
    total = torch.hypot(east, north)
    apart = torch.hypot(a["dx"] - b["dx"], a["dy"] - b["dy"])
    rows = [
        {
            "ra_deg": round(float(ra[i]), 6),
            "dec_deg": round(float(dec[i]), 6),
            "moved_east_mas": round(float(east[i]), 1),
            "moved_north_mas": round(float(north[i]), 1),
            "filters_differ_by_mas": round(float(apart[i]), 1),
            "nJy": [round(float(m["nJy"][i]), 1) for m in (a, b)],
            "explained_by_a_point_source": [round(float(m["point"][i]), 4) for m in (a, b)],
        }
        for i in torch.nonzero(good)[:, 0].tolist()
    ]
    rows.sort(key=lambda r: -math.hypot(r["moved_east_mas"], r["moved_north_mas"]))
    head = {"bands": bands, "sources": len(rows), "scatter_per_axis_mas": [round(v, 2) for v in spread]}
    print(head, "median motion", round(float(total[good].median()), 2), "mas")
    for r in rows[:8]:
        print(r)
    Path(out).write_text(json.dumps(head | {"motions": rows}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
