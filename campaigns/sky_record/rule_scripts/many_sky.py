"""The rule of many_fields/ on the maps that the scripts of the first rule make."""

import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.append(os.path.dirname(os.path.abspath(__file__)) + "/../many_fields")
from filters import FILTERS
from learned import LEVELS
from one_rule import FWHM, Bands

CELL = 0.032  # arcsec


def look(net, names, maps, light, sig, kernels, one=None, tile=1024, mg=128):
    """The rule's sky and its variance ``(B, H, W)``, in the units of the maps.

    ``names`` holds the bands by wavelength, ``maps`` ``(B, 2, H, W)`` their sums D and W, ``light`` what a unit of light
    adds to the noise of blank sky, ``sig`` that noise in MJy/sr, and ``kernels`` the blurs. ``one`` is the W that one
    exposure gives on average, for the bands that have none."""
    fwhm = torch.tensor(
        [
            float((k.sum() ** 2 / (k**2).sum() / (4 * math.pi)) ** 0.5) * FWHM
            for k in kernels
        ]
    )  # cells
    depth = torch.stack([m.sum() / (m > 0).sum().clamp(min=1) for m in maps[:, 1]])
    if one is not None:
        depth = torch.where(depth > 0, depth, torch.as_tensor(one, dtype=depth.dtype))
    unit = 1 / (depth * fwhm**2).sqrt()
    column = lambda v: torch.as_tensor(v, dtype=torch.float32)[None]
    bands = Bands(
        wave=column([FILTERS[b][0] for b in names]),
        width=column([FILTERS[b][1] for b in names]),
        fwhm=column(fwhm * CELL),
        cell=column([CELL] * len(names)),
        unit=column(unit) * column(sig),  # MJy/sr
        light=column(light) * column(unit),
    )
    u = unit[:, None, None]
    d, w = maps[:, 0] * u, maps[:, 1] * u**2
    S, V = torch.zeros_like(d), torch.zeros_like(d)
    h, wd = d.shape[1:]
    whole = 2 ** (LEVELS - 1)
    with torch.no_grad():
        for y in range(0, h, tile):
            for x in range(0, wd, tile):
                y0, x0 = max(0, y - mg), max(0, x - mg)
                y1, x1 = min(h, y + tile + mg), min(wd, x + tile + mg)
                pad = (0, (x0 - x1) % whole, 0, (y0 - y1) % whole)
                p, q = (F.pad(m[:, y0:y1, x0:x1], pad)[None] for m in (d, w))
                s, hidden, about, found = net.trunk(p, q, bands, LEVELS)
                v = net._error(s, found[-1][2], q.clamp(min=0), hidden, about)
                to = slice(y, min(h, y + tile)), slice(x, min(wd, x + tile))
                at = tuple(
                    slice(t.start - o, t.stop - o)
                    for t, o in zip(to, (y0, x0), strict=True)
                )
                S[:, *to], V[:, *to] = s[0][:, *at], v[0][:, *at]
    return S * u, V * u**2
