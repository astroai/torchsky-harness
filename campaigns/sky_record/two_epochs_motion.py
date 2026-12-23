"""What moved and what varied in a year: the change of each compact source, split into a shift and a change of flux.

A small shift of a point source changes the image by minus the shift times the gradient of the kernel.  So the difference
of two records that ``two_epochs.py`` saved gives the motion of every source and its change of flux by one small linear
fit.  The pointing and the gain of both epochs are solved on all sources of the field, so motions and changes are
relative to them, which are nearly all galaxies.

usage: two_epochs_motion.py F277W.json F356W.json OUT.json
The records are read from the .pt files next to the tables."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from tasks_smacs import PITCH
from torch import Tensor
from torchsky.experimental.record import Record
from two_epochs import JANSKY, most, shifted, stamps, write

HALF = 12  # cells around each source
CORE = 4.5  # radius of the fit, cells
MAS = PITCH * 1e3  # milliarcsec per cell


def solve(
    design: Tensor, data: Tensor, weight: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Least squares for every source, with a design ``(N, C, Q, P)`` on the sums of a record.

    Returns the coefficients, their covariance, and how much they lower chi-square."""
    normal = torch.einsum("ncqp,nqrp,nerp->nce", design, weight, design)
    right = torch.einsum("ncqp,nqp->nc", design, data)
    covariance = torch.linalg.pinv(normal, hermitian=True)
    fit = (covariance @ right[..., None])[..., 0]
    return fit, covariance, (fit * right).sum(1)


def motions(
    records: dict[str, Record], change: Record, ra: Tensor, dec: Tensor
) -> dict[str, Tensor]:
    """Flux, point-likeness and shift (milliarcsec, new minus old) of the sources at (ra, dec)."""
    old, new = records.values()
    both, size = old + new, change.target.shape[0]
    kernel, middle = both.kernel[0].double(), both.kernel.shape[-1] // 2
    x, y = change.target.wcs.world_to_pixel(ra, dec)
    cx, cy = (v.round().long().clamp(HALF + 8, size - HALF - 9) for v in (x, y))
    o = torch.arange(-HALF, HALF + 1.0)
    core = (torch.hypot(o[:, None], o) < CORE).flatten()
    data, weight = (m[..., core] for m in stamps(both, cx, cy, HALF))
    diff, weight_c = (m[..., core] for m in stamps(change, cx, cy, HALF))
    cut = slice(middle - HALF, middle + HALF + 1)
    level = kernel.sum((-1, -2))[:, None].expand(len(ra), -1, int(core.sum()))

    def model(dx: Tensor, dy: Tensor) -> Tensor:
        return shifted(kernel, dx, dy)[..., cut, cut].flatten(-2)[..., core]

    dx, dy = x - cx, y - cy
    for _ in range(8):  # position, flux and a flat level in the mean image
        gx, gy = (
            model(dx + 0.5, dy) - model(dx - 0.5, dy),
            model(dx, dy + 0.5) - model(dx, dy - 0.5),
        )
        shape = torch.stack([model(dx, dy), gx, gy], 1)
        fit, _, lower = solve(torch.cat([shape, level[:, None]], 1), data, weight)
        flux = torch.where(fit[:, 0].abs() > 1e-9, fit[:, 0], 1e-9)
        dx, dy = (
            dx + (fit[:, 1] / flux).clamp(-0.5, 0.5),
            dy + (fit[:, 2] / flux).clamp(-0.5, 0.5),
        )
    part, covariance, _ = solve(shape, diff, weight_c)
    seen = (weight[:, 0, 0].amin(-1) > 0) & (weight_c[:, 0, 0].amin(-1) > 0)
    return {
        "nJy": flux * PITCH**2 * JANSKY * 1e9,
        "point": lower / most(data, weight),
        "varied": 100 * part[:, 0] / flux,
        "dx": part[:, 1] / flux * MAS,
        "dy": part[:, 2] / flux * MAS,
        "error": covariance[:, 1, 1].sqrt() / flux.abs() * MAS,
        "seen": seen,
        "inside": (x - cx).abs().lt(1) & (y - cy).abs().lt(1),
    }


def scatter(v: Tensor) -> float:
    """Standard deviation from the median distance to the median, which outliers do not change."""
    return 1.4826 * float((v - v.median()).abs().median())


def main(first: str, second: str, out: str) -> None:
    saved = [
        torch.load(Path(p).with_suffix(".pt"), weights_only=False)
        for p in (first, second)
    ]
    bands = [json.loads(Path(p).read_text())["band"] for p in (first, second)]
    old, new = saved[0]["records"].values()
    found = (old + new).detect(bands[0], 60.0)
    ra, dec = found["ra_deg"].double(), found["dec_deg"].double()
    a, b = (motions(s["records"], s["change"], ra, dec) for s in saved)
    good = torch.ones_like(ra, dtype=torch.bool)
    for m in (a, b):
        good &= m["seen"] & m["inside"] & (m["nJy"] > 10) & (m["error"] < 2)
    dx, dy = (torch.stack([a[k], b[k]]).mean(0) for k in ("dx", "dy"))
    middle = [float(v[good].median()) for v in (dx, dy)]
    compact = good & (torch.minimum(a["point"], b["point"]) > 0.95)
    compact &= torch.minimum(a["nJy"], b["nJy"]) > 50
    wcs = saved[0]["change"].target.wcs
    x, y = wcs.world_to_pixel(ra, dec)
    ra1, dec1 = wcs.pixel_to_world(
        x + (dx - middle[0]) / MAS, y + (dy - middle[1]) / MAS
    )
    east, north = (
        (ra1 - ra) * torch.cos(torch.deg2rad(dec)) * 3.6e6,
        (dec1 - dec) * 3.6e6,
    )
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
            "flux_changed_percent": [round(float(m["varied"][i]), 2) for m in (a, b)],
            "explained_by_a_point_source": [
                round(float(m["point"][i]), 4) for m in (a, b)
            ],
        }
        for i in torch.nonzero(good)[:, 0].tolist()
    ]
    rows.sort(key=lambda r: -math.hypot(r["moved_east_mas"], r["moved_north_mas"]))
    head = {
        "bands": bands,
        "sources": len(rows),
        "scatter_per_axis_mas": [round(scatter(v[good]), 2) for v in (dx, dy)],
        "compact_sources_above_50_nJy": int(compact.sum()),
        "scatter_of_their_flux_percent": [
            round(scatter(m["varied"][compact]), 2) for m in (a, b)
        ],
    }
    print(head, "median motion", round(float(total[good].median()), 2), "mas")
    for r in rows[:8]:
        print(r)
    write(out, "motions", rows, head)


if __name__ == "__main__":
    main(*sys.argv[1:])
