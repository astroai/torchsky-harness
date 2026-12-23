"""Picture of changes that ``two_epochs.py`` found: before, after, and the change in each of two filters.

usage: two_epochs_picture.py F277W.json F356W.json OUT.png OLD_VISIT NEW_VISIT "NAME=RA,DEC" "NAME=RA,DEC,moved 17 mas" ...
The records are read from the .pt files next to the tables, and the visits are those of the first table.  A source with a
label of its own moved: its change is drawn with zero in mid grey.  The others are labelled with the magnitude of the change."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from torch.nn import functional as F
from torchsky.experimental.record import Record

HALF = 34  # cells of 0.032 arcsec


def stamp(record: Record, ra: float, dec: float) -> torch.Tensor:
    """Mean image around a place, smoothed over 3 cells."""
    x, y = record.target.wcs.world_to_pixel(
        *(torch.tensor([v], dtype=torch.float64) for v in (ra, dec))
    )
    x, y = int(x.round()), int(y.round())
    d, w = record.data[0, 0], record.weight[0, 0, 0]
    cut = (slice(y - HALF, y + HALF + 1), slice(x - HALF, x + HALF + 1))
    return F.avg_pool2d((d[cut] / w[cut].clamp(min=1e-30))[None, None], 3, 1, 1)[0, 0]


def magnitude(table: dict, ra: float, dec: float) -> str:
    """Magnitude of the change that the table holds at a place."""

    def apart(r: dict) -> float:
        return (
            math.hypot(
                (r["ra_deg"] - ra) * math.cos(math.radians(dec)), r["dec_deg"] - dec
            )
            * 3600
        )

    found = min(table["changes"], key=apart)
    if apart(found) > 0.1:
        raise ValueError(
            f"no change within 0.1 arcsec of {ra}, {dec} in {table['band']}"
        )
    return f"{found['ab_magnitude']:.1f} mag"


def main(a: str, b: str, out: str, old: str, new: str, *sources: str) -> None:
    tables = [json.loads(Path(p).read_text()) for p in (a, b)]
    saved = [torch.load(Path(p).with_suffix(".pt"), weights_only=False) for p in (a, b)]
    bands = [t["band"] for t in tables]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
    fig, axes = plt.subplots(
        len(sources), 4, figsize=(6.4, 1.62 * len(sources) + 0.26), squeeze=False
    )
    for line, source in zip(axes, sources, strict=True):
        name, place = source.split("=")
        ra, dec, *moved = place.split(",")
        ra, dec = float(ra), float(dec)
        before, after = (stamp(saved[0]["records"][v], ra, dec) for v in (old, new))
        top = math.asinh(
            float(torch.quantile(torch.cat([before, after]), 0.997)) / 0.0018
        )
        for ax, z in zip(line[:2], (before, after), strict=True):
            stretched = torch.asinh(z.clamp(min=0) / 0.0018).numpy()
            ax.imshow(
                stretched,
                cmap="gray",
                vmin=0,
                vmax=top,
                origin="lower",
                interpolation="nearest",
            )
        for ax, s, t in zip(line[2:], saved, tables, strict=True):
            z = stamp(s["change"], ra, dec)
            if not moved:
                z = z * math.copysign(1.0, float(z[HALF, HALF]))
            top = float(z.abs().max())
            ax.imshow(
                z.numpy(),
                cmap="gray",
                vmin=-top if moved else -0.1 * top,
                vmax=top,
                origin="lower",
            )
            label = moved[0] if moved else magnitude(t, ra, dec)
            ax.text(
                0.05,
                0.05,
                label,
                color="black" if moved else "white",
                transform=ax.transAxes,
                va="bottom",
            )
        line[0].text(
            0.05, 0.95, name, color="white", transform=line[0].transAxes, va="top"
        )
        for ax in line:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_frame_on(False)
    titles = (
        f"{bands[0]}, 2023",
        f"{bands[0]}, 2024",
        *(f"Change in {b}" for b in bands),
    )
    for ax, title in zip(axes[0], titles, strict=True):
        ax.set_title(title, fontsize=9, loc="left")
    axes[0][0].plot([4, 4 + 0.5 / 0.032], [4, 4], color="white", lw=1.5)
    axes[0][0].text(4, 6.5, "0.5 arcsec", color="white")
    fig.subplots_adjust(
        0.005, 0.005, 0.995, 1 - 0.24 / fig.get_figheight(), wspace=0.03, hspace=0.03
    )
    fig.savefig(out, dpi=220)


if __name__ == "__main__":
    main(*sys.argv[1:])
