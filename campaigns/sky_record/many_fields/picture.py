"""A picture of what the rule makes of one exposure per filter, on fields that it never saw.

One row per field. Left: one exposure of each of three filters, coadded. Middle: the final sky from the same exposures.
Right: the coadd of all other exposures, which made neither. The three have the same colours and the same stretch.

usage: picture.py FIELDS_DIR RULE.pt OUT.png SCRATCH_DIR --sure SURE.pt NAME:BLUE,GREEN,RED[:SIZE[:X,Y]] ...
where SIZE is the side of the square and X,Y its middle from the middle of the field, in arcsec. In the name of one of
Hubble's filters an underscore may stand for the space, as in ACS_F814W.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from learned import Sure, finish, load, load_sure
from one_rule import OneRule
from score import SHARP, coadd, covering, empty, open_field, rule_for, square
from torch import Tensor
from torchsky.experimental.record import gather

SOFT = 1.0  # cells, the window of the coadds
TITLES = (
    "One exposure per filter",
    "The final sky, from the same exposures",
    "All the others",
)
INK = "#1a1a1a"


def colours(maps: Tensor, black: Tensor, white: Tensor, bend: float = 12.0) -> Tensor:
    """``(3, H, W)`` maps, blue first, as an ``(H, W, 3)`` picture: one stretch of the total light, its colours kept."""
    x = ((maps - black) / (white - black)).clamp(min=0)
    total = x.mean(0)
    stretched = torch.asinh(bend * total) / torch.asinh(torch.tensor(bend))
    x = x * (stretched / total.clamp(min=1e-6))
    x = x / x.amax(0).clamp(min=1)  # what is too bright keeps its colour too
    return x.flip(0).permute(1, 2, 0)


def row(fields: Path, scratch: Path, net: OneRule, sure: Sure | None, what: str):
    """What is known of the field, its filters, the side of the square, and the three pictures."""
    name, bands, *rest = what.split(":")
    names = bands.replace("_", " ").split(",")
    size = float(rest[0]) if rest else 12.0
    middle = tuple(map(float, rest[1].split(","))) if len(rest) > 1 else (0.0, 0.0)
    about, field = open_field(fields / f"{name}.pt", scratch, "cpu")
    if missing := [b for b in names if b not in field]:
        raise ValueError(f"{name} has {', '.join(field)}, not {', '.join(missing)}")
    field = {b: field[b] for b in field if b in names}
    cell = min(f.fwhm for f in field.values()) / SHARP
    target = square(about, cell, size, middle)
    first = {b: covering(f, target)[0] for b, f in field.items()}
    exposures = [field[b].exposures[k] for b, k in first.items()]
    others = [
        e for b, k in first.items() for i, e in enumerate(field[b].exposures) if i != k
    ]
    blurs = [empty(e) for f in field.values() for e in f.exposures]
    _, final, _, _ = finish(exposures, blurs, target, rule_for(net, field), sure)
    one, all_ = (coadd(gather([*e, *blurs], target), SOFT) for e in (exposures, others))
    order = [final.bands.index(b) for b in names]
    maps = [sky.mean[order, 0] for sky in (one, final, all_)]
    flat = maps[2].flatten(1)
    noise = 1.48 * (flat - flat.median(1, True).values).abs().median(1).values
    black = flat.quantile(0.02, 1) - noise
    white = flat[:, :: max(1, flat.shape[1] // 10**6)].quantile(0.998, 1)
    limits = black[:, None, None], white[:, None, None]
    return about, names, size, [colours(m, *limits) for m in maps]


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("fields", "rule", "out", "scratch"):
        p.add_argument(name, type=Path)
    p.add_argument("what", nargs="+")
    p.add_argument("--sure", type=Path)
    p.add_argument(
        "--targets", type=Path, default=Path(__file__).parent / "nircam.json"
    )
    a = p.parse_args()
    a.scratch.mkdir(parents=True, exist_ok=True)
    net, sure = load(a.rule), load_sure(a.sure) if a.sure else None
    known = {f["name"]: f["target"] for f in json.loads(a.targets.read_text())}
    figure, axes = plt.subplots(
        len(a.what), 3, figsize=(10.8, 3.75 * len(a.what)), squeeze=False
    )
    for line, what in zip(axes, a.what, strict=True):
        about, names, size, pictures = row(a.fields, a.scratch, net, sure, what)
        for ax, picture in zip(line, pictures, strict=True):
            ax.imshow(picture.numpy(), origin="lower", interpolation="lanczos")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        title = known.get(about["name"]) or about["kind"]
        line[0].set_ylabel(
            f"{title}, {size:g}″\n{', '.join(names)}", fontsize=11, color=INK
        )
    for ax, title in zip(axes[0], TITLES, strict=True):
        ax.set_title(title, fontsize=12, color=INK, loc="left")
    figure.tight_layout(pad=0.4, w_pad=0.5, h_pad=0.8)
    figure.savefig(a.out, dpi=150)


if __name__ == "__main__":
    main()
