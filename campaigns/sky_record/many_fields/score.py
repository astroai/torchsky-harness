"""The rule against classical skies, on fields that it never saw.

The exposures of a filter are split into those that make the sky and two halves that check it. The product of the mean
residuals of the halves over one pixel has the squared error of the sky as its expectation, without noise. Its mean is
taken in classes of brightness: light over one blur, in units of the noise of the exposures that made the sky.

There are two ways to sort the pixels. The first goes by the light there is, as all exposures together tell it. It asks
how well a sky does at things of a given brightness, and there the best possible rule can lose: where faint stars are
rare, a spot is more often noise than a star, and what is right on average is too low at the stars. The second goes by
the light that the exposures which made the sky show. It is all that a user can know, and the best rule wins everywhere.

The skies: the rule with one filter alone and with all of them, the last solve about the latter, coadds smoothed with a
Gaussian, and the classical fit of a positive sky. The widths and iterations of the last two are chosen afterwards, for
every class by itself, which favours them.

Every filter is also predicted from the others alone: by the rule; by a power law through the nearest filter and the next
one that does not overlap it; and by the nearest filter times a constant, for constants of 0, 1 and 2, which give the
error for any other.

usage: score.py FIELDS_DIR RULE.pt OUT.json SCRATCH_DIR [--sure SURE.pt] [--given 1 3] [--size 20] [--device cuda]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from batches import POINTS, SIDE, UNUSED, corners_of, read_field, within
from cameras import blur
from filters import FILTERS, PIXEL, camera, is_hubble
from learned import Learned, Sure, finish, lit, load, load_sure
from one_rule import FWHM, OneRule, widen
from prepare import grid
from torch import Tensor
from torch.nn import functional as F
from torchsky.experimental.record import (
    Exposure,
    Positive,
    Record,
    Response,
    Sky,
    gather,
    infer,
    predict,
)
from torchsky.map import Target
from torchsky.wcs import WCS
from train import CLASSES, smooth

SHARP = 3.3  # cells per full width of the sharpest blur
EDGE = 1.0  # arcsec along the border of a square that are not scored
WIDTHS = (0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0, 5.6)  # cells
ITERATIONS = (5, 10, 20, 40, 80, 160, 320)
SHOWN = ", by what is shown"  # ends the names of the sums that sort the pixels so
MOST = 40.0  # log of the light that a power law may give: its square still has a value in single precision


@dataclass(frozen=True)
class Lattice:
    """The pointing of an exposure: positions at the corners of its blocks, straight lines between them."""

    place: Tensor  # (2, V + 1, U + 1) arcsec from the middle of the field
    plane: WCS  # the tangent plane there, one arcsec per cell

    def positions(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        rows, columns = (n - 1 for n in self.place.shape[1:])
        v, u = (y + 0.5) / SIDE, (x + 0.5) / SIDE
        i, j = (
            v.floor().clamp(0, rows - 1).long(),
            u.floor().clamp(0, columns - 1).long(),
        )
        v, u = v - i, u - j
        p = self.place
        top = p[:, i, j] * (1 - u) + p[:, i, j + 1] * u
        low = p[:, i + 1, j] * (1 - u) + p[:, i + 1, j + 1] * u
        return tuple(top * (1 - v) + low * v)

    def pixel_to_world(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        return self.plane.pixel_to_world(*self.positions(x, y))


@dataclass
class Filter:
    """The exposures of one filter of a prepared field."""

    exposures: list[Exposure]
    everything: list[
        Tensor
    ]  # what the common sky of all exposures predicts at their values
    light: float
    one: float  # noise of one exposure over one blur
    fwhm: float


def open_field(
    path: Path, scratch: Path, device: str
) -> tuple[dict, dict[str, Filter]]:
    d = read_field(path)
    about, out = d["about"], {}
    header = grid(about["ra"], about["dec"], 1.0, 2.0).header | {
        "CRPIX1": 1.0,
        "CRPIX2": 1.0,
    }
    for name, b in d["bands"].items():
        table = blur(name, about["detector"], scratch)
        table = Response(replace(table.psf, modes=table.psf.modes.to(device)))
        sigma, exposures, everything = b["sigma"], [], []
        for k in range(len(b["data"])):
            ok = torch.isfinite(b["place"][k, 0])
            rows, columns = int(ok.any(1).sum()) - 1, int(ok.any(0).sum()) - 1

            def image(m: Tensor, k=k, rows=rows, columns=columns) -> Tensor:
                m = m[k, :rows, :columns].permute(0, 2, 1, 3)
                return m.reshape(rows * SIDE, columns * SIDE).to(device).float()

            weight = image(b["weight"])
            place = b["place"][k, :, : rows + 1, : columns + 1].double().to(device)
            exposures.append(
                Exposure(
                    image(b["data"]) * sigma,
                    sigma**2 / (weight.clamp(min=1) * b["scale"][k].item()),
                    Lattice(place, WCS(header)),
                    table,
                    name,
                    (weight > 0) & (weight < UNUSED),
                )
            )
            everything.append(image(b["sky"]) * sigma)
        depth = 0.8 * (UNUSED - 1) * float(b["scale"].mean()) / sigma**2
        out[name] = Filter(
            exposures,
            everything,
            float(b["light"].mean()) / sigma,
            PIXEL[camera(name)] / (depth**0.5 * b["width_arcsec"]),
            b["width_arcsec"],
        )
    return about, dict(sorted(out.items(), key=lambda i: FILTERS[i[0]][0]))


def square(
    about: dict, cell: float, size: float, middle: tuple[float, float]
) -> Target:
    """A square of the field's tangent plane around ``middle``, in arcsec from the middle of the field."""
    header = dict(grid(about["ra"], about["dec"], cell, size).header)
    step = size / header["NAXIS1"]
    header["CRPIX1"] -= middle[0] / step
    header["CRPIX2"] -= middle[1] / step
    return Target(header)


def _step(target: Target) -> float:
    return target.header["CDELT2"] * 3600


def covering(f: Filter, target: Target, least: float = 0.6) -> list[int]:
    """The exposures that see so much of a square. One of Hubble's chips sees half of a field."""
    side = _step(target) * target.shape[1]
    low = [(0.5 - target.header[k]) * _step(target) for k in ("CRPIX1", "CRPIX2")]
    points = ((POINTS + 1) / 2 * side + low).T
    out = []
    for k, e in enumerate(f.exposures):
        blocks = e.keep.unfold(0, SIDE, SIDE).unfold(1, SIDE, SIDE)
        used = blocks.float().mean((-1, -2)) > 0.1
        corners = corners_of(e.wcs.place.cpu().numpy())[used.cpu().numpy()]
        if within(corners, points).sum() > least * len(POINTS):
            out.append(k)
    return out


# ------------------------------------------------------------------ the check


def between(maps: Tensor, place: Tensor) -> Tensor:
    """The values ``(N,)`` of ``maps`` ``(1, H, W)`` at ``place`` ``(N, 2)``, x and y from -1 to 1, linearly between the
    cells. The curve through the cells that serves the sky swings below zero beside a peak, which no variance may."""
    grid = place[None, None].to(maps)
    return (
        F.grid_sample(maps[None], grid, padding_mode="border", align_corners=False)
        .view(-1)
        .double()
    )


class Check:
    """The exposures of one filter that check a sky, to be summed over the pixels of a square."""

    def __init__(self, f: Filter, held: list[int], target: Target, unit: float) -> None:
        self.unit, self.parts, self.shown = unit, [], None
        side = self.side = _step(target) * target.shape[1]
        self.pixel = pixel = PIXEL[camera(f.exposures[0].band)]
        corner = [
            (0.5 - target.header[k]) * _step(target) for k in ("CRPIX1", "CRPIX2")
        ]
        self.count = int(side / pixel) + 1
        for half, k in enumerate(held):
            e, everything = f.exposures[k], f.everything[k]
            rows, columns = (
                torch.arange(n, dtype=torch.float64, device=e.data.device)
                for n in e.data.shape
            )
            v, u = torch.meshgrid(rows, columns, indexing="ij")
            x, y = (p - c for p, c in zip(e.wcs.positions(u, v), corner, strict=True))
            inside = (
                e.keep
                & (torch.minimum(x, y) > EDGE)
                & (torch.maximum(x, y) < side - EDGE)
            )
            bins = (y[inside] / pixel).long() * self.count + (x[inside] / pixel).long()
            blank = e.variance * (1 + f.light * everything.clamp(min=0))
            self.parts.append(
                (
                    half % 2,
                    e,
                    inside,
                    bins,
                    1 / blank[inside].double(),
                    everything[inside],
                    torch.stack([x[inside], y[inside]], -1),
                )
            )

    def compare(self, sky: Sky) -> dict[str, Tensor]:
        """The pixels of the square that both halves see: which ones; what the sky leaves in each half; its squared error,
        without noise; its stated variance; the light, what the sky has of it, and the squared light, without noise; the
        class of brightness; and the information of each half. In units of the noise."""
        n, device = self.count**2, sky.mean.device
        w, r, seen = (
            torch.zeros(2, n, dtype=torch.float64, device=device) for _ in range(3)
        )
        light, stated = (
            torch.zeros(n, dtype=torch.float64, device=device) for _ in range(2)
        )
        for half, e, inside, bins, weight, everything, place in self.parts:
            miss = (e.data - predict(sky, e))[inside]
            ok = torch.isfinite(miss)
            bins, weight = bins[ok], weight[ok]
            w[half].index_add_(0, bins, weight)
            r[half].index_add_(0, bins, weight * miss[ok])
            seen[half].index_add_(0, bins, weight * e.data[inside][ok])
            light.index_add_(0, bins, weight * everything[ok])
            if sky.variance is not None:
                spread = between(sky.variance, 2 * place[ok] / self.side - 1)
                stated.index_add_(0, bins, weight * spread)
        both = torch.nonzero((w > 0).all(0))[:, 0]
        w, square = w[:, both], self.unit**2
        total, left = w.sum(0), r[:, both] / w / self.unit
        value = seen[:, both].sum(0) / total / self.unit
        return {
            "bin": both,
            "left": left,
            "error2": left.prod(0),
            "stated": stated[both] / total / square,
            "light": value,
            "kept": value - r[:, both].sum(0) / total / self.unit,
            "light2": (seen[:, both] / w).prod(0) / square,
            "class": torch.bucketize(
                light[both] / total / self.unit, CLASSES.to(total)
            ),
            "information": w * square,
        }

    def show(self, sky: Sky) -> None:
        """Sort the pixels also by what this sky has there."""
        found = self.compare(sky)
        self.shown = found["class"].new_zeros(self.count**2)
        self.shown[found["bin"]] = torch.bucketize(
            found["kept"], CLASSES.to(found["kept"])
        )

    def __call__(self, sky: Sky) -> dict[str, list[float]]:
        """Per class of brightness: the pixels of the square, and the sums over them of the squared error of the sky, of
        its stated variance, of the light and what the sky has of it, and of the squared light. The same again by what
        the exposures show, if there is a sky that says so."""
        found = self.compare(sky)
        sums = torch.zeros(
            len(CLASSES) + 1, dtype=torch.float64, device=sky.mean.device
        )
        names = "error2", "stated", "light", "kept", "light2"
        rows = {k: found[k] for k in names}
        rows["pixels"] = torch.ones_like(found["error2"])
        ways = {"": found["class"]}
        if self.shown is not None:
            ways[SHOWN] = self.shown[found["bin"]]
        return {
            k + way: sums.index_add(0, which, v).tolist()
            for way, which in ways.items()
            for k, v in rows.items()
        }


# ------------------------------------------------------------------ the skies
def coadd(record: Record, width: float) -> Sky:
    d, w = (
        smooth(m[None], width)[0] for m in (record.data[:, 0], record.weight[:, 0, 0])
    )
    enough = w > 1e-3 * w.amax((-1, -2), keepdim=True)
    mean = torch.zeros_like(record.data)
    mean[:, 0] = torch.where(enough, d / w.where(enough, 1.0), 0.0)
    return Sky(record.target, record.bands, mean, None, record.kernel)


def shown(record: Record, field: dict[str, Filter]) -> Sky:
    """What the exposures show over one blur, filter by filter: the coadd weighted with a Gaussian as wide as the blur."""
    cell = record.target.header["CDELT2"] * 3600
    parts = [
        coadd(alone(record, b), field[b].fwhm / FWHM / cell).mean for b in record.bands
    ]
    return Sky(record.target, record.bands, torch.cat(parts), None, record.kernel)


def only(sky: Sky, band: str) -> Sky:
    b = sky.bands.index(band)
    variance = None if sky.variance is None else sky.variance[b : b + 1]
    return Sky(
        sky.target, (band,), sky.mean[b : b + 1], variance, sky.kernel[b : b + 1]
    )


def alone(record: Record, *bands: str) -> Record:
    """The record of some of its filters."""
    b = [record.bands.index(band) for band in bands]
    parts = (m[b] for m in (record.data, record.weight, record.kernel))
    return Record(record.target, bands, *parts, tuple(record.count[k] for k in b))


def empty(e: Exposure) -> Exposure:
    """An exposure that adds its blur to a record and no value."""
    return replace(e, mask=torch.zeros_like(e.keep))


def without(record: Record, band: str) -> Record:
    """The record with nothing of one filter but its blur."""
    data, weight = record.data.clone(), record.weight.clone()
    b = record.bands.index(band)
    data[b] = weight[b] = 0
    return Record(
        record.target, record.bands, data, weight, record.kernel, record.count
    )


def laws(
    sky: Sky, band: str, fwhm: dict[str, float], faint: float
) -> Iterator[tuple[str, Tensor]]:
    """Simple guesses ``(H, W)`` of one filter from the others: from the nearest in wavelength, times a constant, and from
    a power law through it and the next one that lets through other light.

    ``faint`` is the light below which a power law has no meaning."""
    cell = sky.target.header["CDELT2"] * 3600
    others = [b for b in sky.bands if b != band]

    def far(b: str) -> float:
        return math.log(FILTERS[b][0] / FILTERS[band][0])

    def seen(b: str) -> Tensor:
        """The sky of a filter through the blur of the target, if that is the wider one."""
        spread = max(0.0, fwhm[band] ** 2 - fwhm[b] ** 2) / (FWHM * cell) ** 2
        return widen(sky[b][None, :1], sky.mean.new_tensor([[[spread]]]))[0, 0, 0]

    def overlap(a: str, b: str) -> bool:
        """Whether two filters let through some of the same light. Their ratio is mostly noise, so it gives no slope."""
        (one, width), (other, wide) = FILTERS[a], FILTERS[b]
        return abs(one - other) < (width + wide) / 2

    near = sorted(others, key=lambda b: abs(far(b)))
    for constant in (0, 1, 2):
        yield f"constant {constant}", constant * seen(near[0])
    if apart := [b for b in near if not overlap(near[0], b)]:
        x, y = far(near[0]), far(apart[0])
        p, q = (seen(b).clamp(min=faint).log() for b in (near[0], apart[0]))
        guess = (p * y - q * x) / (y - x)
        yield "power law", guess.clamp(max=MOST).exp()


def rule_for(net: OneRule, field: dict[str, Filter]) -> Learned:
    return Learned(
        net,
        {b: f.light for b, f in field.items()},
        {b: f.one for b, f in field.items()},
    )


def skies(
    net: OneRule,
    sure: Sure | None,
    field: dict[str, Filter],
    made: dict[str, list[int]],
    target: Target,
    brief: bool = False,
) -> Iterator[tuple[str, Sky]]:
    """Every sky, by name, from the exposures ``made`` of each filter. The first is what they show. ``brief`` ends after
    the skies of the rule with all filters."""
    rule = rule_for(net, field)
    exposures = [field[b].exposures[k] for b, ks in made.items() for k in ks]
    # a sky can only predict exposures whose blur went into its record
    blurs = [empty(e) for b in made for e in field[b].exposures]
    record = gather([*exposures, *blurs], target)
    yield "shown", shown(record, field)
    first, final, _, _ = finish(exposures, blurs, target, rule, sure)
    yield "rule", first
    yield "rule, last solve", final
    if brief:
        return
    telescopes = [[b for b in made if is_hubble(b) == which] for which in (False, True)]
    for mine in telescopes if all(telescopes) else ():
        yield "rule, one telescope", infer(alone(record, *mine), rule)
    for b in made if len(made) > 1 else ():
        yield "rule, one filter", infer(alone(record, b), rule)
        sky = infer(without(record, b), rule)
        yield "rule, filter not given", only(sky, b)
        for name, image in laws(
            sky, b, {k: f.fwhm for k, f in field.items()}, 0.3 * field[b].one
        ):
            mean = torch.zeros_like(only(sky, b).mean)
            mean[0, 0] = image
            yield (
                f"{name}, filter not given",
                replace(only(sky, b), mean=mean, variance=None),
            )
    record = gather(
        [*(lit(e, rule.light[e.band], first) for e in exposures), *blurs], target
    )
    for width in WIDTHS:
        yield f"coadd {width}", coadd(record, width)
    for iterations in ITERATIONS:
        yield f"positive {iterations}", infer(record, Positive(iterations))


# ------------------------------------------------------------------ all of it
def choose(names: list[str], most: int) -> list[str]:
    """Up to ``most`` filters, evenly spread over those there are."""
    if len(names) <= most:
        return names
    return [names[round(k * (len(names) - 1) / (most - 1))] for k in range(most)]


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("fields", type=Path)
    p.add_argument("rule", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("scratch", type=Path)
    p.add_argument(
        "--sure", type=Path, help="from sure.py: states the error of the last solve"
    )
    p.add_argument("--given", type=int, nargs="+", default=[1, 3])
    p.add_argument("--bands", type=int, default=5)
    p.add_argument("--size", type=float, default=20.0, help="side of a square, arcsec")
    p.add_argument("--squares", type=int, default=4, help="per field")
    p.add_argument(
        "--names",
        default="",
        help="fields, separated by commas; all test fields if empty",
    )
    p.add_argument(
        "--brief", action="store_true", help="only the rule with all filters"
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    a.scratch.mkdir(parents=True, exist_ok=True)
    names = [n for n in a.names.split(",") if n] or [
        q.stem
        for q in sorted(a.fields.glob("*.json"))
        if json.loads(q.read_text())["test"]
    ]
    net, rows = load(a.rule, a.device), []
    sure = load_sure(a.sure, a.device) if a.sure else None
    for name in names:
        start = time.time()
        about, field = open_field(a.fields / f"{name}.pt", a.scratch, a.device)
        cell = min(f.fwhm for f in field.values()) / SHARP
        step, used = a.size * 0.75, set()
        for number in range(a.squares):
            middle = step * (number % 2 * 2 - 1), step * (number // 2 % 2 * 2 - 1)
            target = square(about, cell, a.size, middle)
            there = {b: covering(f, target) for b, f in field.items()}
            for given in a.given:
                enough = [b for b, ks in there.items() if len(ks) >= given + 2]
                if not enough:
                    continue
                bands = choose(enough, a.bands)
                used |= set(bands)
                order = {}
                for b in bands:
                    chance = torch.Generator().manual_seed(number)
                    turn = torch.randperm(len(there[b]), generator=chance)
                    order[b] = [there[b][k] for k in turn]
                made = {b: order[b][:given] for b in bands}
                checks = {
                    b: Check(
                        field[b], order[b][given:], target, field[b].one / given**0.5
                    )
                    for b in bands
                }
                part = {b: field[b] for b in bands}
                for kind, sky in skies(net, sure, part, made, target, a.brief):
                    for b in sky.bands:
                        if kind == "shown":
                            checks[b].show(only(sky, b))
                        where = {
                            "field": name,
                            "kind": about["kind"],
                            "square": number,
                            "given": given,
                        }
                        rows.append(
                            where | {"band": b, "sky": kind} | checks[b](only(sky, b))
                        )
        print(
            name,
            about["kind"],
            ", ".join(b for b in field if b in used)
            or "no filter with enough exposures",
            round(time.time() - start),
            "s",
            flush=True,
        )
        a.out.write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
