"""One public field, ready to train on: exposures on one frame, without backgrounds, stripes and cosmic rays.

Everything is done against a sky made from the exposures themselves, with ``torchsky.experimental.record``:

1. the exposures of a filter are registered to the best-covered one, and then all of them to their common sky;
2. stripes are taken out, the values that no sky explains are marked, and the noise is scaled to what is seen;
3. the filters are put on the frame of one of them, from the shifts of small tiles.

The result holds, for every exposure, the values in units of the filter's noise, their weights, what the common sky
predicts there, and a lattice of positions. It holds no grid: training chooses its own cells.

usage: prepare.py FIELDS.json NAME OUT_DIR SCRATCH_DIR [--threads 4] [--bands 6] [--size 72] [--files DIR]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path

import torch
from archive import Opened
from batches import SIDE, UNUSED
from cameras import blur, exposure_file, open_exposure, visit
from filters import FILTERS, PIXEL, camera, is_hubble, is_long
from torch import Tensor
from torch.nn import functional as F
from torchsky.experimental.record import (
    Exposure,
    Positive,
    Response,
    Sky,
    calibrate,
    gather,
    infer,
    predict,
)
from torchsky.map import Target
from torchsky.wcs import WCS
from train import smooth

SHARP = 3.3  # cells per full width of the blur in the common sky, unless that takes more than two cells per pixel
FRAME = 0.032  # arcsec; the cells on which the filters are registered to each other
TILE = 256  # of these cells
AROUND = 41  # of them, the surroundings that a peak of the correlation of two filters stands out from
FULL = UNUSED - 1  # the weight of the best values of an exposure, as it is stored
ROLLS = 3  # visits of a filter with blurs of their own


def grid(ra: float, dec: float, cell: float, size: float) -> Target:
    n = 2 * round(size / cell / 2)
    return Target(
        {
            "NAXIS": 2,
            "NAXIS1": n,
            "NAXIS2": n,
            "CTYPE1": "RA---TAN",
            "CTYPE2": "DEC--TAN",
            "CRPIX1": (n + 1) / 2,
            "CRPIX2": (n + 1) / 2,
            "CRVAL1": ra,
            "CRVAL2": dec,
            "CDELT1": -size / n / 3600,
            "CDELT2": size / n / 3600,
            "CUNIT1": "deg",
            "CUNIT2": "deg",
        }
    )


def choose(bands: dict, most: int) -> list[str]:
    """Up to ``most`` filters, half of each channel, as far apart in wavelength as they can be."""
    out = []
    for long in (False, True):
        names = sorted(
            (b for b in bands if is_long(b) == long), key=lambda b: FILTERS[b][0]
        )
        while len(names) > most // 2:  # drop the one closest to its neighbours
            waves = [math.log(FILTERS[b][0]) for b in names]
            gaps = [waves[i + 1] - waves[i - 1] for i in range(1, len(names) - 1)]
            names.pop(1 + gaps.index(min(gaps)) if gaps else 0)
        out += names
    return out


def width_of(table: Tensor, oversample: int) -> float:
    """Full width, in pixels, of the Gaussian that has the same noise-equivalent area as a blur."""
    t = table[0].double()
    return (
        math.sqrt(float(t.sum() ** 2 / (t**2).sum()) / (4 * math.pi) * 8 * math.log(2))
        / oversample
    )


# ------------------------------------------------------------------ positions
def lattice(e: Exposure, target: Target, size: float) -> Tensor:
    """Positions ``(2, V, U)`` in arcsec from the middle of the field, at the corners of blocks of pixels."""
    nodes = (
        torch.arange(0, n + 1, SIDE, dtype=torch.float64) - 0.5 for n in e.data.shape
    )
    v, u = torch.meshgrid(*nodes, indexing="ij")
    wcs = e.wcs if isinstance(e.wcs, WCS) else WCS(dict(e.wcs))
    x, y = target.wcs.world_to_pixel(*wcs.pixel_to_world(u, v))
    cells = target.shape[1]
    return (torch.stack([x, y]) - (cells - 1) / 2) * size / cells


def touched(place: Tensor, size: float) -> Tensor:
    """The blocks ``(V, U)`` with a corner on the field."""
    inside = (place.abs() < size / 2).all(0)
    return F.max_pool2d(inside.double()[None, None], 2, 1)[0, 0] > 0


# ------------------------------------------------------------------ registration
def informative(e: Exposure, on: Tensor, most: int) -> Exposure:
    """The exposure with only the values that a registration needs: near what stands out of the noise, and some others."""
    here = on.repeat_interleave(SIDE, 0).repeat_interleave(SIDE, 1) & e.keep
    z = torch.where(here, e.data / e.variance.sqrt(), 0.0)[None, None]
    near = here & (
        F.max_pool2d((F.avg_pool2d(z, 3, 1, 1) > 1.5).float(), 5, 1, 2)[0, 0] > 0
    )
    share = torch.where(
        near,
        most / max(1, int(near.sum())),
        0.2 * most / max(1, int((here & ~near).sum())),
    )
    chance = torch.rand(here.shape, generator=torch.Generator().manual_seed(0))
    return replace(e, mask=here & (chance < share))


def moved(e: Exposure, dx: float, dy: float) -> Exposure:
    """The exposure with its pointing moved along the axes of the field, in arcsec."""
    tables, header = {}, e.wcs
    if isinstance(e.wcs, WCS):  # Hubble's distortion has tables beside the header
        names = ("cpdis1", "cpdis2", "det2im1", "det2im2")
        tables, header = {k: getattr(e.wcs, k) for k in names}, e.wcs.to_header()
    header = dict(header)
    header["CRVAL1"] -= dx / 3600 / math.cos(math.radians(header["CRVAL2"]))
    header["CRVAL2"] += dy / 3600
    return replace(e, wcs=WCS(header, **tables) if tables else header)


@dataclass
class Shift:
    dx: float
    dy: float
    background: float


def shift_of(
    e: Exposure, on: Tensor, sky: Sky, reach: float, most: int = 150_000
) -> Shift | None:
    """The shift, in arcsec, that puts an exposure on the frame of ``sky``, or ``None`` if the sky cannot tell."""
    try:
        _, row = calibrate(
            [informative(e, on, most)], sky, reach_arcsec=reach, gain_error=0.0
        )
    except (ValueError, RuntimeError):
        return None
    if (
        math.hypot(float(row["dx_arcsec_error"][0]), float(row["dy_arcsec_error"][0]))
        > 0.1 * PIXEL[camera(e.band)]
    ):
        return None
    return Shift(*(float(row[k][0]) for k in ("dx_arcsec", "dy_arcsec", "background")))


def one_blur_per_visit(
    exposures: dict[str, Exposure], first: str, target: Target
) -> tuple[dict[str, Exposure], list[Exposure]]:
    """The exposures, and one without values of every visit but the first: the telescope rolls between visits, and a sky
    only predicts exposures whose blur went into it. The two chips of one of Hubble's cameras count as one blur.

    With more than ``ROLLS`` visits all take the blur of the first, to bound the cost. The common sky then misses how
    the spikes of bright stars turn, which matters little for what it is used for."""
    visits = {visit(f): f for f in exposures} | {visit(first): first}

    def on_the_sky(f: str) -> Response:
        return Response(gather([exposures[f]], target).kernel[0])

    if len(visits) > ROLLS:
        one = on_the_sky(first)
        return {f: replace(e, response=one) for f, e in exposures.items()}, []
    if is_hubble(exposures[first].band):
        blurs = {v: on_the_sky(f) for v, f in visits.items()}
        exposures = {
            f: replace(e, response=blurs[visit(f)]) for f, e in exposures.items()
        }
    others = [exposures[f] for v, f in visits.items() if v != visit(first)]
    return exposures, [replace(e, mask=torch.zeros_like(e.keep)) for e in others]


def register(
    exposures: dict[str, Exposure], on: dict[str, Tensor], first: list[str], sky: Sky
) -> dict[str, Exposure]:
    """The exposures that ``sky``, made of those named ``first`` of one visit, can place. The pointing of a visit holds
    to a few thousandths of an arcsec from one exposure to the next, so only one of every visit is searched for."""
    known = {visit(first[0]): Shift(0.0, 0.0, 0.0)}
    out = {f: exposures[f] for f in first}
    for name, e in exposures.items():
        if name in out:
            continue
        before = known.get(visit(name))
        start = moved(e, before.dx, before.dy) if before else e
        s = shift_of(start, on[name], sky, 0.0 if before else 1.2)
        if s is None and before is None:
            continue
        s = s or Shift(0.0, 0.0, 0.0)
        out[name] = replace(moved(start, s.dx, s.dy), data=e.data - s.background)
        if before is None:
            known[visit(name)] = s
    return out


# ------------------------------------------------------------------ cleaning
def slope(image: Tensor) -> Tensor:
    """The largest difference between a value and its neighbours."""
    x, y = (torch.nan_to_num(image.diff(dim=d)).abs() for d in (1, 0))
    across = torch.maximum(F.pad(x, (0, 1)), F.pad(x, (1, 0)))
    return torch.maximum(
        across, torch.maximum(F.pad(y, (0, 0, 0, 1)), F.pad(y, (0, 0, 1, 0)))
    )


def grow(m: Tensor) -> Tensor:
    """The marked values and their neighbours."""
    return F.max_pool2d(m.float()[None, None], 3, 1, 1)[0, 0] > 0


def confirmed(
    opened: dict[str, Opened], exposures: dict[str, Exposure], target: Target
) -> dict[str, Exposure]:
    """The exposures of Hubble's CCDs with only the values that others of the same visit confirm.

    A cosmic ray hits one value in fifty, and the pipeline leaves it in. The exposures of a visit lie on each other to a
    few thousandths of an arcsec, so the lower median of their coadds is a sky without cosmic rays, a little too smooth:
    a value may miss it by the slope there as well as by its noise."""
    out, band = {}, next(iter(exposures.values())).band
    width = 0.4 * PIXEL[camera(band)] / (target.header["CDELT2"] * 3600)

    def read(image: Tensor, e: Exposure) -> Tensor:
        return predict(Sky(target, (band,), image[None, None], None, None), e)

    for v in dict.fromkeys(visit(f) for f in exposures):
        names, coadds = [f for f in exposures if visit(f) == v], []
        for f in names:
            record = gather([exposures[f]], target)
            maps = torch.stack([record.data[0, 0], record.weight[0, 0, 0]])
            d, w = smooth(maps[None], width)[0]
            enough = 0.1 * record.weight[record.weight > 0].median()
            coadds.append(torch.where(w > enough, d / w, math.nan))
        coadds = torch.stack(coadds)
        twice = torch.isfinite(coadds).sum(0) > 1
        sky = torch.where(twice, coadds.nanmedian(0).values, 0.0)
        for f in names:
            e = exposures[f]
            model, sure = read(sky, e), read(twice.float(), e) > 0.99
            noise = (e.variance + opened[f].light * model.clamp(min=0)).sqrt()
            miss, steep = (e.data - model).abs(), slope(model)
            wrong = e.keep & sure & (miss > 4 * noise + steep)
            wrong |= grow(wrong) & (miss > 2.5 * noise + 0.7 * steep)
            out[f] = replace(e, mask=e.keep & sure & ~wrong)
    return out


@dataclass
class Cleaned:
    exposure: Exposure
    model: Tensor  # what the sky predicts, NaN off the field
    noise: float  # seen over stated
    lost: float  # share of the values marked


def clean(e: Exposure, light: float, sky: Sky) -> Cleaned:
    """Take out the stripes, mark the values that the sky does not explain, and scale the noise to what is seen."""
    model = predict(sky, e)
    ok = e.keep & torch.isfinite(model)
    bright, steep = torch.nan_to_num(model).clamp(min=0), slope(model)
    variance = e.variance + light * bright
    data = e.data
    # the sky is known to 5% or half a pixel's slope: neither may count as a cosmic ray or as noise
    room = variance + (0.05 * bright) ** 2 + (0.5 * steep) ** 2
    calm = ok & (room < 1.5 * variance)
    calmest = ok & (
        room / variance
        < min(1.5, float(torch.quantile((room / variance)[ok][::37], 0.2)))
    )
    for axis in (1, 0):
        left = torch.where(
            calm & ((data - model) ** 2 < 25 * variance), data - model, math.nan
        )
        enough = torch.isfinite(left).sum(axis) >= 128
        level = torch.where(enough, left.nanmedian(axis).values.nan_to_num(), 0.0)
        data = data - level.unsqueeze(axis)
    z = ((data - model) / variance.sqrt())[calmest]
    noise = float(1.4826 * (z - z.median()).abs().median()) if z.numel() > 1000 else 1.0
    z2 = torch.nan_to_num((data - model) ** 2 / (room + (noise**2 - 1) * variance))

    wrong = ok & (z2 > 25)
    wrong |= ok & grow(wrong) & (z2 > 9)
    new = replace(e, data=data, variance=e.variance * noise**2, mask=e.keep & ~wrong)
    return Cleaned(new, model, noise, float(wrong.sum() / ok.sum().clamp(min=1)))


# ------------------------------------------------------------------ one filter
@dataclass
class Prepared:
    sky: Sky
    raw: dict[str, Exposure]  # with every value that the detector vouches for
    clean: dict[str, Exposure]
    light: dict[str, float]
    start: dict[str, float]
    fwhm: float  # arcsec
    report: dict


def one_band(name: str, field: dict, options: argparse.Namespace) -> Prepared:
    clock = [time.time()]
    response = blur(name, field.get("detector", ""), options.scratch)
    pixel = PIXEL[camera(name)]
    fwhm = width_of(response.psf.modes, response.psf.oversample) * pixel
    target = grid(field["ra"], field["dec"], max(fwhm / SHARP, pixel / 2), options.size)
    source = options.files or options.scratch
    files = field["bands"][name]["files"]
    with ThreadPoolExecutor(4) as pool:
        paths = list(pool.map(lambda f: exposure_file(f, source), files))
    opened: dict[str, Opened] = {}
    for p in paths:
        opened |= open_exposure(p, name, response)
    if not options.files:
        for p in paths:
            p.unlink(missing_ok=True)
    clock.append(time.time())

    exposures = {f: o.exposure for f, o in opened.items()}
    on = {
        f: touched(lattice(e, target, options.size), options.size)
        for f, e in exposures.items()
    }
    first = max(opened, key=lambda f: int(on[f].sum()))
    exposures = {
        f: e
        for f, e in exposures.items()
        if int(on[f].sum()) > 0.05 * int(on[first].sum())
    }
    # register to the exposure with most values on the field, then to all of them together
    exposures, blurs = one_blur_per_visit(exposures, first, target)
    start, least = [first], 5
    everything = {f: e.keep for f, e in exposures.items()}
    if is_hubble(name):  # one chip may see half of the field, so the visit goes first
        start, least = [f for f in exposures if visit(f) == visit(first)], 3
        if camera(name) != "IR":
            exposures = confirmed(opened, exposures, target)
    placed = register(
        exposures,
        on,
        start,
        infer(gather([*(exposures[f] for f in start), *blurs], target), Positive(10)),
    )
    if len(placed) < least:
        raise ValueError(f"{len(placed)} exposures of {name} could be registered")
    clock.append(time.time())
    sky = infer(gather(placed.values(), target), Positive(25))
    again = {}
    for f, e in placed.items():
        s = shift_of(e, on[f], sky, 0.0)
        if s is not None:
            again[f] = math.hypot(s.dx, s.dy)
            placed[f] = replace(moved(e, s.dx, s.dy), data=e.data - s.background)
    clock.append(time.time())
    cleaned = {f: clean(e, opened[f].light, sky) for f, e in placed.items()}
    # the weights of the last sky hold the light of the sources
    lit = (
        replace(
            c.exposure,
            variance=c.exposure.variance
            + opened[f].light * torch.nan_to_num(c.model).clamp(min=0),
        )
        for f, c in cleaned.items()
    )
    record = gather(lit, target)
    sky = infer(record, Positive(30))
    clock.append(time.time())
    report = {
        "files": list(placed),
        "fwhm_arcsec": round(fwhm, 4),
        "cells": target.shape[0],
        "blurs": record.kernel.shape[1],
        "moved_arcsec": [round(_distance(exposures[f], placed[f]), 4) for f in placed],
        "moved_again_arcsec": {f: round(m, 4) for f, m in again.items()},
        "noise": [round(c.noise, 3) for c in cleaned.values()],
        "lost": [round(c.lost, 5) for c in cleaned.values()],
        "level": [round(opened[f].level, 4) for f in placed],
        "read_error": round(record.read_error(name), 5),
        "seconds": [round(b - a, 1) for a, b in pairwise(clock)],
    }
    return Prepared(
        sky=sky,
        raw={f: replace(c.exposure, mask=everything[f]) for f, c in cleaned.items()},
        clean={f: c.exposure for f, c in cleaned.items()},
        light={f: opened[f].light for f in cleaned},
        start={f: opened[f].start for f in cleaned},
        fwhm=fwhm,
        report=report,
    )


def _distance(a: Exposure, b: Exposure) -> float:
    """How far apart two pointings of one exposure are, in arcsec."""
    (x, y), (u, v) = (
        e.wcs.crval.tolist()
        if isinstance(e.wcs, WCS)
        else (e.wcs["CRVAL1"], e.wcs["CRVAL2"])
        for e in (a, b)
    )
    return math.hypot((x - u) * math.cos(math.radians(y)), y - v) * 3600


# ------------------------------------------------------------------ one frame for all filters
def look(sky: Sky, size: float) -> Tensor:
    """The sky of a filter on the common cells, in units of its scatter and with its bright parts held down."""
    n = round(size / FRAME)
    image = F.interpolate(
        sky.mean[:1], size=(n, n), mode="bicubic", antialias=True, align_corners=False
    )[0, 0]
    level = image.median()
    return torch.asinh(
        (image - level) / (1.4826 * (image - level).abs().median()).clamp(min=1e-9) / 2
    )


def common_shift(a: Tensor, b: Tensor) -> tuple[int, int]:
    """The shift of ``b`` from ``a`` in whole cells, however large: where their correlation stands out the most from its
    surroundings, which a slope in both images fills too."""
    n = 2 * a.shape[-1]
    p, q = (torch.fft.rfft2(m - m.mean(), s=(n, n)) for m in (a, b))
    c = torch.fft.fftshift(torch.fft.irfft2(p.conj() * q, s=(n, n)))
    c = c - F.avg_pool2d(c[None], AROUND, 1, AROUND // 2)[0]
    v, u = divmod(int(c.argmax()), n)
    return u - n // 2, v - n // 2


def tile_shifts(a: Tensor, b: Tensor, about: tuple[int, int]) -> Tensor:
    """Rows ``(x, y, dx, dy, height)``: the shift of ``b`` from ``a`` in tiles, by the peak of their correlation."""
    window = torch.hann_window(TILE, periodic=False)
    window, last, rows = window[:, None] * window, a.shape[-1] - TILE, []
    x0, y0 = about
    for y in range(max(0, y0), last + min(0, y0) + 1, TILE // 2):
        for x in range(max(0, x0), last + min(0, x0) + 1, TILE // 2):
            p, q = (
                a[y - y0 : y - y0 + TILE, x - x0 : x - x0 + TILE],
                b[y : y + TILE, x : x + TILE],
            )
            p, q = (window * (m - m.mean()) for m in (p, q))
            c = torch.fft.irfft2(
                torch.fft.rfft2(p).conj() * torch.fft.rfft2(q), s=(TILE, TILE)
            )
            c = torch.fft.fftshift(c) / ((p**2).sum() * (q**2).sum()).sqrt().clamp(
                min=1e-12
            )
            v, u = divmod(int(c.argmax()), TILE)
            if not (0 < u < TILE - 1 and 0 < v < TILE - 1):
                continue
            top = []
            for low, high in ((c[v, u - 1], c[v, u + 1]), (c[v - 1, u], c[v + 1, u])):
                top.append(float((low - high) / (2 * (low - 2 * c[v, u] + high))))
            place = (x + TILE / 2, y + TILE / 2)
            rows.append(
                (
                    *place,
                    u - TILE // 2 + top[0] + x0,
                    v - TILE // 2 + top[1] + y0,
                    float(c[v, u]),
                )
            )
    return torch.tensor(rows, dtype=torch.float64).view(-1, 5)


def between(a: Sky, b: Sky, size: float) -> tuple[Tensor, dict]:
    """The linear map that puts filter ``b`` on the frame of ``a``: shifts in arcsec per ``(1, x, y)`` in arcsec."""
    p, q = look(a, size), look(b, size)
    x0, y0 = common_shift(p, q)
    rows = tile_shifts(p, q, (x0, y0))
    rows = rows[
        (rows[:, 4] > 0.3)
        & ((rows[:, 2] - x0).abs() < 4)
        & ((rows[:, 3] - y0).abs() < 4)
    ]
    if len(rows) < 8:
        raise ValueError(f"only {len(rows)} tiles agree")
    place = (rows[:, :2] - p.shape[-1] / 2) * FRAME
    half = size / 2
    design = torch.cat([torch.ones(len(rows), 1, dtype=torch.float64), place / half], 1)
    ridge = torch.diag(
        torch.tensor([0.0, 1.0, 1.0], dtype=torch.float64)
    )  # a turn needs more than a few tiles
    trust = torch.ones(len(rows), dtype=torch.float64)
    for _ in range(30):
        aw = design * trust[:, None]
        fit = torch.linalg.solve(aw.T @ design + ridge, aw.T @ rows[:, 2:4])
        miss = (rows[:, 2:4] - design @ fit).norm(dim=1)
        scale = float(miss.median()) + 1e-3
        trust = 1 / (1 + (miss / (2 * scale)) ** 2)
    fit = fit * FRAME
    fit[1:] /= half
    shift = [round(s, 5) for s in fit[0].tolist()]
    report = {
        "tiles": len(rows),
        "scatter_arcsec": round(scale * FRAME, 5),
        "shift_arcsec": shift,
    }
    return fit, report


# ------------------------------------------------------------------ what is kept
def pack(p: Prepared, turn: Tensor, size: float) -> dict:
    """The small arrays of one filter, in units of its noise."""
    names = list(p.clean)
    sigma = (
        float(
            torch.stack(
                [p.clean[f].variance[p.clean[f].keep][::97].median() for f in names]
            ).median()
        )
        ** 0.5
    )
    places, windows = [], []
    for f in names:
        place = lattice(p.clean[f], p.sky.target, size)
        on = touched(place, size)
        spans = [torch.nonzero(on.any(axis))[:, 0] for axis in (1, 0)]
        windows.append([(int(s[0]), int(s[-1]) + 1) for s in spans])
        x, y = place
        places.append(
            place
            - torch.einsum("khw,kd->dhw", torch.stack([torch.ones_like(x), x, y]), turn)
        )
    rows, columns = (max(w[k][1] - w[k][0] for w in windows) for k in (0, 1))
    shape = len(names), rows, columns, SIDE, SIDE
    out = {
        "data": torch.zeros(shape, dtype=torch.float16),
        "weight": torch.zeros(shape, dtype=torch.uint8),
        "sky": torch.zeros(shape, dtype=torch.float16),
        "place": torch.full((len(names), 2, rows + 1, columns + 1), math.nan),
        "scale": torch.zeros(len(names)),
        "light": torch.tensor([p.light[f] / sigma for f in names]),
        "start": torch.tensor([p.start[f] for f in names], dtype=torch.float64),
        "sigma": sigma,
        "width_arcsec": p.fwhm,
    }

    def blocks(image: Tensor, window: list[tuple[int, int]]) -> Tensor:
        (v0, v1), (u0, u1) = window
        part = image[v0 * SIDE : v1 * SIDE, u0 * SIDE : u1 * SIDE]
        return part.unfold(0, SIDE, SIDE).unfold(1, SIDE, SIDE)

    for k, (f, w) in enumerate(zip(names, windows, strict=True)):
        e, everything = p.clean[f], p.raw[f].keep
        model = predict(p.sky, e) / sigma
        value = e.data / sigma
        good = (
            everything
            & torch.isfinite(model)
            & (value.abs() < 6e4)
            & (model.abs() < 6e4)
        )
        weight = torch.where(good, sigma**2 / e.variance, 0.0)
        best = float(torch.quantile(weight[good][::101], 0.99))
        coded = (weight / best * FULL).round().clamp(1, FULL) + UNUSED * ~e.keep
        (v0, v1), (u0, u1) = w
        at = k, slice(0, v1 - v0), slice(0, u1 - u0)
        out["data"][at] = blocks(torch.where(good, value, 0.0), w).half()
        out["weight"][at] = blocks(torch.where(good, coded, 0.0), w).to(torch.uint8)
        out["sky"][at] = blocks(torch.where(good, model, 0.0), w).half()
        out["place"][k, :, : v1 - v0 + 1, : u1 - u0 + 1] = places[k][
            :, v0 : v1 + 1, u0 : u1 + 1
        ].float()
        out["scale"][k] = best / FULL
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("fields", type=Path)
    parser.add_argument("name")
    parser.add_argument("out", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--bands", type=int, default=6)
    parser.add_argument(
        "--size", type=float, default=72.0, help="side of the field, arcsec"
    )
    parser.add_argument(
        "--files",
        type=Path,
        default=None,
        help="read the exposures from here, and keep them",
    )
    options = parser.parse_args()
    torch.set_num_threads(options.threads)
    field = next(
        f for f in json.loads(options.fields.read_text()) if f["name"] == options.name
    )
    options.scratch.mkdir(parents=True, exist_ok=True)
    options.out.mkdir(parents=True, exist_ok=True)
    start, bands, report = time.time(), {}, {}
    for name in choose(field["bands"], options.bands):
        try:
            bands[name] = one_band(name, field, options)
            report[name] = bands[name].report
        except (ValueError, RuntimeError, OSError) as error:
            report[name] = {"failed": str(error)}
        print(field["name"], name, json.dumps(report[name]), flush=True)
    if not bands:
        raise SystemExit("no filter could be prepared")
    # one frame for all filters: that of the long-wave filter with the most light. Each of the others is put on the one
    # nearest in wavelength that is already there, because the sky changes least between the two
    first = min(bands, key=lambda b: (not is_long(b), -FILTERS[b][1]))
    turns, packed = {first: torch.zeros(3, 2, dtype=torch.float64)}, {}

    def apart(a: str, b: str) -> float:
        return abs(math.log(FILTERS[a][0] / FILTERS[b][0]))

    for name in sorted(bands, key=lambda b: apart(b, first)):
        if name != first:
            near = min(turns, key=lambda b: apart(b, name))
            try:
                turn, frame = between(bands[near].sky, bands[name].sky, options.size)
            except ValueError as error:
                report[name]["failed"] = str(error)
                print(field["name"], name, "on", near, "failed:", error, flush=True)
                continue
            turns[name], report[name]["frame"] = (
                turn + turns[near],
                {"on": near} | frame,
            )
            print(field["name"], name, report[name]["frame"], flush=True)
        packed[name] = pack(bands[name], turns[name], options.size)
    about = {
        k: field[k]
        for k in ("name", "kind", "test", "target", "ra", "dec", "programs", "detector")
    }
    part, whole = (options.out / f"{field['name']}{end}" for end in (".part", ".pt"))
    torch.save({"about": about, "size": options.size, "bands": packed}, part)
    (options.out / f"{field['name']}.json").write_text(
        json.dumps(about | {"report": report}, indent=1)
    )
    part.rename(whole)
    print(
        field["name"],
        "done in",
        round(time.time() - start),
        "s,",
        round(whole.stat().st_size / 1e6),
        "MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
