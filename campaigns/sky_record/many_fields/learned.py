"""The learned rule as a prior of ``torchsky.experimental.record``, and all the steps from exposures to one sky.

1. The exposures are gathered into a record.
2. The rule turns the record into a sky with a variance (``Learned``), which becomes the blur of one sharp image
   (``complete``).
3. The last solve compares this sky with the exposures through their true blur (``solve``).
4. A small network says how much of that last step to take, and how large the error of the result is (``Sure``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from filters import FILTERS
from one_rule import ABOUT, FWHM, Bands, OneRule
from torch import Tensor, nn
from torch.nn import functional as F
from torchsky.experimental.record import (
    Around,
    Exposure,
    Record,
    Sky,
    gather,
    infer,
    predict,
)
from torchsky.map import Target

LEVELS = 7
NUMBERS = 10  # that describe the last solve in a cell


def load(path: Path, device: str = "cpu") -> OneRule:
    """The rule that ``train.py`` wrote: the running mean of its weights."""
    saved = torch.load(path, map_location=device, weights_only=True)
    net = OneRule(saved["width"]).to(device)
    net.load_state_dict(saved["mean"])
    return net.eval().requires_grad_(False)


def load_sure(path: Path, device: str = "cpu") -> Sure:
    """The network that ``sure.py`` wrote."""
    saved = torch.load(path, map_location=device, weights_only=True)
    net = Sure(saved["hidden"]).to(device)
    net.load_state_dict(saved["net"])
    return net.eval().requires_grad_(False)


def cell_of(target: Target) -> float:
    """Side of a cell, arcsec."""
    x = torch.tensor([0.0, 1.0], dtype=torch.float64) + target.shape[1] / 2
    ra, dec = target.wcs.pixel_to_world(x, torch.full_like(x, target.shape[0] / 2))
    across = float(ra.diff()) * math.cos(math.radians(float(dec[0])))
    return math.hypot(across, float(dec.diff())) * 3600


@dataclass(frozen=True)
class Seen:
    """What the rule makes of a record, per band of the record. Maps are ``(B, H, W)`` in the unit of the data."""

    sky: Tensor
    variance: Tensor
    unit: Tensor  # (B,) noise of the record over one blur
    hidden: Tensor  # (B, C, H, W), the last hidden layer
    about: Tensor  # (B, 6), what the rule is told of a band


@dataclass(frozen=True, eq=False)
class Learned:
    """What the rule makes of a record: the blurred sky of every band, and its variance.

    Args:
        net: the rule.
        light: per band, the variance that a unit of light adds to a value, over the variance of a blank one. The
            exposures of the record must have the variance of blank values.
        unit: per band without a value in the record, the noise that one exposure would have over one blur.
    """

    net: OneRule
    light: Mapping[str, float]
    unit: Mapping[str, float]

    def __call__(self, record: Record) -> tuple[Tensor, Tensor]:
        sky = complete(self.look(record), record)
        return sky.mean, sky.variance

    @torch.no_grad()
    def look(self, record: Record) -> Seen:
        names, device = record.bands, record.data.device
        order = sorted(range(len(names)), key=lambda b: FILTERS[names[b]][0])
        cell = cell_of(record.target)
        kernel = record.kernel[:, 0].double()
        area = kernel.sum((-1, -2)) ** 2 / (kernel**2).sum((-1, -2))  # cells
        fwhm = (area / (4 * math.pi)).sqrt() * FWHM  # cells
        data, weight = record.data[:, 0], record.weight[:, 0, 0]
        seen = (weight > 0).sum((-1, -2))
        depth = weight.sum((-1, -2)).double() / seen.clamp(min=1)
        unit = torch.stack(
            [
                1 / (depth[b] * fwhm[b] ** 2).sqrt()
                if int(seen[b])
                else fwhm.new_tensor(self.unit[name])
                for b, name in enumerate(names)
            ]
        )

        def column(values: Sequence[float] | Tensor) -> Tensor:
            values = torch.as_tensor(values, dtype=torch.float64, device=device)
            return values[order][None].to(data.dtype)

        bands = Bands(
            wave=column([FILTERS[b][0] for b in names]),
            width=column([FILTERS[b][1] for b in names]),
            fwhm=column(fwhm * cell),
            cell=column([cell] * len(names)),
            unit=column(unit),
            light=column([self.light[b] for b in names]) * column(unit),
        )
        rows, columns = data.shape[-2:]
        whole = 2 ** (LEVELS - 1)
        room = 0, -columns % whole, 0, -rows % whole
        unit = unit.to(data.dtype)
        scale = unit[:, None, None]
        d, w = (F.pad(m[order], room)[None] for m in (data * scale, weight * scale**2))
        sky, hidden, about, found = self.net.trunk(d, w, bands, LEVELS)
        variance = self.net._error(sky, found[-1][2], w.clamp(min=0), hidden, about)
        back = torch.argsort(torch.tensor(order, device=device))
        cut = slice(0, rows), slice(0, columns)
        return Seen(
            sky[0, back][:, *cut] * scale,
            variance[0, back][:, *cut] * scale**2,
            unit,
            hidden[back][:, :, *cut],
            about[back, :, 0, 0],
        )


def wrong(sky: Sky) -> Tensor:
    """By how much the last solve may correct the rule's sky, as a variance: its stated error, and 3% of its light."""
    return sky.variance + (0.03 * sky.mean[:, 0]) ** 2


def complete(seen: Seen, record: Record) -> Sky:
    """The rule's sky as the blur of one sharp image, as close to it as its error asks for.

    The rule tells one map per band: the sky through the mean blur. The blur of a single exposure differs from that by a
    few percent, many times the noise at a bright star. The image gives the maps of these differences too."""
    mean = torch.zeros_like(record.data)
    mean[:, 0] = seen.sky
    told = Sky(record.target, record.bands, mean, seen.variance, record.kernel)
    data, weight = torch.zeros_like(record.data), torch.zeros_like(record.weight)
    weight[:, 0, 0] = 1 / wrong(told)
    data[:, 0] = weight[:, 0, 0] * seen.sky
    nothing = replace(
        told, mean=torch.zeros_like(mean), variance=seen.sky**2 + seen.variance
    )
    sky = infer(
        replace(record, data=data, weight=weight), Around(nothing, iterations=80)
    )
    return replace(sky, variance=seen.variance)


def lit(e: Exposure, light: float, sky: Sky) -> Exposure:
    """The exposure with the photon noise of ``sky`` in its variance."""
    bright = torch.nan_to_num(predict(sky, e)).clamp(min=0)
    return replace(e, variance=e.variance * (1 + light * bright))


def solve(
    exposures: Sequence[Exposure], sky: Sky, passes: int = 2
) -> tuple[Sky, Record]:
    """The last solve, with the blur: the exposures decide wherever the rule is unsure. Also returns their record.

    The rule has already read these exposures, so faint light gets some of their noise back: ``Sure`` says how much of
    this step to take."""
    prior = replace(sky, variance=wrong(sky))
    new = prior
    for _ in range(passes):
        record = gather(exposures, sky.target, sky=new)
        new = infer(record, Around(prior, start=new, iterations=20))
    return new, record


class Sure(nn.Module):
    """What to make of the last solve in every cell: the share of its step to take, and the variance of the result."""

    def __init__(self, hidden: int, width: int = 48) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(NUMBERS + hidden + ABOUT, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, 2),
        )
        nn.init.zeros_(self.net[4].weight)
        # it starts near the rule's sky, with the variance of the formula
        self.net[4].bias.data = torch.tensor([-2.0, 0.0])

    def forward(self, x: Tensor, least: Tensor) -> tuple[Tensor, Tensor]:
        """The shares ``(N,)``, 0 to 1, and the variances ``(N,)`` for the rows ``x`` of ``evidence``. ``least`` is the
        variance that the solve leaves by formula."""
        share, more = self.net(x).unbind(1)
        return torch.sigmoid(share), least * torch.exp(5 * torch.tanh(more / 5))


def evidence(
    seen: Seen, first: Sky, final: Sky, record: Record, b: int, cells: Tensor
) -> tuple[Tensor, Tensor]:
    """What ``Sure`` is told of the flat ``cells`` of band ``b``, and the variance by formula, in units of the noise."""
    unit, k2 = seen.unit[b], record.kernel[b, 0] ** 2
    z, s = final.mean[b, 0] / unit, first.mean[b, 0] / unit
    v, left = first.variance[b] / unit**2, final.variance[b] / unit**2
    w = record.weight[b, 0, 0].clamp(min=0) * unit**2
    half = k2.shape[-1] // 2
    size = [n + 2 * half for n in w.shape]
    wide = torch.fft.rfft2(w, s=size) * torch.fft.rfft2(k2 / k2.sum(), s=size)
    over = torch.fft.irfft2(wide, s=size)[half:-half, half:-half].clamp(min=0)
    mean, square = (F.avg_pool2d(m[None, None], 3, 1, 1)[0, 0] for m in (z, z**2))
    z, s, v, left, w, over, rough = (
        m.flatten()[cells] for m in (z, s, v, left, w, over, (square - mean**2))
    )
    left, v = left.clamp(min=1e-7), v.clamp(min=1e-7)
    w, over = w + 0.02, over + 0.02
    least = left + (0.005 * z) ** 2
    numbers = [
        torch.asinh(z * over.sqrt()),
        torch.asinh(z),
        torch.log(left * over) / 3,
        torch.log(over) / 2,
        torch.log(w / over) / 2,
        torch.log(left) / 3,
        torch.log1p((0.005 * z) ** 2 / left) / 2,
        torch.log(v / left) / 2,
        torch.asinh((z - s) / least.sqrt()),
        torch.log1p(rough.clamp(min=0) / least) / 3,
    ]
    hidden = seen.hidden[b].flatten(1)[:, cells].T.float()
    about = seen.about[b].expand(len(z), -1)
    return torch.cat([torch.stack(numbers, 1), hidden, about], 1), least


def finish(
    exposures: Sequence[Exposure],
    blurs: Sequence[Exposure],
    target: Target,
    rule: Learned,
    sure: Sure | None = None,
) -> tuple[Sky, Sky, Record, Seen]:
    """From exposures to one sky: the rule's sky, the final one, the record of the last solve and what the rule saw.

    ``blurs`` are exposures without a value, whose blur the sky shall hold. Without ``sure`` the final sky is the last
    solve itself, with the variance that it leaves by formula."""
    record = gather([*exposures, *blurs], target)
    seen = rule.look(record)
    first = complete(seen, record)
    bright = [lit(e, rule.light[e.band], first) for e in exposures]
    final, record = solve([*bright, *blurs], first)
    if sure is not None:
        share, variance = (torch.empty_like(final.variance) for _ in range(2))
        every = torch.arange(variance[0].numel(), device=variance.device)
        for b in range(len(final.bands)):
            for cells in every.split(1 << 20):
                x, least = evidence(seen, first, final, record, b, cells)
                with torch.no_grad():
                    take, v = sure(x, least)
                share[b].view(-1)[cells] = take
                variance[b].view(-1)[cells] = v * seen.unit[b] ** 2
        mean = torch.lerp(first.mean, final.mean, share[:, None])
        final = replace(final, mean=mean, variance=variance)
    return first, final, record, seen
