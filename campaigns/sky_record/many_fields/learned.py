"""The learned rule as a prior of ``torchsky.experimental.record``, and the last solve about its sky."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from filters import FILTERS
from one_rule import FWHM, Bands, OneRule
from torch import Tensor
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


def load(path: Path, device: str = "cpu") -> OneRule:
    """The rule that ``train.py`` wrote: the running mean of its weights."""
    saved = torch.load(path, map_location=device, weights_only=True)
    net = OneRule(saved["width"]).to(device)
    net.load_state_dict(saved["mean"])
    return net.eval().requires_grad_(False)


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
        bands = record.bands
        order = sorted(range(len(bands)), key=lambda b: FILTERS[bands[b]][0])
        cell = _cell(record.target)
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
                for b, name in enumerate(bands)
            ]
        )

        def column(values: Iterable[float] | Tensor) -> Tensor:
            values = torch.as_tensor(values, dtype=torch.float64, device=data.device)
            return values[order][None].to(data.dtype)

        about = Bands(
            wave=column([FILTERS[b][0] for b in bands]),
            width=column([FILTERS[b][1] for b in bands]),
            fwhm=column(fwhm * cell),
            cell=column([cell] * len(bands)),
            unit=column(unit),
            light=column([self.light[b] for b in bands]) * column(unit),
        )
        rows, columns = data.shape[-2:]
        whole = 2 ** (LEVELS - 1)
        room = 0, -columns % whole, 0, -rows % whole
        scale = unit.to(data.dtype)[:, None, None]
        maps = (F.pad(m[order], room)[None] for m in (data * scale, weight * scale**2))
        with torch.no_grad():
            sky, variance, _ = self.net(*maps, about, LEVELS)
        back = torch.argsort(torch.tensor(order, device=data.device))
        sky, variance = (m[0, back, :rows, :columns] for m in (sky, variance))
        mean = torch.zeros_like(record.data)
        mean[:, 0] = sky * scale
        return mean, variance * scale**2


def _cell(target: Target) -> float:
    """Side of a cell, arcsec."""
    x = torch.tensor([0.0, 1.0], dtype=torch.float64) + target.shape[1] / 2
    ra, dec = target.wcs.pixel_to_world(x, torch.full_like(x, target.shape[0] / 2))
    across = float(ra.diff()) * math.cos(math.radians(float(dec[0])))
    return math.hypot(across, float(dec.diff())) * 3600


def lit(e: Exposure, light: float, sky: Sky) -> Exposure:
    """The exposure with the photon noise of ``sky`` in its variance."""
    bright = torch.nan_to_num(predict(sky, e)).clamp(min=0)
    return replace(e, variance=e.variance * (1 + light * bright))


def solve(exposures: Iterable[Exposure], sky: Sky, passes: int = 2) -> Sky:
    """The last solve, with the blur: the exposures decide wherever the rule is unsure.

    The rule's sky may be wrong by its stated error and by 3% of its light."""
    exposures = list(exposures)
    prior = replace(sky, variance=sky.variance + (0.03 * sky.mean[:, 0]) ** 2)
    new = prior
    for _ in range(passes):
        record = gather(exposures, sky.target, sky=new)
        new = infer(record, Around(prior, start=new, iterations=20))
    return new
