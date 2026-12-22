"""One learned rule that turns a record into a sky, with the same weights for every place, scale, band and telescope.

The record's maps are summed four by four into a tree.  From the coarsest level to the finest, the rule reads what the
data of a level add to the sky found so far and predicts a Gaussian prior for the next one,

    s = m + U z + e,    z ~ N(0, 1) shared by all bands,    e ~ N(0, diag(L)),

and the record then updates that prior exactly.  The update costs O(bands) per cell, and gives a variance.

A band is described by three numbers (wavelength, sharpness, noise), not by weights of its own.  Bands talk through the
shared z and through a pooled message that starts at zero and vanishes when a band is alone.  So one band alone is a
special case of the same network, and a further telescope can only add to it.

:class:`Learned` makes the trained rule a prior of the small API, so that a sky is two lines:

    first = infer(gather(exposures, grid, order=2), Learned(rule, bands))
    sky = infer(gather(exposures, grid, sky=first), Around(first))

The first line reads the coarse structure of the record cell by cell.  The second is one exact solve with the blur, about
that sky and with its variance: it matters for bright, compact sources.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Band:
    """What the rule knows of an instrument: pivot wavelength (micron), image width (arcsec), blank noise (MJy/sr)."""

    wavelength: float
    fwhm: float
    noise: float


def describe(bands: list[Band]) -> tuple[Tensor, Tensor]:
    """The three numbers per band on a comparable scale, and the log noise that converts between the bands' units."""
    rows = [
        [math.log(b.wavelength / 2.2) / 0.5, math.log(b.fwhm / 0.12) / 0.2, math.log(b.noise / 0.01) / 0.7]
        for b in bands
    ]
    return torch.tensor(rows), torch.tensor([math.log(b.noise) for b in bands])


def down(x: Tensor) -> Tensor:
    """Sum the four children of each cell."""
    return F.avg_pool2d(x, 2) * 4


def up(x: Tensor) -> Tensor:
    return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)


def around(x: Tensor) -> Tensor:
    """Mean over a cell and its eight neighbours."""
    return F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1)


def small_net(inputs: int, outputs: int) -> nn.Sequential:
    """Two layers whose output starts at zero."""
    net = nn.Sequential(nn.Linear(inputs, 32), nn.Tanh(), nn.Linear(32, outputs))
    nn.init.zeros_(net[2].weight)
    nn.init.zeros_(net[2].bias)
    return net


class Rule(nn.Module):
    """The learned prior.  ``forward`` takes data and weight maps [N, B, H, W] in units of each band's blank noise."""

    def __init__(self, width: int = 32, floor: float = 0.05) -> None:
        super().__init__()
        c = self.width = width
        self.floor = floor
        self.inp = nn.Conv2d(6 + c, c, 3, padding=1)
        self.mid = nn.Conv2d(c, c, 3, padding=1)
        self.mid2 = nn.Conv2d(c, c, 3, padding=1)
        self.film = small_net(3, 6 * c)  # the instrument scales and shifts the features of the three layers
        self.val, self.gate = nn.Conv2d(c, c, 1), nn.Conv2d(c, c, 1)
        self.msg = nn.Conv2d(c, c, 1, bias=False)
        self.out = nn.Conv2d(c, 4, 1)  # two loadings, log scale, mean shift
        nn.init.zeros_(self.msg.weight)
        nn.init.normal_(self.out.weight, std=0.01)
        nn.init.zeros_(self.out.bias)
        with torch.no_grad():
            self.out.bias[0] = 0.5  # start with one factor common to all bands
        self.pair = small_net(6, 1)  # how much one band's structure sets the prior scale of another
        self.one = small_net(3, 13)  # scale of a band's own brightness, floor, last filter
        r2 = torch.tensor([[i * i + j * j for j in range(-3, 4)] for i in range(-3, 4)])
        radii = torch.unique(r2)
        self.register_buffer("ring", torch.searchsorted(radii, r2), persistent=False)
        self.rings = len(radii)

    def _bands(self, about: Tensor, log_noise: Tensor) -> dict[str, Tensor]:
        n = len(about)
        one, eye = self.one(about), torch.eye(n)
        both = torch.cat([about[:, None].expand(n, n, -1), about[None].expand(n, n, -1)], -1)
        units = log_noise[None] - log_noise[:, None]
        other = -1.5 + self.pair(both)[..., 0] + units
        return {
            "film": self.film(about).view(n, 3, 2, self.width, 1, 1),
            "mix": eye * (0.5 + one[:, :1]) + (1 - eye) * other,
            "own": torch.exp(-1.2 + one[:, 1]).view(1, n, 1, 1),
            "floor": self.floor * torch.exp(one[:, 2]).view(1, n, 1, 1),
            "last": one[:, 3 : 3 + self.rings][:, self.ring].view(n, 1, 7, 7),
        }

    def _step(self, sky: Tensor, h: Tensor, d: Tensor, w: Tensor, level: int, c: dict[str, Tensor]):
        n, b, rows, columns = sky.shape
        wp = w + 0.02
        root = wp.sqrt()
        r = d - w * sky
        innovation, weight = r / root, around(wp)
        # prior scale: structure in excess of the noise, here and in the other bands
        excess = ((around(r * r / wp) - 1) / weight).clamp(min=0) + (c["own"] * sky.detach()) ** 2
        coupling = torch.exp(2 * c["mix"].clamp(max=4))
        scale = (torch.einsum("bc,nchw->nbhw", coupling, excess.detach()) + c["floor"] ** 2).sqrt()
        x = torch.stack(
            [
                torch.asinh(innovation),
                torch.log(wp),
                torch.asinh(sky * root),
                torch.asinh(sky),
                torch.log(scale * root),
                torch.full_like(sky, 0.3 * level),
            ],
            2,
        ).view(n * b, 6, rows, columns)
        film = c["film"].repeat(n, 1, 1, 1, 1, 1)
        with torch.autocast(sky.device.type, dtype=torch.bfloat16):
            z = self.inp(torch.cat([x.to(torch.bfloat16), h], 1))
            z = F.gelu(z * (1 + film[:, 0, 0]) + film[:, 0, 1])
            z = z + F.gelu(self.mid(z) * (1 + film[:, 1, 0]) + film[:, 1, 1])
            q = z
            if b > 1:
                gate = torch.sigmoid(self.gate(z)) * (w / (w + 0.05)).view(n * b, 1, rows, columns)
                value = (gate * self.val(z)).view(n, b, -1, rows, columns)
                gate = gate.view(n, b, -1, rows, columns)
                pooled = (value.sum(1, True) - value) / (0.1 + gate.sum(1, True) - gate)
                q = z + self.msg(pooled.view(n * b, -1, rows, columns))
            z = z + F.gelu(self.mid2(q) * (1 + film[:, 2, 0]) + film[:, 2, 1])
            o = self.out(z)
        o = o.float().view(n, b, 4, rows, columns)
        spread = torch.exp(2.5 * torch.tanh(o[:, :, 2] / 2.5)) * scale
        mean = sky + torch.tanh(o[:, :, 3]) * scale  # where no data can correct it, at most one scale per level
        own = spread**2
        u1, u2 = (2 * torch.tanh(o[:, :, i]) * spread for i in (0, 1))
        # exact update of s = mean + u1 z1 + u2 z2 + e with the data (d, w) of this level
        shrink = 1 / (1 + w * own)
        g, y = w * shrink, d - w * mean
        a11 = 1 + (u1 * g * u1).sum(1, True)
        a12 = (u1 * g * u2).sum(1, True)
        a22 = 1 + (u2 * g * u2).sum(1, True)
        det = a11 * a22 - a12 * a12
        t1, t2 = (u1 * shrink * y).sum(1, True), (u2 * shrink * y).sum(1, True)
        shared = (u1 * (a22 * t1 - a12 * t2) + u2 * (a11 * t2 - a12 * t1)) / det
        sky = mean + shared + own * shrink * (y - w * shared)
        variance = own * shrink + shrink**2 * (a22 * u1 * u1 - 2 * a12 * u1 * u2 + a11 * u2 * u2) / det
        return sky, z, variance

    def forward(self, data: Tensor, weight: Tensor, about: Tensor, log_noise: Tensor, levels: int = 7):
        """The sky at the finest level, and (level, mean, variance) for every level, coarsest first."""
        c = self._bands(about, log_noise)
        d, w = [data], [weight]
        for _ in range(levels - 1):
            d.append(down(d[-1]))
            w.append(down(w[-1]))
        n, b, rows, columns = d[-1].shape
        sky = torch.zeros_like(d[-1])
        h = torch.zeros(n * b, self.width, rows, columns, dtype=torch.bfloat16, device=data.device)
        found = []
        for level in range(levels - 1, -1, -1):
            if level < levels - 1:
                sky, h = up(sky), up(h)
            sky, h, variance = self._step(sky, h, d[level], w[level], level, c)
            found.append((level, sky, variance))
        return sky + F.conv2d(sky, c["last"], padding=3, groups=b), found


MODEL_ERROR = 0.03  # fractional error that the training loss adds to the variance the rule predicts


@dataclass(frozen=True)
class Learned:
    """The trained rule as a prior for ``infer``: a record deposited with ``order=2`` in, a sky and its variance out."""

    rule: Rule
    bands: dict[str, Band]
    levels: int = 7

    def __call__(self, record) -> tuple[Tensor, Tensor]:
        known = [self.bands[b] for b in record.bands]
        about, log_noise = describe(known)
        noise = torch.exp(log_noise).view(-1, 1, 1)
        rows, columns = record.data.shape[-2:]
        size = 2 ** (self.levels - 1)
        pad = (0, -columns % size, 0, -rows % size)
        data, weight = F.pad(record.data[:, 0] * noise, pad), F.pad(record.weight[:, 0, 0] * noise**2, pad)
        with torch.no_grad():
            sky, found = self.rule(data[None], weight[None], about, log_noise, self.levels)
        mean = sky[0, :, :rows, :columns] * noise
        variance = found[-1][2][0, :, :rows, :columns] * noise**2 + (MODEL_ERROR * mean) ** 2
        return mean[:, None], variance
