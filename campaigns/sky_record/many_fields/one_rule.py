"""One learned rule for every place, scale, filter and telescope, trained on many fields.

The record's maps are summed four by four into a tree. From the coarsest level to the finest, the rule reads what the
data of a level add to the sky found so far, and predicts a Gaussian prior for the next one,

    s = m + U z + e,    z ~ N(0, 1) shared by all bands,    e ~ N(0, diag(L)),

which the record then updates exactly. After each update a band also hears what the others say of it. The log of the
brightness walks at random along the log of the wavelength; each other band is first blurred to the width of this one,
if it is sharper; and the best guess of the walk is averaged with the band's own estimate, by their variances. A band
that no exposure covers takes the guess.

The weights are the same for every band and place. What tells bands apart is a short description of the instrument. A
band alone is a special case of the network.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

ABOUT = 6  # numbers that describe a band
FWHM = math.sqrt(8 * math.log(2))
ROOM = 16  # cells of margin around a map that is blurred


@dataclass(frozen=True)
class Bands:
    """What the rule is told of the bands of a record, each ``(N, B)``, in order of wavelength."""

    wave: Tensor  # pivot wavelength, micron
    width: Tensor  # width of the filter, micron
    fwhm: Tensor  # full width at half maximum of the blur, arcsec
    cell: Tensor  # side of a cell, arcsec
    unit: Tensor  # the unit of the maps, MJy/sr: about the noise of the record over one blur
    light: Tensor  # variance that a unit of light adds to a value, over the variance of a blank one

    def describe(self) -> Tensor:
        return torch.stack(
            [
                torch.log(self.wave / 2.0),
                torch.log(self.width / self.wave / 0.1) / 1.5,
                torch.log(self.fwhm / self.cell / 4.0) / 0.5,
                torch.log(self.fwhm / 0.1) / 0.7,
                torch.log(self.unit / 0.01) / 1.5,
                torch.log(self.light + 1e-3) / 1.5 + 2.0,
            ],
            -1,
        )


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


def widen(maps: Tensor, spread: Tensor) -> Tensor:
    """Every map ``(N, S, H, W)`` blurred for every target, ``(N, T, S, H, W)``.

    ``spread`` ``(N, T, S)`` is the variance of the blur per axis, in cells. The blur is the discrete Gaussian: its
    variance is exact however narrow it is."""
    if float(spread.max()) < 0.02:
        return maps[:, None].expand(-1, spread.shape[1], -1, -1, -1)
    rows, columns = maps.shape[-2:]
    room = min(ROOM, rows, columns)
    wide = F.pad(maps, [room] * 4, mode="replicate")
    size = wide.shape[-2:]
    y = torch.cos(2 * math.pi * torch.fft.fftfreq(size[0], device=maps.device)) - 1
    x = torch.cos(2 * math.pi * torch.fft.rfftfreq(size[1], device=maps.device)) - 1
    gain = torch.exp(spread[..., None, None] * (y[:, None] + x))
    out = torch.fft.irfft2(torch.fft.rfft2(wide)[:, None] * gain, s=size)
    return out[..., room : room + rows, room : room + columns]


def walk(y: Tensor, known: Tensor, step: Tensor) -> tuple[Tensor, Tensor]:
    """What the other bands say of each band, if its value walks at random from one band to the next.

    ``y`` ``(N, B, B, H, W)`` holds, for every target, the values of all bands, in order of wavelength; ``known``
    ``(N, B, H, W)`` their inverse variances; ``step`` ``(N, B - 1)`` the variance of the walk between neighbours.
    Returns the best guess of each target from the others and its inverse variance, both ``(N, B, H, W)``."""
    bands = known.shape[1]
    empty = torch.zeros_like(known[:, :1])

    def pass_along(y: Tensor, known: Tensor, step: Tensor) -> tuple[Tensor, Tensor]:
        """From the first band to the last; every target hears the bands before it."""
        info = vector = empty.expand(-1, bands - 1, -1, -1)
        heard = [(empty, empty)]
        for s in range(
            bands - 1
        ):  # the targets that are left are s + 1, ..., bands - 1
            info = info + known[:, s : s + 1]
            vector = vector + known[:, s : s + 1] * y[:, s + 1 :, s]
            loss = 1 + info * step[:, s, None, None, None]
            info, vector = info / loss, vector / loss
            heard.append((info[:, :1], vector[:, :1]))
            info, vector = info[:, 1:], vector[:, 1:]
        return torch.cat([h[0] for h in heard], 1), torch.cat([h[1] for h in heard], 1)

    left = pass_along(y, known, step)
    right = (h.flip(1) for h in pass_along(y.flip(1, 2), known.flip(1), step.flip(1)))
    info, vector = (a + b for a, b in zip(left, right, strict=True))
    return vector / info.clamp(min=1e-8), info


class OneRule(nn.Module):
    """The learned prior. ``forward`` takes the data and weight maps ``(N, B, H, W)`` of a record, in units of each band."""

    def __init__(self, width: int = 32, floor: float = 0.05) -> None:
        super().__init__()
        c = self.width = width
        self.floor = floor
        self.inp = nn.Conv2d(6 + c, c, 3, padding=1)
        self.mid = nn.Conv2d(c, c, 3, padding=1)
        self.mid2 = nn.Conv2d(c, c, 3, padding=1)
        self.film = small_net(
            ABOUT, 6 * c
        )  # the instrument scales and shifts the features of the three layers
        self.val, self.gate = nn.Conv2d(c, c, 1), nn.Conv2d(c, c, 1)
        self.msg = nn.Conv2d(c, c, 1, bias=False)
        self.out = nn.Conv2d(
            c, 6, 1
        )  # two loadings, log scale, mean shift; colour shift and distrust of the walk
        nn.init.zeros_(self.msg.weight)
        nn.init.normal_(self.out.weight, std=0.01)
        nn.init.zeros_(self.out.bias)
        with torch.no_grad():
            self.out.bias[0] = 0.5  # start with one factor common to all bands
        self.pair = small_net(
            2 * ABOUT, 1
        )  # how much one band's structure sets the prior scale of another
        r2 = torch.tensor([[i * i + j * j for j in range(-3, 4)] for i in range(-3, 4)])
        radii = torch.unique(r2)
        self.register_buffer("ring", torch.searchsorted(radii, r2), persistent=False)
        self.rings = len(radii)
        self.one = small_net(
            ABOUT, 4 + self.rings
        )  # scale of a band's own light, floor, scatter of its colour, last filter
        self.rate = nn.Parameter(
            torch.zeros(())
        )  # log variance of the walk per unit of log wavelength
        # the stated error: a correction, per cell, of the variance that the last update leaves
        self.err = nn.Sequential(
            nn.Conv2d(c + 6 + ABOUT, c, 1),
            nn.GELU(),
            nn.Conv2d(c, c, 1),
            nn.GELU(),
            nn.Conv2d(c, 1, 1),
        )
        nn.init.zeros_(self.err[4].weight)
        nn.init.zeros_(self.err[4].bias)

    def _bands(self, bands: Bands) -> dict[str, Tensor]:
        about, log_unit = bands.describe(), torch.log(bands.unit)
        n, b, _ = about.shape
        one, eye = self.one(about), torch.eye(b, device=about.device)
        both = torch.cat(
            [about[:, :, None].expand(n, b, b, -1), about[:, None].expand(n, b, b, -1)],
            -1,
        )
        other = (
            -1.5 + self.pair(both)[..., 0] + log_unit[:, None] - log_unit[:, :, None]
        )
        sigma2 = (bands.fwhm / FWHM / bands.cell) ** 2
        return {
            "about": about.view(n * b, ABOUT, 1, 1),
            "film": self.film(about).view(n * b, 3, 2, self.width, 1, 1),
            "mix": eye * (0.5 + one[..., :1]) + (1 - eye) * other,
            "own": torch.exp(-1.2 + one[..., 1]).view(n, b, 1, 1),
            "floor": self.floor * torch.exp(one[..., 2]).view(n, b, 1, 1),
            "scatter": (0.02 * torch.exp(2 * one[..., 3])).view(n, b, 1, 1),
            "last": one[..., 4:][..., self.ring].view(n * b, 1, 7, 7),
            "unit": log_unit.view(n, b, 1, 1),
            "light": bands.light.view(n, b, 1, 1),
            "step": torch.exp(self.rate)
            * torch.log(bands.wave).diff(dim=1).abs().clamp(min=1e-3),
            "spread": (sigma2[:, :, None] - sigma2[:, None]).clamp(
                min=0
            ),  # by which each source is too sharp
        }

    def _step(
        self,
        sky: Tensor,
        h: Tensor,
        d: Tensor,
        w: Tensor,
        level: int,
        c: dict[str, Tensor],
    ):
        n, b, rows, columns = sky.shape
        # the photons of the light found so far are noise too; a cell that gives nothing but interpolation gives nothing
        real = (w > 0) / (1 + c["light"] * sky.detach().clamp(min=0))
        d, w = d * real, w * real
        wp = w + 0.02
        root = wp.sqrt()
        r = d - w * sky
        innovation, weight = r / root, around(wp)
        # prior scale: structure in excess of the noise, here and in the other bands
        excess = ((around(r * r / wp) - 1) / weight).clamp(min=0) + (
            c["own"] * sky.detach()
        ) ** 2
        coupling = torch.exp(2 * c["mix"].clamp(max=4))
        scale = (
            torch.einsum("nbc,nchw->nbhw", coupling, excess.detach()) + c["floor"] ** 2
        ).sqrt()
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
        film = c["film"].to(
            torch.bfloat16
        )  # else the layers go to single precision and back
        with torch.autocast(sky.device.type, dtype=torch.bfloat16):
            z = self.inp(torch.cat([x.to(torch.bfloat16), h], 1))
            z = F.gelu(z * (1 + film[:, 0, 0]) + film[:, 0, 1])
            z = z + F.gelu(self.mid(z) * (1 + film[:, 1, 0]) + film[:, 1, 1])
            q = z
            if b > 1:
                there = (w / (w + 0.05)).view(n * b, 1, rows, columns).to(z.dtype)
                gate = torch.sigmoid(self.gate(z)) * there
                value = (gate * self.val(z)).view(n, b, -1, rows, columns)
                gate = gate.view(n, b, -1, rows, columns)
                pooled = (value.sum(1, True) - value) / (0.1 + gate.sum(1, True) - gate)
                q = z + self.msg(pooled.view(n * b, -1, rows, columns))
            z = z + F.gelu(self.mid2(q) * (1 + film[:, 2, 0]) + film[:, 2, 1])
            o = self.out(z)
        o = o.float().view(n, b, 6, rows, columns)
        spread = torch.exp(2.5 * torch.tanh(o[:, :, 2] / 2.5)) * scale
        mean = (
            sky + torch.tanh(o[:, :, 3]) * scale
        )  # where no data can correct it, at most one scale per level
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
        variance = (
            own * shrink
            + shrink**2 * (a22 * u1 * u1 - 2 * a12 * u1 * u2 + a11 * u2 * u2) / det
        )
        if b > 1:
            sky, variance = self._hear(
                sky, variance, o[:, :, 4], o[:, :, 5], c["spread"] / 4**level, c
            )
        return sky, z, variance

    def _hear(
        self,
        sky: Tensor,
        variance: Tensor,
        shift: Tensor,
        distrust: Tensor,
        spread: Tensor,
        c: dict[str, Tensor],
    ):
        """Average each band with what the walk along the wavelength makes of the others."""
        bright = (
            sky + (sky**2 + 4 * variance).sqrt()
        ) / 2  # the sky where it is well above its error, else the error
        bright = bright.clamp(min=1e-4)
        y = torch.log(widen(bright, spread).clamp(min=1e-5)) + c["unit"][:, None]
        guess, info = walk(y, 1 / (variance / bright**2 + c["scatter"]), c["step"])
        guess = torch.exp((guess - c["unit"]).clamp(-12, 12) + torch.tanh(shift))
        # the walk is of the logarithm, so what it can miss is a share of the light: of what the others say, or of what
        # the band itself has seen beyond its noise, which no other band may have
        light = guess**2 + (sky.detach() ** 2 - variance.detach()).clamp(min=0)
        doubt = (
            light
            * (1 / info.clamp(min=1e-6) + c["scatter"])
            * torch.exp(1.0 + 3 * torch.tanh(distrust / 3))
        )
        gain = torch.where(
            info > 1e-6, variance / (variance + doubt.clamp(min=1e-12)), 0.0
        )
        return sky + gain * (guess - sky), variance * (1 - 0.999 * gain)

    def forward(self, data: Tensor, weight: Tensor, bands: Bands, levels: int = 7):
        """The blurred sky at the finest level, its variance over one value, and ``(level, mean, variance)`` for every
        level, coarsest first."""
        sky, h, about, found = self.trunk(data, weight, bands, levels)
        stated = self._error(sky, found[-1][2], weight.clamp(min=0), h, about)
        return sky, stated, found

    def trunk(self, data: Tensor, weight: Tensor, bands: Bands, levels: int = 7):
        """The sky, the last hidden layer ``(N * B, C, H, W)``, the description of the bands, and all levels."""
        c = self._bands(bands)
        d, w = [data], [weight]
        for _ in range(levels - 1):
            d.append(down(d[-1]))
            w.append(down(w[-1]))
        n, b, rows, columns = d[-1].shape
        sky = torch.zeros_like(d[-1])
        h = torch.zeros(
            n * b, self.width, rows, columns, dtype=torch.bfloat16, device=data.device
        )
        found = []
        for level in range(levels - 1, -1, -1):
            if level < levels - 1:
                sky, h = up(sky), up(h)
            sky, h, variance = self._step(sky, h, d[level], w[level], level, c)
            found.append((level, sky, variance))
        rows, columns = sky.shape[-2:]
        last = F.conv2d(
            sky.reshape(1, n * b, rows, columns), c["last"], padding=3, groups=n * b
        )
        return sky + last.view_as(sky), h, c["about"], found

    def _error(
        self, sky: Tensor, variance: Tensor, w: Tensor, h: Tensor, about: Tensor
    ) -> Tensor:
        """The variance of the sky over one value. It learns from the sky and does not change it."""
        sky, variance, h = sky.detach(), variance.detach().clamp(min=1e-7), h.detach()
        n, b, rows, columns = sky.shape
        wp = w + 0.02
        base = variance + (0.03 * sky) ** 2
        x = torch.stack(
            [
                torch.asinh(sky * wp.sqrt()),
                torch.asinh(sky),
                torch.log(variance * wp) / 3,
                torch.log(wp) / 2,
                torch.log(variance) / 3,
                torch.log1p((0.03 * sky) ** 2 / variance) / 2,
            ],
            2,
        ).view(n * b, 6, rows, columns)
        r = self.err(
            torch.cat([h.float(), x, about.detach().expand(-1, -1, rows, columns)], 1)
        ).view(n, b, rows, columns)
        return base * torch.exp(4 * torch.tanh(r / 4))
