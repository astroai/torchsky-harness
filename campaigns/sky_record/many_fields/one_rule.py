"""One learned rule for every place, scale, filter and telescope, trained on many fields.

The record's maps are summed four by four into a tree. From the coarsest level to the finest, the rule reads what the
data of a level add to the sky found so far, and predicts two Gaussian priors for the next one,

    s = m + U z + e,    z ~ N(0, 1) shared by all bands,    e ~ N(0, diag(L)),

one for a quiet sky and one for a cell with something in it. The record updates both exactly, and the data of all bands
decide between them: the odds that the rule expects, times the odds that the data give. So most of the sky can stay calm
and a faint star still passes. A cell also knows whether the coarser one was quiet.

After each update a band hears what the others say of it. The log of the brightness walks at random along the log of the
wavelength; each other band is first blurred to the width of this one, if it is sharper; and the best guess of the walk
is averaged with the band's own estimate, by their variances. A band that no exposure covers takes the guess.

A walk is wrong for an emission line, or for a star among dust. So every band keeps its colour, the log of its light over
the guess of the walk, from level to level: what the data of coarser cells made of it is where the finer ones start.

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
INPUTS, OUTPUTS = 10, 12  # maps that the layers of a level read and write, per band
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


def short(device: torch.device) -> torch.dtype:
    """Half precision where the device is quick at it, else single: most processors only imitate it."""
    quick = device.type != "cpu" or torch.cpu.get_capabilities().get("amx_bf16")
    return torch.bfloat16 if quick else torch.float32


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
        told, sure = y.unbind(2), known.split(1, 1)  # by the band that speaks
        info = vector = empty.expand(-1, bands - 1, -1, -1)
        heard = [(empty, empty)]
        for s in range(
            bands - 1
        ):  # the targets that are left are s + 1, ..., bands - 1
            info = info + sure[s]
            vector = vector + sure[s] * told[s][:, s + 1 :]
            loss = 1 + info * step[:, s, None, None, None]
            info, vector = info / loss, vector / loss
            heard.append((info[:, :1], vector[:, :1]))
            info, vector = info[:, 1:], vector[:, 1:]
        return torch.cat([h[0] for h in heard], 1), torch.cat([h[1] for h in heard], 1)

    left = pass_along(y, known, step)
    right = (h.flip(1) for h in pass_along(y.flip(1, 2), known.flip(1), step.flip(1)))
    info, vector = (a + b for a, b in zip(left, right, strict=True))
    return vector / info.clamp(min=1e-8), info


def update(
    shift: Tensor,
    spread: Tensor,
    loadings: tuple[Tensor, Tensor],
    r: Tensor,
    w: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """What the data of a level say of ``s = shift + spread (l1 z1 + l2 z2 + e)``, for all bands at once.

    ``r`` is the sum of ``s`` and noise of variance ``1 / w``, times ``w``. ``z1`` and ``z2`` are shared by the bands, ``e``
    is not; all are standard normal. Returns the mean of ``s``, its variance, and ``(N, 1, H, W)`` the log of the
    probability of the data, without the terms that no prior changes."""
    own, (u1, u2) = spread**2, (m * spread for m in loadings)
    shrink = 1 / (1 + w * own)
    g, y = w * shrink, r - w * shift
    # the second loading less what it shares with the first: sums of squares only, exact at any brightness
    a1 = 1 + (g * u1**2).sum(1, True)
    common = (g * u1 * u2).sum(1, True) / a1
    u2 = u2 - common * u1
    a2 = 1 + common**2 + (g * u2**2).sum(1, True)
    t1, t2 = ((u * shrink * y).sum(1, True) for u in (u1, u2))
    shared = u1 * t1 / a1 + u2 * t2 / a2
    mean = shift + shared + own * shrink * (y - w * shared)
    variance = own * shrink + shrink**2 * (u1**2 / a1 + u2**2 / a2)
    fit = own * shrink * y * y + (2 * r - w * shift) * shift - torch.log1p(w * own)
    both = t1**2 / a1 + t2**2 / a2 - torch.log(a1) - torch.log(a2)
    return mean, variance, (fit.sum(1, True) + both) / 2


class OneRule(nn.Module):
    """The learned prior. ``forward`` takes the data and weight maps ``(N, B, H, W)`` of a record, in units of each band."""

    def __init__(self, width: int = 32, floor: float = 0.05) -> None:
        super().__init__()
        c = self.width = width
        self.floor = floor
        self.inp = nn.Conv2d(INPUTS + c, c, 3, padding=1)
        self.mid = nn.Conv2d(c, c, 3, padding=1)
        self.mid2 = nn.Conv2d(c, c, 3, padding=1)
        self.film = small_net(
            ABOUT, 6 * c
        )  # the instrument scales and shifts the features of the three layers
        self.val, self.gate = nn.Conv2d(c, c, 1), nn.Conv2d(c, c, 1)
        self.msg = nn.Conv2d(c, c, 1, bias=False)
        # of a quiet sky: two loadings, log scale and shift; change of the colour and how free it is; the first four again
        # for a sky that is not quiet; the log odds of that, and how much the data count in them
        self.out = nn.Conv2d(c, OUTPUTS, 1)
        nn.init.zeros_(self.msg.weight)
        nn.init.normal_(self.out.weight, std=0.01)
        nn.init.zeros_(self.out.bias)
        with torch.no_grad():
            self.out.bias[[0, 6]] = 0.5  # start with one factor common to all bands
            self.out.bias[10] = -4.0
        self.pair = small_net(
            2 * ABOUT, 1
        )  # how much one band's structure sets the prior scale of another
        r2 = torch.tensor([[i * i + j * j for j in range(-3, 4)] for i in range(-3, 4)])
        radii = torch.unique(r2)
        self.register_buffer("ring", torch.searchsorted(radii, r2), persistent=False)
        self.rings = len(radii)
        self.one = small_net(
            ABOUT, 5 + self.rings
        )  # scale of a band's own light, floor, scatter of its colour, its change per level, last filter
        self.rate = nn.Parameter(
            torch.zeros(())
        )  # log variance of the walk per unit of log wavelength
        self.stay = nn.Parameter(
            torch.tensor(3.0)
        )  # log odds that a cell gains if the coarser one is not quiet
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
        scatter, drift = (
            (0.02 * torch.exp(2 * one[..., k])).view(n, b, 1, 1) for k in (3, 4)
        )
        step = torch.exp(self.rate) * torch.log(bands.wave).diff(dim=1).abs().clamp(
            min=1e-3
        )
        _, info = walk(one.new_zeros(n, b, b, 1, 1), 1 / scatter, step)
        return {
            "about": about.view(n * b, ABOUT, 1, 1),
            "film": self.film(about).view(n * b, 3, 2, self.width, 1, 1),
            "mix": eye * torch.tanh(one[..., :1]) + (1 - eye) * other,
            "own": torch.exp(-1.2 + one[..., 1]).view(n, b, 1, 1),
            "floor": self.floor * torch.exp(one[..., 2]).view(n, b, 1, 1),
            "scatter": scatter,
            "drift": drift,
            "far": 1 / info.clamp(min=1e-6),  # variance of the guess if none had noise
            "last": one[..., 5:][..., self.ring].view(n * b, 1, 7, 7),
            "unit": log_unit.view(n, b, 1, 1),
            "light": bands.light.view(n, b, 1, 1),
            "step": step,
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
        colour: tuple[Tensor, Tensor, Tensor] | None,
        parent: Tensor,
    ):
        n, b, rows, columns = sky.shape
        # the photons of the light found so far are noise too; a cell that gives nothing but interpolation gives nothing
        real = (w > 0) / (1 + c["light"] * sky.detach().clamp(min=0))
        d, w = d * real, w * real
        wp = w + 0.02
        root = wp.sqrt()
        r = d - w * sky
        innovation, weight = r / root, around(wp)
        # how far the light of this level may be from what the coarser ones say: a little where the sky is quiet; where it
        # is not, as far as the data are from it beyond their noise, here and in the other bands, or a part of the light
        excess = ((around(r * r / wp) - 1) / weight).clamp(min=0) + (
            c["own"] * sky.detach()
        ) ** 2
        coupling = torch.exp(2 * c["mix"].clamp(max=4))
        quiet = c["floor"].expand_as(sky)
        loud = (
            torch.einsum("nbc,nchw->nbhw", coupling, excess.detach()) + quiet**2
        ).sqrt()
        x = torch.stack(
            [
                torch.asinh(innovation),
                torch.log(wp),
                torch.asinh(sky * root),
                torch.asinh(sky),
                torch.log(quiet * root),
                torch.full_like(sky, 0.3 * level),
                torch.log1p(colour[2]) if colour else torch.zeros_like(sky),
                torch.log(loud / quiet),
                (innovation**2 / 8).clamp(max=4),
                parent.expand_as(sky),
            ],
            2,
        ).view(n * b, INPUTS, rows, columns)
        kind = h.dtype
        film = c["film"].to(kind)  # else the layers go to single precision and back
        with torch.autocast(sky.device.type, dtype=kind, enabled=kind != sky.dtype):
            z = self.inp(torch.cat([x.to(kind), h], 1))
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
        o = o.float().view(n, b, OUTPUTS, rows, columns).unbind(2)
        calm, active = (
            update(
                torch.tanh(shift) * scale,  # one scale at most, without data
                torch.exp(2.5 * torch.tanh(wide / 2.5)) * scale,
                (2 * torch.tanh(first), 2 * torch.tanh(second)),
                r,
                w,
            )
            for (first, second, wide, shift), scale in ((o[:4], quiet), (o[6:10], loud))
        )
        # which of the two it is: by the coarser cell, by what the layers see around it, and by the data of all bands
        trust = torch.exp(1.5 * torch.tanh(o[11].mean(1, True)))
        odds = self.stay * parent + o[10].mean(1, True)
        p = torch.sigmoid(odds + trust * (active[2] - calm[2]))
        sky = sky + calm[0] + p * (active[0] - calm[0])
        variance = (
            calm[1]
            + p * (active[1] - calm[1])
            + p * (1 - p) * (active[0] - calm[0]) ** 2
        )
        if b > 1:
            sky, variance, colour = self._hear(
                sky, variance, o[4], o[5], c["spread"] / 4**level, c, colour
            )
        return sky, z, variance, colour, p

    def _hear(
        self,
        sky: Tensor,
        variance: Tensor,
        change: Tensor,
        free: Tensor,
        spread: Tensor,
        c: dict[str, Tensor],
        colour: tuple[Tensor, Tensor, Tensor] | None,
    ):
        """Average each band with what the walk along the wavelength makes of the others, in its own colour.

        The colour is the log of a band's light over the guess of the walk: its mean, its variance, and the square of the
        last miss in units of its expected error. The coarser level leaves it here; the data of this one correct it."""
        bright = (
            sky + (sky**2 + 4 * variance).sqrt()
        ) / 2  # the sky where it is well above its error, else the error
        bright = bright.clamp(min=1e-4)
        y = torch.log(widen(bright, spread).clamp(min=1e-5)) + c["unit"][:, None]
        guess, info = walk(y, 1 / (variance / bright**2 + c["scatter"]), c["step"])
        guess, far = guess - c["unit"], 1 / info.clamp(min=1e-6)
        free = torch.exp(1.0 + 3 * torch.tanh(free / 3))
        if colour is None:
            mean, loose = 0.0, (far + c["scatter"]) * free
        else:
            noise = (far - c["far"]).clamp(min=0)
            mean, loose = colour[0], colour[1] + (c["drift"] + noise) * free
        mean = mean + torch.tanh(change)
        told = torch.exp((guess + mean).clamp(-12, 12))
        # a colour can miss a share of the light: of what the others tell, or of what the band itself has seen beyond its
        # noise, which no other band may have
        light = told**2 + (sky.detach() ** 2 - variance.detach()).clamp(min=0)
        gain = variance / (variance + (light * loose).clamp(min=1e-12))
        # what this level's data say of the colour: nothing where the band is not seen
        seen = (sky**2 - variance).clamp(min=0) / variance
        miss, trust = torch.log(bright) - guess - mean, seen / (1 + loose * seen)
        colour = (
            mean + loose * trust * miss,
            loose * (1 - loose * trust),
            around(miss**2 * trust).detach(),
        )
        return sky + gain * (told - sky), variance * (1 - 0.999 * gain), colour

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
            n * b,
            self.width,
            rows,
            columns,
            dtype=short(data.device),
            device=data.device,
        )
        found, colour, loud = [], None, torch.zeros_like(sky[:, :1])
        for level in range(levels - 1, -1, -1):
            if level < levels - 1:
                sky, h, loud = up(sky), up(h), up(loud)
                colour = colour and tuple(up(m) for m in colour)
            sky, h, variance, colour, loud = self._step(
                sky, h, d[level], w[level], level, c, colour, loud
            )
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
