"""A small workflow API for images of the sky, taken from data = noise(instrument(sky)).

Nouns: :class:`Exposure` (what was measured, where, and how it was blurred), :class:`Record` (all that a set of
exposures says about the sky) and :class:`Sky`.  Verbs: :func:`predict` (sky to exposure), :func:`gather` (exposures to
record), :func:`infer` (record to sky), :func:`calibrate` (exposures and sky to instrument), and the reads of a record:
``coadd``, ``detect``, ``measure`` and ``residual``.

Why a record of a few maps is enough.  Write the data as d_i = sum_q c_qi S_q(x_i) + noise of inverse variance w_i, with
S_q = K_q * s the sky blurred by mode q of the response, x_i the position of value i and c_qi known numbers.  Then

    chi2(s) = const - 2 sum_q <D_q, S_q> + sum_qp <W_qp, S_q S_p>
    D_q  = sum_i w_i c_qi d_i delta(y - x_i)
    W_qp = sum_i w_i c_qi c_pi delta(y - x_i)

A telescope passes no spatial frequency above f_c = D / lambda.  Only frequencies of D_q up to f_c and of W_qp up to 2 f_c
touch chi2, so both can be stored on a regular grid.  This holds for any number of exposures and for any dither, rotation,
distortion, mask, weight and undersampling.  It needs noise that is independent between pixels.

The same algebra covers more than the blur.  Coefficients (1, cos 2 psi, sin 2 psi) give the I, Q, U maps of a polarised
survey, and (1, t, t^2) give variability and motion.

This is a prototype for a design proposal, not a torchsky API.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import torch
from torch import Tensor
from torch.nn import functional as F
from torchsky.wcs import WCS

# --------------------------------------------------------------------------- grid helpers


def _lagrange(t: Tensor, order: int) -> Tensor:
    """Weights of the ``order`` nodes around a position with fractional part ``t``."""
    nodes = range(1 - order // 2, order // 2 + 1)
    out = []
    for j in nodes:
        p = torch.ones_like(t)
        for k in nodes:
            if k != j:
                p = p * (t - k) / (j - k)
        out.append(p)
    return torch.stack(out, -1)


def _split(x: Tensor, y: Tensor, order: int, shape: tuple[int, int]):
    x0, y0 = torch.floor(x), torch.floor(y)
    wx, wy = _lagrange((x - x0).float(), order), _lagrange((y - y0).float(), order)
    x0, y0 = x0.long() - (order // 2 - 1), y0.long() - (order // 2 - 1)
    inside = (x0 >= 0) & (y0 >= 0) & (x0 + order <= shape[1]) & (y0 + order <= shape[0])
    return x0, y0, wx, wy, inside


def deposit(x: Tensor, y: Tensor, values: Sequence[Tensor], shape: tuple[int, int], order: int = 4) -> list[Tensor]:
    """Add ``values`` at grid positions (x, y) to a grid: the adjoint of :func:`interpolate`."""
    x0, y0, wx, wy, ok = _split(x, y, order, shape)
    x0, y0, wx, wy = x0[ok], y0[ok], wx[ok], wy[ok]
    vals = [v[ok] for v in values]
    out = [torch.zeros(shape[0] * shape[1], dtype=v.dtype) for v in vals]
    for i in range(order):
        for j in range(order):
            index, c = (y0 + i) * shape[1] + x0 + j, wy[:, i] * wx[:, j]
            for o, v in zip(out, vals, strict=True):
                o.index_add_(0, index, c * v)
    return [o.view(shape) for o in out]


def interpolate(image: Tensor, x: Tensor, y: Tensor, order: int = 6) -> Tensor:
    """Read ``image[..., H, W]`` at grid positions (x, y); zero outside the grid."""
    shape = (int(image.shape[-2]), int(image.shape[-1]))
    x0, y0, wx, wy, ok = _split(x.reshape(-1), y.reshape(-1), order, shape)
    x0, y0 = x0.clamp(0, shape[1] - order), y0.clamp(0, shape[0] - order)
    flat = image.reshape(-1, shape[0] * shape[1])
    out = torch.zeros(flat.shape[0], x0.numel(), dtype=image.dtype)
    for i in range(order):
        for j in range(order):
            out += flat[:, (y0 + i) * shape[1] + x0 + j] * (wy[:, i] * wx[:, j])
    return (out * ok).reshape(*image.shape[:-2], *x.shape)


def convolve(image: Tensor, kernel: Tensor, adjoint: bool = False) -> Tensor:
    """Convolve with a centred odd kernel, zero outside; ``adjoint`` gives the correlation."""
    h, w = image.shape[-2:]
    k = kernel.shape[-1] // 2
    size = (h + 2 * k, w + 2 * k)
    f = torch.fft.rfft2(kernel, s=size)
    if adjoint:
        padded = F.pad(image, (k, k, k, k))
        return torch.fft.irfft2(torch.fft.rfft2(padded, s=size) * f.conj(), s=size)[..., :h, :w]
    return torch.fft.irfft2(torch.fft.rfft2(image, s=size) * f, s=size)[..., k : k + h, k : k + w]


# --------------------------------------------------------------------------- nouns


@dataclass(frozen=True)
class Grid:
    """A tangent-plane grid: FITS-style header cards and a shape."""

    header: dict
    shape: tuple[int, int]
    pitch_arcsec: float

    @classmethod
    def tan(
        cls,
        ra_deg: float,
        dec_deg: float,
        pitch_arcsec: float,
        shape: tuple[int, int],
        angle_deg: float = 0.0,
        flip: float = 1.0,
    ) -> Grid:
        """A grid centred on one direction; ``flip`` = -1 gives the usual sky with east to the left."""
        c, s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
        p = pitch_arcsec / 3600
        header = {
            "NAXIS": 2,
            "NAXIS1": shape[1],
            "NAXIS2": shape[0],
            "CTYPE1": "RA---TAN",
            "CTYPE2": "DEC--TAN",
            "CRVAL1": ra_deg,
            "CRVAL2": dec_deg,
            "CRPIX1": (shape[1] + 1) / 2,
            "CRPIX2": (shape[0] + 1) / 2,
            "CD1_1": c * p,
            "CD1_2": -s * p * flip,
            "CD2_1": s * p,
            "CD2_2": c * p * flip,
        }
        return cls(header, shape, pitch_arcsec)

    @classmethod
    def like(cls, wcs: WCS, ra_deg: float, dec_deg: float, pitch_arcsec: float, shape: tuple[int, int]) -> Grid:
        """A tangent grid centred on one direction and turned like the pixels of ``wcs`` there."""
        flat = cls.tan(ra_deg, dec_deg, pitch_arcsec, shape)
        u, v = wcs.world_to_pixel(*(torch.tensor([a], dtype=torch.float64) for a in (ra_deg, dec_deg)))
        step = torch.tensor([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]]).double()
        x, y = flat.pixel(*wcs.pixel_to_world(u + step[:, 0], v + step[:, 1]))
        ax, ay = float(x[1] - x[0]), float(y[1] - y[0])
        cross = ax * float(y[2] - y[0]) - ay * float(x[2] - x[0])
        angle = math.degrees(math.atan2(ay, ax))
        return cls.tan(ra_deg, dec_deg, pitch_arcsec, shape, angle, math.copysign(1.0, cross))

    def pixel(self, ra_deg: Tensor, dec_deg: Tensor) -> tuple[Tensor, Tensor]:
        return WCS(self.header).world_to_pixel(ra_deg, dec_deg)

    def world(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        return WCS(self.header).pixel_to_world(x, y)


@dataclass(frozen=True)
class Response:
    """The blur of an instrument, pixel included, as a few kernels on the record's grid.

    ``kernel`` is [Q, k, k]; mode 0 sums to one for a source of unit flux.  ``weights`` gives the coefficients
    [..., Q] at detector pixels (x, y), so a blur that changes over the field needs no new class."""

    kernel: Tensor
    weights: Callable[[Tensor, Tensor], Tensor] | None = None


@dataclass(frozen=True)
class Exposure:
    """Calibrated values, their variance, where they point and how they were blurred.

    ``mask`` is True for the values to keep."""

    data: Tensor
    variance: Tensor
    wcs: WCS | dict
    response: Response
    band: str
    mask: Tensor | None = None
    time_mjd: float = 0.0

    @property
    def keep(self) -> Tensor:
        ok = torch.isfinite(self.data) & torch.isfinite(self.variance) & (self.variance > 0)
        return ok if self.mask is None else ok & self.mask

    def on(self, grid: Grid, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        """Grid positions of detector pixels (x, y)."""
        wcs = self.wcs if isinstance(self.wcs, WCS) else WCS(dict(self.wcs))
        return grid.pixel(*wcs.pixel_to_world(x.double(), y.double()))

    def coefficients(self, x: Tensor, y: Tensor) -> Tensor:
        if self.response.weights is None:
            return torch.ones(*x.shape, 1)
        return self.response.weights(x, y)


@dataclass(frozen=True)
class Sky:
    """The sky as each band's telescope passes it, before pixels sample it: ``mean`` [B, Q, H, W]."""

    grid: Grid
    bands: tuple[str, ...]
    mean: Tensor
    variance: Tensor | None = None  # [B, H, W], of mode 0

    def __getitem__(self, band: str) -> Tensor:
        return self.mean[self.bands.index(band)]


@dataclass(frozen=True)
class Fluxes:
    """Point-source fluxes in the data's unit times arcsec^2.

    ``error`` is marginal: it includes the other sources and the background solved with each one.  ``covariance`` is a
    sparse [N, N] matrix that holds every pair solved together."""

    flux: Tensor
    error: Tensor
    covariance: Tensor
    ra_deg: Tensor
    dec_deg: Tensor


@dataclass(frozen=True)
class Record:
    """What a set of exposures says about the sky, per band.  Records on one grid add and subtract."""

    grid: Grid
    bands: tuple[str, ...]
    data: Tensor  # [B, Q, H, W]
    weight: Tensor  # [B, Q, Q, H, W]
    kernel: Tensor  # [B, Q, k, k]
    count: tuple[int, ...] = ()

    def _with(self, other: Record, sign: int) -> Record:
        if self.bands != other.bands or self.grid != other.grid:
            raise ValueError("records add on the same grid and bands")
        return replace(
            self,
            data=self.data + sign * other.data,
            weight=self.weight + sign * other.weight,
            count=tuple(a + sign * b for a, b in zip(self.count, other.count, strict=True)),
        )

    def __add__(self, other: Record) -> Record:
        return self._with(other, 1)

    def __sub__(self, other: Record) -> Record:
        return self._with(other, -1)

    def __getitem__(self, band: str) -> tuple[Tensor, Tensor, Tensor]:
        """Data map, weight map and kernel of mode 0."""
        b = self.bands.index(band)
        return self.data[b, 0], self.weight[b, 0, 0], self.kernel[b, 0]

    def chi2(self, sky: Sky) -> Tensor:
        """chi^2 of all the exposures at ``sky``, up to a constant that does not depend on the sky."""
        s = sky.mean
        return torch.einsum("bqpyx,bqyx,bpyx->", self.weight, s, s) - 2 * (self.data * s).sum()

    def residual(self, sky: Sky) -> Record:
        """The record of what ``sky`` leaves unexplained: a difference image for every exposure at once."""
        return replace(self, data=self.data - torch.einsum("bqpyx,bpyx->bqyx", self.weight, sky.mean))

    def coadd(self, band: str, fwhm_arcsec: float) -> tuple[Tensor, Tensor]:
        """Weighted mean image smoothed by ``fwhm_arcsec`` on top of the instrument's blur, and its variance."""
        d, w, _ = self[band]
        s = fwhm_arcsec / self.grid.pitch_arcsec
        o = torch.arange(-int(1.5 * s) - 1, int(1.5 * s) + 2, dtype=d.dtype)
        g = torch.exp(-4 * math.log(2) * (o / s) ** 2)
        g2 = (g / g.sum())[:, None] * (g / g.sum())
        n = convolve(w, g2).clamp(min=1e-3 * float(w.mean()))
        return convolve(d, g2) / n, convolve(w, g2 * g2) / n**2

    def detect(self, band: str, snr: float) -> dict[str, Tensor]:
        """Peaks of the matched filter above ``snr``: optimal for an isolated point source in all exposures together."""
        d, w, k = self[band]
        b = convolve(d, k, adjoint=True)
        a = convolve(w, k * k, adjoint=True).clamp(min=1e-3 * float(w.mean()) * float((k * k).sum()))
        s = b / a.sqrt()
        peak = (s == F.max_pool2d(s[None, None], 5, 1, 2)[0, 0]) & (s > snr)
        y, x = torch.nonzero(peak, as_tuple=True)
        ra, dec = self.grid.world(x.double(), y.double())
        return {"ra_deg": ra, "dec_deg": dec, "flux": (b / a)[y, x] * self.grid.pitch_arcsec**2, "snr": s[y, x]}

    def measure(
        self,
        band: str,
        ra_deg: Tensor,
        dec_deg: Tensor,
        sky: Sky | None = None,
        background: bool = True,
        radius_arcsec: float = 0.4,
        tile_arcsec: float = 4.0,
    ) -> Fluxes:
        """Joint fluxes of point sources at given positions, all blends solved together.

        The field is cut into tiles.  Each tile is solved with every source within two ``radius_arcsec`` of it, and
        keeps the sources inside it.  With ``background`` a tile fits one level.  With ``sky``, a model of everything
        that is not in the list, the fluxes are measured on what the model leaves; an error of the model is then
        corrected by the data to first order."""
        d, w, k = self[band]
        if sky is not None:
            d = d - w * sky[band][0]
        x, y = self.grid.pixel(ra_deg, dec_deg)
        n, half = x.numel(), k.shape[-1] // 2
        r, t = (
            min(math.ceil(radius_arcsec / self.grid.pitch_arcsec), half - 3),
            max(1, round(tile_arcsec / self.grid.pitch_arcsec)),
        )
        o = torch.arange(-r, r + 1)
        oy, ox = (v.reshape(-1) for v in torch.meshgrid(o, o, indexing="ij"))
        cx, cy = x.round().long(), y.round().long()
        gx, gy = cx[:, None] + ox, cy[:, None] + oy
        inside = (gx >= 0) & (gy >= 0) & (gx < d.shape[1]) & (gy < d.shape[0])
        flux, error = torch.zeros(n, dtype=torch.float64), torch.full((n,), float("inf"), dtype=torch.float64)
        pairs, values = [], []
        order = torch.argsort(cx)
        for ty in range(int(cy.min()) // t, int(cy.max()) // t + 1):
            row = order[((cy >= ty * t - 2 * r) & (cy < (ty + 1) * t + 2 * r))[order]]
            xs = cx[row]
            for tx in range(int(cx.min()) // t, int(cx.max()) // t + 1):
                lo, hi = torch.searchsorted(xs, torch.tensor([tx * t - 2 * r, (tx + 1) * t + 2 * r])).tolist()
                j = row[lo:hi]
                own = (cx[j] >= tx * t) & (cx[j] < (tx + 1) * t) & (cy[j] >= ty * t) & (cy[j] < (ty + 1) * t)
                if not bool(own.any()):
                    continue
                x0, x1 = max(0, tx * t - 3 * r), min(d.shape[1], (tx + 1) * t + 3 * r + 1)
                y0, y1 = max(0, ty * t - 3 * r), min(d.shape[0], (ty + 1) * t + 3 * r + 1)
                read = interpolate(k, half + gx[j] - x[j, None], half + gy[j] - y[j, None], 6).double() * inside[j]
                node = (gy[j].clamp(y0, y1 - 1) - y0) * (x1 - x0) + gx[j].clamp(x0, x1 - 1) - x0
                a = torch.zeros(j.numel() + int(background), (y1 - y0) * (x1 - x0), dtype=torch.float64)
                a[: j.numel()].scatter_add_(1, node, read)
                wt, dt = (m[y0:y1, x0:x1].double().reshape(-1) for m in (w, d))
                if background:
                    a[-1] = (a[:-1] > 0).any(0).double()
                normal = (a * wt) @ a.T
                scale = normal.diagonal().clamp(min=1e-30).rsqrt()
                covariance = torch.linalg.pinv(normal * scale[:, None] * scale, hermitian=True) * scale[:, None] * scale
                solution = covariance @ (a @ dt)
                q = torch.nonzero(own)[:, 0]
                flux[j[q]], error[j[q]] = solution[q], covariance.diagonal()[q].clamp(min=0).sqrt()
                m = j.numel()
                pairs.append(torch.stack([j[q].repeat_interleave(m), j.repeat(q.numel())]))
                values.append(covariance[q, :m].reshape(-1))
        area = self.grid.pitch_arcsec**2
        covariance = torch.sparse_coo_tensor(
            torch.cat(pairs, 1), torch.cat(values) * area**2, (n, n), check_invariants=False
        )
        return Fluxes(flux * area, error * area, covariance, ra_deg, dec_deg)


# --------------------------------------------------------------------------- verbs


def predict(sky: Sky, exposure: Exposure) -> Tensor:
    """What ``exposure`` would record of ``sky``, without noise, on its own pixels."""
    h, w = exposure.data.shape
    v, u = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    x, y = exposure.on(sky.grid, u.reshape(-1), v.reshape(-1))
    s = interpolate(sky[exposure.band], x, y).reshape(-1, h, w)
    return (s * exposure.coefficients(u, v).movedim(-1, 0)).sum(0)


def gather(exposures: Sequence[Exposure], grid: Grid, sky: Sky | None = None, order: int = 4) -> Record:
    """Everything the exposures say about the sky, on ``grid``.

    With ``sky``, a current estimate, the residuals are deposited instead of the values.  The record means the same,
    and the interpolation error of the grid then acts only on the difference from that sky, so it is second order."""
    bands = tuple(dict.fromkeys(e.band for e in exposures))
    kernel = torch.stack([next(e.response.kernel for e in exposures if e.band == b) for b in bands])
    modes = kernel.shape[1]
    data = torch.zeros(len(bands), modes, *grid.shape)
    weight = torch.zeros(len(bands), modes, modes, *grid.shape)
    count = [0] * len(bands)
    pairs = [(q, p) for q in range(modes) for p in range(q, modes)]
    for e in exposures:
        b = bands.index(e.band)
        count[b] += 1
        keep = e.keep
        v, u = torch.nonzero(keep, as_tuple=True)
        x, y = e.on(grid, u, v)
        iv, d, c = 1 / e.variance[keep], e.data[keep], e.coefficients(u, v)
        if sky is not None:
            d = d - (interpolate(sky[e.band], x, y) * c.T).sum(0)
        maps = deposit(
            x,
            y,
            [iv * d * c[:, q] for q in range(modes)] + [iv * c[:, q] * c[:, p] for q, p in pairs],
            grid.shape,
            order,
        )
        for q in range(modes):
            data[b, q] += maps[q]
        for (q, p), m in zip(pairs, maps[modes:], strict=True):
            weight[b, q, p] += m
            if p != q:
                weight[b, p, q] += m
    if sky is not None:
        mean = torch.stack([sky[b] for b in bands])
        data = data + torch.einsum("bqpyx,bpyx->bqyx", weight, mean)
    return Record(grid, bands, data, weight, kernel, tuple(count))


Prior = Callable[[Record], tuple[Tensor, Tensor | None]]


def infer(record: Record, prior: Prior) -> Sky:
    """The sky given a record.  ``prior`` turns a record into a mean [B, Q, H, W] and a variance [B, H, W] or None."""
    mean, variance = prior(record)
    return Sky(record.grid, record.bands, mean, variance)


@dataclass(frozen=True)
class Positive:
    """The classic prior: the best nonnegative image behind the blur, by an accelerated projected gradient."""

    iterations: int = 40

    def __call__(self, record: Record) -> tuple[Tensor, None]:
        d, w, k = record.data, record.weight, record.kernel
        if k.shape[1] != 1:
            raise ValueError("this prior takes a response with one mode")
        d, w, k = d[:, 0], w[:, 0, 0], k[:, 0]
        # the step bounds the largest curvature: a map of K^T W K 1 is an upper bound for a nonnegative kernel
        bound = convolve(convolve(torch.ones_like(w), k.abs()) * w, k.abs(), adjoint=True).clamp(min=1e-12)
        bound = bound.amax((-1, -2), keepdim=True)
        x = z = torch.zeros_like(d)
        a = 1.0
        for _ in range(self.iterations):
            new = (z - convolve(w * convolve(z, k) - d, k, adjoint=True) / bound).clamp(min=0)
            b = (1 + math.sqrt(1 + 4 * a * a)) / 2
            x, z, a = new, new + (a - 1) / b * (new - x), b
        return convolve(x, k)[:, None], None


@dataclass(frozen=True)
class Around:
    """The prior of a sky already in hand: a learned one, last year's, or a coadd, with its variance.

    The new sky is ``sky + K * delta``, with K the blur and delta independent Gaussians whose variance gives ``sky.variance``
    after the blur.  Its posterior mean is one linear system in the record's sums, solved here by conjugate gradients.  So
    the data speak where the starting sky is unsure, and leave it alone where it is sure or where no pixel reaches.

    Gather the record about the best sky so far: the solve is then exact but for the change it makes.  A second pass
    removes most of what is left: ``infer(gather(exposures, grid, sky=new), Around(sky, start=new))``."""

    sky: Sky
    start: Sky | None = None  # the sky the record was gathered about, when that is not ``sky``
    iterations: int = 40

    def __call__(self, record: Record) -> tuple[Tensor, None]:
        k = record.kernel
        if k.shape[1] != 1 or self.sky.variance is None:
            raise ValueError("this prior takes a response with one mode and a sky with a variance")
        w, k, mean = record.weight[:, 0, 0], k[:, 0], self.sky.mean[:, 0]
        here = mean if self.start is None else self.start.mean[:, 0]
        # A deposit of order 4 has negative lobes that can win in a cell at the edge of a hole.  The slope at ``here`` is
        # exact all the same.  The curvature takes the smallest map that is never negative and bounds the true one.
        positive = w.clamp(min=0)
        slope = record.data[:, 0] - w * here + positive * (here - mean)
        # a cell that no pixel reaches, such as a saturated core, gets no correction of its own
        v = torch.where(w == 0, 0.0, self.sky.variance / (k**2).sum((-1, -2), keepdim=True)).clamp(min=1e-20)
        # scaled by the diagonal of the system, so that one very bright star does not set the pace for the whole map
        scale = (v / (1 + v * convolve(positive, k * k, adjoint=True).clamp(min=0))).sqrt()
        own = scale**2 / v

        def back(z: Tensor) -> Tensor:
            return scale * convolve(z, k, adjoint=True)

        r = back(slope)
        x, p, size = torch.zeros_like(r), r, (r * r).sum((-1, -2), keepdim=True)
        for _ in range(self.iterations):
            q = own * p + back(positive * convolve(scale * p, k))
            a = size / (p * q).sum((-1, -2), keepdim=True).clamp(min=1e-30)
            x, r = x + a * p, r - a * q
            new = (r * r).sum((-1, -2), keepdim=True)
            p, size = r + new / size.clamp(min=1e-30) * p, new
        return (mean + convolve(scale * x, k))[:, None], None


def coarse_shift(exposure: Exposure, sky: Sky, reach_arcsec: float) -> tuple[float, float]:
    """The shift in whole cells, up to ``reach_arcsec``, at which ``sky`` fits one exposure best.

    The exposure's own record gives chi2 at every shift from two correlations: sum w S(x + t)^2 - 2 sum d S(x + t)."""
    s = sky[exposure.band][0]
    d, w, _ = gather([exposure], sky.grid, order=2)[exposure.band]
    m = math.ceil(reach_arcsec / sky.grid.pitch_arcsec)
    size = (s.shape[0] + m, s.shape[1] + m)
    fs, fs2, fd, fw = (torch.fft.rfft2(v, s=size) for v in (s, s * s, d, w))
    chi2 = torch.roll(torch.fft.irfft2(fw.conj() * fs2 - 2 * fd.conj() * fs, s=size), (m, m), (0, 1))
    best = int(chi2[: 2 * m + 1, : 2 * m + 1].argmin())
    return float(best % (2 * m + 1) - m), float(best // (2 * m + 1) - m)


def calibrate(
    exposures: Sequence[Exposure], sky: Sky, clip: float = 4.0, reach_arcsec: float = 1.0
) -> tuple[list[Exposure], dict[str, Tensor]]:
    """Solve each exposure's pointing, gain and background against ``sky`` and return corrected exposures.

    Four numbers per exposure, by Gauss-Newton steps with a Huber weight at ``clip`` sigma, until a step is below a tenth
    of its own error.  The steps start from the best of all shifts up to ``reach_arcsec``, because two visits of a
    telescope can disagree by many pixels.  The table holds the shifts along the grid (arcsec), the gain, the background
    and their errors."""
    out, rows, errors = [], [], []
    for e in exposures:
        keep = e.keep
        v, u = torch.nonzero(keep, as_tuple=True)
        x, y = e.on(sky.grid, u, v)
        c, d, iv = e.coefficients(u, v).T, e.data[keep].double(), 1 / e.variance[keep].double()
        s = sky[e.band]

        def read(dx: float, dy: float, x=x, y=y, c=c, s=s) -> Tensor:
            return (interpolate(s, x + dx, y + dy) * c).sum(0).double()

        first = coarse_shift(e, sky, reach_arcsec) if reach_arcsec > 0 else (0.0, 0.0)
        p = torch.tensor([*first, 1.0, 0.0], dtype=torch.float64)  # shift x, shift y, gain, background
        for _ in range(10):
            sx, sy, gain, level = p.tolist()
            value = read(sx, sy)
            slope_x = (read(sx + 0.25, sy) - read(sx - 0.25, sy)) * 2 * gain
            slope_y = (read(sx, sy + 0.25) - read(sx, sy - 0.25)) * 2 * gain
            a = torch.stack([slope_x, slope_y, value, torch.ones_like(value)], -1)
            z = d - level - gain * value
            soft = torch.ones_like(z)
            for _ in range(5):
                aw = a * (iv * soft)[:, None]
                covariance = torch.linalg.inv(aw.T @ a)
                step = covariance @ (aw.T @ z)
                soft = clip / ((z - a @ step).abs() * iv.sqrt()).clamp(min=clip)
            p = p + step
            error = covariance.diagonal().sqrt()
            if bool((step.abs() < 0.1 * error).all()):
                break
        header = dict(e.wcs.header if isinstance(e.wcs, WCS) else e.wcs)
        x0, y0 = sky.grid.pixel(*(torch.tensor([header[k]], dtype=torch.float64) for k in ("CRVAL1", "CRVAL2")))
        ra, dec = sky.grid.world(x0 + p[0], y0 + p[1])
        header["CRVAL1"], header["CRVAL2"] = float(ra), float(dec)
        gain, level = float(p[2]), float(p[3])
        out.append(replace(e, data=(e.data - level) / gain, variance=e.variance / gain**2, wcs=header))
        unit = torch.tensor([sky.grid.pitch_arcsec, sky.grid.pitch_arcsec, 1.0, 1.0], dtype=torch.float64)
        rows.append(p * unit)
        errors.append(error * unit)
    names = ("dx_arcsec", "dy_arcsec", "gain", "background")
    table = {n: v for n, v in zip(names, torch.stack(rows, 1), strict=True)}
    return out, table | {n + "_error": v for n, v in zip(names, torch.stack(errors, 1), strict=True)}
