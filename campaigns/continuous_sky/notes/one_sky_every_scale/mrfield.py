"""A multiresolution Gaussian frame in (x, lam) with exact instrument operators.

Functional form (linear in the coefficients c):

    I(x, lam) = sum_g sum_{i,j,q}  c^g_{q,i,j}  h_g^2 N(x - x^g_{ij}; s_g^2)  b_q(lam)

Each grid g is a lattice of isotropic Gaussians of width s_g = 0.7 h_g at spatial
level l (h_l = h_0 / 2^l), carrying a set of spectral functions b_q: a constant
plus dyadic levels of Gaussian bumps in ln(lam). A grid exists only where some
instrument resolves that (spatial level, spectral level) pair.

The form is closed under what an instrument does:

* a Gaussian PSF of width s_psf turns N(.; s_g^2) into N(.; s_g^2 + s_psf^2);
* a passband T(lam) turns b_q into the number R_q = int T b_q / int T;
* pixel integration is Gauss-Legendre quadrature of the resulting smooth function.

So any exposure is predicted by a contraction with R, a short cascade of exact
lattice blurs and decimations (when the PSF is much wider than the lattice), and
one local gather per pixel. Every step is linear and has an explicit adjoint.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor
import torch.nn.functional as F

from sim import DT, LAM, Band, Exposure

SQRT2PI = math.sqrt(2.0 * math.pi)
S_RATIO = 0.7  # Gaussian width / lattice spacing: lattice sum is constant to 1.3e-4
CHUNK_VALUES = 6_000_000


def n1(d: Tensor, sigma: float) -> Tensor:
    return torch.exp(-0.5 * (d / sigma) ** 2) / (SQRT2PI * sigma)


# --------------------------------------------------------------------------
# spectral basis
# --------------------------------------------------------------------------
class SpectralBasis:
    """Constant (level 0) plus dyadic levels of Gaussian bumps in u = ln(lam)."""

    def __init__(self, n_levels: int, lam_lo: float = 0.36, lam_hi: float = 2.50):
        self.u_lo, self.u_hi = math.log(lam_lo), math.log(lam_hi)
        self.level, self.center, self.sigma, self.du = [0], [0.5 * (self.u_lo + self.u_hi)], [math.inf], [math.inf]
        for m in range(1, n_levels + 1):
            q = 2 ** (m + 1)
            du = (self.u_hi - self.u_lo) / q
            for k in range(q):
                self.level.append(m)
                self.center.append(self.u_lo + (k + 0.5) * du)
                self.sigma.append(S_RATIO * du)
                self.du.append(du)
        self.n = len(self.level)
        self.table = self.evaluate(LAM)  # (Q, n_lam)

    def spacing(self, m: int) -> float:
        return math.inf if m == 0 else (self.u_hi - self.u_lo) / 2 ** (m + 1)

    def evaluate(self, lam: Tensor) -> Tensor:
        u = torch.log(lam.to(DT))
        rows = [torch.ones_like(u)]
        for k in range(1, self.n):
            rows.append(self.du[k] * n1(u - self.center[k], self.sigma[k]))
        return torch.stack(rows)

    def band_matrix(self, bands: list[Band]) -> Tensor:
        t = torch.stack([b.throughput for b in bands])  # (C, n_lam)
        return (t @ self.table.T) / t.sum(-1, keepdim=True)


# --------------------------------------------------------------------------
# grids
# --------------------------------------------------------------------------
@dataclass
class Grid:
    level: int
    h: float
    x0: float
    y0: float
    ny: int
    nx: int
    spec: Tensor  # indices into the spectral basis
    offset: int = 0

    @property
    def sigma(self) -> float:
        return S_RATIO * self.h

    @property
    def shape(self) -> tuple[int, int, int]:
        return (int(self.spec.numel()), self.ny, self.nx)

    @property
    def size(self) -> int:
        return int(self.spec.numel()) * self.ny * self.nx


def spatial_level(psf_sigma: float, h0: float) -> int:
    """Finest level an instrument supports: the first with s_l <= s_psf / 2."""
    lev = 0
    while S_RATIO * h0 / 2**lev > 0.5 * psf_sigma:
        lev += 1
    return lev


def spectral_level(bands: list[Band], basis: SpectralBasis, max_level: int) -> int:
    """Finest spectral level a band set supports: the first whose bump spacing
    is no wider than the median spacing of the band centres (or one band's width)."""
    centers = sorted({round(math.log(b.center), 6) for b in bands})
    if len(centers) > 1:
        gaps = sorted(b - a for a, b in zip(centers[:-1], centers[1:]))
        spacing = gaps[len(gaps) // 2]
    else:
        lo, hi = bands[0].lo_hi
        spacing = math.log(hi / lo)
    m = 0
    while m < max_level and basis.spacing(m) > spacing:
        m += 1
    return m


def plan_grids(exposures: list[Exposure], basis: SpectralBasis, h0: float, max_spec: int,
               log=print) -> list[Grid]:
    """Allocate a grid for every (spatial level, spectral level) some instrument resolves."""
    inst: dict[str, dict] = {}
    for e in exposures:
        d = inst.setdefault(e.instrument, dict(bands=[], sig=math.inf, box=[math.inf, math.inf, -math.inf, -math.inf]))
        d["bands"] += e.bands
        d["sig"] = min(d["sig"], e.psf_sigma)
        cx, cy = e.corners()
        b = d["box"]
        d["box"] = [min(b[0], float(cx.min())), min(b[1], float(cy.min())), max(b[2], float(cx.max())),
                    max(b[3], float(cy.max()))]
    for name, d in inst.items():
        d["L"] = spatial_level(d["sig"], h0)
        d["M"] = spectral_level(d["bands"], basis, max_spec)
        lo = min(b.lo_hi[0] for b in d["bands"])
        hi = max(b.lo_hi[1] for b in d["bands"])
        d["u"] = (math.log(lo), math.log(hi))
        log(f"  {name:4s} psf_sigma={d['sig']:.4f}\"  spatial level {d['L']} (h={h0 / 2 ** d['L']:.4f}\")  "
            f"spectral level {d['M']}  lam {lo:.2f}-{hi:.2f}")
    grids: list[Grid] = []
    levels = torch.tensor(basis.level)
    for lev in range(max(d["L"] for d in inst.values()) + 1):
        h = h0 / 2**lev
        by_box: dict[tuple, list[int]] = {}
        for m in range(max_spec + 1):
            who = [d for d in inst.values() if d["L"] >= lev and d["M"] >= m]
            if not who:
                continue
            box = (min(d["box"][0] for d in who), min(d["box"][1] for d in who),
                   max(d["box"][2] for d in who), max(d["box"][3] for d in who))
            u_lo, u_hi = min(d["u"][0] for d in who), max(d["u"][1] for d in who)
            keep = [k for k in torch.nonzero(levels == m).flatten().tolist()
                    if m == 0 or (basis.center[k] + 3 * basis.sigma[k] > u_lo and basis.center[k] - 3 * basis.sigma[k] < u_hi)]
            by_box.setdefault(box, []).extend(keep)
        for box, spec in by_box.items():
            x0 = math.floor((box[0] - 2 * h) / h) * h
            y0 = math.floor((box[1] - 2 * h) / h) * h
            nx = int(math.ceil((box[2] + 2 * h - x0) / h)) + 1
            ny = int(math.ceil((box[3] + 2 * h - y0) / h)) + 1
            grids.append(Grid(lev, h, x0, y0, ny, nx, torch.tensor(spec)))
    off = 0
    for g in grids:
        g.offset = off
        off += g.size
        ms = sorted({basis.level[k] for k in g.spec.tolist()})
        log(f"  grid level {g.level} h={g.h:7.4f}\" {g.ny}x{g.nx} lattice, {g.spec.numel():3d} spectral functions "
            f"(levels {ms[0]}-{ms[-1]}), {g.size:,} coefficients")
    log(f"  total {off:,} coefficients")
    return grids


# --------------------------------------------------------------------------
# one exposure's operator
# --------------------------------------------------------------------------
def gauss_legendre(n: int) -> tuple[Tensor, Tensor]:
    import numpy as np

    t, w = np.polynomial.legendre.leggauss(n)
    return torch.tensor(t / 2.0, dtype=DT), torch.tensor(w / 2.0, dtype=DT)


@dataclass
class Part:
    """One grid's contribution to an exposure's common lattice."""

    grid: int
    R: Tensor  # (C, Qg) band integrals of the grid's spectral functions
    my: Tensor  # (n_fy, n_sy)
    mx: Tensor  # (n_fx, n_sx)


class ExposureOperator:
    """Linear map from all grid coefficients to one exposure's pixels.

    Every level is first carried to one common lattice of spacing h_f, chosen from
    the exposure's own resolution, and the pixels are then read from that lattice
    by a single local gather. With v_l = s_l^2 + s_psf^2 the total variance of level
    l, the level's field is

        f_l(x) = sum_i c_i h_l^2 N(x - x_i; v_l)
               = sum_k g_k h_f^2 N(x - x_k; s_r^2),   g_k = sum_i c_i h_l^2 N(x_k - x_i; v_l - s_r^2)

    The second line is a lattice quadrature of a Gaussian convolution; its relative
    error is exp(-2 pi^2 s_a^2 s_r^2 / ((s_a^2 + s_r^2) h_f^2)) with s_a^2 = v_l - s_r^2,
    below 1e-6 when both widths are at least 1.2 h_f. g is evaluated exactly on the
    lattice nodes by two separable matrices. When the PSF is too narrow for that
    (v < 2.88 h^2 on the finest lattice), the finest level is read directly with its
    own width, which is exact by definition, and the coarser levels still satisfy
    the bound because s_{l-1}^2 - s_l^2 = 1.47 h_l^2.

    Pixel integration is Gauss-Legendre quadrature folded into the gather weights.
    """

    def __init__(self, exp: Exposure, grids: list[Grid], basis: SpectralBasis):
        self.exp = exp
        self.n_pix = exp.shape[0] * exp.shape[1]
        rfull = basis.band_matrix(exp.bands)
        cx, cy = exp.corners()
        box = (float(cx.min()), float(cy.min()), float(cx.max()), float(cy.max()))
        use = []
        for gi, g in enumerate(grids):
            reach = 5.0 * math.hypot(g.sigma, exp.psf_sigma) + exp.pix
            inside = (g.x0 - reach < box[2] and g.x0 + (g.nx - 1) * g.h + reach > box[0]
                      and g.y0 - reach < box[3] and g.y0 + (g.ny - 1) * g.h + reach > box[1])
            if inside and float(rfull[:, g.spec].abs().max()) > 1e-9:
                use.append(gi)
        self.parts: list[Part] = []
        if not use:
            return
        fine = min(grids[gi].h for gi in use)
        var_min = (S_RATIO * fine) ** 2 + exp.psf_sigma**2
        ratio = exp.pix / math.sqrt(var_min)
        nq = 1 if ratio < 0.5 else 2 if ratio < 1.0 else 3 if ratio < 1.6 else 4
        extra = exp.pix**2 / 12.0 if nq == 1 else 0.0
        if (var_min + extra) / fine**2 < 2.88:
            hf, srem, direct = fine, math.sqrt(var_min + extra) / fine, True
        else:
            hf = max(grids[gi].h for gi in use)
            while (var_min + extra) / hf**2 < 2.88:
                hf /= 2.0
            srem, direct = 1.2, False
        self.hf, self.srem, self.nq = hf, srem, nq

        # pixel quadrature points on the sky and on the common lattice
        h, w = exp.shape
        yy, xx = torch.meshgrid(torch.arange(h, dtype=DT), torch.arange(w, dtype=DT), indexing="ij")
        t, wt = gauss_legendre(nq)
        dx = t[None, :].expand(nq, nq).reshape(-1)
        dy = t[:, None].expand(nq, nq).reshape(-1)
        xi, eta = exp.sky_of_pixels(xx.reshape(1, -1) + dx[:, None], yy.reshape(1, -1) + dy[:, None])
        wq = (wt[:, None] * wt[None, :]).reshape(-1)
        u, v = xi / hf, eta / hf  # lattice node k sits at k * hf
        uc, vc = u.mean(0), v.mean(0)
        j0, i0 = torch.round(uc).long(), torch.round(vc).long()
        qoff = max(float((u - uc).abs().max()), float((v - vc).abs().max()))
        half = int(math.ceil(4.5 * srem + qoff + 0.5))
        self.half = half
        ax, ay = int(j0.min()) - half, int(i0.min()) - half
        self.nx, self.ny = int(j0.max()) + half - ax + 1, int(i0.max()) + half - ay + 1
        self.ax, self.ay = ax, ay

        # gather stencil: indices and weights, cached in single precision
        d = torch.arange(-half, half + 1)
        tt = 2 * half + 1
        lin = torch.empty(self.n_pix, tt * tt, dtype=torch.int32)
        wgt = torch.empty(self.n_pix, tt * tt, dtype=torch.float32)
        step = max(1, CHUNK_VALUES // (nq * nq * tt * tt))
        for a in range(0, self.n_pix, step):
            sl = slice(a, a + step)
            rows = (i0[sl, None] - ay + d[None, :])[:, :, None]
            cols = (j0[sl, None] - ax + d[None, :])[:, None, :]
            lin[sl] = (rows * self.nx + cols).reshape(-1, tt * tt).to(torch.int32)
            wy = n1(v[:, sl, None] - i0[sl, None] - d.to(DT), srem)
            wx = n1(u[:, sl, None] - j0[sl, None] - d.to(DT), srem)
            wgt[sl] = torch.einsum("q,qpi,qpj->pij", wq, wy, wx).reshape(-1, tt * tt).float()
        self.lin, self.wgt = lin, wgt

        # per-grid separable resampling onto the common lattice
        xf = (ax + torch.arange(self.nx, dtype=DT)) * hf
        yf = (ay + torch.arange(self.ny, dtype=DT)) * hf
        for gi in use:
            g = grids[gi]
            xs = g.x0 + g.h * torch.arange(g.nx, dtype=DT)
            ys = g.y0 + g.h * torch.arange(g.ny, dtype=DT)
            if direct and g.h == fine:
                mx = ((xf[:, None] - xs[None, :]).abs() < 1e-6 * hf).to(DT)
                my = ((yf[:, None] - ys[None, :]).abs() < 1e-6 * hf).to(DT)
            else:
                pre = math.sqrt(g.sigma**2 + exp.psf_sigma**2 + extra - (srem * hf) ** 2)
                mx = g.h * n1(xf[:, None] - xs[None, :], pre)
                my = g.h * n1(yf[:, None] - ys[None, :], pre)
                mx[(xf[:, None] - xs[None, :]).abs() > 6.0 * pre] = 0.0
                my[(yf[:, None] - ys[None, :]).abs() > 6.0 * pre] = 0.0
            if float(mx.abs().sum()) == 0.0 or float(my.abs().sum()) == 0.0:
                continue
            self.parts.append(Part(gi, rfull[:, g.spec], my, mx))

    def lattice(self, coefs: list[Tensor]) -> Tensor:
        """(C, ny, nx) common lattice from the grids' coefficients (differentiable)."""
        lat = None
        for part, coef in zip(self.parts, coefs):
            if part.R.shape[0] <= part.R.shape[1]:  # fewer channels than spectral functions
                term = part.my @ torch.einsum("cq,qyx->cyx", part.R, coef) @ part.mx.T
            else:
                term = torch.einsum("cq,qyx->cyx", part.R, part.my @ coef @ part.mx.T)
            lat = term if lat is None else lat + term
        return lat

    def gather(self, lat: Tensor) -> Tensor:
        """(C, P) pixel values from the common lattice."""
        c = lat.shape[0]
        table = lat.detach().reshape(c, -1).T.float().contiguous()
        return F.embedding_bag(self.lin, table, per_sample_weights=self.wgt, mode="sum").T.to(DT)

    def gather_adjoint(self, res: Tensor) -> Tensor:
        """(C, ny, nx) adjoint of gather applied to (C, P) residuals."""
        c = res.shape[0]
        out = torch.zeros(c, self.ny * self.nx, dtype=torch.float32)
        r32 = res.float()
        lin = self.lin.reshape(-1)
        for k in range(c):  # 1-D index_add_ is ~30x faster than the row-wise 2-D form
            out[k].index_add_(0, lin, (self.wgt * r32[k, :, None]).reshape(-1))
        return out.reshape(c, self.ny, self.nx).to(DT)


class Field:
    """Coefficients of all grids in one flat vector, plus the operators that read them."""

    def __init__(self, grids: list[Grid], basis: SpectralBasis):
        self.grids, self.basis = grids, basis
        self.n = sum(g.size for g in grids)

    def coef(self, theta: Tensor, gi: int) -> Tensor:
        g = self.grids[gi]
        return theta[g.offset : g.offset + g.size].view(g.shape)

    def operator(self, exp: Exposure) -> ExposureOperator:
        return ExposureOperator(exp, self.grids, self.basis)

    @torch.no_grad()
    def predict(self, theta: Tensor, op: ExposureOperator) -> Tensor:
        """(C, H, W) prediction of an exposure."""
        if not op.parts:
            return torch.zeros(op.exp.n_channels, *op.exp.shape, dtype=DT)
        lat = op.lattice([self.coef(theta, p.grid) for p in op.parts])
        return op.gather(lat).view(op.exp.n_channels, *op.exp.shape)

    def normal(self, theta: Tensor, ops: list[ExposureOperator], residual) -> tuple[Tensor, list[Tensor]]:
        """Return A^T r and the predictions, with r_e = residual(e, A_e theta)."""
        theta = theta.detach().requires_grad_(True)
        grad = torch.zeros_like(theta)
        preds = []
        for e, op in enumerate(ops):
            lat = op.lattice([self.coef(theta, p.grid) for p in op.parts])
            with torch.no_grad():
                out = op.gather(lat)
                dlat = op.gather_adjoint(residual(e, out))
            (g,) = torch.autograd.grad((lat * dlat).sum(), theta)
            grad += g
            preds.append(out)
        return grad, preds


# --------------------------------------------------------------------------
# solver: preconditioned conjugate gradients inside iteratively reweighted l1
# --------------------------------------------------------------------------
class Problem:
    def __init__(self, field: Field, exposures: list[Exposure], log=print):
        self.field, self.exps, self.log = field, exposures, log
        self.ops = [field.operator(e) for e in exposures]
        self.y = [e.data.reshape(e.n_channels, -1) for e in exposures]
        ivar = [(1.0 / e.noise**2)[:, None].expand(e.n_channels, e.shape[0] * e.shape[1]) for e in exposures]
        train = [e.train.reshape(1, -1).to(DT) for e in exposures]
        self.w = [iv * t for iv, t in zip(ivar, train)]
        self.wval = [iv * (1.0 - t) for iv, t in zip(ivar, train)]
        self.n_train = sum(float((w > 0).sum()) for w in self.w)
        self.n_val = sum(float((w > 0).sum()) for w in self.wval)

    def hess(self, p: Tensor) -> Tensor:
        return self.field.normal(p, self.ops, lambda e, out: self.w[e] * out)[0]

    def rhs(self) -> Tensor:
        return self.field.normal(torch.zeros(self.field.n, dtype=DT), self.ops, lambda e, out: self.w[e] * self.y[e])[0]

    def chi2(self, theta: Tensor) -> tuple[float, float, list[Tensor]]:
        _, preds = self.field.normal(theta, self.ops, lambda e, out: torch.zeros_like(out))
        tr = sum(float((w * (p - y) ** 2).sum()) for w, p, y in zip(self.w, preds, self.y))
        va = sum(float((w * (p - y) ** 2).sum()) for w, p, y in zip(self.wval, preds, self.y))
        return tr / self.n_train, va / max(self.n_val, 1.0), preds

    def diagonal(self, probes: int, seed: int = 3) -> Tensor:
        """Hutchinson estimate of diag(A^T W A), smoothed over each lattice."""
        g = torch.Generator().manual_seed(seed)
        acc = torch.zeros(self.field.n, dtype=DT)
        for _ in range(probes):
            v = (torch.randint(0, 2, (self.field.n,), generator=g) * 2 - 1).to(DT)
            acc += v * self.hess(v)
        acc /= probes
        out = torch.empty_like(acc)
        for gi, gr in enumerate(self.field.grids):
            d = self.field.coef(acc, gi)
            d = F.avg_pool2d(d[None], 5, stride=1, padding=2, count_include_pad=False)[0]
            out[gr.offset : gr.offset + gr.size] = d.clamp_min(0.0).reshape(-1)
        return out

    def pcg(self, b: Tensor, lam: Tensor, precond: Tensor, theta: Tensor, n_iter: int, tol: float = 1e-6) -> Tensor:
        r = b - self.hess(theta) - lam * theta
        z = r / precond
        p = z.clone()
        rz = torch.dot(r, z)
        rz0 = float(rz)
        for it in range(n_iter):
            hp = self.hess(p) + lam * p
            alpha = rz / torch.dot(p, hp)
            theta = theta + alpha * p
            r = r - alpha * hp
            z = r / precond
            rz_new = torch.dot(r, z)
            if float(rz_new) < tol**2 * rz0:
                break
            p = z + (rz_new / rz) * p
            rz = rz_new
        self.log(f"    pcg {it + 1} iterations, preconditioned residual {math.sqrt(float(rz_new) / rz0):.2e}")
        return theta

    def solve(self, kappa: float, rounds: int = 4, n_iter: int = 60, probes: int = 16, delta: float = 0.3) -> Tensor:
        """MAP estimate under an l1 prior, kappa in units of each coefficient's noise.

        The penalty is kappa * sum_i |c_i| / s_i with s_i = diag(A^T W A)_i^{-1/2},
        the classical k-sigma threshold of multiscale restoration. It is minimized
        by iteratively reweighted least squares, each round solved by PCG.
        """
        b = self.rhs()
        d = self.diagonal(probes)
        floor = 1e-8 * float(d.max())
        dpos = d.clamp_min(floor)
        s = dpos.rsqrt()
        theta = torch.zeros(self.field.n, dtype=DT)
        lam = dpos.clone()  # round 0: unit prior signal-to-noise per coefficient
        for rnd in range(rounds + 1):
            theta = self.pcg(b, lam, dpos + lam, theta, n_iter)
            tr, va, _ = self.chi2(theta)
            self.log(f"  round {rnd}: chi2/N train {tr:.4f}  validation {va:.4f}")
            lam = kappa / (s * torch.sqrt(theta**2 + (delta * s) ** 2))
        return theta
