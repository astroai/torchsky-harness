"""One exact solve after the rule: corrections with the shape of the blur, allowed where the rule's own variance says the data should still speak.
    S = S_rule + K * delta,  delta ~ N(0, v),  minimise chi2(S; D, W) + sum delta^2 / v      (conjugate gradients on the record's sums)
D, W are deposited with an order-4 kernel and weights that hold the noise of the source, so the gradient is exact to fourth order.
A second pass reads the exposures again at the new sky (noise of the source, exact residual); the prior stays about S_rule.
Order-4 weights can leave a cell at the edge of a hole (a saturated core) with a sum below zero: the curvature uses max(W, 0), the smallest
diagonal that bounds the true one, so that the system is always positive definite.  A cell that no pixel reaches keeps the rule's value."""

import sys
from common import *


def conv(z, Kf, L, hh, adj=False):
    n, m = z.shape[-2:]
    if adj:
        return torch.fft.irfft2(torch.fft.rfft2(F.pad(z, (hh, hh, hh, hh)), s=L) * Kf.conj(), s=L)[..., :n, :m]
    return torch.fft.irfft2(torch.fft.rfft2(z, s=L) * Kf, s=L)[..., hh : hh + n, hh : hh + m]


def dep4(x, y, vals, shape, o=4):
    h, w = shape
    mm = o // 2 - 1
    xf, yf = torch.floor(x), torch.floor(y)
    wx, wy = lag_weights(x - xf, o), lag_weights(y - yf, o)
    xf, yf = xf.long() - mm, yf.long() - mm
    q = (xf >= 0) & (yf >= 0) & (xf + o <= w) & (yf + o <= h)
    xf, yf, wx, wy = xf[q], yf[q], wx[q], wy[q]
    vals = [v[q] for v in vals]
    out = [torch.zeros(h * w) for _ in vals]
    for i in range(o):
        for j in range(o):
            c = wy[:, i] * wx[:, j]
            ix = (yf + i) * w + xf + j
            for u, v in zip(out, vals):
                u.index_add_(0, ix, c * v)
    return [u.view(h, w) for u in out]


def record4(S, b, ks, bx, sig, floor=0.0):
    """residual record about S: sum w (d - S(x)) and sum w, with the noise of the source in w; pixels far off (hits) are left out"""
    G, W = torch.zeros_like(S), torch.zeros_like(S)
    for k in ks:
        e = torch.load(DATA + f"smacs/clean_b_{b}_{k}.pt", mmap=True)
        X, Y = e["X"], e["Y"]
        q = e["ok"] & (X > bx[0]) & (X < bx[1] - 1) & (Y > bx[2]) & (Y < bx[3] - 1)
        X, Y, d, vb = X[q] - bx[0], Y[q] - bx[2], e["d"][q] / sig, e["vb"][q] / sig**2
        s = gather(S[None], X, Y, 6)[0]
        w = 1 / (vb + e["kap"] / sig * s.clamp(min=0) + (floor * s) ** 2)
        g, c = dep4(X, Y, [w * (d - s), w], S.shape)
        G += g
        W += c
    return G, W


def solve(S, v, G, W, K, iters=20, start=None):
    """delta and K * delta from conjugate gradients on  (K^T W K + 1/v) delta = K^T G,  scaled by the diagonal, so that one saturated star does not set the pace"""
    n, m = S.shape
    hh = K.shape[-1] // 2
    L = [int(2 ** math.ceil(math.log2(t + 2 * hh))) for t in (n, m)]
    Kf = torch.fft.rfft2(K, s=L)
    K2 = torch.fft.rfft2(K**2, s=L)
    r_ = (v / (1 + v * conv(W, K2, L, hh, True).clamp(min=0))).sqrt()
    e = r_ * r_ / v
    A = lambda z: e * z + r_ * conv(W * conv(r_ * z, Kf, L, hh), Kf, L, hh, True)
    b = r_ * conv(G, Kf, L, hh, True)
    x = torch.zeros_like(b) if start is None else start / r_
    r = b - A(x) if start is not None else b.clone()
    p = r.clone()
    rs = (r * r).sum()
    for _ in range(iters):
        Ap = A(p)
        a = rs / (p * Ap).sum()
        x += a * p
        r -= a * Ap
        rn = (r * r).sum()
        p = r + rn / rs * p
        rs = rn
    return r_ * x, conv(r_ * x, Kf, L, hh)


def polish(S, V, b, ks, bx, sig, beta=0.03, scale=1.0, passes=2, floor=0.0, log=None, iters=20, keep=True):
    K = torch.load(DATA + f"smacs/K_b_{b}.pt")
    k2 = float((K**2).sum())
    S0 = S
    v = (((beta * S0) ** 2 + scale * V) / k2).clamp(min=1e-12)
    x = None
    for p in range(passes):
        G, W = record4(S, b, ks, bx, sig, floor)
        v_ = torch.where(W == 0, 1e-12, v) if keep else v
        W = W.clamp(min=0)
        x, d = solve(S0, v_, G + W * (S - S0), W, K, iters, x)
        S = S0 + d
        if log is not None:
            log.append((float(d.abs().max()), float((d.abs() / S0.clamp(min=20))[S0 > 50].median())))
    return S
