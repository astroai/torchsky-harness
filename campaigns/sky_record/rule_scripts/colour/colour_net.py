"""A band with no exposure at a place, from the skies of the bands that have some.  One small network for any set of bands and any target:
    S_b = sum_c w_c exp(t_c + g_c) [ f_c + a_c (f_c - <f_c>_3) + b_c (<f_c>_3 - <f_c>_9) ]
t_c is the step from band c to the target of the best guess for a spectrum that wanders at random: log flux is a random walk in log wavelength, seen with the
errors e_c.  Between two bands that is a power law, beyond the last one a constant flux, and noisy bands count for less.  The network starts there and learns the
departures: a gate on t_c, which can switch it off, and the free colours g_c.
f_c is the rule's sky of band c in flux units, <>_k its mean over k x k cells.  The weights w, the colours g and the sharpness a, b come from scale-free features
(ratios between bands, signal over error, wavelengths and widths), so the prediction is linear in the brightness and does not depend on units."""

import math, torch, torch.nn as nn, torch.nn.functional as F
from tree4 import LAM, FWHM


def bx_(t, k):
    return F.avg_pool2d(F.pad(t, (k // 2,) * 4, mode="replicate"), k, 1)


def walk(lg, noise, L, rate=1.0):
    """best guess of log flux at the target, and its variance, for a random walk in log wavelength with variance ``rate`` per unit; lg, noise: (n,C,h,w)"""
    n, C, h, w = lg.shape
    G = -0.5 * rate * (L[:, None] - L).abs()
    g = -0.5 * rate * L.abs()
    M = torch.zeros(n, h, w, C + 1, C + 1)
    M[..., :C, :C] = G + torch.diag_embed(noise.permute(0, 2, 3, 1))
    M[..., C, :C] = 1
    M[..., :C, C] = 1
    r = torch.cat([g, torch.ones(1)])
    z = torch.linalg.solve(M, r.expand(n, h, w, C + 1)[..., None])[..., 0]
    return (z[..., :C] * lg.permute(0, 2, 3, 1)).sum(-1), (-(z * r).sum(-1)).clamp(
        min=1e-4
    )


class Colour(nn.Module):
    def __init__(s, H=48):
        super().__init__()
        s.t = nn.Sequential(
            nn.Conv2d(13, H, 1), nn.GELU(), nn.Conv2d(H, H, 1), nn.GELU()
        )
        s.o = nn.Sequential(nn.Conv2d(2 * H, H, 1), nn.GELU(), nn.Conv2d(H, 5, 1))
        s.v = nn.Sequential(nn.Conv2d(2 * H + 2, H, 1), nn.GELU(), nn.Conv2d(H, 1, 1))
        for q in (s.o[-1], s.v[-1]):
            nn.init.normal_(q.weight, std=0.01)
            nn.init.zeros_(q.bias)

    def forward(s, f, e, bands, target):
        """f, e: (n,C,h,w) sky and its stated error in flux units -> (n,h,w) sky of the target in the same units, and its variance"""
        n, C, h, w = f.shape
        f1, f2 = bx_(f, 3), bx_(f, 9)
        a = f2.clamp(min=0).mean(1, True) + e.mean(1, True)
        L = torch.tensor([math.log(LAM[b] / LAM[target]) for b in bands])
        W = torch.tensor([math.log(FWHM[b] / FWHM[target]) for b in bands])
        c = lambda v: v.view(1, C, 1, 1).expand(n, C, h, w)
        q = 0.3 * e
        lg = torch.log(f.clamp(min=0) + q)
        p0, v0 = walk(lg, (e / (f.clamp(min=0) + q)).square().clamp(1e-4, 10.0), L)
        step = (p0[:, None] - lg).clamp(-3, 3).detach()
        v0 = v0.detach()
        x = torch.stack(
            [
                torch.log((f.clamp(min=0) + q) / a),
                torch.log((f1.clamp(min=0) + q) / a),
                torch.log((f2.clamp(min=0) + q) / a),
                torch.asinh(f / e) / 3,
                torch.asinh(f2 / e) / 3,
                torch.log(e / a) / 2,
                c(L),
                c(L * L),
                c(W) / 0.3,
                torch.full_like(f, math.log(LAM[target] / 2.2)),
                torch.full_like(f, math.log(FWHM[target] / 0.12) / 0.2),
                torch.log(a.expand_as(f)) / 3,
                step / 2,
            ],
            2,
        ).view(n * C, 13, h, w)
        t = s.t(x)
        H = t.shape[1]
        p = t.view(n, C, H, h, w).mean(1)
        o = s.o(
            torch.cat([t, p[:, None].expand(n, C, H, h, w).reshape(n * C, H, h, w)], 1)
        ).view(n, C, 5, h, w)
        k = torch.softmax(o[:, :, 0] - c(L.abs()) / 0.3, 1)
        g = 3 * torch.tanh(o[:, :, 1] / 3) + (1 + torch.tanh(o[:, :, 4])) * step
        al, be = (2 * torch.tanh(o[:, :, j] / 2) for j in (2, 3))
        S = (k * torch.exp(g) * (f + al * (f - f1) + be * (f1 - f2))).sum(1)
        m = (k.unsqueeze(2) * t.view(n, C, H, h, w)).sum(1)
        r0 = (k * torch.exp(2 * g) * e * e).sum(1) + v0 * S**2
        r0 = r0.detach()
        y = torch.cat([p, m], 1).detach()
        ex = torch.stack(
            [torch.log(r0 / a[:, 0] ** 2) / 3, torch.asinh(S / r0.sqrt())], 1
        ).detach()
        return S, r0 * torch.exp(4 * torch.tanh(s.v(torch.cat([y, ex], 1))[:, 0] / 4))
