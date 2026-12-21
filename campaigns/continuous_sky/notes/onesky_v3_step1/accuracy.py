"""Operator accuracy: one Gaussian item through an analytic kernel (two Gaussians), reference path (sky grid) against direct path
(compact items sampled on each fine level's own nodes), both against the closed form. Errors in units of the brightest pixel."""
import math, sys, json
import torch
from torchsky.map.exposure_fit._items import ItemSky
from torchsky.map.exposure_fit._render import Levels, render_fft_batch, pooled_level, direct_levels, bspline_prefilter

torch.manual_seed(0)
dt = torch.float64
PS, PIX = 0.04, 0.031
core = float(sys.argv[1]) if len(sys.argv) > 1 else 0.018          # kernel core sigma [arcsec]
N = 61
lv = Levels(0.005, 2, 24, 1.0, a=0.5)
det = tuple(l for l in range(lv.L + 1) if not pooled_level(lv, PS, l))

def rot(t): return torch.tensor([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]], dtype=dt)
def cov(sa, sb, t): return rot(t) @ torch.diag(torch.tensor([sa**2, sb**2], dtype=dt)) @ rot(t).T
KERN = [(0.8, cov(core * 0.9, core * 1.15, 0.4)), (0.2, cov(0.06, 0.06, 0.0))]      # detector frame
def gauss(d, C):
    Ci = torch.linalg.inv(C)
    return torch.exp(-0.5 * torch.einsum("...i,ij,...j->...", d, Ci, d)) / (2 * math.pi * torch.sqrt(torch.linalg.det(C)))

def stamps(R):
    out = []
    for l in range(lv.L + 1):
        u = lv.u[l].to(dt)
        v = u if l in det else u @ R
        k = sum(a * gauss(v, C) for a, C in KERN)
        out.append((k * lv.w[l].to(dt) * lv.pitch[l] ** 2)[None, None, None])
    return out

def one(s_a, s_b, seed):
    g = torch.Generator().manual_seed(seed)
    R = rot(float(torch.rand(1, generator=g)) * 6.28) @ torch.diag(torch.tensor([1.0, -1.0], dtype=dt))   # rotation with parity
    sky = ItemSky(torch.zeros(1, N, N, dtype=dt), PS, None, 4, n_levels=1)
    x = (torch.rand(2, generator=g, dtype=dt) - 0.5) * 0.2
    th = float(torch.rand(1, generator=g)) * math.pi
    with torch.no_grad():
        sky.lc.fill_(-60.0); sky.lc[0, 0, 0] = 0.0
        sky.pos[0, 0] = x; sky.ang[0, 0] = th
        sky.lw[0, 0] = 0.5 * torch.log(torch.tensor([s_a**2 - sky.floor**2, s_b**2 - sky.floor**2], dtype=dt).clamp(min=1e-12))
    ii = (torch.arange(21, dtype=dt) - 10) * PIX
    gy, gx = torch.meshgrid(ii, ii, indexing="ij")
    pix = torch.stack([gx.flatten(), gy.flatten()], -1) + (torch.rand(2, generator=g, dtype=dt) - 0.5) * PIX
    pos = (pix @ R.T)[None, None]                                   # sky positions of the pixels
    Sig = cov(*[float(w) for w in sky.widths(0)[0].detach()], th)
    truth = sum(a * gauss(x - pos[0, 0], R @ C @ R.T + Sig) for a, C in KERN)
    Ks = stamps(R)
    ones = torch.ones(1, 1, pos.shape[2], dtype=dt)
    Phi = torch.ones(1, 1, 1, dtype=dt)
    with torch.no_grad():
        ref = render_fft_batch(sky, sky.coeffs(), Phi, lv, Ks, ones, pos, Rs=R[None], det_frame=det)[0, 0]
        Aw, Ac, idx = sky.coeffs_split(2.0 * PS)
        new = render_fft_batch(sky, Aw + Ac, Phi, lv, Ks, ones, pos, Rs=R[None], det_frame=det,
                               direct={"levels": direct_levels(lv, PS, sky.floor), "C_wide": bspline_prefilter(Aw), "A_comp": Ac, "idx": idx, "view": 0, "detach": False})[0, 0]
    pk = float(truth.max())
    return [float((ref - truth).abs().max()) / pk, float((new - truth).abs().max()) / pk, float(ref.sum() / truth.sum()), float(new.sum() / truth.sum()),
            float(ref.max()) / pk, float(new.max()) / pk, int(idx.numel())]

print(f"kernel core sigma {core} arcsec; sky pitch {PS}; direct levels {sorted(direct_levels(lv, PS, 0.4 * PS))} of pitches {lv.pitch}")
print("item widths [sky pitch]   max|err|/peak: grid   direct      peak ratio: grid   direct   compact")
rows = {}
for sa, sb in [(0.41, 0.41), (0.6, 0.6), (1.0, 1.0), (1.5, 1.5), (0.41, 0.9), (0.6, 1.8), (1.9, 1.9), (2.1, 2.1), (2.5, 2.5), (2.1, 6.0), (4.0, 4.0), (8.0, 8.0)]:
    r = torch.tensor([one(sa * PS, sb * PS, s) for s in range(6)], dtype=dt)
    m = r.mean(0); w = r.max(0).values
    rows[f"{sa}x{sb}"] = [float(m[0]), float(w[0]), float(m[1]), float(w[1]), float(m[4]), float(m[5])]
    print(f"  {sa:4.2f} x {sb:4.2f}            {m[0]:.2e} (worst {w[0]:.2e})  {m[1]:.2e} (worst {w[1]:.2e})     {m[4]:.4f}  {m[5]:.4f}   {int(m[6])}")
json.dump(rows, open(sys.argv[2], "w"), indent=1) if len(sys.argv) > 2 else None
