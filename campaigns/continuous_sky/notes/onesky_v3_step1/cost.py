"""Indicative cost of one render (forward + backward) of a 1.5 arcsec patch: reference path against direct path. CPU, 2 threads.
100 items per square arcsecond, K = 12, Q = 5, sky pitch 0.04, render pitch 0.005 (NIRCam short-wavelength geometry)."""
import math, time, torch
from torchsky.map.exposure_fit._items import ItemSky, item_lattice
from torchsky.map.exposure_fit._render import Levels, render_fft_batch, pooled_level, direct_levels, bspline_prefilter
torch.set_num_threads(2); torch.manual_seed(0)
PS, PIX, K, Q, N = 0.04, 0.031, 12, 5, 101
half = (N - 1) / 2 * PS
n_items = int(100 * (2 * half) ** 2)
lv = Levels(0.005, 2, 24, 10.0, a=0.5)
det = tuple(l for l in range(lv.L + 1) if not pooled_level(lv, PS, l))
sky = ItemSky(torch.rand(K, N, N) + 0.1, PS, None, n_items, max_width=2.56)
with torch.no_grad():                       # widths: log-uniform from the floor to 0.5 arcsec (one in five items wider than 0.32 in real fits)
    w = torch.exp(torch.empty(n_items, 2).uniform_(math.log(0.017), math.log(0.5)))
    sky.lw[0] = 0.5 * torch.log((w**2 - sky.floor**2).clamp(min=1e-10))
B = 1
ii = (torch.arange(48) - 23.5) * PIX
gy, gx = torch.meshgrid(ii, ii, indexing="ij")
th = 0.3; R = torch.tensor([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
pos = (torch.stack([gx.flatten(), gy.flatten()], -1) @ R.T)[None, None].expand(B, Q, -1, -1).contiguous()
stamps = []
for l in range(lv.L + 1):
    r2 = (lv.u[l] ** 2).sum(-1)
    k = torch.exp(-0.5 * r2 / 0.02**2) / (2 * math.pi * 0.02**2) * 0.8 + 0.2 / (2 * math.pi * 0.3**2) * (1 + r2 / 0.3**2) ** -1.5 * 0.5
    stamps.append((k * lv.w[l] * lv.pitch[l] ** 2)[None, None, None].expand(B, 1, Q, -1, -1).contiguous())
ones = torch.ones(B, 1, pos.shape[2]); Phi = torch.rand(B, Q, K)
def run(direct):
    for prm in sky.parameters(): prm.grad = None
    t0 = time.perf_counter()
    if direct:
        Aw, Ac, idx = sky.coeffs_split(2.0 * PS)
        out = render_fft_batch(sky, Aw + Ac, Phi, lv, stamps, ones, pos, Rs=R[None], det_frame=det,
                               direct={"levels": direct_levels(lv, PS, sky.floor), "C_wide": bspline_prefilter(Aw), "A_comp": Ac, "idx": idx, "view": 0, "detach": False})
    else:
        out = render_fft_batch(sky, sky.coeffs(), Phi, lv, stamps, ones, pos, Rs=R[None], det_frame=det)
    t1 = time.perf_counter()
    out.sum().backward()
    return t1 - t0, time.perf_counter() - t1, float(out.detach().mean())
print(f"{n_items} items on {N} x {N} nodes; levels {['%.3f' % p for p in lv.pitch]}; direct {sorted(direct_levels(lv, PS, sky.floor))}; compact {int((sky.widths(0).amax(1) < 2 * PS).sum())}")
for name, d in (("reference", False), ("direct", True)):
    run(d); r = [run(d) for _ in range(3)]
    print(f"{name:10s} forward {min(x[0] for x in r):6.2f} s  backward {min(x[1] for x in r):6.2f} s  mean pixel {r[0][2]:.5f}")
