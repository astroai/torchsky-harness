"""WFC3/IR exposures onto the module-b grid: project, register to the JWST F277W reference (affine), subtract background, flag hits, write evidence maps.
usage: prep_hst.py BAND THREADS"""

import sys
from common import *
from prep_jwst import tan, frame
import numpy as np, torchfits, time
from torchsky.wcs import WCS

b = sys.argv[1]
torch.set_num_threads(int(sys.argv[2]))
t0 = time.time()
n = NG
fs = [l.split()[0] for l in open(DATA + "hst/list.txt") if l.split()[1] == b]
ra0, dec0, ex, ey = frame("b")
refJ = torch.from_numpy(np.array(np.load(DATA + "smacs/maps/ref_b_F277W.npy", mmap_mode="r")))


def blur(z, sg):
    r = int(3.5 * sg) + 1
    g = torch.exp(-0.5 * (torch.arange(-r, r + 1) / sg) ** 2)
    g = g / g.sum()
    return F.conv2d(
        F.conv2d(z[None, None], g[None, None, :, None], padding=(r, 0)), g[None, None, None, :], padding=(0, r)
    )[0, 0]


E = []
for f in fs:
    p = DATA + f"hst/{f}_flt.fits"
    h = dict(torchfits.read_header(p, 1))
    h0 = dict(torchfits.read_header(p, 0))
    d = torchfits.read(p, hdu=1).float()
    er = torchfits.read(p, hdu=2).float()
    dq = torchfits.read(p, hdu=3).to(torch.int64)
    w = WCS(h)
    yy, xx = torch.meshgrid(
        torch.arange(d.shape[0], dtype=torch.float64), torch.arange(d.shape[1], dtype=torch.float64), indexing="ij"
    )
    ra, dec = w.pixel_to_world(xx.reshape(-1), yy.reshape(-1))
    xi, eta = tan(ra, dec, ra0, dec0)
    X = ((xi * ex[0] + eta * ex[1]) / H + (n - 1) / 2).float()
    Y = ((xi * ey[0] + eta * ey[1]) / H + (n - 1) / 2).float()
    ok = ((dq & ~(8192 | 2048 | 64)) == 0).reshape(-1) & torch.isfinite(d).reshape(-1) & (er > 0).reshape(-1)
    d = d.reshape(-1)
    er = er.reshape(-1)
    T = float(h0["EXPTIME"])
    vb = float((er[ok] ** 2).median())
    med = float(d[ok].median())
    E.append(
        dict(
            X=X,
            Y=Y,
            d=torch.where(ok, d, torch.zeros(1)),
            ok=ok,
            vb=vb,
            bg0=med,
            T=T,
            name=f,
            kap=1 / T,
            mjd=h0.get("EXPSTART"),
        )
    )
print(
    b,
    [
        (
            e["name"],
            round(e["T"]),
            round(e["bg0"], 3),
            round(e["vb"] ** 0.5, 4),
            round(float(e["ok"].float().mean()), 3),
        )
        for e in E
    ],
    flush=True,
)
# coarse shift by cross-correlation at 0.064" of asinh-compressed images
g = lambda z: torch.asinh(z)
R2 = F.avg_pool2d(blur(refJ, 4.0)[None, None], 2)[0, 0]
R2 = g(R2)
L = R2.shape[0]
for e in E:
    s = 1 / e["vb"] ** 0.5
    q = e["ok"]
    D, W = cic(e["X"][q] / 2, e["Y"][q] / 2, [(e["d"][q] - e["bg0"]) * s, torch.ones(int(q.sum()))], L)
    Db, Wb = blur(D, 2.0), blur(W, 2.0)
    I = torch.where(Wb > 0.02, Db / Wb.clamp(min=0.02), torch.zeros(1))
    cov = (Wb > 0.02).float()
    I = g(I.clamp(-3, 1e4))
    r = R2 * cov
    I = (I - I.sum() / cov.sum()) * cov
    r = (r - r.sum() / cov.sum()) * cov
    c = torch.fft.irfft2(torch.fft.rfft2(r) * torch.fft.rfft2(I).conj(), s=(L, L))
    c = torch.roll(c, (20, 20), (0, 1))[:41, :41]
    j = int(c.argmax())
    dy, dx = j // 41 - 20, j % 41 - 20
    e["A"] = torch.tensor([dx * 2.0, 0, 0, dy * 2.0, 0, 0])
    e["pk"] = float(c.max() / (I.norm() * r.norm()))
print(
    "coarse shift [mas]",
    [(round(float(e["A"][0]) * 32), round(float(e["A"][3]) * 32), round(e["pk"], 2)) for e in E],
    flush=True,
)
U = lambda e: torch.stack([torch.ones_like(e["X"]), e["X"] / n * 2 - 1, e["Y"] / n * 2 - 1], -1)


def pos(e):
    u = U(e)
    return e["X"] + u @ e["A"][:3], e["Y"] + u @ e["A"][3:]


# refine: affine per exposure against the band's own coadd, band anchored on JWST in the first two passes
for it in range(4):
    if it < 2:
        base = blur(refJ, 2.0)
        tmpl = None
    else:
        D = torch.zeros(n, n)
        W = torch.zeros(n, n)
        for e in E:
            x, y = pos(e)
            q = e["ok"] & (~e.get("hit", torch.zeros_like(e["ok"])))
            a, c = cic(x[q], y[q], [(e["d"][q] - e["bgm"][q]) / e["vb"], torch.full((int(q.sum()),), 1 / e["vb"])], n)
            D += a
            W += c
        base = blur(D, 2.2) / blur(W, 2.2).clamp(min=1e-3 * float(W.max()))
    gx = torch.zeros_like(base)
    gy = torch.zeros_like(base)
    gx[:, 1:-1] = (base[:, 2:] - base[:, :-2]) / 2
    gy[1:-1] = (base[2:] - base[:-2]) / 2
    st = torch.stack([base, gx, gy])
    msg = []
    for e in E:
        x, y = pos(e)
        q = e["ok"] & (x > 8) & (y > 8) & (x < n - 9) & (y < n - 9)
        G = gather(st, x, y, 2)
        sg = e["vb"] ** 0.5
        P = poly(e["X"], e["Y"])
        if "bgm" not in e:
            e["bgm"] = torch.full_like(e["d"], e["bg0"])
        r = e["d"] - e["bgm"]
        A = torch.cat([G[1][:, None] * U(e), G[2][:, None] * U(e), G[0][:, None], P], 1)[q].double()
        yv = r[q].double()
        w = torch.ones_like(yv)
        s0 = G[0][q]
        if it < 2:
            v = (e["vb"] + (0.3 * r[q].abs().clamp(min=0)) ** 2).double()
        else:
            v = (e["vb"] + (0.05 * s0) ** 2).double()
        for _ in range(8):
            N = (A * (w / v)[:, None]).T @ A
            N = N + 1e-9 * torch.diag(torch.diagonal(N))
            c = torch.linalg.solve(N, (A * (w / v)[:, None]).T @ yv)
            z = (yv - A @ c) / v.sqrt()
            w = torch.where(z.abs() < 2.5, 1.0, 2.5 / z.abs()).double()
        gain = float(c[6])
        e["A"] = e["A"] + (c[:6] / max(gain, 1e-6)).float().clamp(-3, 3)
        e["bgm"] = e["bgm"] + P @ c[7:].float()
        e["gain"] = gain
        msg.append((round(float(e["A"][0]) * 32, 1), round(float(e["A"][3]) * 32, 1), round(gain, 3)))
        if it >= 2:
            pred = G[0] * gain
            rr = e["d"] - e["bgm"] - pred
            loc = 0.35 * (gx.abs() + gy.abs())
            lo = gather(loc[None], x, y, 2)[0]
            e["hit"] = rr.abs() > 5 * (e["vb"] + (0.1 * pred) ** 2 + lo**2).sqrt()
    if it == 3:  # bring the band's mean frame onto JWST once more
        pass
    print(b, it, "shift mas / gain", msg, round(time.time() - t0), flush=True)
SIG = float(np.median([e["vb"] for e in E])) ** 0.5
print("SIG", b, SIG, "hits", [round(float(e["hit"].float().mean()), 4) for e in E])
# frame of the band relative to JWST: fit shift of the mean coadd against the JWST reference
os.makedirs(DATA + "hst/maps", exist_ok=True)
from maps_util import dep4

arr = np.lib.format.open_memmap(DATA + f"hst/maps/b_{b}.npy", mode="w+", dtype=np.float16, shape=(len(E), 4, n, n))
D = torch.zeros(n, n)
W = torch.zeros(n, n)
keep = []
for e in E:
    x, y = pos(e)
    q = e["ok"] & (~e["hit"])
    d = (e["d"] - e["bgm"])[q] / SIG
    vb = e["vb"] / SIG**2
    a, c = cic(x[q], y[q], [d / vb, torch.full_like(d, 1 / vb)], n)
    D += a
    W += c
    keep.append((x[q], y[q], d, vb, a, c))
ref = blur(D, 2.0) / blur(W, 2.0).clamp(min=0.02)
for i, (e, (x, y, d, vb, a, c)) in enumerate(zip(E, keep)):
    S = gather(ref[None], x, y, 4)[0]
    k = e["kap"] / SIG
    wl = 1 / (vb + k * S.clamp(min=0) + (0.03 * S) ** 2)
    DL, OL = dep4(x, y, [wl * d, wl], n)
    arr[i] = torch.stack([a, c, DL, OL]).numpy().astype(np.float16)
    torch.save(
        dict(X=x, Y=y, d=d, vb=vb, kap=k, T=e["T"], name=e["name"], mjd=e["mjd"]), DATA + f"hst/clean_{b}_{i + 1}.pt"
    )
    blank = S.abs() < 0.7
    z = (d - S)[blank] / vb**0.5
    print(e["name"], "blank scatter", round(float(1.4826 * (z - z.median()).abs().median()), 3), "n", len(d))
np.save(DATA + f"hst/maps/ref_b_{b}.npy", ref.numpy().astype(np.float32))
arr.flush()
print("done", b, round(time.time() - t0))
