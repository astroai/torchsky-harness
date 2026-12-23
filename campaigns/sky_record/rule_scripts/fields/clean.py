"""All-exposure positive sky per band/module from two maps; flag hits, refine background + rows/cols, noise scale. Saves cleaned exposures."""

from common import *
import torchfits, time

mod, b = "b", sys.argv[1]
torch.set_num_threads(int(sys.argv[2]))
par = torch.load(ROOT + f"reg_{mod}_{b}.pt")
t0 = time.time()


def epsf(b, mod, pitch, half):
    c = torchfits.read(DATA + f"psf/STDPSF_NRC{mod.upper()}L_{b}.fits").double().mean(0, keepdim=True)
    px = 0.0629
    n = int(half / pitch)
    ax = torch.arange(-n, n + 1, dtype=torch.float64) * pitch / px * 4 + 50
    gy, gx = torch.meshgrid(ax, ax, indexing="ij")
    ok = (gx >= 3) & (gx <= 97) & (gy >= 3) & (gy <= 97)
    K = gather(c, gx.reshape(-1), gy.reshape(-1), 6).view(2 * n + 1, 2 * n + 1) * ok
    r = torch.hypot(gx - 50, gy - 50) / 4 * px
    t = ((0.74 - r) / 0.12).clamp(0, 1)
    return K * t * t * (3 - 2 * t)


K = epsf(b, mod, H, 0.75).float()
K = K / K.sum()
torch.save(K, ROOT + f"K_{mod}_{b}.pt")
n = NG
L = 4608
Kh = torch.fft.rfft2(K, s=(L, L))
hh = K.shape[-1] // 2


def A(s):
    return torch.fft.irfft2(torch.fft.rfft2(s, s=(L, L)) * Kh, s=(L, L))[hh : hh + n, hh : hh + n]


def At(r):
    z = torch.zeros(L, L)
    z[hh : hh + n, hh : hh + n] = r
    return torch.fft.irfft2(torch.fft.rfft2(z) * Kh.conj(), s=(L, L))[:n, :n]


def solve(D, O, s0, iters):
    lip = At(O * A(torch.ones(n, n)))
    lip = lip.clamp(min=1e-2 * float(lip.median()))
    s = s0.clamp(min=0)
    z = s
    tk = 1.0
    for it in range(iters):
        g = At(O * A(z) - D)
        sn = (z - g / lip).clamp(min=0)
        tn = (1 + math.sqrt(1 + 4 * tk * tk)) / 2
        if ((z - sn) * (sn - s)).sum() > 0:
            tn = 1.0
            z = sn
        else:
            z = sn + (tk - 1) / tn * (sn - s)
        s = sn
        tk = tn
    return s


E = {}
for k in KS[b]:
    e = load(b, mod, k)
    sh, bg = par[(b, k)]
    X = e["X"].reshape(-1)
    Y = e["Y"].reshape(-1)
    m = e["m"].reshape(-1)
    raw = e["d"].reshape(-1)
    kap = float((e["vp"].reshape(-1)[m][::53] / raw[m][::53]).median())
    bgv = poly(X, Y) @ bg
    E[k] = dict(X=X - sh[0], Y=Y - sh[1], m=m, d=raw - bgv, vr=e["vr"].reshape(-1), kap=kap, bgv=bgv, S=None, nu=1.0)
s = None
for it in range(2):
    D = torch.zeros(n, n)
    O = torch.zeros(n, n)
    for k, e in E.items():
        ok = e["m"] if e["S"] is None else e["ok"]
        S = torch.zeros_like(e["d"]) if e["S"] is None else e["S"]
        if e["S"] is None:
            S = e["d"].clamp(min=0)
        v = (e["vr"] + e["kap"] * (e["bgv"] + S.clamp(min=0))) * e["nu"] ** 2 + (0.02 * S) ** 2
        w = torch.where(ok, 1 / v, torch.zeros_like(v))
        a, c = cic(e["X"][ok], e["Y"][ok], [w[ok] * e["d"][ok], w[ok]], n) if it == 0 else (None, None)
        if it > 0:  # exact order-4 deposit for the final sky
            x, y, ww, dd = e["X"][ok], e["Y"][ok], w[ok], e["d"][ok]
            o = 4
            mm = o // 2 - 1
            xf = torch.floor(x)
            yf = torch.floor(y)
            wx = lag_weights(x - xf, o)
            wy = lag_weights(y - yf, o)
            xf = xf.long() - mm
            yf = yf.long() - mm
            q = (xf >= 0) & (yf >= 0) & (xf + o <= n) & (yf + o <= n)
            xf, yf, wx, wy, ww, dd = xf[q], yf[q], wx[q], wy[q], ww[q], dd[q]
            a = torch.zeros(n * n)
            c = torch.zeros(n * n)
            for i in range(o):
                for j in range(o):
                    t = (wy[:, i] * wx[:, j]) * ww
                    idx = (yf + i) * n + xf + j
                    a.index_add_(0, idx, t * dd)
                    c.index_add_(0, idx, t)
            a = a.view(n, n)
            c = c.view(n, n)
        D += a
        O += c
    if s is None:
        s = torch.where(O > 0, D / O.clamp(min=1e-9), torch.zeros_like(D)).clamp(min=0)
    s = solve(D, O.clamp(min=0), s, 40 if it == 0 else 60)
    M = A(s)
    print(mod, b, "sky", it, round(time.time() - t0), flush=True)
    gx = torch.zeros_like(M)
    gy = torch.zeros_like(M)
    gx[:, 1:-1] = (M[:, 2:] - M[:, :-2]) / 2
    gy[1:-1] = (M[2:] - M[:-2]) / 2
    gr = torch.hypot(gx, gy)
    st = torch.stack([M, F.max_pool2d(gr[None, None], 3, 1, 1)[0, 0]])
    for k, e in E.items():
        S, g = gather(st, e["X"], e["Y"], 4)
        r = e["d"] - S
        v = e["vr"] + e["kap"] * (e["bgv"] + S.clamp(min=0))
        sg = v.sqrt()
        blank = e["m"] & (S.abs() < 2 * sg) & (r.abs() < 5 * sg)
        R = torch.where(blank, r, torch.full_like(r, float("nan"))).view(2048, 2048)
        few = lambda v, axis: torch.where(
            torch.isfinite(R).sum(axis) >= 256, v.nan_to_num(0), 0.0
        )  # no stripe is taken out of a row that an extended galaxy fills
        row = few(torch.nanmedian(R, 1).values, 1)
        R = R - row[:, None]
        col = few(torch.nanmedian(R, 0).values, 0)
        rc = (row[:, None] + col[None]).reshape(-1)
        e["d"] = e["d"] - rc
        e["bgv"] = e["bgv"] + rc
        r = r - rc
        z = (r / sg)[blank][::7]
        e["nu"] = float(1.4826 * (z - z.median()).abs().median())
        tol = (v * e["nu"] ** 2 + (0.05 * S) ** 2 + (0.5 * g) ** 2).sqrt()
        bad = (r.abs() > 5 * tol) & e["m"]
        bad = (
            F.max_pool2d((r.abs() > 5 * tol).float().view(1, 1, 2048, 2048) * e["m"].view(1, 1, 2048, 2048), 1)[
                0, 0
            ].reshape(-1)
            > 0
        )
        near = F.max_pool2d(bad.float().view(1, 1, 2048, 2048), 3, 1, 1)[0, 0].reshape(-1) > 0
        bad = bad | (near & (r.abs() > 3 * tol))
        e["ok"] = e["m"] & ~bad
        e["S"] = S
        print(
            f"  {b} {k} noise scale {e['nu']:.3f} flagged {float(bad.float().mean()) * 100:.2f}% rows rms {float(row.std()):.2e} cols {float(col.std()):.2e}",
            flush=True,
        )
for k, e in E.items():
    torch.save(
        dict(
            X=e["X"].view(2048, 2048),
            Y=e["Y"].view(2048, 2048),
            d=e["d"].view(2048, 2048),
            vb=((e["vr"] + e["kap"] * e["bgv"]) * e["nu"] ** 2).view(2048, 2048),
            kap=e["kap"] * e["nu"] ** 2,
            ok=e["ok"].view(2048, 2048),
            m=e["m"].view(2048, 2048),
        ),
        ROOT + f"clean_{mod}_{b}_{k}.pt",
    )
torch.save(dict(s=s, M=M), ROOT + f"ref_{mod}_{b}.pt")
print("done", round(time.time() - t0))
