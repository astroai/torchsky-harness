"""Predictions of the held-out long-wave exposures of protocol v1 in the One Sky box, from the training exposures alone.
usage: box_predict.py CKPT|coadd:WIDTH OUTDIR THREADS [bands] [solve]   With "solve", the exact solve with the blur follows the rule.  The sky comes from the 7 training exposures per filter.  On the held-out exposure only background (quadratic), affine and gain are fitted,
on one half of interleaved 4 x 4 blocks to predict the other half, as torchsky's predict_exposure(cross_fit=True) does (which also fits a kernel code and stripes)."""

import sys, os, json, time
from common import *
import numpy as np, tree4
from polish import polish

tree4.set_hst({"F105W": 0.0915, "F125W": 0.1078, "F140W": 0.1240, "F160W": 0.0492})
SIG = {"F277W": 0.0062, "F356W": 0.0061, "F444W": 0.0084}
HELD = {"F277W": (4, 7), "F356W": (3, 5), "F444W": (2, 3)}
bx = (1536, 2752, 1600, 2816)
D = DATA + "protocol_v1/"


def maps(b, A, which=0):
    m = np.load(DATA + f"smacs/maps/b_{b}.npy", mmap_mode="r")
    q = np.zeros((2, bx[3] - bx[2], bx[1] - bx[0]), np.float32)
    for k in A:
        q += np.nan_to_num(
            m[k - 1, which : which + 2, bx[2] : bx[3], bx[0] : bx[1]].astype(np.float32), posinf=0, neginf=0
        )
    return torch.from_numpy(q)


def rule(ck, q, bands):
    c = torch.load(ck, weights_only=False)
    J = c["args"]["J"]
    if c.get("kind") == 4:
        net = tree4.Rule4(c["args"]["C"])
        net.load_state_dict(c["net"])
        f = lambda D_, W_: net(D_, W_, *tree4.describe(bands), J)
    else:
        raise SystemExit("a rule of the first architecture, not kept here")
    with torch.no_grad():
        s, o = f(q[None, :, 0], q[None, :, 1])
    return s[0], o[-1][2][0]


def slopes(S, modes=0):
    """the sky, its two slopes, and the changes that blur numbers make: width, two ellipticities, two for the wings"""
    d = lambda z, a: (torch.roll(z, -1, a) - torch.roll(z, 1, a)) / 2
    dd = lambda z, a: torch.roll(z, -1, a) + torch.roll(z, 1, a) - 2 * z
    gx, gy = torch.zeros_like(S), torch.zeros_like(S)
    gx[:, 1:-1] = (S[:, 2:] - S[:, :-2]) / 2
    gy[1:-1] = (S[2:] - S[:-2]) / 2
    out = [S, gx, gy]
    if modes:
        xx, yy = dd(S, 1), dd(S, 0)
        L = xx + yy
        LL = dd(L, 1) + dd(L, 0)
        out += [L, xx - yy, 2 * d(d(S, 0), 1), LL, dd(LL, 1) + dd(LL, 0)][:modes]
    return torch.stack(out)


def adjust(S, b, k, modes=0):
    """prediction of exposure k of band b in raw units on the protocol's cut, nuisances cross-fitted; modes: blur numbers per exposure"""
    r = f"jw02736001001_{VIS[b]}_{k:05d}_nrcblong"
    z = np.load(f"{D}xpred/{r}.npz")
    y0, x0 = int(z["y0"]), int(z["x0"])
    ny, nx = z["data"].shape
    sl = (slice(y0, y0 + ny), slice(x0, x0 + nx))
    e = torch.load(DATA + f"smacs/clean_b_{b}_{k}.pt", mmap=True)
    raw = torch.from_numpy(z["data"])
    X, Y = (e["X"][sl] - bx[0]).reshape(-1), (e["Y"][sl] - bx[2]).reshape(-1)
    d = e["d"][sl].reshape(-1) / SIG[b]
    bgv = raw.reshape(-1) / SIG[b] - d
    ok = e["ok"][sl].reshape(-1) & torch.from_numpy(z["valid"]).reshape(-1)
    vb = e["vb"][sl].reshape(-1) / SIG[b] ** 2
    kap = e["kap"] / SIG[b]
    st = slopes(S, modes)
    i, j = torch.meshgrid(torch.arange(ny), torch.arange(nx), indexing="ij")
    half = (((i // 4) + (j // 4)) % 2).reshape(-1)
    u = torch.stack([torch.ones(ny * nx), 2 * j.reshape(-1) / nx - 1, 2 * i.reshape(-1) / ny - 1], -1)
    P = torch.cat([u, (u[:, 1] * u[:, 2])[:, None], u[:, 1:] ** 2], 1)
    out = torch.zeros(ny * nx)
    par = []
    for h in (0, 1):
        dx, dy = torch.zeros(ny * nx), torch.zeros(ny * nx)
        q = torch.zeros(6)
        for it in range(3):
            G = gather(st, X + dx, Y + dy, 6)
            fit = ok & (half == h)
            v = vb + kap * G[0].clamp(min=0) + (0.02 * G[0]) ** 2
            A = torch.cat([G[1][:, None] * u, G[2][:, None] * u, G[0][:, None], P, G[3:].T], 1).double()
            rr = (d - G[0]).double()
            w = torch.ones_like(rr)
            for _ in range(6):
                ww = (w / v)[fit]
                N = (A[fit] * ww[:, None]).T @ A[fit]
                c = torch.linalg.solve(N + 1e-9 * torch.diag(torch.diagonal(N)), (A[fit] * ww[:, None]).T @ rr[fit])
                t = ((rr - A @ c) / v.sqrt()).abs()
                w = torch.where(t < 3, 1.0, 3 / t)
            dx = dx + (u.double() @ c[:3]).float()
            dy = dy + (u.double() @ c[3:6]).float()
        G = gather(st, X + dx, Y + dy, 6)
        fin = (G[0] * (1 + c[6]) + (P.double() @ c[7:13]) + (G[3:].T.double() @ c[13:])).float()
        out = torch.where(half != h, fin, out)
        par.append(
            [round(float(c[6]), 4), round(float(dx.mean()) * 32, 2), round(float(dy.mean()) * 32, 2)]
            + [round(float(v), 3) for v in c[13:]]
        )
    return r, ((out + bgv) * SIG[b]).view(ny, nx).numpy(), sl, par


if __name__ == "__main__":
    ck, out, th = sys.argv[1:4]
    torch.set_num_threads(int(th))
    bands = (sys.argv[4] if len(sys.argv) > 4 else "F277W,F356W,F444W").split(",")
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    q = torch.stack([maps(b, [k for k in range(1, 10) if k not in HELD[b]]) for b in bands])
    print("maps", round(time.time() - t0, 1))
    t1 = time.time()
    if ck.startswith("coadd"):
        from baseline_coadd import blur

        sg = float(ck.split(":")[1])
        S = torch.stack([blur(m[0], sg) / blur(m[1], sg).clamp(min=0.02 * float(m[1].median() + 1e-3)) for m in q])
    else:
        S, V = rule(ck, q, bands)
        print("rule", round(time.time() - t1, 1), "s")
    if "solve" in sys.argv:
        S = torch.stack(
            [
                polish(S[i], V[i], b, [k for k in range(1, 10) if k not in HELD[b]], bx, SIG[b])
                for i, b in enumerate(bands)
            ]
        )
    print("sky of the box", tuple(S.shape), round(time.time() - t1, 1), "s", flush=True)
    for i, b in enumerate(bands):
        for k in HELD[b]:
            r, m, sl, par = adjust(S[i], b, k)
            full = np.full((2048, 2048), np.nan, np.float32)
            full[sl] = m
            np.savez_compressed(f"{out}/{r}.npz", model=full, model_valid=np.isfinite(full))
            print(b, k, "gain-1, shift mas per half", par, round(time.time() - t0, 1), flush=True)
