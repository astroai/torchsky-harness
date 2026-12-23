"""Held-out scores on the test strip for JWST and HST bands.  Held out: JWST exposures 3 and 8; HST exposures 2 and 6 of each band.
usage: score3.py CKPT OUT THREADS CONFIG... where CONFIG = name:nJWST:nHST[:target] (target band gets no exposures when written -BAND)"""

import sys, json, time
from common import *
import tree4

tree4.set_hst({"F105W": 0.0915, "F125W": 0.1078, "F140W": 0.1240, "F160W": 0.0492})
import numpy as np

X0, X1, Y0, Y1 = 2750, 4150, 200, 4150
MG = 64
bx = (X0 - MG, X1 + MG, Y0 - MG, Y1 + MG)
JW = ("F277W", "F356W", "F444W")
SIG = {"F277W": 0.0062, "F356W": 0.0061, "F444W": 0.0084}
SJ = {0: [()], 1: [(1,), (5,), (9,)], 2: [(1, 5), (2, 9)], 4: [(1, 2, 5, 9)], 7: [(1, 2, 4, 5, 6, 7, 9)]}
SH = {0: [()], 1: [(1,), (4,), (7,)], 2: [(1, 5), (4, 7)], 5: [(1, 3, 4, 5, 7)]}


def fmap(b):
    return DATA + f"smacs/maps/b_{b}.npy" if b in JW else DATA + f"hst/maps/b_{b}.npy"


def fref(b):
    return fmap(b).replace("/b_", "/ref_b_")


def crop(a):
    return torch.nan_to_num(
        torch.from_numpy(np.array(a[..., bx[2] : bx[3], bx[0] : bx[1]]).astype(np.float32)),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )


def maps(b, A, which=0):
    m = np.load(fmap(b), mmap_mode="r")
    h, w = bx[3] - bx[2], bx[1] - bx[0]
    return sum((crop(m[k - 1, which : which + 2]) for k in A), torch.zeros(2, h, w))


class Held:
    def __init__(s, b):
        s.b = b
        s.f = 2 if b in JW else 4
        s.ref = crop(np.load(fref(b), mmap_mode="r"))
        s.n = s.ref.shape
        s.px = []
        for k in (3, 8) if b in JW else (2, 6):
            if b in JW:
                e = torch.load(DATA + f"smacs/clean_b_{b}_{k}.pt")
                X, Y = e["X"].reshape(-1), e["Y"].reshape(-1)
                q = e["ok"].reshape(-1)
                sg = SIG[b]
                d, vb, kap = e["d"].reshape(-1) / sg, e["vb"].reshape(-1) / sg**2, e["kap"] / sg
            else:
                e = torch.load(DATA + f"hst/clean_{b}_{k}.pt")
                X, Y, d, kap = e["X"], e["Y"], e["d"], e["kap"]
                vb = torch.full_like(d, e["vb"])
                q = torch.ones_like(d, dtype=torch.bool)
            q = q & (X >= X0) & (X < X1) & (Y >= Y0) & (Y < Y1)
            X, Y, d, vb = X[q] - bx[0], Y[q] - bx[2], d[q], vb[q]
            S = gather(s.ref[None], X, Y, 4)[0]
            s.px.append(
                dict(
                    X=X,
                    Y=Y,
                    d=d,
                    v=vb + kap * S.clamp(min=0),
                    vb=vb,
                    cls=torch.bucketize(S / vb.sqrt(), torch.tensor([1.0, 3.0, 10.0, 50.0, 200.0])),
                )
            )
        s.refc = F.avg_pool2d(s.ref[None, None], s.f)[0, 0]

    def cell(s, p, r):
        w = 1 / p["v"]
        f = s.f
        h, wd = s.n[0] // f, s.n[1] // f
        x = (p["X"] - (f - 1) / 2) / f
        y = (p["Y"] - (f - 1) / 2) / f
        x0, y0 = torch.floor(x), torch.floor(y)
        fx, fy = x - x0, y - y0
        x0, y0 = x0.long(), y0.long()
        a = torch.zeros(h * wd)
        c = torch.zeros(h * wd)
        for i, j, q in ((0, 0, (1 - fy) * (1 - fx)), (0, 1, (1 - fy) * fx), (1, 0, fy * (1 - fx)), (1, 1, fy * fx)):
            ii = (y0 + i).clamp(0, h - 1) * wd + (x0 + j).clamp(0, wd - 1)
            a.index_add_(0, ii, q * w * r)
            c.index_add_(0, ii, q * w)
        return (a / c.clamp(min=1e-6)).view(h, wd), c.view(h, wd)

    def score(s, S, ret=False):
        R = []
        n_, c2 = torch.zeros(6), torch.zeros(6)
        for p in s.px:
            r = p["d"] - gather(S[None], p["X"], p["Y"], 6)[0]
            c2.index_add_(0, p["cls"], r * r / p["v"])
            n_.index_add_(0, p["cls"], torch.ones_like(r))
            R.append(s.cell(p, r))
        ok = ((R[0][1] > 0.35) & (R[1][1] > 0.35)) | ((R[0][1] > 0.02) & (R[1][1] > 0.02) & (s.refc > 30))
        cr = R[0][0] * R[1][0]
        cls = torch.bucketize(s.refc, torch.tensor([1.0, 3.0, 10.0, 50.0, 200.0]))
        q = [ok & (cls == i) for i in range(6)]
        o = dict(
            chi2=[float(x) for x in c2 / n_.clamp(min=1)],
            err2=[float(cr[i].mean()) for i in q],
            se=[float(cr[i].std() / max(1, int(i.sum())) ** 0.5) for i in q],
            ncell=[int(i.sum()) for i in q],
            sig=[float((s.refc[i] ** 2).mean()) ** 0.5 for i in q],
        )
        return (o, cr, ok, cls) if ret else o


_net = {}


def run(ck, Ab, tile=512, mg=64, extra=None):
    """Ab: dict band -> exposures used"""
    if ck not in _net:
        c = torch.load(ck, weights_only=False)
        b = c["args"]["bands"].split(",")
        if c.get("kind") == 4:
            n = tree4.Rule4(c["args"]["C"])
        else:
            raise SystemExit("a rule of the first architecture, not kept here")
        n.load_state_dict(c["net"])
        n.eval()
        _net[ck] = (n, b, c["args"]["J"], c.get("kind"))
    net, bands, J, kind = _net[ck]
    bands = list(extra) if extra else bands
    dl = tree4.describe(bands)
    q = torch.stack([maps(b, Ab.get(b, ())) for b in bands])
    B, _, h, w = q.shape
    S, V = torch.zeros(B, h, w), torch.zeros(B, h, w)
    with torch.no_grad():
        for y in range(0, h, tile):
            for x in range(0, w, tile):
                y0, x0 = max(0, y - mg), max(0, x - mg)
                y1, x1 = min(h, y + tile + mg), min(w, x + tile + mg)
                p = q[:, :, y0:y1, x0:x1]
                H_, W_ = p.shape[-2:]
                p = F.pad(p, (0, (-W_) % 64, 0, (-H_) % 64))
                s, o = net(p[None, :, 0], p[None, :, 1], *dl, J) if kind == 4 else net(p[None, :, 0], p[None, :, 1], J)
                s, v = s[0, :, :H_, :W_], o[-1][2][0, :, :H_, :W_]
                yy, xx = min(tile, h - y), min(tile, w - x)
                S[:, y : y + yy, x : x + xx] = s[:, y - y0 : y - y0 + yy, x - x0 : x - x0 + xx]
                V[:, y : y + yy, x : x + xx] = v[:, y - y0 : y - y0 + yy, x - x0 : x - x0 + xx]
    return S, V, bands


if __name__ == "__main__":
    # score_strip.py CKPT OUT THREADS name:nJWST:nHST:targets[:bands]   or   name:F277W=1,F444W=7,F160W=5:targets
    ck, out, th = sys.argv[1:4]
    torch.set_num_threads(int(th))
    res = {}
    H = {}
    t0 = time.time()
    f = lambda v: " ".join(f"{x:8.3f}" for x in v)
    trained = torch.load(ck, weights_only=False)["args"]["bands"].split(",")
    for cfg in sys.argv[4:]:
        p = cfg.split(":")
        if "=" in p[1]:
            cnt = {k: int(v) for k, v in (q.split("=") for q in p[1].split(","))}
            tg = p[2].split(",")
            bands = list(cnt)
        else:
            nj, nh = int(p[1]), int(p[2])
            hide = p[3].startswith("-")
            tg = p[3].lstrip("-").split(",")
            bands = p[4].split(",") if len(p) > 4 else trained
            cnt = {b: (0 if hide and b in tg else nj if b in JW else nh) for b in bands}
        sets = {b: (SJ if b in JW else SH)[cnt[b]] for b in bands}
        reps = max(len(v) for v in sets.values())
        acc = {}
        vv = {}
        for i in range(reps):
            S, V, _ = run(ck, {b: sets[b][i % len(sets[b])] for b in bands}, extra=bands)
            for b in tg:
                if b not in H:
                    H[b] = Held(b)
                o, cr, ok, cls = H[b].score(S[bands.index(b)], ret=True)
                vc = F.avg_pool2d(V[bands.index(b)][None, None], H[b].f)[0, 0]
                o["var"] = [float(vc[ok & (cls == j)].mean()) for j in range(6)]
                acc.setdefault(b, []).append(o)
        for b in tg:
            r = {
                k: [float(np.mean([q[k][j] for q in acc[b]])) for j in range(6)] for k in ("chi2", "err2", "se", "var")
            }
            r["ncell"] = acc[b][0]["ncell"]
            r["sig"] = acc[b][0]["sig"]
            r["counts"] = cnt
            res[f"{p[0]} {b}"] = r
            print(f"{p[0]:14s} {b} err2", f(r["err2"]), " var", f(r["var"]), flush=True)
        json.dump(res, open(out, "w"))
    print("seconds", round(time.time() - t0))
