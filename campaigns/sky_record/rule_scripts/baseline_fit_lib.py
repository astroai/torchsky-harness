"""Held-out score on the test strip (module b, x 2750..4150, y 200..4150; never used in training). Exposures 3 and 8 held out."""

import sys, json, time
from common import *
import numpy as np

X0, X1, Y0, Y1 = 2750, 4150, 200, 4150
MG = 64
HELD = (3, 8)
bx = (X0 - MG, X1 + MG, Y0 - MG, Y1 + MG)
SIG = {"F277W": 0.0062, "F356W": 0.0061, "F444W": 0.0084}
MD = DATA + "smacs/maps/"
SETS = {1: [(1,), (5,), (9,)], 2: [(1, 5), (2, 9)], 4: [(1, 2, 5, 9)], 7: [(1, 2, 4, 5, 6, 7, 9)]}
CL = [(-1e9, 1), (1, 3), (3, 10), (10, 50), (50, 200), (200, 1e9)]
CN = ["<1", "1-3", "3-10", "10-50", "50-200", ">200"]


class Held:
    def __init__(s, b):
        s.b = b
        ref = torch.from_numpy(np.array(np.load(f"{MD}ref_b_{b}.npy", mmap_mode="r")[bx[2] : bx[3], bx[0] : bx[1]]))
        s.px = []
        n = (ref.shape[0], ref.shape[1])
        s.n = n
        for k in HELD:
            e = torch.load(DATA + f"smacs/clean_b_{b}_{k}.pt")
            X = e["X"].reshape(-1)
            Y = e["Y"].reshape(-1)
            q = e["ok"].reshape(-1) & (X >= X0) & (X < X1) & (Y >= Y0) & (Y < Y1)
            X = X[q] - bx[0]
            Y = Y[q] - bx[2]
            sg = SIG[b]
            S = gather(ref[None], X, Y, 4)[0]
            vb = e["vb"].reshape(-1)[q] / sg**2
            v = vb + e["kap"] / sg * S.clamp(min=0)
            s.px.append(
                dict(
                    X=X,
                    Y=Y,
                    d=e["d"].reshape(-1)[q] / sg,
                    v=v,
                    vb=vb,
                    S=S,
                    cls=torch.bucketize(S / vb.sqrt(), torch.tensor([1.0, 3.0, 10.0, 50.0, 200.0])),
                )
            )
        s.refc = F.avg_pool2d(ref[None, None], 2)[0, 0]

    def cell(s, p, r):  # weighted mean of residuals on 0.064" cells
        w = 1 / p["v"]
        h, wd = s.n[0] // 2, s.n[1] // 2
        x = (p["X"] - 0.5) / 2
        y = (p["Y"] - 0.5) / 2
        x0 = torch.floor(x)
        y0 = torch.floor(y)
        fx = x - x0
        fy = y - y0
        x0 = x0.long()
        y0 = y0.long()
        a = torch.zeros(h * wd)
        c = torch.zeros(h * wd)
        for i, j, q in ((0, 0, (1 - fy) * (1 - fx)), (0, 1, (1 - fy) * fx), (1, 0, fy * (1 - fx)), (1, 1, fy * fx)):
            ii = (y0 + i).clamp(0, h - 1) * wd + (x0 + j).clamp(0, wd - 1)
            a.index_add_(0, ii, q * w * r)
            c.index_add_(0, ii, q * w)
        return (a / c.clamp(min=1e-6)).view(h, wd), c.view(h, wd)

    def score(s, S):
        out = {}
        R = []
        n_ = torch.zeros(6)
        c2 = torch.zeros(6)
        for p in s.px:
            r = p["d"] - gather(S[None], p["X"], p["Y"], 6)[0]
            c2.index_add_(0, p["cls"], r * r / p["v"])
            n_.index_add_(0, p["cls"], torch.ones_like(r))
            R.append(s.cell(p, r))
        ok = (R[0][1] > 0.35) & (R[1][1] > 0.35) | ((R[0][1] > 0.02) & (R[1][1] > 0.02) & (s.refc > 30))
        cr = R[0][0] * R[1][0]
        cls = torch.bucketize(s.refc, torch.tensor([1.0, 3.0, 10.0, 50.0, 200.0]))
        e = [float(cr[ok & (cls == i)].mean()) for i in range(6)]
        ne = [int((ok & (cls == i)).sum()) for i in range(6)]
        # relative error for bright classes: error rms / signal rms
        sig = [float((s.refc[ok & (cls == i)] ** 2).mean()) ** 0.5 for i in range(6)]
        return dict(chi2=[float(x) for x in c2 / n_.clamp(min=1)], n=[int(x) for x in n_], err2=e, ncell=ne, sig=sig)


def maps(bands, A, which):
    out = []
    for b in bands:
        m = np.load(f"{MD}b_{b}.npy", mmap_mode="r")
        out.append(
            sum(
                torch.from_numpy(np.array(m[k - 1, which : which + 2, bx[2] : bx[3], bx[0] : bx[1]]).astype(np.float32))
                for k in A
            )
        )
    return torch.stack(out)  # (B,2,h,w)


def coadd(b, A, sg):
    D, W = maps([b], A, 0)[0]
    r = int(4 * sg) + 1
    g = torch.exp(-0.5 * (torch.arange(-r, r + 1) / sg) ** 2)
    g = g / g.sum()
    f = lambda z: F.conv2d(
        F.conv2d(z[None, None], g[None, None, :, None], padding=(r, 0)), g[None, None, None, :], padding=(0, r)
    )[0, 0]
    return f(D) / f(W).clamp(min=1e-4)


def mlpos(b, A, stops, l1=0.0):
    D, O = maps([b], A, 2)[0]
    K = torch.load(DATA + f"smacs/K_b_{b}.pt")
    h, w = D.shape
    Lh, Lw = [int(2 ** math.ceil(math.log2((v + 48) / 9)) * 9) for v in (h, w)]
    Kh = torch.fft.rfft2(K, s=(Lh, Lw))
    hh = K.shape[-1] // 2
    A_ = lambda s: torch.fft.irfft2(torch.fft.rfft2(s, s=(Lh, Lw)) * Kh, s=(Lh, Lw))[hh : hh + h, hh : hh + w]

    def At(r):
        z = torch.zeros(Lh, Lw)
        z[hh : hh + h, hh : hh + w] = r
        return torch.fft.irfft2(torch.fft.rfft2(z) * Kh.conj(), s=(Lh, Lw))[:h, :w]

    lip = At(O.clamp(min=0) * A_(torch.ones(h, w)))
    lip = lip.clamp(min=0.05 * float(lip.median()))
    s = coadd(b, A, 1.5).clamp(min=0)
    z = s
    tk = 1.0
    out = {}
    for it in range(max(stops)):
        g = At(O * A_(z) - D) + l1
        sn = (z - g / lip).clamp(min=0)
        tn = (1 + math.sqrt(1 + 4 * tk * tk)) / 2
        if ((z - sn) * (sn - s)).sum() > 0:
            tn = 1.0
            z = sn
        else:
            z = sn + (tk - 1) / tn * (sn - s)
        s = sn
        tk = tn
        if it + 1 in stops:
            out[it + 1] = A_(s)
    return out
