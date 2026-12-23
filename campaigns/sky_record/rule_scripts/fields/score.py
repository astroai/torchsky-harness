"""Held-out scores on another field, with the weights as they were trained on the cluster field: nothing is fitted here.
The rule alone, the rule and the exact solve, and two classical skies: coadds of six widths and positive deconvolution stopped at three lengths.
usage: score.py CKPT OUT.json THREADS UNITS CONFIG...   with CONFIG = name:F277W=1,F444W=4:targets  or  classic:BAND:n,n
UNITS is 'train' (the rule reads the sky in the units of its training field, so a deeper exposure is a larger weight) or 'own' (units of this
field's own noise, told to the rule by the number that describes the band's noise)."""

import sys, json, time
from common import *
import polish as P, numpy as np

sys.path.append(str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import tree4

tree4.set_hst({"F105W": 0.0915, "F125W": 0.1078, "F140W": 0.1240, "F160W": 0.0492})
TRAIN = dict(tree4.SIGMA)
SIG = {b: json.load(open(ROOT + f"sig_{b}.json")) for b in BANDS}
X0, X1, Y0, Y1 = CFG["strip"]
MG = 64
bx = (X0 - MG, X1 + MG, Y0 - MG, Y1 + MG)
HELD = {b: tuple(v) for b, v in CFG["held"].items()}
SETS = {b: {int(n): [tuple(a) for a in v] for n, v in s.items()} for b, s in CFG["sets"].items()}
C6 = ("<1", "1-3", "3-10", "10-50", "50-200", ">200")
EDGE = torch.tensor([1.0, 3.0, 10.0, 50.0, 200.0])


def crop(a):
    return torch.nan_to_num(
        torch.from_numpy(np.array(a[..., bx[2] : bx[3], bx[0] : bx[1]]).astype(np.float32)),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )


def maps(b, A, which=0):
    m = np.load(ROOT + f"maps/b_{b}.npy", mmap_mode="r")
    return sum((crop(m[k - 1, which : which + 2]) for k in A), torch.zeros(2, bx[3] - bx[2], bx[1] - bx[0]))


class Held:
    def __init__(s, b):
        s.f = 2
        s.ref = crop(np.load(ROOT + f"maps/ref_b_{b}.npy", mmap_mode="r"))
        s.n = s.ref.shape
        s.px = []
        for k in HELD[b]:
            e = torch.load(ROOT + f"clean_b_{b}_{k}.pt")
            X, Y = e["X"].reshape(-1), e["Y"].reshape(-1)
            q = e["ok"].reshape(-1) & (X >= X0) & (X < X1) & (Y >= Y0) & (Y < Y1)
            X, Y, d, vb = (
                X[q] - bx[0],
                Y[q] - bx[2],
                e["d"].reshape(-1)[q] / SIG[b],
                e["vb"].reshape(-1)[q] / SIG[b] ** 2,
            )
            S = gather(s.ref[None], X, Y, 4)[0]
            s.px.append(
                dict(X=X, Y=Y, d=d, v=vb + e["kap"] / SIG[b] * S.clamp(min=0), cls=torch.bucketize(S / vb.sqrt(), EDGE))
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

    def score(s, S):
        R = []
        n_, c2 = torch.zeros(6), torch.zeros(6)
        for p in s.px:
            r = p["d"] - gather(S[None], p["X"], p["Y"], 6)[0]
            c2.index_add_(0, p["cls"], r * r / p["v"])
            n_.index_add_(0, p["cls"], torch.ones_like(r))
            R.append(s.cell(p, r))
        ok = ((R[0][1] > 0.35) & (R[1][1] > 0.35)) | ((R[0][1] > 0.02) & (R[1][1] > 0.02) & (s.refc > 30))
        cr = R[0][0] * R[1][0]
        cls = torch.bucketize(s.refc, EDGE)
        q = [ok & (cls == i) for i in range(6)]
        east = (
            torch.arange(cr.shape[1]) >= (CFG["split"] - bx[0]) // s.f
        )  # the half of the field that a later training must not read
        return (
            dict(
                chi2=[float(x) for x in c2 / n_.clamp(min=1)],
                err2=[float(cr[i].mean()) for i in q],
                ncell=[int(i.sum()) for i in q],
                half=[float(cr[i & east].mean()) for i in q],
                nhalf=[int((i & east).sum()) for i in q],
            ),
            cr,
            ok,
            cls,
        )


def ratio(a, b, ok, cls, seed=0):
    """squared error of a over that of b per class, with a 68% interval from a bootstrap over blocks of 2 arcseconds"""
    h, w = a.shape
    blk = ((torch.arange(h) // 32)[:, None] * (w // 32 + 1) + (torch.arange(w) // 32)[None]).expand(h, w)
    nb = int(blk.max()) + 1
    g = torch.Generator().manual_seed(seed)
    r = {}
    for q, name in enumerate(C6):
        m = ok & (cls == q)
        if int(m.sum()) < 200:
            continue
        s, t = (torch.zeros(nb).index_add_(0, blk[m], x[m]) for x in (a, b))
        ix = torch.randint(0, nb, (2000, nb), generator=g)
        e = s[ix].sum(1) / t[ix].sum(1)
        r[name] = [float(s.sum() / t.sum())] + [float(x) for x in torch.quantile(e, torch.tensor([0.16, 0.84]))]
    return r


def rule(ck, use, units, tile=512, mg=64):
    c = torch.load(ck, weights_only=False)
    net = tree4.Rule4(c["args"]["C"])
    net.load_state_dict(c["net"])
    net.eval()
    bands = list(use)
    rho = torch.tensor([TRAIN[b] / SIG[b] if units == "train" else 1.0 for b in bands])
    if units == "own":
        tree4.SIGMA.update({b: SIG[b] for b in bands})
    dl = tree4.describe(bands)
    q = torch.stack([maps(b, use[b]) for b in bands]) * torch.stack([rho, rho**2], 1)[:, :, None, None]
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
                s, o = net(p[None, :, 0], p[None, :, 1], *dl, c["args"]["J"])
                s, v = s[0, :, :H_, :W_], o[-1][2][0, :, :H_, :W_]
                yy, xx = min(tile, h - y), min(tile, w - x)
                S[:, y : y + yy, x : x + xx] = s[:, y - y0 : y - y0 + yy, x - x0 : x - x0 + xx]
                V[:, y : y + yy, x : x + xx] = v[:, y - y0 : y - y0 + yy, x - x0 : x - x0 + xx]
    return S * rho[:, None, None], V * (rho**2)[:, None, None]


def blur(z, sg):
    r = int(3.5 * sg) + 1
    g = torch.exp(-0.5 * (torch.arange(-r, r + 1) / sg) ** 2)
    g = g / g.sum()
    return F.conv2d(
        F.conv2d(z[None, None], g[None, None, :, None], padding=(r, 0)), g[None, None, None, :], padding=(0, r)
    )[0, 0]


def coadd(b, A, sg):
    q = maps(b, A)
    d, w = blur(q[0], sg), blur(q[1], sg)
    return d / w.clamp(min=0.02 * float(w.median()))


def positive(b, A, stops):
    """accelerated projected gradient on the order-4 record, the sky behind the blur kept positive; the blurred sky at each stop"""
    D, O = maps(b, A, 2)
    O = O.clamp(min=0)
    K = torch.load(ROOT + f"K_b_{b}.pt")
    n, m = D.shape
    hh = K.shape[-1] // 2
    L = [int(2 ** math.ceil(math.log2(t + 2 * hh))) for t in (n, m)]
    Kf = torch.fft.rfft2(K, s=L)
    A_ = lambda z: P.conv(z, Kf, L, hh)
    At = lambda z: P.conv(z, Kf, L, hh, True)
    lip = At(O * A_(torch.ones(n, m)))
    lip = lip.clamp(min=1e-2 * float(lip.median()))
    s = torch.where(O > 0, D / O.clamp(min=1e-9), torch.zeros_like(D)).clamp(min=0)
    s = blur(s, 1.5)
    z = s
    tk = 1.0
    out = {}
    for it in range(1, max(stops) + 1):
        sn = (z - At(O * A_(z) - D) / lip).clamp(min=0)
        tn = (1 + math.sqrt(1 + 4 * tk * tk)) / 2
        if ((z - sn) * (sn - s)).sum() > 0:
            tn = 1.0
            z = sn
        else:
            z = sn + (tk - 1) / tn * (sn - s)
        s = sn
        tk = tn
        if it in stops:
            out[it] = A_(s)
    return out


if __name__ == "__main__":
    ck, out, th, units = sys.argv[1:5]
    torch.set_num_threads(int(th))
    t0 = time.time()
    H = {}
    res = {}
    f = lambda v: " ".join(f"{x:9.4f}" for x in v)
    keep = {}
    for cfg in sys.argv[5:]:
        p = cfg.split(":")
        if p[0] == "classic":
            b = p[1]
            H.setdefault(b, Held(b))
            for n in map(int, p[2].split(",")):
                al = {}
                for A in SETS[b][n]:
                    for sg in (0.7, 1.0, 1.5, 2.2, 3.2, 4.5):
                        o = H[b].score(coadd(b, A, sg))[0]
                        al.setdefault(f"coadd {sg}", []).append(o["err2"] + o["half"])
                    for it, Z in positive(b, A, (10, 20, 40)).items():
                        o = H[b].score(Z)[0]
                        al.setdefault(f"positive {it}", []).append(o["err2"] + o["half"])
                al = {k: np.mean(v, 0).tolist() for k, v in al.items()}
                r = dict(all=al)
                for kind in ("coadd", "positive"):
                    q = [min(v[j] for k, v in al.items() if k.startswith(kind)) for j in range(12)]
                    r[kind], r[kind + " half"] = q[:6], q[6:]
                    r[kind + " setting"] = [
                        min((k for k in al if k.startswith(kind)), key=lambda k: al[k][j]) for j in range(6)
                    ]
                    print(
                        b,
                        "n",
                        n,
                        f"{kind:9s}",
                        f(r[kind]),
                        " half",
                        f(r[kind + " half"]),
                        round(time.time() - t0),
                        flush=True,
                    )
                res[f"{b} n{n} classic"] = r
        else:
            cnt = {k: int(v) for k, v in (q.split("=") for q in p[1].split(","))}
            reps = max(len(SETS[b][n]) for b, n in cnt.items())
            acc = {}
            for i in range(reps):
                use = {b: SETS[b][n][i % len(SETS[b][n])] for b, n in cnt.items()}
                S, V = rule(ck, use, units)
                for b in p[2].split(","):
                    H.setdefault(b, Held(b))
                    j = list(use).index(b)
                    for kind in ("rule", "solved"):
                        Z = S[j] if kind == "rule" else P.polish(S[j], V[j], b, use[b], bx, SIG[b])
                        o, cr, ok, cls = H[b].score(Z)
                        V_ = F.avg_pool2d((V[j] + (0.03 * S[j]) ** 2)[None, None], 2)[0, 0]
                        o["var"] = [float(V_[ok & (cls == q)].mean()) for q in range(6)]
                        acc.setdefault((b, kind), []).append(o)
                        c = keep.setdefault((p[0], b, kind), [torch.zeros_like(cr), ok, cls])
                        c[0] += cr / reps
            for (b, kind), a in acc.items():
                r = {
                    k: [float(np.mean([q[k][j] for q in a])) for j in range(6)] for k in ("chi2", "err2", "var", "half")
                }
                r.update(ncell=a[0]["ncell"], nhalf=a[0]["nhalf"], counts=cnt)
                res[f"{p[0]} {b} {kind}"] = r
                print(
                    f"{p[0]:12s} {b} {kind:6s} err2",
                    f(r["err2"]),
                    " half",
                    f(r["half"]),
                    " var",
                    f(r["var"]),
                    round(time.time() - t0),
                    flush=True,
                )
        json.dump(dict(sigma=SIG, units=units, strip=CFG["strip"], scores=res), open(out, "w"), indent=1)
