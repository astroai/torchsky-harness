"""Do the stated errors hold, and what does the last solve gain from them?  On places and exposures that no training read.
usage: eval_err.py strip|field OUT.json THREADS CKPT HEADS CONFIG...   with CONFIG = F277W=4:F277W ; for 'field' SKY_FIELD is set and the half that no training read is used"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = (
    os.environ.get("SKY_RECORD_DATA", "data") + "/"
)  # folder that holds the maps and the trained rules


import sys, json, time, math

sys.path.insert(0, HERE)
where, out, th, ck, hd = sys.argv[1:6]
if where == "strip":
    sys.path.insert(0, HERE + "/..")
    from score_final import *
else:
    sys.path.insert(0, HERE + "/../fields")
    import common

    common.CFG["strip"][0] = common.CFG["split"]
    from score import *
import tree4, rule_err, polish as P
from rule_err import Head, trunk

torch.set_num_threads(int(th))
C6 = ("<1", "1-3", "3-10", "10-50", "50-200", ">200")
EDGE = torch.tensor([1.0, 3.0, 10.0, 50.0, 200.0])
t0 = time.time()
f = lambda v: " ".join(f"{x:8.3f}" for x in v)
c = torch.load(ck, weights_only=False)
net = tree4.Rule4(32)
net.load_state_dict(c["net"])
net.eval()
heads = {}
if hd != "none":
    for k, v in torch.load(hd, weights_only=False)["heads"].items():
        heads[k] = Head()
        heads[k].load_state_dict(v)
        heads[k].eval()
STR = where == "strip"
JWS = ("F277W", "F356W", "F444W")
HE = (lambda b: (3, 8) if b in JWS else (2, 6)) if STR else (lambda b: HELD[b])
sets = (lambda b, n: (SJ if b in JWS else SH)[n]) if STR else (lambda b, n: SETS[b][n])


def run_all(use, tile=512, mg=64):
    bands = list(use)
    rho = torch.tensor([1.0 if STR else TRAIN[b] / SIG[b] for b in bands])
    dl = tree4.describe(bands)
    q = (
        torch.stack([maps(b, use[b]) for b in bands])
        * torch.stack([rho, rho**2], 1)[:, :, None, None]
    )
    B, _, h, w = q.shape
    S = torch.zeros(B, h, w)
    V = {k: torch.zeros(B, h, w) for k in ("old", *heads)}
    with torch.no_grad():
        for y in range(0, h, tile):
            for x in range(0, w, tile):
                y0, x0 = max(0, y - mg), max(0, x - mg)
                y1, x1 = min(h, y + tile + mg), min(w, x + tile + mg)
                p = q[:, :, y0:y1, x0:x1]
                H_, W_ = p.shape[-2:]
                p = F.pad(p, (0, (-W_) % 64, 0, (-H_) % 64))
                s, o, z = trunk(net, p[None, :, 0], p[None, :, 1], *dl, 7)
                v = o[-1][2]
                yy, xx = min(tile, h - y), min(tile, w - x)
                cut = lambda a: a[0, :, y - y0 : y - y0 + yy, x - x0 : x - x0 + xx]
                S[:, y : y + yy, x : x + xx] = cut(s)
                V["old"][:, y : y + yy, x : x + xx] = cut(v)
                for k, hh in heads.items():
                    V[k][:, y : y + yy, x : x + xx] = cut(
                        hh(z, s, v, p[None, :, 1], dl[0])
                    )
    return S * rho[:, None, None], {
        k: v * (rho**2)[:, None, None] for k, v in V.items()
    }


def polish2(S, v0, b, ks, passes=2, iters=20, cell=True):
    """the last solve with prior variance v0 of the sky (of its mean over 2 x 2 cells if cell), and the variance of that mean that is left:
    v mean_k |K B|^2 / (1 + W v |K|^2), B the 2 x 2 mean, W averaged over the blur"""
    K = (
        torch.load(DATA + f"smacs/K_b_{b}.pt")
        if STR
        else torch.load(P.ROOT + f"K_b_{b}.pt")
    )
    KB = F.avg_pool2d(F.pad(K, (1, 1, 1, 1))[None, None], 2, 1)[0, 0]
    k2 = float(((KB if cell else K) ** 2).sum())
    S0 = S
    v = (v0 / k2).clamp(min=1e-12)
    x = None
    for p in range(passes):
        G, W = P.record4(S, b, ks, bx, SIG[b], 0.0)
        v_ = torch.where(W == 0, 1e-12, v)
        W = W.clamp(min=0)
        x, d = P.solve(S0, v_, G + W * (S - S0), W, K, iters, x)
        S = S0 + d
    n, m = S.shape
    hh = K.shape[-1] // 2
    L = [int(2 ** math.ceil(math.log2(t + 2 * hh))) for t in (n, m)]
    K2 = torch.fft.rfft2(K**2, s=L)
    Ws = P.conv(W, K2, L, hh, True).clamp(min=0) / float((K**2).sum())
    Kh = torch.fft.fft2(K, s=(128, 128)).abs() ** 2
    Bh = torch.fft.fft2(torch.full((2, 2), 0.25), s=(128, 128)).abs() ** 2
    lt = torch.linspace(-12, 12, 121)
    tab = torch.stack([(Kh * Bh / (1 + math.exp(float(u)) * Kh)).mean() for u in lt])
    u = ((torch.log((Ws * v).clamp(min=1e-6)) + 12) / 0.2).clamp(0, 119.999)
    i = u.long()
    fr = u - i
    g = tab[i] * (1 - fr) + tab[i + 1] * fr
    return S, v * g


def boot(num, den, ok, cls, seed=0):
    """sum num / sum den per class with a 68% interval over blocks of 2 arcseconds"""
    h, w = num.shape
    s = 32
    blk = (
        (torch.arange(h) // s)[:, None] * (w // s + 1) + (torch.arange(w) // s)[None]
    ).expand(h, w)
    nb = int(blk.max()) + 1
    g = torch.Generator().manual_seed(seed)
    r = {}
    for q, name in enumerate(C6):
        m = ok & (cls == q)
        if int(m.sum()) < 200:
            r[name] = [float("nan")] * 3
            continue
        a, b = (torch.zeros(nb).index_add_(0, blk[m], x[m]) for x in (num, den))
        ix = torch.randint(0, nb, (2000, nb), generator=g)
        e = a[ix].sum(1) / b[ix].sum(1)
        r[name] = [float(a.sum() / b.sum())] + [
            float(x) for x in torch.quantile(e, torch.tensor([0.16, 0.84]))
        ]
    return r


def KP(b):
    return next(
        p
        for p in (
            DATA + f"smacs/K_b_{b}.pt",
            DATA + f"smacs/K_{b}.pt",
        )
        if __import__("os").path.exists(p)
    )


H = {}
res = {}
HM = {}
for cfg in sys.argv[6:]:
    cc, tg = cfg.split(":")[:2]
    cnt = {k: int(v) for k, v in (q.split("=") for q in cc.split(","))}
    reps = max(len(sets(b, n)) for b, n in cnt.items())
    acc = {}
    crs = {}
    for i in range(reps):
        use = {b: sets(b, n)[i % len(sets(b, n))] for b, n in cnt.items()}
        S, V = run_all(use)
        for b in tg.split(","):
            j = list(use).index(b)
            if b not in H:
                H[b] = Held(b)
                (D1, O1), (D2, O2) = (maps(b, [k], 2) for k in HE(b))
                m = torch.zeros_like(D1, dtype=torch.bool)
                m[MG:-MG, MG:-MG] = True
                q4 = lambda a: F.avg_pool2d(a[None, None], 2)[0, 0] * 4
                HM[b] = (
                    D1,
                    O1,
                    D2,
                    O2,
                    (q4(m.float()) > 3.5) & (q4(O1) > 0.3) & (q4(O2) > 0.3),
                    torch.bucketize(q4(H[b].ref) / 4, EDGE),
                )
            D1, O1, D2, O2, mk, cl = HM[b]
            sc = (lambda Z: H[b].score(Z, ret=True)) if STR else H[b].score
            s = S[j]
            o, cr, ok, cls = sc(s)
            q4 = lambda a: F.avg_pool2d(a[None, None], 2)[0, 0] * 4
            PP = q4(O1) * q4(O2)
            G = q4(D1 - O1 * s) * q4(D2 - O2 * s)
            pool = lambda a: F.avg_pool2d(a[None, None], H[b].f)[0, 0]
            crs.setdefault((b, "rule"), []).append(cr)
            for k, v in V.items():
                vv = v[j] + (0.03 * s) ** 2 if k == "old" else v[j]
                acc.setdefault((b, "rule, " + k), []).append(
                    (PP * q4(vv) / 4, G, mk, cl, pool(vv), cr, ok, cls)
                )
                if cnt[b] and b in JWS:
                    Z, vz = polish2(s, vv, b, use[b], cell=k != "old")
                    _, c2, _, _ = sc(Z)
                    G2 = q4(D1 - O1 * Z) * q4(D2 - O2 * Z)
                    acc.setdefault((b, "solved, " + k), []).append(
                        (PP * q4(vz) / 4, G2, mk, cl, pool(vz), c2, ok, cls)
                    )
                    crs.setdefault((b, "solved, " + k), []).append(c2)
    mean = lambda l: sum(l) / len(l)
    for (b, k), l in acc.items():
        A = [mean([q[i] for q in l]) for i in (0, 1, 4, 5)]
        mk, cl, ok, cls = l[0][2], l[0][3], l[0][6], l[0][7]
        r = dict(
            err2=[float(A[3][ok & (cls == q)].mean()) for q in range(6)],
            maps=boot(A[0], A[1], mk, cl),
            cells=boot(A[2], A[3], ok, cls),
        )
        if k.startswith("solved") and k != "solved, old":
            r["against_old"] = boot(A[3], mean(crs[b, "solved, old"]), ok, cls)
        res[f"{cc} {b} {k}"] = r
        print(
            f"{cc} {b} {k:18s} err2",
            f(r["err2"]),
            "| stated/actual maps",
            f([v[0] for v in r["maps"].values()]),
            " pixels",
            f([v[0] for v in r["cells"].values()]),
            ("| err2 against old " + f([v[0] for v in r["against_old"].values()]))
            if "against_old" in r
            else "",
            round(time.time() - t0),
            flush=True,
        )
    json.dump(res, open(out, "w"), indent=1)
