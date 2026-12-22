"""A band with no exposure at the place, on parts of the sky that no training read: the network of colours against a power law, against one flux ratio per
brightness class (learned on the training region of the same field, or picked afterwards on the answer), and against the rule itself.
usage: eval_colour.py strip|field OUT.json THREADS CKPT COLOUR CONFIG...   with CONFIG = F444W=7,F160W=5:F277W"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))


import sys, json, time, math

sys.path.insert(0, HERE)
where, out, th, ck, cn = sys.argv[1:6]
if where == "strip":
    sys.path.insert(0, HERE + "/..")
    from score_final import *
else:
    sys.path.insert(0, HERE + "/../fields")
    import common

    common.CFG["strip"][0] = common.CFG["split"]
    from score import *
import places as PL_
from places import (
    alone,
    SIGMA,
    LAM,
    JW as JWS,
    rho as rho_,
    ref as ref_,
    BANDS,
    REG,
    PRE,
)
from colour_net import Colour
import tree4

torch.set_num_threads(int(th))
STR = where == "strip"
m = "b" if STR else ("deep" if "deep" in ROOT else "group")
sets = (lambda b, n: (SJ if b in JWS else SH)[n]) if STR else (lambda b, n: SETS[b][n])
net = tree4.Rule4(32)
net.load_state_dict(torch.load(ck, weights_only=False)["net"])
net.eval()
CN = {k: Colour() for k in ("home", "all")}
w_ = torch.load(cn, weights_only=False)["nets"]
[CN[k].load_state_dict(w_[k]) for k in CN]
t0 = time.time()
E = torch.tensor([1.0, 3.0, 10.0, 50.0, 200.0])
f = lambda v: " ".join(f"{x:7.3f}" for x in v)
H = {}
res = {}


def blur(z, sg):
    r = int(3.5 * sg) + 1
    g = torch.exp(-0.5 * (torch.arange(-r, r + 1) / sg) ** 2)
    g = g / g.sum()
    return F.conv2d(
        F.conv2d(z[None, None], g[None, None, :, None], padding=(r, 0)),
        g[None, None, None, :],
        padding=(0, r),
    )[0, 0]


def sky(b, A):
    r = rho_(m, b)
    q = maps(b, A)
    return alone(
        net, torch.stack([q[0] * r, q[1] * r * r]), b
    )  # in the units of the first field


def tiled(net, S, e, bands, tg, tile=512, mg=32):
    """the network of colours in tiles, which bounds the memory"""
    h, w = S.shape[-2:]
    A, B = torch.zeros(h, w), torch.zeros(h, w)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y0, x0 = max(0, y - mg), max(0, x - mg)
            a, b = net(
                S[None, :, y0 : y + tile + mg, x0 : x + tile + mg],
                e[None, :, y0 : y + tile + mg, x0 : x + tile + mg],
                bands,
                tg,
            )
            yy, xx = min(tile, h - y), min(tile, w - x)
            c = (slice(y - y0, y - y0 + yy), slice(x - x0, x - x0 + xx))
            A[y : y + yy, x : x + xx] = a[0].squeeze()[c]
            B[y : y + yy, x : x + xx] = b[0].squeeze()[c]
    return A, B


for cfg in sys.argv[6:]:
    c, tg = cfg.split(":")
    cnt = {k: int(v) for k, v in (q.split("=") for q in c.split(","))}
    bands = list(cnt)
    r = rho_(m, tg)
    H.setdefault(tg, Held(tg))
    h = H[tg]
    sc = (lambda Z: h.score(Z, ret=True)) if STR else h.score
    q = [sky(b, sets(b, n)[0]) for b, n in cnt.items()]
    S = torch.stack([s * SIGMA[b] for (s, v), b in zip(q, bands)])
    e = torch.stack(
        [
            (v.clamp(min=1e-4) + (0.03 * s) ** 2).sqrt() * SIGMA[b]
            for (s, v), b in zip(q, bands)
        ]
    )
    u = SIGMA[tg] / r  # flux units -> this field's noise units
    P = {}
    V = {}
    with torch.no_grad():
        for k in CN:
            a, b = tiled(CN[k], S, e, bands, tg)
            P[f"colours, {k}"], V[f"colours, {k}"] = a / u, b / u**2
    near = max(range(len(bands)), key=lambda i: -abs(math.log(LAM[bands[i]] / LAM[tg])))
    lo = [i for i in range(len(bands)) if LAM[bands[i]] < LAM[tg]]
    hi = [i for i in range(len(bands)) if LAM[bands[i]] > LAM[tg]]
    if lo and hi:
        i, j = (
            max(lo, key=lambda i: LAM[bands[i]]),
            min(hi, key=lambda i: LAM[bands[i]]),
        )
        w = math.log(LAM[tg] / LAM[bands[i]]) / math.log(LAM[bands[j]] / LAM[bands[i]])
        P["power law"] = (
            S[i].clamp(min=0.3 * u).pow(1 - w) * S[j].clamp(min=0.3 * u).pow(w) / u
        )
    o, cr0, ok, cls = sc(torch.zeros(h.n))
    hd = S[near] / u
    d2 = tree4.FWHM[tg] ** 2 - tree4.FWHM[bands[near]] ** 2
    soft = lambda z: blur(z, math.sqrt(d2) / 2.355 / 0.032) if d2 > 0 else z
    hd = soft(hd)
    g = F.avg_pool2d(hd[None, None], h.f)[0, 0]
    rr = torch.zeros_like(hd)
    cf = torch.bucketize(h.ref, E)
    for i in range(6):
        mk = ok & (cls == i)
        a = float((g * h.refc)[mk].sum() / (g * g)[mk].sum().clamp(min=1e-9))
        rr = torch.where(cf == i, a * hd, rr)
    P["one ratio per class, picked afterwards"] = rr
    if (
        tg in BANDS[m] and bands[near] in BANDS[m]
    ):  # fair: classes of the observed band, ratios from the training region of the same field
        p = (
            torch.from_numpy(
                np.load(f"{PRE}{m}_{bands[near]}_2.npy")[0].astype(np.float32)
            )
            * SIGMA[bands[near]]
            / SIGMA[tg]
            * r
        )
        p = soft(p)
        t = ref_(m, tg, REG[m]) * r
        ci, cj = torch.bucketize(p, E), torch.bucketize(hd, E)
        rr = torch.zeros_like(hd)
        for i in range(6):
            mk = ci == i
            a = float((p * t)[mk].sum() / (p * p)[mk].sum().clamp(min=1e-9))
            rr = torch.where(cj == i, a * hd, rr)
        P["one ratio per class, from the training region"] = rr
    sig = [float((h.refc[ok & (cls == i)] ** 2).mean()) for i in range(6)]
    first = None
    for k, Z in P.items():
        o, cr, _, _ = sc(Z)
        er = [float(cr[ok & (cls == i)].mean()) for i in range(6)]
        r_ = dict(
            relative_error=[
                math.copysign(math.sqrt(abs(a) / b), a) for a, b in zip(er, sig)
            ],
            err2=er,
        )
        if k in V:
            vc = F.avg_pool2d(V[k][None, None], h.f)[0, 0]
            r_["stated_over_actual"] = [
                float(vc[ok & (cls == i)].mean()) / er[i] for i in range(6)
            ]
        res[f"{tg} from {c}, {k}"] = r_
        print(
            f"{m:5s} {tg} from {c:18s} {k:46s}",
            f(r_["relative_error"][1:]),
            ("| stated/actual " + f(r_["stated_over_actual"])) if k in V else "",
            round(time.time() - t0),
            flush=True,
        )
    json.dump(res, open(out, "w"), indent=1)
