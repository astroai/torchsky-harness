"""Train only the stated error, with the mean of the rule frozen.  The target is the product of the residuals of two disjoint halves of the exposures that the
rule was not given, summed over 2 x 2 cells (one native pixel): its expectation is the squared error of the sky there, with no noise and no sampling error in it.  Loss: w (log V + e1 e2 / V), whose minimum is V = E[e1 e2].
usage: train_err.py --init CKPT --out HEADS --steps N --mix cluster=0.5,deep=0.25,group=0.25"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = (
    os.environ.get("SKY_RECORD_DATA", "data") + "/"
)  # folder that holds the maps and the trained rules


import os, sys, time, json, argparse

sys.path.insert(0, HERE)
sys.path.append(HERE + "/..")
import numpy as np, torch, torch.nn.functional as F
from tree4 import Rule4, describe, set_hst, down
from rule_err import Head, trunk

set_hst({"F105W": 0.0915, "F125W": 0.1078, "F140W": 0.1240, "F160W": 0.0492})
p = argparse.ArgumentParser()
p.add_argument("--init", required=True)
p.add_argument("--out", required=True)
p.add_argument("--steps", type=int, default=1500)
p.add_argument("--mix", default="cluster=0.5,deep=0.25,group=0.25")
p.add_argument("--P", type=int, default=256)
p.add_argument("--bs", type=int, default=3)
p.add_argument("--lr", type=float, default=3e-3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--threads", type=int, default=2)
p.add_argument("--drop", type=float, default=0.2)
p.add_argument("--lone", type=float, default=0.25)
p.add_argument("--fa", type=float, default=0.35)
p.add_argument("--J", type=int, default=7)
p.add_argument("--heads", default="")
a = p.parse_args()
torch.set_num_threads(a.threads)
torch.manual_seed(a.seed)
rng = np.random.default_rng(a.seed)
bands = "F160W,F277W,F444W".split(",")
B = len(bands)
JW = {"F277W", "F356W", "F444W"}
tel = np.array([b in JW for b in bands])
desc, lsig = describe(bands)
FD = DATA + "fields/"


def op(m, b, ref=False):
    r = "ref_" if ref else ""
    if m in "ab":
        return (
            None
            if (b not in JW and m == "a")
            else np.load(
                (DATA + "smacs/maps/" if b in JW else DATA + "hst/maps/")
                + f"{r}{m}_{b}.npy",
                mmap_mode="r",
            )
        )
    return (
        np.load(f"{FD}{m}/maps/{r}b_{b}.npy", mmap_mode="r")
        if b in json.load(open(f"{FD}{m}/field.json"))["bands"]
        else None
    )


mix = {k: float(v) for k, v in (q.split("=") for q in a.mix.split(","))}
field = list(mix)
share = np.array([mix[f] for f in field])
share = share / share.sum()
places = [m for f in mix for m in ({"cluster": "ab"}.get(f) or [f])]
M = {m: [op(m, b) for b in bands] for m in places}
RF = {m: [op(m, b, True) for b in bands] for m in places}
RHO = {
    m: [
        1.0
        if m in "ab" or M[m][i] is None
        else __import__("tree4").SIGMA[b] / json.load(open(f"{FD}{m}/sig_{b}.json"))
        for i, b in enumerate(bands)
    ]
    for m in places
}
REG = {
    "a": (140, 4200, 140, 4200),
    "b": (140, 2700, 140, 4200),
    "deep": (140, 1940, 400, 3900),
    "group": (960, 2360, 380, 4000),
}  # never the strips that are scored
net = Rule4(32)
net.load_state_dict(torch.load(a.init, weights_only=False)["net"])
net.eval()


def batch(f):
    out = [[] for _ in range(7)]
    rho = []
    KA = []
    have = [
        i
        for i in range(B)
        if any(M[m][i] is not None for m in ({"cluster": "ab"}.get(f) or [f]))
    ]
    use = (
        np.array(have)
        if rng.random() < 0.25
        else np.sort(
            rng.choice(have, int(rng.integers(1, min(len(have), 5) + 1)), replace=False)
        )
    )
    for _ in range(a.bs):
        m = (
            (
                "a"
                if rng.random() < a.fa and any(M["a"][i] is not None for i in use)
                else "b"
            )
            if f == "cluster"
            else f
        )
        x0, x1, y0, y1 = REG[m]
        x = int(rng.integers(x0, x1 - a.P))
        y = int(rng.integers(y0, y1 - a.P))
        r = [[] for _ in range(7)]
        ka = []
        KA.append(ka)
        here = np.array([M[m][i] is not None and i in use for i in range(B)])
        nA = int(
            rng.choice(
                [1, 2, 3, 4, 5, 6, 7], p=[0.25, 0.2, 0.15, 0.12, 0.1, 0.09, 0.09]
            )
        )
        u = rng.random()
        on = rng.random(B) > a.drop
        if u < a.lone:
            on = np.arange(B) == rng.choice(np.flatnonzero(here))
        elif u < a.lone + 0.15 and here[tel].any() and here[~tel].any():
            on = on & (tel == (rng.random() < 0.5))
        if not (on & here).any():
            on = np.arange(B) == rng.choice(np.flatnonzero(here))
        for ib in use:
            z = torch.zeros(a.P, a.P)
            if not here[ib]:
                for L in r:
                    L.append(z)
                ka.append(0)
                continue
            q = torch.from_numpy(
                np.asarray(M[m][ib][:, :, y : y + a.P, x : x + a.P]).astype(np.float32)
            )
            ok = torch.isfinite(q).all(1, True)
            q = torch.where(ok, q, torch.zeros(1))
            n = q.shape[0]
            pm = rng.permutation(n)
            k = nA if rng.random() < 0.5 else int(rng.integers(1, n - 1))
            k = min(k, n - 2) if on[ib] else 0
            ka.append(k)
            A, Bs = pm[:k], pm[k:]
            h = (len(Bs) + int(rng.random() < 0.5)) // 2
            B1, B2 = Bs[:h], Bs[h:]
            r[0].append(q[A, 0].sum(0) if k else z)
            r[1].append(q[A, 1].sum(0) if k else z)
            r[2].append(q[B1, 2].sum(0))
            r[3].append(q[B1, 3].sum(0))
            r[4].append(q[B2, 2].sum(0))
            r[5].append(q[B2, 3].sum(0))
            r[6].append(
                torch.from_numpy(
                    np.asarray(RF[m][ib][y : y + a.P, x : x + a.P]).astype(np.float32)
                )
            )
        h = torch.tensor([RHO[m][ib] for ib in use], dtype=torch.float32)[:, None, None]
        rho.append(h)
        for j, (L, v) in enumerate(zip(out, r)):
            L.append(torch.stack(v) * (1 / h if j == 6 else h if j % 2 == 0 else h**2))
    return use, [torch.stack(v) for v in out], torch.stack(rho), torch.tensor(KA)


heads = {f"{w} {k}": Head() for w in ("home", "all") for k in ("sqrt",)}
opt = {
    k: torch.optim.AdamW(h.parameters(), lr=a.lr, weight_decay=1e-4)
    for k, h in heads.items()
}
print(
    "head parameters",
    sum(q.numel() for q in heads["home sqrt"].parameters()),
    flush=True,
)
if a.heads:
    [
        heads[k].load_state_dict(v)
        for k, v in torch.load(a.heads, weights_only=False)["heads"].items()
    ]
st = a.out.replace(".pt", "_state.pt")
start = 0
ema = {k: {n: v.clone() for n, v in h.state_dict().items()} for k, h in heads.items()}
mrg = 24
EDGE = torch.tensor([1.0, 3.0, 10.0, 50.0, 200.0])
acc = {}
t0 = time.time()
cnt = {k: 0 for k in heads}


def save():
    torch.save(
        dict(heads={k: v for k, v in ema.items()}, init=a.init, args=vars(a)), a.out
    )
    torch.save(
        dict(
            raw={k: h.state_dict() for k, h in heads.items()},
            opt={k: o.state_dict() for k, o in opt.items()},
            cnt=cnt,
            acc=acc,
            step=step,
        ),
        st + ".tmp",
    )
    os.replace(st + ".tmp", st)


if os.path.exists(st):  # go on after an interruption
    q = torch.load(st, weights_only=False)
    start = q["step"]
    cnt = q["cnt"]
    acc = q["acc"]
    rng = np.random.default_rng(a.seed + 1000 + start)
    ema = torch.load(a.out, weights_only=False)["heads"]
    for k in heads:
        heads[k].load_state_dict(q["raw"][k])
        opt[k].load_state_dict(q["opt"][k])
    print("resume from", start, flush=True)
for step in range(start + 1, a.steps + 1):
    f = field[rng.choice(len(field), p=share)]
    use, (DA, WA, D1, P1, D2, P2, RR), rho, KA = batch(f)
    with torch.no_grad():
        S, outs, z = trunk(net, DA, WA, desc[use], lsig[use], a.J)
        V = outs[-1][2]
    c = slice(mrg, a.P - mrg)
    n_, B_, h_, w_ = S.shape
    zc = z.view(n_ * B_, net.C, h_, w_)[..., c, c]
    Sc, Vc, Wc = S[..., c, c], V[..., c, c], WA[..., c, c]
    jw = tel[use]
    parts = []
    for lv, ib in (
        (1, np.flatnonzero(jw)),
        (2, np.flatnonzero(~jw)),
    ):  # cells of one native pixel: 2 x 2 for JWST, 4 x 4 for HST
        if not len(ib):
            continue
        to = lambda t: F.avg_pool2d(t[:, ib], 2**lv) * 4**lv
        g1, g2, p1, p2 = (to(q[..., c, c]) for q in (D1 - P1 * S, D2 - P2 * S, P1, P2))
        ok = (p1 > 0.08 * 4**lv) & (p2 > 0.08 * 4**lv)
        PP = torch.where(ok, p1 * p2, torch.ones(1))
        G = g1 * g2 * ok
        parts.append(
            (
                ib,
                lambda t, lv=lv, ib=ib: F.avg_pool2d(t[:, ib], 2**lv),
                p1,
                p2,
                ok,
                PP,
                G,
                G / PP,
                torch.bucketize(
                    F.avg_pool2d((RR * rho)[:, ib][..., c, c], 2**lv), EDGE
                ),
            )
        )
    for k, hd in heads.items():
        if k.startswith("home") and f != "cluster":
            continue
        for g in opt[k].param_groups:
            g["lr"] = (
                a.lr
                * min(1, (step + 1) / 50)
                * (0.5 * (1 + np.cos(np.pi * step / a.steps)) * 0.98 + 0.02)
            )
        Vo = hd(zc, Sc, Vc, Wc, desc[use])
        loss = 0
        n_ok = sum(int(q[4].sum()) for q in parts)
        for ib, mean, p1, p2, ok, PP, G, e, cl in parts:
            vo = mean(Vo)
            v = vo.detach()
            t1, t2 = p1.clamp(min=0) * v, p2.clamp(min=0) * v
            w = (t1 * t2 / ((0.5 + t1) * (0.5 + t2) + t1 * t2)).sqrt() * ok
            loss = loss + (w * (torch.log(vo) + e / vo)).sum() / max(1, n_ok)
            if step > a.steps * 0.6 or step % 200 > 150:
                T = (PP * v) * ok, G, (PP * mean(Vc + (0.03 * Sc) ** 2)) * ok
                ka = KA[:, ib]
                for ng, (lo, hi) in enumerate(((0, 0), (1, 1), (2, 3), (4, 99))):
                    im = (ka >= lo) & (ka <= hi)
                    if not im.any():
                        continue
                    ix = cl[im].reshape(-1)
                    q = acc.setdefault(
                        (k, f if jw[ib[0]] else "hst", ng), torch.zeros(3, 6)
                    )
                    q += torch.stack(
                        [torch.zeros(6).index_add_(0, ix, t[im].reshape(-1)) for t in T]
                    )
        opt[k].zero_grad()
        loss.backward()
        opt[k].step()
        cnt[k] += 1
        d = min(0.99, (1 + cnt[k]) / (10 + cnt[k]))
        for n, q in hd.state_dict().items():
            ema[k][n].mul_(d).add_(q, alpha=1 - d)
    if step % 100 == 0:
        print(
            step,
            round((time.time() - t0) / 60, 1),
            "min",
            "cluster, 1 and 4+ exposures",
            {
                k: [
                    [
                        round(float(x), 2)
                        for x in acc[k, "cluster", g][0] / acc[k, "cluster", g][1]
                    ]
                    for g in (1, 3)
                    if (k, "cluster", g) in acc
                ]
                for k in heads
            },
            flush=True,
        )
    if step % 100 == 0:
        save()
save()
r = lambda t: " ".join(f"{float(x):6.2f}" for x in t)
for f_ in field + ["hst"]:
    for g, l in enumerate(("no exposure", "1 exposure", "2-3", "4 or more")):
        if ("all sqrt", f_, g) not in acc:
            continue
        q = acc["all sqrt", f_, g]
        print(f"{f_:8s} {l:12s} {'before':10s}", r(q[2] / q[1]))
        for k in heads:
            if (k, f_, g) in acc:
                q = acc[k, f_, g]
                print(f"{f_:8s} {l:12s} {k:10s}", r(q[0] / q[1]))
print("saved", a.out, round((time.time() - t0) / 60, 1), "min")
