"""Go on training the rule on several fields.  The network, the loss and the sampling of exposures are those of train_bands.py.  Every field keeps its own depth:
its records are read in the units of the first field, and its loss counts in its own noise, so that no field dominates.
usage: train_fields.py --init CKPT --out CKPT --steps N --mix cluster=0.5,deep=0.25,group=0.25"""

import sys, time, json, argparse

sys.path.append(str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np, torch, torch.nn.functional as F
from tree4 import Rule4, describe, set_hst, down

set_hst({"F105W": 0.0915, "F125W": 0.1078, "F140W": 0.1240, "F160W": 0.0492})
p = argparse.ArgumentParser()
p.add_argument("--bands", default="F105W,F125W,F140W,F160W,F277W,F356W,F444W")
p.add_argument("--minutes", type=float, default=20)
p.add_argument("--out", required=True)
p.add_argument("--C", type=int, default=32)
p.add_argument("--P", type=int, default=192)
p.add_argument("--bs", type=int, default=4)
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--threads", type=int, default=4)
p.add_argument("--drop", type=float, default=0.2)
p.add_argument("--lone", type=float, default=0.25)
p.add_argument("--J", type=int, default=7)
p.add_argument("--fa", type=float, default=0.35)
p.add_argument("--area", type=float, default=1.0)
p.add_argument("--steps", type=int, default=0)
p.add_argument("--init", default="")
p.add_argument("--mix", default="cluster=1")
a = p.parse_args()
torch.set_num_threads(a.threads)
torch.manual_seed(a.seed)
rng = np.random.default_rng(a.seed)
bands = a.bands.split(",")
B = len(bands)
JW = {"F277W", "F356W", "F444W"}
tel = np.array([b in JW for b in bands])
desc, lsig = describe(bands)
DATA = __import__("os").environ.get("SKY_RECORD_DATA", "data") + "/"
FD = DATA + "fields/"


def op(m, b, ref=False):
    r = "ref_" if ref else ""
    if m in "ab":
        return (
            None
            if (b not in JW and m == "a")
            else np.load((DATA + "smacs/maps/" if b in JW else DATA + "hst/maps/") + f"{r}{m}_{b}.npy", mmap_mode="r")
        )
    return (
        np.load(f"{FD}{m}/maps/{r}b_{b}.npy", mmap_mode="r")
        if b in json.load(open(f"{FD}{m}/field.json"))["bands"]
        else None
    )


mix = {k: float(v) for k, v in (q.split("=") for q in a.mix.split(","))}
where = {"cluster": "ab"}
places = [m for f in mix for m in (where.get(f) or [f])]
field = list(mix)
share = np.array([mix[f] for f in field])
share = share / share.sum()
M = {m: [op(m, b) for b in bands] for m in places}
RF = {m: [op(m, b, True) for b in bands] for m in places}
RHO = {
    m: [
        1.0 if m in "ab" or M[m][i] is None else __import__("tree4").SIGMA[b] / json.load(open(f"{FD}{m}/sig_{b}.json"))
        for i, b in enumerate(bands)
    ]
    for m in places
}  # noise of the first field over the noise of this one
REG = {
    "a": (140, 4200, 140, 4200),
    "b": (140, 2700, 140, 4200),
    "deep": (140, 1940, 400, 3900),
    "group": (960, 2360, 380, 4000),
}  # never the strips that are scored
net = Rule4(a.C)
if a.init:
    net.load_state_dict(torch.load(a.init)["net"])
print("parameters", sum(q.numel() for q in net.parameters()), flush=True)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)


def batch(use):
    out = [[] for _ in range(7)]
    rho = []
    for _ in range(a.bs):
        f = field[rng.choice(len(field), p=share)]
        m = ("a" if rng.random() < a.fa and any(M["a"][i] is not None for i in use) else "b") if f == "cluster" else f
        if not any(M[m][i] is not None for i in use):
            m = "b"
        x0, x1, y0, y1 = REG[m]
        x = int(rng.integers(x0, x1 - a.P))
        y = int(rng.integers(y0, y1 - a.P))
        r = [[] for _ in range(7)]
        here = np.array([M[m][i] is not None and i in use for i in range(B)])
        nA = int(rng.choice([1, 2, 3, 4, 5, 6, 7], p=[0.25, 0.2, 0.15, 0.12, 0.1, 0.09, 0.09]))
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
                continue
            q = torch.from_numpy(np.asarray(M[m][ib][:, :, y : y + a.P, x : x + a.P]).astype(np.float32))
            ok = torch.isfinite(q).all(1, True)
            q = torch.where(ok, q, torch.zeros(1))
            n = q.shape[0]
            pm = rng.permutation(n)
            k = nA if rng.random() < 0.5 else int(rng.integers(1, n - 1))
            k = min(k, n - 2) if on[ib] else 0
            A, Bs = pm[:k], pm[k:]
            r[0].append(q[A, 0].sum(0) if k else z)
            r[1].append(q[A, 1].sum(0) if k else z)
            r[2].append(q[Bs, 2].sum(0))
            r[3].append(q[Bs, 3].sum(0))
            r[4].append(q[Bs, 0].sum(0))
            r[5].append(q[Bs, 1].sum(0))
            r[6].append(torch.from_numpy(np.asarray(RF[m][ib][y : y + a.P, x : x + a.P]).astype(np.float32)))
        h = torch.tensor([RHO[m][ib] for ib in use], dtype=torch.float32)[:, None, None]
        rho.append(h)
        for j, (L, v) in enumerate(zip(out, r)):
            L.append(torch.stack(v) * (1 / h if j == 6 else h if j % 2 == 0 else h**2))
    return [torch.stack(v) for v in out], torch.stack(rho)


t0 = time.time()
step = 0
log = []
mrg = 24
last = 0


def save():
    torch.save(dict(net=net.state_dict(), args=vars(a), steps=step, kind=4), a.out)


while True:
    frac = (step / a.steps) if a.steps else (time.time() - t0) / 60 / a.minutes
    if frac >= 1:
        break
    for g in opt.param_groups:
        g["lr"] = a.lr * min(1, (step + 1) / 50) * (0.5 * (1 + np.cos(np.pi * min(1, frac))) * 0.98 + 0.02)
    use = (
        np.arange(B)
        if (B == 1 or rng.random() < 0.25)
        else np.sort(rng.choice(B, int(rng.integers(1, min(B, 5) + 1)), replace=False))
    )
    nb = len(use)
    (DA, WA, DL, OL, DB, WB, RR), rho = batch(use)
    S, outs = net(DA, WA, desc[use], lsig[use], a.J)
    has = (WA.sum((2, 3)) > 0).float()
    c = slice(mrg, a.P - mrg)
    D_, O_, S_, R_ = DL[..., c, c], OL[..., c, c], S[..., c, c], RR[..., c, c]
    Rn = R_ * rho
    f_ = (1 + 0.02 * Rn.clamp(min=0) + (0.03 * Rn) ** 2) / (1 + 0.02 * Rn.clamp(min=0) + (0.1 * Rn) ** 2)
    D_, O_ = D_ * f_, O_ * f_
    u = rho[..., 0, 0] ** 2
    N = O_.sum((2, 3)) / u
    on = (N > 30).float()
    each = (O_ * (S_**2 - R_**2) - 2 * D_ * (S_ - R_)).sum((2, 3)) / N.clamp(min=30) * on
    wt = on * (has + 0.1 * (1 - has))
    lf = (wt * each).sum() / on.sum().clamp(min=1)
    per = torch.full((B,), float("nan"))
    per[use] = ((each * has * on).sum(0) / (has * on).sum(0)).detach()
    lc = 0
    d, w = DB, WB
    lev = {j: (s, V) for j, s, V in outs}
    for j in range(a.J):
        s, V = lev[j]
        ok = w > 0.05
        y = d / w.clamp(min=1e-3)
        var = 1 / w.clamp(min=1e-3) + V + (0.03 * s) ** 2
        k = max(1, mrg >> j)
        sl = slice(k, s.shape[-1] - k)
        nll = (3.0 * torch.log1p((y - s) ** 2 / (5 * var)) + 0.5 * torch.log(var)) * ok
        nll = torch.where(ok, nll, torch.zeros_like(nll))
        lc = lc + nll[..., sl, sl].sum() / ok[..., sl, sl].sum().clamp(min=1)
        d, w = down(d), down(w)
    loss = lf + 0.2 * lc
    opt.zero_grad()
    step += 1
    if not torch.isfinite(loss):
        print("skip", step, flush=True)
        continue
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    if torch.isfinite(gn):
        opt.step()
    log.append((float(lf.detach()), float(lc.detach()), per.detach().tolist()))
    if step % 50 == 0:
        print(
            step,
            round((time.time() - t0) / 60, 1),
            "min; fit",
            round(float(np.mean([l[0] for l in log[-50:]])), 4),
            "median",
            round(float(np.median([l[0] for l in log[-50:]])), 4),
            "calib",
            round(float(np.mean([l[1] for l in log[-50:]])), 3),
            "per band median",
            [round(float(np.nanmedian([l[2][i] for l in log[-100:]])), 3) for i in range(B)],
            flush=True,
        )
    if time.time() - t0 - last > 300:
        last = time.time() - t0
        save()
save()
print("saved", a.out, step)
