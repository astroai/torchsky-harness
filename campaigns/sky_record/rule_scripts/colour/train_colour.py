"""Train the network of colours: predict all exposures of one band from the skies of the others.   usage: train_colour.py OUT THREADS STEPS"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))


import sys, time

sys.path.insert(0, HERE)
from places import *
from colour_net import Colour, bx_

out, th, N = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
torch.set_num_threads(th)
torch.manual_seed(0)
rng = np.random.default_rng(0)
t0 = time.time()
f16 = lambda t: (
    (
        torch.where((t.abs() > 6e4).any(0, True), torch.zeros(1), t)
        if t.ndim == 3
        else t.clamp(-6e4, 6e4)
    )
    .numpy()
    .astype(np.float16)
)  # a cell too bright for half precision is left out
PL = {"a": 0.15, "b": 0.35, "deep": 0.25, "group": 0.25}
T = {}
I = {}
for m, bs in BANDS.items():
    for b in bs:
        n = nexp(m, b)
        pm = np.random.default_rng(1).permutation(n)
        h = n // 2
        T[m, b] = (
            f16(summed(m, b, pm[:h], REG[m], 2)),
            f16(summed(m, b, pm[h:], REG[m], 2)),
            f16(ref(m, b, REG[m])),
        )
        I[m, b] = [
            np.load(f"{PRE}{m}_{b}_{i}.npy", mmap_mode="r")
            for i in ((0, 1, 2) if m != "a" else (0, 1))
        ]
print("loaded", round(time.time() - t0), flush=True)
nets = {"home": Colour(), "all": Colour()}
opt = {
    k: torch.optim.AdamW(v.parameters(), lr=3e-3, weight_decay=1e-4)
    for k, v in nets.items()
}
ema = {k: {n: v.clone() for n, v in q.state_dict().items()} for k, q in nets.items()}
cnt = {k: 0 for k in nets}
print("parameters", sum(p.numel() for p in nets["all"].parameters()), flush=True)
PZ, bs = 112, 6
EDGE = torch.tensor([1.0, 3.0, 10.0, 50.0, 200.0])
acc = {}
for step in range(1, N + 1):
    m = rng.choice(list(PL), p=list(PL.values()))
    bands = list(BANDS[m])
    tg = bands[rng.integers(len(bands))]
    oth = [b for b in bands if b != tg]
    C = [b for b in oth if rng.random() < 0.6] or [oth[rng.integers(len(oth))]]
    x0, x1, y0, y1 = REG[m]
    hh, ww = y1 - y0, x1 - x0
    f = []
    e = []
    D1 = []
    D2 = []
    R = []
    u = SIGMA[tg]
    for _ in range(bs):
        y, x = int(rng.integers(0, hh - PZ)), int(rng.integers(0, ww - PZ))
        s_ = (slice(y, y + PZ), slice(x, x + PZ))
        q = [
            torch.from_numpy(
                np.array(
                    I[m, b][rng.integers(len(I[m, b]))][(slice(None), *s_)]
                ).astype(np.float32)
            )
            for b in C
        ]
        f.append(torch.stack([v[0] * SIGMA[b] for v, b in zip(q, C)]))
        e.append(
            torch.stack(
                [
                    (v[1].clamp(min=1e-4) + (0.03 * v[0]) ** 2).sqrt() * SIGMA[b]
                    for v, b in zip(q, C)
                ]
            )
        )
        a, b_, r = T[m, tg]
        D1.append(torch.from_numpy(a[(slice(None), *s_)].astype(np.float32)))
        D2.append(torch.from_numpy(b_[(slice(None), *s_)].astype(np.float32)))
        R.append(torch.from_numpy(r[s_].astype(np.float32)))
    f, e, D1, D2, R = (torch.stack(v) for v in (f, e, D1, D2, R))
    c = slice(8, PZ - 8)
    D1, D2, R_ = D1[..., c, c], D2[..., c, c], R[..., c, c]
    D, O = (D1 + D2)[:, 0], (D1 + D2)[:, 1].clamp(min=0)
    wt = 1 / (1 + O * (0.1 * bx_(R[None], 3)[0][..., c, c]) ** 2)
    lv = 1 if tg in JW else 2
    to = lambda t: F.avg_pool2d(t[None], 2**lv)[0] * 4**lv
    p1, p2 = to(D1[:, 1]), to(D2[:, 1])
    ok = (p1 > 0.1 * 4**lv) & (p2 > 0.1 * 4**lv)
    PP = torch.where(ok, p1 * p2, torch.ones(1))
    cl = torch.bucketize(to(R_) / 4**lv * rho(m, tg), EDGE)
    for k, net in nets.items():
        if k == "home" and m not in "ab":
            continue
        for g in opt[k].param_groups:
            g["lr"] = (
                3e-3
                * min(1, step / 50)
                * (0.5 * (1 + np.cos(np.pi * step / N)) * 0.98 + 0.02)
            )
        S, V = net(f, e, C, tg)
        S, V = S[..., c, c] / u, V[..., c, c] / u**2
        lm = (wt * (O * (S**2 - R_**2) - 2 * D * (S - R_))).mean()
        Sd = S.detach()
        g1, g2 = to(D1[:, 0] - D1[:, 1] * Sd), to(D2[:, 0] - D2[:, 1] * Sd)
        G = g1 * g2 * ok
        vo = to(V) / 4**lv
        v = vo.detach()
        t1, t2 = p1.clamp(min=0) * v, p2.clamp(min=0) * v
        w = (t1 * t2 / ((0.5 + t1) * (0.5 + t2) + t1 * t2)).sqrt() * ok
        lv_ = (
            w * (torch.log(vo.clamp(min=1e-9)) + G / PP / vo.clamp(min=1e-9))
        ).sum() / ok.sum().clamp(min=1)
        loss = lm + 0.3 * lv_
        if not bool(torch.isfinite(loss)):
            print(step, k, m, C, tg, "loss is not finite: step left out", flush=True)
            continue
        opt[k].zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.t.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_(net.o.parameters(), 1.0)
        opt[k].step()
        cnt[k] += 1
        d = min(0.99, (1 + cnt[k]) / (10 + cnt[k]))
        for n_, q in net.state_dict().items():
            ema[k][n_].mul_(d).add_(q, alpha=1 - d)
        key = (k, m, tg)
        q = acc.setdefault(key, torch.zeros(3, 6))
        q *= 0.97
        ix = cl.reshape(-1)
        q += torch.stack(
            [
                torch.zeros(6).index_add_(0, ix, t.reshape(-1))
                for t in (G, (to(R_) / 4**lv) ** 2 * PP * ok, PP * v * ok)
            ]
        )
    if step % 100 == 0:
        print(
            step,
            round((time.time() - t0) / 60, 1),
            "min |",
            " | ".join(
                f"{k} {m_} {t_} "
                + " ".join(
                    f"{float((q[0, i] / q[1, i]).clamp(min=0).sqrt()):.2f}"
                    for i in range(1, 6)
                )
                for (k, m_, t_), q in acc.items()
                if t_ in ("F277W", "F444W") and (k == "all") and m_ != "a"
            ),
            flush=True,
        )
    if step % 500 == 0 or step == N:
        torch.save(dict(nets=ema, steps=step), out)
print("stated over actual")
[
    print(k, " ".join(f"{float(q[2, i] / q[0, i]):6.2f}" for i in range(6)))
    for k, q in acc.items()
]
