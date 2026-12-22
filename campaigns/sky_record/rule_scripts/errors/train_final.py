"""usage: train_final.py OUT.pt STEPS THREADS ROWS.pt...   'home' learns on the cluster alone, 'all' on the three fields"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))


import sys, time, math

sys.path.insert(0, HERE)
sys.path.append(HERE + "/..")
import torch, tree4
from final_head import FinalHead

out, steps, th = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
torch.set_num_threads(th)
torch.manual_seed(0)
rows = [r for p in sys.argv[4:] for r in torch.load(p, weights_only=False)]
tree4.set_hst({"F105W": 0.0915, "F125W": 0.1078, "F140W": 0.1240, "F160W": 0.0492})
desc, _ = tree4.describe(("F160W", "F277W", "F444W"))
n = [len(r["e"]) for r in rows]
tag = lambda k: torch.cat(
    [torch.full((m,), r[k], dtype=torch.int16) for r, m in zip(rows, n)]
)
sc = torch.cat([r["scal"] for r in rows], 1)
hid = torch.cat([r["hid"] for r in rows], 1)
e = torch.cat([r["e"] for r in rows])
p = torch.cat([r["p"] for r in rows], 1)
ref = torch.cat([r["ref"] for r in rows])
cls, band, num, place = (tag(k) for k in ("cls", "band", "n", "place"))
print(
    "examples",
    len(e),
    "draws",
    len({(r["draw"], r["place"]) for r in rows}),
    "per class",
    torch.bincount(cls.int(), minlength=6).tolist(),
    flush=True,
)
heads = {}
W = lambda v, p: (
    lambda t1, t2: (t1 * t2 / ((0.5 + t1) * (0.5 + t2) + t1 * t2)).sqrt()
)(p[0] * v, p[1] * v)
for name, use in (("home", place < 2), ("all", place >= 0)):
    ix = [torch.nonzero(use & (cls == k))[:, 0] for k in range(6)]
    ix = [i for i in ix if len(i) > 500]
    h = FinalHead()
    opt = torch.optim.AdamW(h.parameters(), lr=3e-3, weight_decay=1e-4)
    ema = {k: v.clone() for k, v in h.state_dict().items()}
    t0 = time.time()
    for s in range(1, steps + 1):
        j = torch.cat([i[torch.randint(len(i), (3000,))] for i in ix])
        v = h(sc[:, j], hid[:, j], desc[band[j].long()].T)
        w = W(v.detach(), p[:, j])
        loss = (w * (torch.log(v) + e[j] / v)).sum() / w.sum()
        for g in opt.param_groups:
            g["lr"] = (
                3e-3
                * min(1, s / 50)
                * (0.49 * (1 + math.cos(math.pi * s / steps)) + 0.02)
            )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(h.parameters(), 1.0)
        opt.step()
        d = min(0.99, (1 + s) / (10 + s))
        [ema[k].mul_(d).add_(q, alpha=1 - d) for k, q in h.state_dict().items()]
    h.load_state_dict(ema)
    heads[name] = h
    print(
        name,
        "trained",
        round(time.time() - t0),
        "s, last loss",
        round(float(loss), 3),
        flush=True,
    )
torch.save(dict(heads={k: h.state_dict() for k, h in heads.items()}), out)
f = lambda t: " ".join(f"{float(x):6.2f}" for x in t)
PP = p[0] * p[1]
with torch.no_grad():
    V = {
        "formula": sc[5].clamp(min=0),
        **{k: h(sc, hid, desc[band.long()].T) for k, h in heads.items()},
    }
for pl, l in enumerate(("a", "b", "deep", "group")):
    for lo, hi in ((1, 1), (2, 3), (4, 9)):
        for k, v in V.items():
            m = (place == pl) & (num >= lo) & (num <= hi)
            r = [
                float((PP * v)[m & (cls == c)].sum() / (PP * e)[m & (cls == c)].sum())
                if int((m & (cls == c)).sum()) > 300
                else float("nan")
                for c in range(6)
            ]
            print(f"{l:6s} n {lo}-{hi} {k:8s} stated/actual", f(r), flush=True)
print("finished")
