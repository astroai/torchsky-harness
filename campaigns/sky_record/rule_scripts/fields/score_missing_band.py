"""A band with no exposure, predicted from the other band of the same place, on the half of a new field that no training read.  The baseline is the
other band's sky, brought to the same sharpness when that is coarser, times one flux ratio per brightness class picked afterwards, which favours it.
usage: missing.py OUT.json THREADS name=CKPT,name=CKPT SEEN=n:MISSING ..."""

import json, common

common.CFG["strip"][0] = common.CFG["split"]
from score import *

out, th, cks = sys.argv[1:4]
torch.set_num_threads(int(th))
cks = dict(q.split("=") for q in cks.split(","))
res = {}
t0 = time.time()
f = lambda v: " ".join(f"{x:7.3f}" for x in v)
W = {"F277W": 0.092, "F444W": 0.145}
for cfg in sys.argv[4:]:
    seen, miss = cfg.split(":")
    seen, n = seen.split("=")
    H = Held(miss)
    s2 = None
    for name, ck in cks.items():
        S, V = rule(ck, {seen: SETS[seen][int(n)][0], miss: ()}, "train")
        o, cr, ok, cls = H.score(S[1])
        cell = lambda z: F.avg_pool2d(z[None, None], H.f)[0, 0]
        s2 = [float(cell(H.ref)[ok & (cls == q)].pow(2).mean()) for q in range(6)]
        if name == list(cks)[0]:
            Z = S[0] * SIG[seen] / SIG[miss]
            d2 = W[miss] ** 2 - W[seen] ** 2
            Z = blur(Z, math.sqrt(d2) / 2.355 / 0.032) if d2 > 0 else Z
            e = []
            z, r_ = cell(Z), cell(H.ref)
            for q in range(6):
                m = ok & (cls == q)
                g = float((z[m] * r_[m]).sum() / (z[m] ** 2).sum())
                o2, c2, _, _ = H.score(g * Z)
                e.append(float(c2[m].mean()))
            res[f"one colour, {miss} from {seen}"] = [math.sqrt(max(x, 0) / y) for x, y in zip(e, s2)]
            print(
                f"{'one colour':16s} {miss} from {seen}",
                f(res[f"one colour, {miss} from {seen}"]),
                round(time.time() - t0),
                flush=True,
            )
        r = [float(cr[ok & (cls == q)].mean()) for q in range(6)]
        res[f"{name}, {miss} from {seen}"] = [math.sqrt(max(x, 0) / y) for x, y in zip(r, s2)]
        print(
            f"{name:16s} {miss} from {seen}", f(res[f"{name}, {miss} from {seen}"]), round(time.time() - t0), flush=True
        )
    json.dump(dict(relative_error=res, classes=C6, strip=CFG["strip"]), open(out, "w"), indent=1)
