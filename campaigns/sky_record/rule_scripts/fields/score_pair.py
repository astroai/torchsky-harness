"""The weights before and after more training, on the half of a new field that no training read, against the better classical sky of each brightness class.
The classical sky may pick its smoothing or its number of iterations per class afterwards, on the same held-out exposures, which favours it.
usage: score_pair.py OUT.json THREADS name=CKPT,name=CKPT CONFIG...   with CONFIG = F277W=3:F277W or F277W=3,F444W=3:F277W,F444W"""

import json, common

common.CFG["strip"][0] = common.CFG["split"]  # only the other half
from score import *

out, th, cks = sys.argv[1:4]
torch.set_num_threads(int(th))
cks = dict(q.split("=") for q in cks.split(","))
H = {}
res = {}
base = {}
t0 = time.time()
f = lambda v: " ".join(f"{x:9.4f}" for x in v)


def mean(maps_):
    return sum(maps_) / len(maps_)


def pick(cr, ok, cls):
    return [float(cr[ok & (cls == q)].mean()) for q in range(6)]


for cfg in sys.argv[4:]:
    c, tg = cfg.split(":")
    cnt = {k: int(v) for k, v in (q.split("=") for q in c.split(","))}
    reps = max(len(SETS[b][n]) for b, n in cnt.items())
    for b in tg.split(","):
        H.setdefault(b, Held(b))
        n = cnt[b]
        if (b, n) in base:
            continue
        al = {}
        for A in SETS[b][n]:
            for sg in (0.7, 1.0, 1.5, 2.2, 3.2, 4.5):
                al.setdefault(f"coadd {sg}", []).append(H[b].score(coadd(b, A, sg))[1])
            for it, Z in positive(b, A, (10, 20, 40)).items():
                al.setdefault(f"positive {it}", []).append(H[b].score(Z)[1])
        _, _, ok, cls = H[b].score(torch.zeros(H[b].n))
        al = {k: mean(v) for k, v in al.items()}
        e = {k: pick(v, ok, cls) for k, v in al.items()}
        best = [min(e, key=lambda k: e[k][q]) for q in range(6)]
        cr = torch.zeros_like(al["coadd 1.0"])
        for q in range(6):
            cr = torch.where(cls == q, al[best[q]], cr)
        base[b, n] = (cr, ok, cls)
        res[f"classical {b} n{n}"] = dict(err2=pick(cr, ok, cls), setting=best, all=e)
        print(f"{'classical':16s} {b} n{n}", f(pick(cr, ok, cls)), best, round(time.time() - t0), flush=True)
    keep = {}
    said = {}
    for name, ck in cks.items():
        for i in range(reps):
            use = {b: SETS[b][n][i % len(SETS[b][n])] for b, n in cnt.items()}
            S, V = rule(ck, use, "train")
            for b in tg.split(","):
                j = list(use).index(b)
                keep.setdefault((name, b), []).append(H[b].score(P.polish(S[j], V[j], b, use[b], bx, SIG[b]))[1])
                o, cr, ok, cls = H[b].score(S[j])
                vc = F.avg_pool2d((V[j] + (0.03 * S[j]) ** 2)[None, None], H[b].f)[0, 0]
                said.setdefault((name, b), []).append(
                    [float(vc[ok & (cls == q)].mean()) / float(cr[ok & (cls == q)].mean()) for q in range(6)]
                )  # stated variance of the rule alone over its squared error
        for b in tg.split(","):
            cr = mean(keep[name, b])
            keep[name, b] = cr
            old, ok, cls = base[b, cnt[b]]
            first = list(cks)[0]
            r = dict(
                err2=pick(cr, ok, cls),
                against_classical=ratio(cr, old, ok, cls),
                rule_variance_over_error=[sum(v[q] for v in said[name, b]) / len(said[name, b]) for q in range(6)],
            )
            if name != first:
                r["against_" + first] = ratio(cr, keep[first, b], ok, cls)
            res[f"{name} {c} {b}"] = r
            print(
                f"{name:16s} {c} {b}",
                f(r["err2"]),
                "| variance",
                f(r["rule_variance_over_error"]),
                "| over classical",
                {k: [round(x, 3) for x in v] for k, v in r["against_classical"].items()},
                ("| over " + first + " " + str({k: [round(x, 3) for x in v] for k, v in r["against_" + first].items()}))
                if name != first
                else "",
                round(time.time() - t0),
                flush=True,
            )
    json.dump(dict(sigma=SIG, strip=CFG["strip"], held_out=CFG["held"], scores=res), open(out, "w"), indent=1)
