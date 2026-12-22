"""The weights before and after more training on the first field's own kept-out strip: relative change of the squared error with paired 68% intervals.
usage: score_pair_strip.py OUT.json THREADS name=CKPT,name=CKPT CONFIG...   with CONFIG as in score_final.py, for instance n4:F277W=4:F277W"""

import sys
from score_final import *

out, th, cks = sys.argv[1:4]
torch.set_num_threads(int(th))
cks = dict(q.split("=") for q in cks.split(","))
H = {}
res = {}
t0 = time.time()
f = lambda v: " ".join(f"{x:8.3f}" for x in v)
for cfg in sys.argv[4:]:
    p = cfg.split(":")
    cnt = {k: int(v) for k, v in (q.split("=") for q in p[1].split(","))}
    bands = list(cnt)
    use = {b: (SJ if b in JW else SH)[cnt[b]][0] for b in bands}
    keep = {}
    for name, ck in cks.items():
        S, V, _ = run(ck, use, extra=bands)
        for b in p[2].split(","):
            if b not in H:
                H[b] = Held(b)
            j = bands.index(b)
            o, cr, ok, cls = H[b].score(P.polish(S[j], V[j], b, use[b], bx, SIG[b]) if cnt[b] else S[j], ret=True)
            keep[name, b] = cr
            first = list(cks)[0]
            o2, _, _, _ = H[b].score(S[j], ret=True)
            vc = F.avg_pool2d((V[j] + (0.03 * S[j]) ** 2)[None, None], H[b].f)[0, 0]
            r = dict(
                err2=o["err2"],
                rule_variance_over_error=[float(vc[ok & (cls == q)].mean()) / o2["err2"][q] for q in range(6)],
                signal2=[
                    float((c := F.avg_pool2d(H[b].ref[None, None], H[b].f)[0, 0])[ok & (cls == q)].pow(2).mean())
                    for q in range(6)
                ],
            )
            if name != first:
                r["against_" + first] = pair(cr, keep[first, b], ok, cls)
            res[f"{name} {p[0]} {b}"] = r
            print(
                f"{name:16s} {p[0]:6s} {b}",
                f(o["err2"]),
                "| variance",
                f(r["rule_variance_over_error"]),
                {
                    k: [round(v["change"], 3)] + [round(x, 3) for x in v["interval"]]
                    for k, v in r["against_" + first].items()
                }
                if name != first
                else "",
                round(time.time() - t0),
                flush=True,
            )
    json.dump(res, open(out, "w"), indent=1)
