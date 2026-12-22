"""How wide should the last solve's prior be?  Its variance is (beta S)^2 + scale V, with V the rule's own.  Squared error for several widths, on the
half that a training may read (to choose) and on the other half (to confirm).
usage: score_solve_width.py CKPT OUT.json THREADS CONFIG... with CONFIG = F277W=1:F277W"""

from score import *

ck, out, th = sys.argv[1:4]
torch.set_num_threads(int(th))
H = {}
res = {}
t0 = time.time()
f = lambda v: " ".join(f"{x:9.4f}" for x in v)
GRID = ((0.03, 1.0), (0.03, 4.0), (0.06, 1.0), (0.06, 4.0), (0.12, 4.0), (0.12, 16.0), (0.25, 16.0))
for cfg in sys.argv[4:]:
    c, b = cfg.split(":")
    cnt = {k: int(v) for k, v in (q.split("=") for q in c.split(","))}
    use = {q: SETS[q][n][0] for q, n in cnt.items()}
    H.setdefault(b, Held(b))
    S, V = rule(ck, use, "train")
    j = list(use).index(b)
    for beta, scale in GRID:
        o, cr, ok, cls = H[b].score(P.polish(S[j], V[j], b, use[b], bx, SIG[b], beta=beta, scale=scale))
        east = torch.arange(cr.shape[1]) >= (CFG["split"] - bx[0]) // H[b].f
        w = [[float(cr[ok & (cls == q) & m].mean()) for q in range(6)] for m in (~east, east)]
        res[f"{c} {b} beta {beta} scale {scale}"] = dict(choose=w[0], confirm=w[1])
        print(
            c,
            b,
            f"beta {beta} scale {scale:4.0f}  choose",
            f(w[0]),
            "  confirm",
            f(w[1]),
            round(time.time() - t0),
            flush=True,
        )
    json.dump(res, open(out, "w"), indent=1)
