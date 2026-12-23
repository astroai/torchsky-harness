"""Held-out scores on the test strip, the rule alone and with the exact solve after it (JWST targets).
usage: score_final.py CKPT OUT.json THREADS name:F277W=1,F444W=7,F160W=5:targets[:solve] ... [A-B:target ...]
A last argument such as joint4-j4:F277W compares two set-ups on the same held-out cells: the relative change of the squared error per class, with a
68% interval from a bootstrap over blocks of 32 x 32 cells (2 arcsec)."""

import sys
from score_strip import *
import polish as P

C6 = ("<1", "1-3", "3-10", "10-50", "50-200", ">200")


def pair(a, b, ok, cls, seed=0):
    h, w = a.shape
    blk = ((torch.arange(h) // 32)[:, None] * (w // 32 + 1) + (torch.arange(w) // 32)[None]).expand(h, w)
    nb = int(blk.max()) + 1
    g = torch.Generator().manual_seed(seed)
    r = {}
    for q, name in enumerate(C6):
        m = ok & (cls == q)
        s, t = (torch.zeros(nb).index_add_(0, blk[m], x[m]) for x in (a - b, b))
        ix = torch.randint(0, nb, (4000, nb), generator=g)
        e = s[ix].sum(1) / t[ix].sum(1)
        r[name] = dict(
            change=float(s.sum() / t.sum()), interval=[float(x) for x in torch.quantile(e, torch.tensor([0.16, 0.84]))]
        )
    return r


if __name__ == "__main__":
    ck, out, th = sys.argv[1:4]
    torch.set_num_threads(int(th))
    res = {}
    H = {}
    CR = {}
    t0 = time.time()
    f = lambda v: " ".join(f"{x:8.3f}" for x in v)
    for cfg in [c for c in sys.argv[4:] if "=" in c]:
        p = cfg.split(":")
        cnt = {k: int(v) for k, v in (q.split("=") for q in p[1].split(","))}
        tg = p[2].split(",")
        bands = list(cnt)
        sol = len(p) > 3 and p[3] == "solve"
        sets = {b: (SJ if b in JW else SH)[cnt[b]] for b in bands}
        reps = max(len(sets[b]) for b in bands)
        acc = {}
        for i in range(reps):
            use = {b: sets[b][i % len(sets[b])] for b in bands}
            t1 = time.time()
            S, V, _ = run(ck, use, extra=bands)
            tr = time.time() - t1
            for b in tg:
                if b not in H:
                    H[b] = Held(b)
                j = bands.index(b)
                V_ = V[j] + (0.03 * S[j]) ** 2
                for kind in ("rule", "solved") if sol and b in JW and cnt[b] else ("rule",):
                    t1 = time.time()
                    Z = S[j] if kind == "rule" else P.polish(S[j], V[j], b, use[b], bx, SIG[b])
                    ts = time.time() - t1
                    o, cr, ok, cls = H[b].score(Z, ret=True)
                    vc = F.avg_pool2d(V_[None, None], H[b].f)[0, 0]
                    o["var"] = [float(vc[ok & (cls == q)].mean()) for q in range(6)]
                    o["rule_seconds"] = tr
                    o["solve_seconds"] = ts
                    acc.setdefault((b, kind), []).append(o)
                    c = CR.setdefault((p[0], b, kind), [torch.zeros_like(cr), ok, cls])
                    c[0] += cr / reps
        for (b, kind), a in acc.items():
            r = {k: [float(np.mean([q[k][j] for q in a])) for j in range(6)] for k in ("chi2", "err2", "se", "var")}
            r.update(
                ncell=a[0]["ncell"],
                sig=a[0]["sig"],
                counts=cnt,
                sets=[list(s) for s in sets[b]],
                rule_seconds=a[0]["rule_seconds"],
                solve_seconds=a[0]["solve_seconds"],
            )
            res[f"{p[0]} {b} {kind}"] = r
            print(
                f"{p[0]:12s} {b} {kind:6s} err2",
                f(r["err2"]),
                " chi2",
                f(r["chi2"]),
                " var",
                f(r["var"]),
                round(time.time() - t0),
                flush=True,
            )
        json.dump(res, open(out, "w"), indent=1)
    for cfg in [c for c in sys.argv[4:] if "=" not in c]:
        n, b = cfg.split(":")
        x, y = n.split("-")
        res[f"{x} against {y}, {b}"] = r = pair(CR[x, b, "solved"][0], CR[y, b, "solved"][0], *CR[x, b, "solved"][1:])
        print(cfg, {k: (round(v["change"], 3), [round(z, 3) for z in v["interval"]]) for k, v in r.items()}, flush=True)
    json.dump(res, open(out, "w"), indent=1)
