"""The rule of many_fields/ on the three fields of the first rule, scored as the first rule was: the same regions, exposures, last solve and classes.
None of the three is among the fields that it learned from.
usage: new_rule.py strip|field OUT.json THREADS RULE.pt CONFIG...   with CONFIG = F277W=4,F444W=4:F277W,F444W ; 0 exposures ask for a band from the
others alone. For 'field' SKY_FIELD is set, and the half that no training of the first rule read is scored too."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
where, out, th, ck = sys.argv[1:5]
STRIP = where == "strip"
if STRIP:
    sys.path.insert(0, HERE)
    from score_final import *
else:
    sys.path.insert(0, HERE + "/fields")
    from score import *
import polish as P

sys.path.append(HERE + "/../many_fields")
from filters import FILTERS
from learned import LEVELS, load
from one_rule import FWHM, Bands

torch.set_num_threads(int(th))
CELL = 0.032  # arcsec
net = load(ck)
CLEAN = (DATA + "smacs/" if STRIP else ROOT) + "clean_b_{}_{}.pt"
KERNEL = (DATA + "smacs/" if STRIP else ROOT) + "K_b_{}.pt"
f = lambda v: " ".join(f"{x:9.3g}" for x in v)
kept = {}


def deposit(b, k):
    """the sums of one exposure on the cells, with the noise of blank sky, and what a unit of light adds to that noise"""
    if (b, k) not in kept:
        e = torch.load(CLEAN.format(b, k), mmap=True)
        X, Y = e["X"], e["Y"]
        q = e["ok"] & (X > bx[0]) & (X < bx[1] - 1) & (Y > bx[2]) & (Y < bx[3] - 1)
        X, Y, d, v = (
            X[q] - bx[0],
            Y[q] - bx[2],
            e["d"][q] / SIG[b],
            e["vb"][q] / SIG[b] ** 2,
        )
        shape = bx[3] - bx[2], bx[1] - bx[0]
        kept[b, k] = (
            torch.stack(P.dep4(X, Y, [d / v, 1 / v], shape)),
            float((e["kap"] / SIG[b] / v).median()),
        )
    return kept[b, k]


def look(use, tile=1024, mg=128):
    """the rule's sky and variance of every band, in the noise of one exposure"""
    names = sorted(use, key=lambda b: FILTERS[b][0])
    maps = torch.stack(
        [
            sum(deposit(b, k)[0] for k in use[b] or ())
            if use[b]
            else torch.zeros(2, bx[3] - bx[2], bx[1] - bx[0])
            for b in names
        ]
    )
    kernel = [torch.load(KERNEL.format(b)) for b in names]
    fwhm = torch.tensor(
        [
            float((k.sum() ** 2 / (k**2).sum() / (4 * math.pi)) ** 0.5) * FWHM
            for k in kernel
        ]
    )  # cells
    depth = torch.stack(
        [
            (
                m[1].sum() / (m[1] > 0).sum()
                if use[b]
                else deposit(b, 1)[0][1].sum() / (deposit(b, 1)[0][1] > 0).sum()
            )
            for m, b in zip(maps, names)
        ]
    )
    unit = 1 / (depth * fwhm**2).sqrt()
    column = lambda v: torch.as_tensor(v, dtype=torch.float32)[None]
    bands = Bands(
        wave=column([FILTERS[b][0] for b in names]),
        width=column([FILTERS[b][1] for b in names]),
        fwhm=column(fwhm * CELL),
        cell=column([CELL] * len(names)),
        unit=column(unit) * column([SIG[b] for b in names]),  # MJy/sr
        light=column([deposit(b, (use[b] or (1,))[0])[1] for b in names])
        * column(unit),
    )
    u = unit[:, None, None]
    d, w = maps[:, 0] * u, maps[:, 1] * u**2
    S, V = torch.zeros_like(d), torch.zeros_like(d)
    h, wd = d.shape[1:]
    whole = 2 ** (LEVELS - 1)
    with torch.no_grad():
        for y in range(0, h, tile):
            for x in range(0, wd, tile):
                y0, x0 = max(0, y - mg), max(0, x - mg)
                y1, x1 = min(h, y + tile + mg), min(wd, x + tile + mg)
                p, q = (
                    F.pad(
                        m[:, y0:y1, x0:x1], (0, (x0 - x1) % whole, 0, (y0 - y1) % whole)
                    )[None]
                    for m in (d, w)
                )
                s, hidden, about, found = net.trunk(p, q, bands, LEVELS)
                v = net._error(s, found[-1][2], q.clamp(min=0), hidden, about)
                to = slice(y, min(h, y + tile)), slice(x, min(wd, x + tile))
                at = (
                    slice(y - y0, y - y0 + to[0].stop - y),
                    slice(x - x0, x - x0 + to[1].stop - x),
                )
                S[:, *to], V[:, *to] = s[0][:, *at], v[0][:, *at]
    return dict(zip(names, S * u)), dict(zip(names, V * u**2))


H, res, t0 = {}, {}, time.time()
for cfg in sys.argv[5:]:
    counts, targets = cfg.split(":")
    cnt = {k: int(v) for k, v in (q.split("=") for q in counts.split(","))}
    sets = {b: (SJ[n] if STRIP else SETS[b][n]) if n else [()] for b, n in cnt.items()}
    reps = max(map(len, sets.values()))
    acc = {}
    for i in range(reps):
        use = {b: sets[b][i % len(sets[b])] for b in cnt}
        S, V = look(use)
        for b in targets.split(","):
            H.setdefault(b, Held(b))
            for kind in ("rule", "solved") if use[b] else ("rule",):
                Z = (
                    S[b]
                    if kind == "rule"
                    else P.polish(S[b], V[b], b, use[b], bx, SIG[b])
                )
                o, cr, ok, cls = H[b].score(Z, ret=True) if STRIP else H[b].score(Z)
                stated = F.avg_pool2d(V[b][None, None], H[b].f)[0, 0]
                o["stated"] = [float(stated[ok & (cls == q)].mean()) for q in range(6)]
                o["signal2"] = [
                    float((H[b].refc[ok & (cls == q)] ** 2).mean()) for q in range(6)
                ]
                acc.setdefault((b, kind), []).append(o)
    for (b, kind), a in acc.items():
        r = {
            k: [float(np.mean([q[k][j] for q in a])) for j in range(6)]
            for k in ("err2", "half", "stated", "signal2")
            if k in a[0]
        }
        res[f"{counts} {b} {kind}"] = r
        print(
            f"{counts:20s} {b} {kind:6s} err2",
            f(r["err2"]),
            "| half " + f(r["half"]) if "half" in r else "",
            "| stated",
            f(r["stated"]),
            round(time.time() - t0),
            flush=True,
        )
    json.dump(res, open(out, "w"), indent=1)
