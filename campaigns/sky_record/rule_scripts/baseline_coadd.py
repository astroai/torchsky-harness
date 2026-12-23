"""Best smoothed coadd per class, and power-law interpolation between two bands, on the same held-out cells as the rule.  usage: baseline_coadd.py THREADS BAND..."""

import sys
from score_strip import *

torch.set_num_threads(int(sys.argv[1]))
W = (0.7, 1.0, 1.5, 2.2, 3.2, 4.5)


def blur(z, sg):
    r = int(3.5 * sg) + 1
    g = torch.exp(-0.5 * (torch.arange(-r, r + 1) / sg) ** 2)
    g = g / g.sum()
    return F.conv2d(
        F.conv2d(z[None, None], g[None, None, :, None], padding=(r, 0)), g[None, None, None, :], padding=(0, r)
    )[0, 0]


def coadd(b, A, sg):
    q = maps(b, A)
    d, w = blur(q[0], sg), blur(q[1], sg)
    return d / w.clamp(min=0.02 * float(w.median()))


if __name__ == "__main__":
    res = {}
    t0 = time.time()
    for b in sys.argv[2:]:
        hd = Held(b)
        sets = SJ if b in JW else SH
        for n in (1, 4, 7) if b in JW else (1, 2, 5):
            o = []
            for sg in W:
                a = [hd.score(coadd(b, A, sg)) for A in sets[n][:2]]
                o.append([float(np.mean([x["err2"][j] for x in a])) for j in range(6)])
            best = [min(x[j] for x in o) for j in range(6)]
            res[f"{b} n{n}"] = dict(best=best, widths=[W[int(np.argmin([x[j] for x in o]))] for j in range(6)], all=o)
            print(
                b,
                n,
                "best coadd err2",
                " ".join(f"{v:8.3f}" for v in best),
                "widths",
                res[f"{b} n{n}"]["widths"],
                round(time.time() - t0),
                flush=True,
            )
    json.dump(res, open(DATA + "tmp_base4_" + "_".join(sys.argv[2:]) + ".json", "w"))
