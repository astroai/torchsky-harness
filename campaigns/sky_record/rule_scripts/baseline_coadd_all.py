"""The best smoothed coadd per class, on the same held-out cells and the same sets of exposures as score_final.py.  usage: baseline_coadd_all.py THREADS OUT.json BAND:n,n,..."""

import sys
from baseline_coadd import *

torch.set_num_threads(int(sys.argv[1]))
res = {}
t0 = time.time()
for a in sys.argv[3:]:
    b, ns = a.split(":")
    hd = Held(b)
    for n in map(int, ns.split(",")):
        o = {
            sg: np.mean([hd.score(coadd(b, A, sg))["err2"] for A in (SJ if b in JW else SH)[n]], 0).tolist() for sg in W
        }
        best = [min(v[j] for v in o.values()) for j in range(6)]
        res[f"{b} n{n}"] = dict(
            best=best, widths=[min(o, key=lambda s: o[s][j]) for j in range(6)], all={str(k): v for k, v in o.items()}
        )
        print(
            b, n, " ".join(f"{v:9.4f}" for v in best), res[f"{b} n{n}"]["widths"], round(time.time() - t0), flush=True
        )
        json.dump(res, open(sys.argv[2], "w"), indent=1)
