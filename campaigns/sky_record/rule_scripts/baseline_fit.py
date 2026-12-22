import sys
from baseline_fit_lib import *

b = sys.argv[1]
torch.set_num_threads(int(sys.argv[2]))
hd = Held(b)
res = {}
t0 = time.time()


def avg(l):
    return {k: [sum(x[k][i] for x in l) / len(l) for i in range(6)] for k in ("chi2", "err2", "n", "ncell", "sig")}


for n in (1, 2, 4, 7):
    for sg in (0.7, 1.0, 1.5, 2.2, 3.2):
        res[f"coadd {sg} n{n}"] = avg([hd.score(coadd(b, A, sg)) for A in SETS[n]])
    o = [mlpos(b, A, (10, 40)) for A in SETS[n][:2]]
    for st in (10, 40):
        res[f"ml+ {st} n{n}"] = avg([hd.score(x[st]) for x in o])
    print(b, n, round(time.time() - t0), flush=True)
json.dump(res, open(DATA + f"smacs/base_{b}.json", "w"))
for k, v in res.items():
    print(
        f"{k:18s} chi2 "
        + " ".join(f"{x:8.3f}" for x in v["chi2"])
        + "  err2 "
        + " ".join(f"{x:8.3f}" for x in v["err2"])
    )
print("pixels", v["n"], "cells", v["ncell"], "signal rms", v["sig"])
