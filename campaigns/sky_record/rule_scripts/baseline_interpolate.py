"""A filter that was never observed at a place, from its two neighbours' coadds: the classical answer to compare the rule with.
usage: baseline_interpolate.py THREADS OUT.json [TARGET LEFT RIGHT]     by default F356W from F277W and F444W; JWST bands with 7 exposures, HST bands with 5"""

import sys
from baseline_coadd import *

torch.set_num_threads(int(sys.argv[1]))
t0 = time.time()
T, L, R = sys.argv[3:6] if len(sys.argv) > 5 else ("F356W", "F277W", "F444W")
LAM, SG = tree4.LAM, tree4.SIGMA
t = np.log(LAM[T] / LAM[L]) / np.log(LAM[R] / LAM[L])
A = {b: (SJ[7] if b in JW else SH[5])[0] for b in (L, R)}
hd = Held(T)
u = SG[T]
res = {}
C = {
    (b, sg): coadd(b, A[b], sg) * SG[b] / u for b in (L, R) for sg in (0.7, 1.0, 1.5, 2.2, 3.2)
}  # both in units of the target's noise
print("coadds", round(time.time() - t0), flush=True)


def show(k, S):
    o = hd.score(S)
    res[k] = o["err2"]
    print(f"{k:42s}", " ".join(f"{x:8.3f}" for x in o["err2"]), round(time.time() - t0), flush=True)
    return o["err2"]


best = {}
for (b1, s1), a in C.items():
    if b1 != L:
        continue
    for (b2, s2), b in C.items():
        if b2 != R:
            continue
        lin = (1 - t) * a + t * b
        pos = (a > 0.5) & (b > 0.5)
        pw = torch.where(pos, torch.exp((1 - t) * torch.log(a.clamp(min=0.5)) + t * torch.log(b.clamp(min=0.5))), lin)
        e = show(f"power law  {s1} {s2}", pw)
        best.setdefault("power law", []).append(e)
out = {k: [min(x[j] for x in v) for j in range(6)] for k, v in best.items()}
print("best per class", out)
json.dump(dict(best=out, all=res), open(sys.argv[2], "w"))
