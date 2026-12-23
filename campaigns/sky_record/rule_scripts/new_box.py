"""The rule of many_fields/ in the One Sky box: predictions of the held-out long-wave exposures of protocol v1, made as box_predict.py makes those of
the first rule. The rule never saw this cluster. box_score.py scores them.
usage: new_box.py RULE.pt OUTDIR THREADS [solve]"""

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import many_sky
from box_predict import *
from learned import load

ck, out, th = sys.argv[1:4]
torch.set_num_threads(int(th))
os.makedirs(out, exist_ok=True)
bands = ("F277W", "F356W", "F444W")
given = {b: [k for k in range(1, 10) if k not in HELD[b]] for b in bands}
q = torch.stack([maps(b, given[b]) for b in bands])
light = []
for b in bands:
    e = torch.load(DATA + f"smacs/clean_b_{b}_{given[b][0]}.pt", mmap=True)
    light.append(
        float(
            e["kap"]
            / SIG[b]
            / (e["vb"][::8, ::8][e["ok"][::8, ::8]] / SIG[b] ** 2).median()
        )
    )
kernels = [torch.load(DATA + f"smacs/K_b_{b}.pt") for b in bands]
t = time.time()
S, V = many_sky.look(load(ck), bands, q, light, [SIG[b] for b in bands], kernels)
if "solve" in sys.argv:
    S = torch.stack(
        [polish(S[i], V[i], b, given[b], bx, SIG[b]) for i, b in enumerate(bands)]
    )
print("sky of the box", tuple(S.shape), round(time.time() - t, 1), "s", flush=True)
for i, b in enumerate(bands):
    for k in HELD[b]:
        r, m, sl, par = adjust(S[i], b, k)
        full = np.full((2048, 2048), np.nan, np.float32)
        full[sl] = m
        np.savez_compressed(f"{out}/{r}.npz", model=full, model_valid=np.isfinite(full))
        print(b, k, "gain-1, shift mas per half", par, flush=True)
