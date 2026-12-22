"""Speed of the three steps on one CPU core, on the test strip.  usage: speed_one_core.py CKPT THREADS"""

import sys, json, time
from score_strip import *
import polish as P

ck, th = sys.argv[1:3]
torch.set_num_threads(int(th))
b = "F277W"
A = (1, 2, 4, 5, 6, 7, 9)
out = {"threads": int(th)}
import box_predict as B

three = ["F277W", "F356W", "F444W"]
q = torch.stack([B.maps(c, A) for c in three])
t = time.time()
S, V = B.rule(ck, q, three)
out["rule, three bands together, million cells of one band per second"] = round(S.numel() / (time.time() - t) / 1e6, 3)
print(out, flush=True)
t = time.time()
S, V, _ = run(ck, {b: A}, extra=[b])
out["rule, one band alone, million cells per second"] = round(S.numel() / (time.time() - t) / 1e6, 3)
print(out, flush=True)
t = time.time()
G, W = P.record4(S[0], b, A, bx, SIG[b])
n = 0
for k in A:
    e = torch.load(DATA + f"smacs/clean_b_{b}_{k}.pt", mmap=True)
    n += int((e["ok"] & (e["X"] > bx[0]) & (e["X"] < bx[1] - 1) & (e["Y"] > bx[2]) & (e["Y"] < bx[3] - 1)).sum())
out["gather, million pixels per second"] = round(n / (time.time() - t) / 1e6, 3)
print(out, flush=True)
K = torch.load(DATA + f"smacs/K_b_{b}.pt")
v = (((0.03 * S[0]) ** 2 + V[0]) / float((K**2).sum())).clamp(min=1e-12)
t = time.time()
P.solve(S[0], v, G, W.clamp(min=0), K, 40)
out["solve with 40 iterations, million cells per second"] = round(S.numel() / (time.time() - t) / 1e6, 3)
print(out, flush=True)
if len(sys.argv) > 3:
    json.dump(out, open(sys.argv[3], "w"), indent=1)
