"""Every band alone, through the rule, on the training regions: from one exposure, from three and from all of them.   usage: pre.py CKPT THREADS"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))


import sys, os, time

sys.path.insert(0, HERE)
from places import *

torch.set_num_threads(int(sys.argv[2]))
os.makedirs(PRE, exist_ok=True)
net = Rule4(32)
net.load_state_dict(torch.load(sys.argv[1], weights_only=False)["net"])
net.eval()
rng = np.random.default_rng(0)
t0 = time.time()
for m, bs in BANDS.items():
    for b in bs:
        os.system(
            f"dd if={mpath(m, b)} of=/dev/null bs=16M 2>/dev/null"
        )  # read once in order: far faster than page by page
        n = nexp(m, b)
        sets = [rng.permutation(n)[:k].tolist() for k in (1, 3)] + [list(range(n))]
        for i, ks in enumerate(sets if m != "a" else sets[1:]):
            S, V = alone(net, summed(m, b, ks, REG[m], 0), b)
            np.save(
                f"{PRE}{m}_{b}_{i}.npy",
                torch.stack([S, V]).clamp(-6e4, 6e4).numpy().astype(np.float16),
            )
            print(m, b, i, ks, round(time.time() - t0), flush=True)
