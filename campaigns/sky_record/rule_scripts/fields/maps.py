"""Per-exposure additive records on the 0.032" grid (float16, noise units): input record (bilinear deposit, blank-sky weights) and loss record (order-4 deposit, weights with source noise and a 3% model error)."""

from common import *
import numpy as np, time

mod, b = "b", sys.argv[1]
torch.set_num_threads(int(sys.argv[2]))
n = NG
t0 = time.time()
ref = torch.load(ROOT + f"ref_{mod}_{b}.pt")["M"]
OUTD = ROOT + "maps/"
os.makedirs(OUTD, exist_ok=True)
SIG = (
    float(
        torch.stack(
            [
                (lambda e: e["vb"][e["ok"]][::97].median())(torch.load(ROOT + f"clean_{mod}_{b}_{k}.pt", mmap=True))
                for k in KS[b]
            ]
        ).median()
    )
    ** 0.5
)
json.dump(SIG, open(ROOT + f"sig_{b}.json", "w"))  # noise of one exposure in blank sky


def dep4(x, y, vals, o=4):
    mm = o // 2 - 1
    xf = torch.floor(x)
    yf = torch.floor(y)
    wx = lag_weights(x - xf, o)
    wy = lag_weights(y - yf, o)
    xf = xf.long() - mm
    yf = yf.long() - mm
    q = (xf >= 0) & (yf >= 0) & (xf + o <= n) & (yf + o <= n)
    xf, yf, wx, wy = xf[q], yf[q], wx[q], wy[q]
    vals = [v[q] for v in vals]
    out = [torch.zeros(n * n) for _ in vals]
    for i in range(o):
        for j in range(o):
            c = wy[:, i] * wx[:, j]
            idx = (yf + i) * n + xf + j
            for u, v in zip(out, vals):
                u.index_add_(0, idx, c * v)
    return [u.view(n, n) for u in out]


arr = np.lib.format.open_memmap(f"{OUTD}{mod}_{b}.npy", mode="w+", dtype=np.float16, shape=(len(KS[b]), 4, n, n))
c0 = []
for k in KS[b]:
    e = torch.load(ROOT + f"clean_{mod}_{b}_{k}.pt")
    ok = e["ok"].reshape(-1)
    X = e["X"].reshape(-1)[ok]
    Y = e["Y"].reshape(-1)[ok]
    d = e["d"].reshape(-1)[ok] / SIG
    vb = e["vb"].reshape(-1)[ok] / SIG**2
    S = gather(ref[None], X, Y, 4)[0] / SIG
    w = 1 / vb
    wl = 1 / (vb + e["kap"] / SIG * S.clamp(min=0) + (0.03 * S) ** 2)
    D, W = cic(X, Y, [w * d, w], n)
    DL, OL = dep4(X, Y, [wl * d, wl])
    arr[k - 1] = torch.stack([D, W, DL, OL]).numpy().astype(np.float16)
    c0.append(float((wl * d * d).sum()))
    if k == 1:
        print(mod, b, "noise", SIG, "median w", float(w.median()), "max D", float(D.abs().max()), flush=True)
arr.flush()
np.save(f"{OUTD}ref_{mod}_{b}.npy", (ref / SIG).numpy().astype(np.float32))
print("done", mod, b, round(time.time() - t0))
