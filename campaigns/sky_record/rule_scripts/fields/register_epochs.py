"""Exposures of several visits: after register.py, solve each exposure's shift and linear distortion (rotation, scale, shear) against the coadd of all,
until the steps are small.  The corrected positions replace those of the prepared exposures."""

from common import *
import time

b = sys.argv[1]
torch.set_num_threads(int(sys.argv[2]))
t0 = time.time()
par = torch.load(ROOT + f"reg_b_{b}.pt")
lin = {k: torch.zeros(2, 3) for k in KS[b]}
for k in KS[b]:
    lin[k][:, 0] = par[(b, k)][0]


def basis(X, Y):
    return torch.stack([torch.ones_like(X), X / NG * 2 - 1, Y / NG * 2 - 1], -1)


E = {}
for k in KS[b]:
    e = load(b, "b", k)
    m = e["m"].reshape(-1)
    v = float((e["vr"] + e["vp"]).reshape(-1)[m][::97].median())
    E[k] = dict(X=e["X"].reshape(-1)[m], Y=e["Y"].reshape(-1)[m], d=e["d"].reshape(-1)[m], v=v)
    E[k]["d"] = E[k]["d"] - poly(E[k]["X"], E[k]["Y"]) @ par[(b, k)][1]
    z = torch.zeros(2048 * 2048)
    z[torch.nonzero(m)[:, 0]] = (E[k]["d"] > 4 * v**0.5).float()
    near = (F.max_pool2d(z.view(1, 1, 2048, 2048), 7, 1, 3)[0, 0].reshape(-1) > 0)[m]  # only pixels near a source
    for a in "XYd":
        E[k][a] = E[k][a][near]
for it in range(int(sys.argv[3])):
    D = torch.zeros(NG, NG)
    W = torch.zeros(NG, NG)
    for k, e in E.items():
        s = basis(e["X"], e["Y"]) @ lin[k].T
        a, c = cic(e["X"] - s[:, 0], e["Y"] - s[:, 1], [e["d"] / e["v"], torch.full_like(e["d"], 1 / e["v"])], NG)
        D += a
        W += c
    C = torch.where(W > 0, D / W.clamp(min=1e-20), torch.zeros_like(W))
    C = F.avg_pool2d(C[None, None], 3, 1, 1)[0, 0] * 0.5 + C * 0.5
    gx = torch.zeros_like(C)
    gy = torch.zeros_like(C)
    gx[:, 1:-1] = (C[:, 2:] - C[:, :-2]) / 2
    gy[1:-1] = (C[2:] - C[:-2]) / 2
    st = torch.stack([C, gx, gy])
    big = 0
    for k, e in E.items():
        B = basis(e["X"], e["Y"])
        s = B @ lin[k].T
        G = gather(st, e["X"] - s[:, 0], e["Y"] - s[:, 1], 2)
        sg = e["v"] ** 0.5
        br = (G[0] > 6 * sg) & (G[0] < 300 * sg)
        r = (e["d"] - G[0])[br].double()
        A = torch.cat([-G[1][br, None] * B[br], -G[2][br, None] * B[br], G[0][br, None]], 1).double()
        w = torch.ones_like(r)
        var = e["v"] + (0.03 * G[0][br]) ** 2
        for _ in range(6):
            Aw = A * (w / var)[:, None]
            q = torch.linalg.solve(Aw.T @ A, Aw.T @ r)
            z = (r - A @ q) / var.sqrt()
            w = torch.where(z.abs() < 3, 1.0, 3 / z.abs()).double()
        st_ = q[:6].view(2, 3).float()
        lin[k] = lin[k] + st_
        big = max(big, float(st_.abs().max()) * 32)
    ms = torch.stack(list(lin.values())).mean(0)
    for k in lin:
        lin[k] = lin[k] - ms
    print(b, it, "largest step (mas)", round(big, 2), "seconds", round(time.time() - t0), flush=True)
    if big < 0.5:
        break
for k in KS[b]:
    print(
        k,
        "shift mas",
        [round(float(x) * 32, 1) for x in lin[k][:, 0]],
        "linear, mas at the edge",
        [round(float(x) * 32, 1) for x in lin[k][:, 1:].reshape(-1)],
    )
torch.save(lin, ROOT + f"lin_{b}.pt")
for k in KS[b]:
    e = torch.load(path(b, "b", k))
    s = basis(e["X"], e["Y"]) @ lin[k].T
    e["X"] = e["X"] - s[..., 0]
    e["Y"] = e["Y"] - s[..., 1]
    torch.save(e, path(b, "b", k))
    par[(b, k)] = (torch.zeros(2), par[(b, k)][1])
torch.save(par, ROOT + f"reg_b_{b}.pt")
