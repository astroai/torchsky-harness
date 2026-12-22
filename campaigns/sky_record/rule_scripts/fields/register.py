"""Per-exposure shift (x,y), and quadratic background, against the band's own coadd (2 iterations); then bands against F277W."""

from common import *
import time

mod = "b"
BANDS = [sys.argv[1]]
torch.set_num_threads(int(sys.argv[2]))
LEVEL = CFG.get("level", 0.5)  # the quantile that starts the background
par = {}
t0 = time.time()


def coadd(b, par, skip=None):
    D = torch.zeros(NG, NG)
    W = torch.zeros(NG, NG)
    for k in KS[b]:
        if k == skip:
            continue
        e = load(b, mod, k)
        m = e["m"].reshape(-1)
        X = e["X"].reshape(-1)[m]
        Y = e["Y"].reshape(-1)[m]
        s, bg = par[(b, k)]
        w = 1 / float((e["vr"] + e["vp"]).reshape(-1)[m][::97].median())
        d = e["d"].reshape(-1)[m] - poly(X, Y) @ bg
        o = par.get(("out", b, k))
        if o is not None:
            keep = ~o
            X, Y, d = X[keep], Y[keep], d[keep]
        a, c = cic(X - s[0], Y - s[1], [d * w, torch.full_like(d, w)], NG)
        D += a
        W += c
    return D, W


for b in BANDS:
    for k in KS[b]:
        e = load(b, mod, k)
        med = float(e["d"][e["m"]][::97].quantile(LEVEL))
        bg = torch.zeros(6)
        bg[0] = med
        par[(b, k)] = (torch.zeros(2), bg)
    for it in range(3):
        D, W = coadd(b, par)
        C = torch.where(W > 0, D / W.clamp(min=1e-20), torch.zeros_like(W))
        C = F.avg_pool2d(C[None, None], 3, 1, 1)[0, 0] * 0.5 + C * 0.5
        gx = torch.zeros_like(C)
        gy = torch.zeros_like(C)
        gx[:, 1:-1] = (C[:, 2:] - C[:, :-2]) / 2
        gy[1:-1] = (C[2:] - C[:-2]) / 2
        st = torch.stack([C, gx, gy])
        msg = []
        for k in KS[b]:
            e = load(b, mod, k)
            m = e["m"].reshape(-1)
            X = e["X"].reshape(-1)[m]
            Y = e["Y"].reshape(-1)[m]
            d = e["d"].reshape(-1)[m]
            s, bg = par[(b, k)]
            v = float((e["vr"] + e["vp"]).reshape(-1)[m][::97].median())
            G = gather(st, X - s[0], Y - s[1], 2)
            r = d - G[0] - poly(X, Y) @ bg
            # background: faint pixels; shift: bright-ish pixels
            sg = v**0.5
            faint = (G[0].abs() < 3 * sg) & (r.abs() < 4 * sg)
            ii = torch.nonzero(faint)[:, 0][::5]
            P = poly(X[ii], Y[ii]).double()
            db = torch.linalg.solve(P.T @ P, P.T @ r[ii].double()).float()
            r = r - poly(X, Y) @ db
            br = (G[0] > 8 * sg) & (G[0] < 300 * sg)
            A = torch.stack([-G[1][br], -G[2][br], G[0][br]], -1).double()
            y = r[br].double()
            w = torch.ones_like(y)
            for _ in range(6):
                var = v + (0.03 * G[0][br]) ** 2
                AtA = (A * (w / var)[:, None]).T @ A
                q = torch.linalg.solve(AtA, (A * (w / var)[:, None]).T @ y)
                z = (y - A @ q) / var.sqrt()
                w = torch.where(z.abs() < 3, 1.0, 3 / z.abs()).double()
            par[(b, k)] = (s + q[:2].float(), bg + db)
            msg.append(
                (
                    round(float((s + q[:2].float())[0]) * 32, 1),
                    round(float((s + q[:2].float())[1]) * 32, 1),
                    round(float(q[2]), 4),
                )
            )
        # zero-mean shift gauge
        ms = torch.stack([par[(b, k)][0] for k in KS[b]]).mean(0)
        for k in KS[b]:
            par[(b, k)] = (par[(b, k)][0] - ms, par[(b, k)][1])
        print(mod, b, it, "shift mas, dgain", msg, "t", round(time.time() - t0), flush=True)
torch.save(par, ROOT + f"reg_{mod}_{b}.pt")
