"""Does the final sky state its error?  On places and exposures that no training read: the variance that the formula leaves, and the learned head, over the squared error
that two exposures kept out show without noise.
usage: eval_final.py strip|field OUT.json THREADS CKPT HEADS CONFIG...   with CONFIG = F277W=4:F277W ; for 'field' SKY_FIELD is set and the half that no training read is used"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = (
    os.environ.get("SKY_RECORD_DATA", "data") + "/"
)  # folder that holds the maps and the trained rules


import sys

HD = sys.argv[5]
sys.argv[5] = "none"
CFGS = sys.argv[6:]
sys.argv = sys.argv[:6]
exec(
    open(HERE + "/eval_err.py").read().split("\nH = {}\n")[0]
)  # the same regions, exposures and records as for the rule's error
from final_head import FinalHead

FH = {}
[
    FH.setdefault(k, FinalHead()).load_state_dict(v)
    for k, v in torch.load(HD, weights_only=False)["heads"].items()
]
q4 = lambda a: F.avg_pool2d(a[..., None, :, :], 2).squeeze(-3) * 4
mean = lambda a: q4(a) / 4
res = {}
HM = {}


def rule_all(use, b, tile=512, mg=64):
    """the rule's sky and variance of band b in this field's units, and its hidden layer over native pixels"""
    bands = list(use)
    j = bands.index(b)
    rho = torch.tensor([1.0 if STR else TRAIN[q] / SIG[q] for q in bands])
    dl = tree4.describe(bands)
    q = (
        torch.stack([maps(k, use[k]) for k in bands])
        * torch.stack([rho, rho**2], 1)[:, :, None, None]
    )
    B, _, h, w = q.shape
    S, V = torch.zeros(h, w), torch.zeros(h, w)
    hid = torch.zeros(32, h // 2, w // 2)
    with torch.no_grad():
        for y in range(0, h, tile):
            for x in range(0, w, tile):
                y0, x0 = max(0, y - mg), max(0, x - mg)
                y1, x1 = min(h, y + tile + mg), min(w, x + tile + mg)
                p = q[:, :, y0:y1, x0:x1]
                H_, W_ = p.shape[-2:]
                p = F.pad(p, (0, (-W_) % 64, 0, (-H_) % 64))
                s, o, z = trunk(net, p[None, :, 0], p[None, :, 1], *dl, 7)
                yy, xx = min(tile, h - y), min(tile, w - x)
                cut = lambda a: a[..., y - y0 : y - y0 + yy, x - x0 : x - x0 + xx]
                S[y : y + yy, x : x + xx] = cut(s[0, j])
                V[y : y + yy, x : x + xx] = cut(o[-1][2][0, j])
                t = mean(cut(z[j].float())[..., : yy // 2 * 2, : xx // 2 * 2])
                hid[:, y // 2 : y // 2 + t.shape[1], x // 2 : x // 2 + t.shape[2]] = t
    return (
        S * rho[j],
        V * rho[j] ** 2,
        q[j, 1] / rho[j] ** 2,
        hid,
        float(rho[j]),
        dl[0][j],
    )


def last(S, V, b, ks):
    """the last solve as polish2 does it, with the weight averaged over the blur"""
    Z, vl = polish2(S, V + (0.03 * S) ** 2, b, ks, cell=False)
    K = (
        torch.load(DATA + f"smacs/K_b_{b}.pt")
        if STR
        else torch.load(P.ROOT + f"K_b_{b}.pt")
    )
    _, W = P.record4(Z, b, ks, bx, SIG[b], 0.0)
    n, m = S.shape
    hh = K.shape[-1] // 2
    L = [int(2 ** math.ceil(math.log2(t + 2 * hh))) for t in (n, m)]
    return (
        Z,
        vl,
        P.conv(W.clamp(min=0), torch.fft.rfft2(K**2, s=L), L, hh, True).clamp(min=0)
        / float((K**2).sum()),
    )


for cfg in CFGS:
    cc, tg = cfg.split(":")[:2]
    cnt = {k: int(v) for k, v in (q.split("=") for q in cc.split(","))}
    for b in tg.split(","):
        reps = max(len(sets(k, n)) for k, n in cnt.items())
        acc = {}
        if b not in HM:
            (D1, O1), (D2, O2) = (maps(b, [k], 2) for k in HE(b))
            m = torch.zeros_like(D1, dtype=torch.bool)
            m[MG:-MG, MG:-MG] = True
            ref = crop(
                np.load(
                    (
                        DATA + f"smacs/maps/ref_b_{b}.npy"
                        if STR
                        else ROOT + f"maps/ref_b_{b}.npy"
                    ),
                    mmap_mode="r",
                )
            )
            HM[b] = (
                D1,
                O1,
                D2,
                O2,
                (q4(m.float()) > 3.5) & (q4(O1) > 0.3) & (q4(O2) > 0.3),
                torch.bucketize(mean(ref), EDGE),
            )
        D1, O1, D2, O2, mk, cl = HM[b]
        for i in range(reps):
            use = {k: sets(k, n)[i % len(sets(k, n))] for k, n in cnt.items()}
            S, V, W, hid, r, d = rule_all(use, b)
            Z, vl, Ws = last(S, V, b, use[b])
            PP = q4(O1) * q4(O2)
            G = q4(D1 - O1 * Z) * q4(D2 - O2 * Z)
            sc = torch.stack(
                [
                    mean(Z) / r,
                    mean(S) / r,
                    mean(V) / r**2,
                    mean(W) * r**2,
                    mean(Ws) * r**2,
                    mean(vl) / r**2,
                    (mean(Z**2) - mean(Z) ** 2) / r**2,
                ]
            ).flatten(1)
            vs = {"formula": mean(vl)}
            with torch.no_grad():
                for k, h in FH.items():
                    vs[k] = (
                        torch.cat(
                            [
                                h(
                                    sc[:, a : a + 400000],
                                    hid.flatten(1)[:, a : a + 400000],
                                    d,
                                )
                                for a in range(0, sc.shape[1], 400000)
                            ]
                        ).view(vs["formula"].shape)
                        * r**2
                    )
            for k, v in vs.items():
                a = acc.setdefault(k, [torch.zeros_like(G), torch.zeros_like(G)])
                a[0] += PP * v
                a[1] += G
        for k, (num, den) in acc.items():
            R = boot(num, den, mk, cl)
            res[f"{cc} {b} {k}"] = R
            print(
                f"{cc} {b} {k:8s} stated/actual",
                f([v[0] for v in R.values()]),
                " from",
                f([v[1] for v in R.values()]),
                " to",
                f([v[2] for v in R.values()]),
                round(time.time() - t0),
                flush=True,
            )
    json.dump(res, open(out, "w"), indent=1)
print("finished")
