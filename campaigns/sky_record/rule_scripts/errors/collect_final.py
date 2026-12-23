"""Examples for the stated error of the final sky.  On boxes of the training regions of the three fields: the rule from n exposures, the exact last solve about it,
and the product of the residuals of two disjoint halves of the exposures that neither was given, over one native pixel (2 x 2 cells).
usage: collect_final.py CKPT OUT.pt DRAWS SEED THREADS"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = (
    os.environ.get("SKY_RECORD_DATA", "data") + "/"
)  # folder that holds the maps and the trained rules


import sys, os, json, math, time

sys.path.insert(0, HERE)
sys.path.append(HERE + "/..")
import numpy as np, torch, torch.nn.functional as F, tree4
from tree4 import Rule4, describe, SIGMA
from rule_err import trunk
import polish as P
from common import gather

ck, out, draws, seed, th = (
    sys.argv[1],
    sys.argv[2],
    int(sys.argv[3]),
    int(sys.argv[4]),
    int(sys.argv[5]),
)
torch.set_num_threads(th)
rng = np.random.default_rng(seed)
tree4.set_hst({"F105W": 0.0915, "F125W": 0.1078, "F140W": 0.1240, "F160W": 0.0492})
FD = DATA + "fields/"
SM = DATA + "smacs/"
BANDS = ("F160W", "F277W", "F444W")
desc, lsig = describe(BANDS)
REG = {
    "a": (140, 4200, 140, 4200),
    "b": (140, 2700, 140, 4200),
    "deep": (140, 1940, 400, 3900),
    "group": (960, 2360, 380, 4000),
}
PLACES = ("a", "b", "deep", "group")
SHARE = (0.15, 0.35, 0.25, 0.25)
EDGE = torch.tensor([1.0, 3.0, 10.0, 50.0, 200.0])
net = Rule4(32)
net.load_state_dict(torch.load(ck, weights_only=False)["net"])
net.eval()
BOX = 960
MG = 64
PER = 6000


def folder(m):
    return (SM, m) if m in "ab" else (FD + m + "/", "b")


def maps(m, b):
    return np.load(
        (DATA + "hst/" if b == "F160W" else folder(m)[0])
        + f"maps/{folder(m)[1]}_{b}.npy",
        mmap_mode="r",
    )


def rho(m, b):
    return 1.0 if m in "ab" else SIGMA[b] / json.load(open(f"{FD}{m}/sig_{b}.json"))


def sums(m, b, A, which, bx):
    q = maps(m, b)
    return sum(
        (
            torch.nan_to_num(
                torch.from_numpy(
                    np.array(
                        q[k - 1, which : which + 2, bx[2] : bx[3], bx[0] : bx[1]]
                    ).astype(np.float32)
                ),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            for k in A
        ),
        torch.zeros(2, bx[3] - bx[2], bx[1] - bx[0]),
    )


def record(m, S, b, ks, bx, sig):
    d_, w_ = folder(m)
    G, W = torch.zeros_like(S), torch.zeros_like(S)
    for k in ks:
        e = torch.load(f"{d_}clean_{w_}_{b}_{k}.pt", mmap=True)
        X, Y = e["X"], e["Y"]
        q = e["ok"] & (X > bx[0]) & (X < bx[1] - 1) & (Y > bx[2]) & (Y < bx[3] - 1)
        X, Y, d, vb = X[q] - bx[0], Y[q] - bx[2], e["d"][q] / sig, e["vb"][q] / sig**2
        s = gather(S[None], X, Y, 6)[0]
        w = 1 / (vb + e["kap"] / sig * s.clamp(min=0))
        g, c = P.dep4(X, Y, [w * (d - s), w], S.shape)
        G += g
        W += c
    return G, W


KER = {}


def kernel(m, b):
    if (m, b) not in KER:
        d_, w_ = folder(m)
        K = torch.load(f"{d_}K_{w_}_{b}.pt")
        Kh = torch.fft.fft2(K, s=(128, 128)).abs() ** 2
        Bh = torch.fft.fft2(torch.full((2, 2), 0.25), s=(128, 128)).abs() ** 2
        KER[m, b] = (
            K,
            torch.stack(
                [
                    (Kh * Bh / (1 + math.exp(float(u)) * Kh)).mean()
                    for u in torch.linspace(-12, 12, 121)
                ]
            ),
        )
    return KER[m, b]


def last(m, S, V, b, ks, bx, sig, passes=2, iters=20):
    """the last solve with its old prior variance, the exposures' weight averaged over the blur, and the variance of a 2 x 2 mean that is left by formula"""
    K, tab = kernel(m, b)
    k2 = float((K**2).sum())
    S0 = S
    v = (((0.03 * S0) ** 2 + V) / k2).clamp(min=1e-12)
    x = None
    for _ in range(passes):
        G, W = record(m, S, b, ks, bx, sig)
        v_ = torch.where(W == 0, 1e-12, v)
        W = W.clamp(min=0)
        x, d = P.solve(S0, v_, G + W * (S - S0), W, K, iters, x)
        S = S0 + d
    n, mm = S.shape
    hh = K.shape[-1] // 2
    L = [int(2 ** math.ceil(math.log2(t + 2 * hh))) for t in (n, mm)]
    Ws = P.conv(W, torch.fft.rfft2(K**2, s=L), L, hh, True).clamp(min=0) / k2
    u = ((torch.log((Ws * v).clamp(min=1e-6)) + 12) / 0.2).clamp(0, 119.999)
    i = u.long()
    f = u - i
    return S, v * (tab[i] * (1 - f) + tab[i + 1] * f), Ws


q4 = lambda a: F.avg_pool2d(a[..., None, :, :], 2).squeeze(-3) * 4


def main():
    rows = []
    t0 = time.time()
    for i in range(draws):
        m = str(rng.choice(PLACES, p=SHARE))
        have = [
            b
            for b in BANDS
            if (b != "F160W" or m == "b")
            and (m in "ab" or os.path.exists(f"{FD}{m}/maps/b_{b}.npy"))
        ]
        tg = str(rng.choice([b for b in have if b != "F160W"]))
        x0, x1, y0, y1 = REG[m]
        x = int(rng.integers(x0, x1 - BOX + 1))
        y = int(rng.integers(y0, y1 - BOX + 1))
        bx = (x, x + BOX, y, y + BOX)
        N = maps(m, tg).shape[0]
        n = min(
            int(
                rng.choice(
                    [1, 2, 3, 4, 5, 6, 7], p=[0.22, 0.18, 0.15, 0.15, 0.12, 0.1, 0.08]
                )
            ),
            N - 2,
        )
        pm = rng.permutation(N) + 1
        A, B = pm[:n], pm[n:]
        h = (len(B) + int(rng.random() < 0.5)) // 2
        use = {tg: A}
        for b in have:
            if b != tg and rng.random() < 0.5:
                nb = maps(m, b).shape[0]
                use[b] = rng.permutation(nb)[: int(rng.integers(1, nb + 1))] + 1
        bands = [b for b in BANDS if b in use]
        ix = [BANDS.index(b) for b in bands]
        r = torch.tensor([rho(m, b) for b in bands])
        q = (
            torch.stack([sums(m, b, use[b], 0, bx) for b in bands])
            * torch.stack([r, r**2], 1)[:, :, None, None]
        )
        j = bands.index(tg)
        rt = float(r[j])
        sig = SIGMA[tg] / rt
        with torch.no_grad():
            S, o, z = trunk(net, q[None, :, 0], q[None, :, 1], desc[ix], lsig[ix], 7)
            V = o[-1][2][0, j]
            S = S[0, j]
            Z, vl, Ws = last(m, S * rt, V * rt**2, tg, A, bx, sig)
            Z, vl, Ws = Z / rt, vl / rt**2, Ws * rt**2
            W = q[j, 1]  # in the units of the training field
            (D1, O1), (D2, O2) = (sums(m, tg, k, 2, bx) for k in (B[:h], B[h:]))
            D1, D2, O1, O2 = D1 * rt, D2 * rt, O1 * rt**2, O2 * rt**2
            c = slice(MG, -MG)
            cut = lambda a: a[..., c, c]
            g1, g2, p1, p2 = (q4(cut(a)) for a in (D1 - O1 * Z, D2 - O2 * Z, O1, O2))
            mean = lambda a: q4(cut(a)) / 4
            ok = (p1 > 0.32) & (p2 > 0.32) & (mean(Ws) > 0)
            ref = torch.nan_to_num(
                torch.from_numpy(
                    np.array(maps_ref(m, tg)[bx[2] : bx[3], bx[0] : bx[1]]).astype(
                        np.float32
                    )
                ),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            cl = torch.bucketize(mean(Z) * rt, EDGE)
            cr = torch.bucketize(mean(ref), EDGE)
            sc = torch.stack(
                [
                    mean(Z),
                    mean(S),
                    mean(V),
                    mean(W),
                    mean(Ws),
                    mean(vl),
                    mean(Z**2) - mean(Z) ** 2,
                ]
            )
            hid = mean(z.float()[j])
            e = g1 * g2 / (p1 * p2)
            for k in range(
                6
            ):  # as many of each class of the sky itself, which does not know the exposures kept out
                f = torch.nonzero(ok & (cl == k))
                f = f[torch.from_numpy(rng.permutation(len(f))[:PER].copy())]
                if len(f):
                    a, b_ = f.T
                    rows.append(
                        dict(
                            scal=sc[:, a, b_].clone(),
                            hid=hid[:, a, b_].half().clone(),
                            e=e[a, b_].clone(),
                            p=torch.stack([p1[a, b_], p2[a, b_]]),
                            ref=cr[a, b_].to(torch.int8),
                            cls=k,
                            band=BANDS.index(tg),
                            n=n,
                            place=PLACES.index(m),
                            others=len(bands) - 1,
                            draw=i,
                        )
                    )
        if i % 5 == 4 or i == draws - 1:
            torch.save(rows, out)
            print(
                i + 1,
                m,
                tg,
                "n",
                n,
                bands,
                "examples",
                sum(len(r_["e"]) for r_ in rows),
                round(time.time() - t0),
                "s",
                flush=True,
            )


def maps_ref(m, b):
    return np.load(folder(m)[0] + f"maps/ref_{folder(m)[1]}_{b}.npy", mmap_mode="r")


if __name__ == "__main__":
    main()
    print("finished", flush=True)
