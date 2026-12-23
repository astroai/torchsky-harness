"""Held-out scores in the One Sky box, protocol v1, long-wave filters: chi2/N with the protocol's sigma on pixels common to every method.
usage: box_baseline_fit_lib.py [LABEL=FOLDER ...]   (folders of <rootname>.npz with model, model_valid on the full detector)"""

from common import DATA
import sys, os, json, numpy as np

OUT = None
if "--json" in sys.argv:
    i = sys.argv.index("--json")
    OUT = sys.argv[i + 1]
    del sys.argv[i : i + 2]
D = DATA + "protocol_v1/"
R = sorted(f[:-4] for f in os.listdir(D + "heldout"))
M = dict(
    pipeline=D + "pred/stage3_blot",
    fusion=D + "pred/ssf4_200m",
    onesky=D + "pred/ks_direct_s0_400m",
    joint=D + "pred/os4_smacs_lat_state",
)
M.update(a.split("=") for a in sys.argv[1:])
BINS = [
    ("<1", -9e9, 1),
    ("1-5", 1, 5),
    ("5-20", 5, 20),
    ("20-50", 20, 50),
    ("50-200", 50, 200),
    (">200", 200, 9e9),
    ("headline", 5, 9e9),
    ("5-200", 5, 200),
]
rows = []
for r in R:
    x = np.load(f"{D}xpred/{r}.npz")
    m = np.load(f"{D}heldout/{r}.npz")
    y0, x0 = int(x["y0"]), int(x["x0"])
    ny, nx = x["data"].shape
    sl = (slice(y0, y0 + ny), slice(x0, x0 + nx))
    d = x["data"].astype(float)
    sg = m["sigma"][sl].astype(float)
    sn = m["snr_ref"][sl]
    ok = m["valid"][sl] & (sg > 0) & np.isfinite(sn) & (m["box_id"][sl] == 0) & x["valid"] & np.isfinite(d)
    P = {}
    for k, p in M.items():
        z = np.load(f"{p}/{r}.npz")
        P[k] = z["model"][sl].astype(float)
        ok &= np.isfinite(P[k]) & z["model_valid"][sl]
    rows.append(
        (
            str(x["band"]),
            sn[ok],
            {k: (((d - P[k]) / np.where(sg > 0, sg, 1)) ** 2)[ok] for k in M},
            {k: ((d - P[k]) / np.where(sg > 0, sg, 1))[ok] for k in M},
        )
    )
for b in ("F277W", "F356W", "F444W", "all"):
    q = [x for x in rows if b in (x[0], "all")]
    sn = np.concatenate([x[1] for x in q])
    print(b, "pixels", [int(((sn >= lo) & (sn < hi)).sum()) for _, lo, hi in BINS])
    for k in M:
        e = np.concatenate([x[2][k] for x in q])
        z = np.concatenate([x[3][k] for x in q])
        print(
            f"   {k:10s}",
            " ".join(f"{n} {e[(sn >= lo) & (sn < hi)].mean():7.3f}" for n, lo, hi in BINS),
            " median pull in blank",
            round(float(np.median(z[sn < 3])), 3),
        )

rng = np.random.default_rng(0)
idx = rng.integers(0, len(rows), (4000, len(rows)))
res = {}
hd = lambda k: (np.array([x[2][k][x[1] >= 5].sum() for x in rows]), np.array([(x[1] >= 5).sum() for x in rows]))
num0, den = hd("onesky")
print("headline, 68% interval over the", len(rows), "held-out exposures, and paired difference from onesky")
for k in M:
    num, _ = hd(k)
    v = num[idx].sum(1) / den[idx].sum(1)
    dv = (num - num0)[idx].sum(1) / den[idx].sum(1)
    lo, hi = np.percentile(v, [16, 84])
    a, c = np.percentile(dv, [16, 84])
    per = [round(float(n / d), 3) for n, d in zip(num, den)]
    print(
        f"   {k:10s} {num.sum() / den.sum():.3f} [{lo:.3f}, {hi:.3f}]   {(num - num0).sum() / den.sum():+.3f} [{a:+.3f}, {c:+.3f}]   per exposure",
        per,
    )
    sn = np.concatenate([x[1] for x in rows])
    e = np.concatenate([x[2][k] for x in rows])
    res[k] = dict(
        headline=float(num.sum() / den.sum()),
        interval=[float(lo), float(hi)],
        difference=float((num - num0).sum() / den.sum()),
        difference_interval=[float(a), float(c)],
        per_exposure=per,
        classes={n: float(e[(sn >= l) & (sn < h)].mean()) for n, l, h in BINS if ((sn >= l) & (sn < h)).any()},
        per_filter={
            b: float(np.concatenate([x[2][k][x[1] >= 5] for x in rows if x[0] == b]).mean())
            for b in ("F277W", "F356W", "F444W")
        },
    )
if OUT:
    json.dump(
        dict(pixels={n: int(((sn >= l) & (sn < h)).sum()) for n, l, h in BINS}, methods=res), open(OUT, "w"), indent=1
    )
