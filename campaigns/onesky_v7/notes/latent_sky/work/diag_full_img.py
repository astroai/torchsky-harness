import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
A, B, names, out = sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4]
fig, ax = plt.subplots(len(names), 4, figsize=(16, 4.2 * len(names)), squeeze=False)
for i, n in enumerate(names):
    a, b = np.load(f"{A}/xpred/{n}.npz"), np.load(f"{B}/xpred/{n}.npz")
    ok = a["valid"] & b["valid"]
    d, e, ma, mb = (x.astype(float) for x in (a["data"], a["err"], a["model"], b["model"]))
    e = np.where(e > 0, e, np.nan)
    med = np.nanmedian(d[ok])
    pa, pb, dm = np.where(ok, (d - ma) / e, np.nan), np.where(ok, (d - mb) / e, np.nan), np.where(ok, (mb - ma) / e, np.nan)
    for j, (im, t, kw) in enumerate([(np.arcsinh((np.where(ok, d, np.nan) - med) / np.nanmedian(e)), f"{n} {a['band']}: data (asinh)", dict(cmap="gray")),
                                      (pa, "pull, latents + state (pipeline-error weights)", dict(cmap="RdBu_r", vmin=-5, vmax=5)),
                                      (pb, "pull, everything on (model-noise weights)", dict(cmap="RdBu_r", vmin=-5, vmax=5)),
                                      (dm, "(model B - model A) / pipeline error", dict(cmap="RdBu_r", vmin=-3, vmax=3))]):
        h = ax[i, j].imshow(im, origin="lower", interpolation="nearest", **kw); ax[i, j].set_title(t, fontsize=9); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
        plt.colorbar(h, ax=ax[i, j], fraction=0.046)
    ex = np.where(ok, pb**2 - pa**2, 0)
    yy, xx = np.unravel_index(np.argsort(ex.ravel())[::-1][:8], ex.shape)
    print(n, "top excess pixels (y, x, excess, d-med, mA-med, mB-med, err):", [(int(y), int(x), round(float(ex[y, x])), round(float(d[y, x] - med), 3), round(float(ma[y, x] - med), 3), round(float(mb[y, x] - med), 3), round(float(e[y, x]), 3)) for y, x in zip(yy, xx)])
plt.tight_layout(); plt.savefig(out, dpi=70)
