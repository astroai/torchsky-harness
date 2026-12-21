"""Figure of check 0a: one short and one deep F277W exposure of the same field: data, model, (data - model) / error, with the
bright pixels that the model does not hold circled.   python fig0a.py DIR OUT.png [SHORT_NAME DEEP_NAME]"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
D, OUT = sys.argv[1], sys.argv[2]
J = json.load(open(f"{D}/check0a.json")); C = np.load(f"{D}/check0a_cuts.npz"); O = {o["name"]: o for o in json.load(open(f"{D}/outliers0a.json"))}
rows = {r["name"]: r for r in J["rows"]}
f277 = [n for n in O if O[n]["filter"] == "F277W"]
short = sys.argv[3] if len(sys.argv) > 3 else sorted([n for n in f277 if O[n]["time"] < 30], key=lambda n: O[n]["n_none"])[len([n for n in f277 if O[n]["time"] < 30]) // 2]
deep = sys.argv[4] if len(sys.argv) > 4 else sorted([n for n in f277 if O[n]["time"] > 30], key=lambda n: -O[n]["n_bright"])[0]
fig, ax = plt.subplots(2, 3, figsize=(10.5, 7.3))
for i, name in enumerate((short, deep)):
    d, m, s, v = (C[f"{name}__{k}"] for k in ("d", "m", "sig", "valid"))
    v = v & np.isfinite(m)
    bg, bgm = np.median(d[v]), np.median(m[v])
    none = v & (d / s > 50) & ((m - bgm) / np.maximum(d - bg, 1e-30) < 0.1)
    hi = np.percentile(d[v], 99.7)
    st = lambda a: np.arcsinh((a - bg) / (0.02 * (hi - bg)))
    r = rows[name]; c = r["cards"]
    ax[i, 0].imshow(np.where(v, st(d), np.nan), origin="lower", cmap="Greys", vmin=0, vmax=st(hi))
    ax[i, 1].imshow(st(m), origin="lower", cmap="Greys", vmin=0, vmax=st(hi))
    im = ax[i, 2].imshow(np.where(v, (d - m) / s, np.nan), origin="lower", cmap="RdBu_r", vmin=-15, vmax=15)
    yy, xx = np.nonzero(none)
    for a in (ax[i, 0], ax[i, 2]):
        a.scatter(xx, yy, s=70, facecolors="none", edgecolors="#eb6834", linewidths=0.9)
    ax[i, 0].set_ylabel(f"{c['READPATT'].strip()}, {c['NGROUPS']} groups, {float(c['EFFEXPTM']):.1f} s", fontsize=10)
    ax[i, 0].set_title(f"data ({int(none.sum())} pixels circled)", fontsize=8.5, loc="left")
    ax[i, 1].set_title("model", fontsize=8.5, loc="left")
    ax[i, 2].set_title("(data - model) / error", fontsize=8.5, loc="left")
    for a in ax[i]:
        a.set_xticks([]); a.set_yticks([])
cb = fig.colorbar(im, ax=ax[:, 2], shrink=0.6, pad=0.02); cb.ax.tick_params(labelsize=7)
fig.subplots_adjust(wspace=0.04, hspace=0.12)
fig.savefig(OUT, dpi=130, bbox_inches="tight", facecolor="white")
print("wrote", OUT, short, deep)
