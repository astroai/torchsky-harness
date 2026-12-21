"""Figure of check 0c: one moving source in held-out HST exposures of three dates: data, model and (data - model) / error for two seeds.
python fig0c.py DIR SPLITS.json SOURCE OUT.png"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
D, SP, SRC, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
J = json.load(open(f"{D}/check0c.json")); st = np.load(f"{D}/check0c_stamps.npz"); labs = list(J["labels"])
mjd = {e["rootname"]: e["mjd"] for e in json.load(open(SP))["exposures"]}
rows = sorted([r for r in J["rows"] if r["source"] == SRC and r["n"] < 8], key=lambda r: mjd[r["exposure"]])
pick = [rows[0], rows[len(rows) // 2], rows[-1]] if "--all" not in sys.argv else rows
want = [a for a in sys.argv[5:] if not a.startswith("--")]
if want: pick = [r for r in rows if r["exposure"] in want]
show = [labs[0], labs[1]]
fig, ax = plt.subplots(len(pick), 2 + len(show), figsize=(2.3 * (2 + len(show)), 2.45 * len(pick)), squeeze=False)
for i, r in enumerate(pick):
    k = f"{r['exposure']}__{r['n']}__"
    d, e, v = st[k + "data"], st[k + "err"], st[k + "valid"]
    m0 = st[k + f"model_{labs[0]}"]
    vmax = np.nanpercentile(np.where(v, d, np.nan), 99.5)
    yr = 2000 + (mjd[r["exposure"]] - 51544.5) / 365.25
    for j, (img, title) in enumerate(((d, "data"), (m0, f"model, {labs[0]}"))):
        ax[i, j].imshow(np.where(v, img, np.nan) if j == 0 else img, origin="lower", cmap="Greys", vmin=0, vmax=vmax)
        ax[i, j].set_title(title.split(",")[0] if i == 0 else "", fontsize=8)
    ax[i, 0].set_ylabel(f"{yr:.1f}  {r['band']}", fontsize=9)
    for j, lab in enumerate(show):
        z = np.where(v, (d - st[k + f"model_{lab}"]) / e, np.nan)
        im = ax[i, 2 + j].imshow(z, origin="lower", cmap="RdBu_r", vmin=-12, vmax=12)
        q = r[lab]
        ax[i, 2 + j].set_title((f"residual, {lab.split(chr(44))[-1].strip()}\n" if i == 0 else "") + f"shift ({q['dx'] * 128:+.0f}, {q['dy'] * 128:+.0f}) mas", fontsize=8)
    for a in ax[i]:
        a.set_xticks([]); a.set_yticks([])
cb = fig.colorbar(im, ax=ax[:, 2:], shrink=0.7, pad=0.02); cb.set_label("(data - model) / error", fontsize=8); cb.ax.tick_params(labelsize=7)
fig.savefig(OUT, dpi=150, bbox_inches="tight", facecolor="white")
print("wrote", OUT, [r["exposure"] for r in pick])
