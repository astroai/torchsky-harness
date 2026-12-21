"""Check 0a, second part: where is the chi-square of the bright pixels (data / error > 50) of an exposure?

    python outliers0a.py DIR      (DIR holds check0a.json and check0a_cuts.npz; writes DIR/outliers0a.json)

Each bright valid pixel is put in one of two classes by what the saved fit, which is one sky for all exposures, holds there:
* "light in the model": the model above its median is at least a third of the data above its median;
* "no light in the model": it is less than a tenth (a transient of this exposure alone: nothing is there in the other exposures).
Also given: how sharp the pixel is (data above the median, over the median of its 8 neighbours above the median), since light
that came through the optics cannot be sharper than the kernel.
"""
import collections, json, sys
import numpy as np
D = sys.argv[1]
J = json.load(open(f"{D}/check0a.json")); C = np.load(f"{D}/check0a_cuts.npz")
rows = {r["name"]: r for r in J["rows"]}
names = sorted({k.split("__")[0] for k in C.files})
out = []
for name in names:
    r = rows[name]
    d, m, s, v = (C[f"{name}__{k}"] for k in ("d", "m", "sig", "valid"))
    v = v & np.isfinite(m)
    bg_d, bg_m = np.median(d[v]), np.median(m[v])
    bright = v & (d / s > 50)
    z2 = ((d - m) / s) ** 2
    frac = (m - bg_m) / np.maximum(d - bg_d, 1e-30)
    nb = np.stack([np.roll(np.roll(d, dy, 0), dx, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)])
    sharp = (d - bg_d) / np.maximum(np.median(nb, 0) - bg_d, 1e-30 + 0.02 * np.abs(d - bg_d))
    none, light = bright & (frac < 0.1), bright & (frac >= 1 / 3)
    tot = float(z2[bright].sum())
    out.append({"name": name, "filter": r["filter"], "obs": f"{int(r['program'])}:{int(r['observation'])}", "time": float(r["cards"]["EFFEXPTM"]),
                "groups": r["cards"]["NGROUPS"], "n_valid": int(v.sum()), "n_bright": int(bright.sum()), "chi2_bright": tot / max(1, int(bright.sum())),
                "n_none": int(none.sum()), "n_light": int(light.sum()), "chi2_share_none": float(z2[none].sum()) / tot if tot else None,
                "chi2_share_light": float(z2[light].sum()) / tot if tot else None,
                "chi2_n_light": float(z2[light].mean()) if light.any() else None, "chi2_n_none": float(z2[none].mean()) if none.any() else None,
                "sharp_none": float(np.median(sharp[none])) if none.any() else None, "sharp_light": float(np.median(sharp[light])) if light.any() else None,
                "chi2_all": float(z2[v].mean()), "chi2_all_without_none": float(z2[v & ~none].mean())})
json.dump(out, open(f"{D}/outliers0a.json", "w"), indent=1)
g = collections.defaultdict(list)
for o in out: g[(o["filter"], o["time"] < 30)].append(o)
med = lambda v: float(np.median([x for x in v if x is not None])) if any(x is not None for x in v) else float("nan")
print("Bright pixels (data / error > 50) of an exposure, by what the model holds there: medians over exposures\n")
print("| Filter | Exposures | N exp | bright pixels | of them, no light in the model | their share of the bright chi2 | chi2/N, no light | chi2/N, light in the model | sharpness, no light | sharpness, light | chi2/N all valid pixels | the same without the no-light pixels |")
for (f, short), O in sorted(g.items()):
    print(f"| {f} | {'short (2 groups, 21.5 s)' if short else 'deep (5 groups, 96.6 s)'} | {len(O)} | {med([o['n_bright'] for o in O]):.0f} | {med([o['n_none'] for o in O]):.0f} | "
          f"{100 * med([o['chi2_share_none'] for o in O]):.0f}% | {med([o['chi2_n_none'] for o in O]):.0f} | {med([o['chi2_n_light'] for o in O]):.1f} | "
          f"{med([o['sharp_none'] for o in O]):.1f} | {med([o['sharp_light'] for o in O]):.1f} | {med([o['chi2_all'] for o in O]):.2f} | {med([o['chi2_all_without_none'] for o in O]):.2f} |")
by = collections.defaultdict(list)
for o in out: by[(o["obs"], o["filter"])].append(o)
print("\nPer observation and filter: reduced chi-square on bright pixels, all of them, and only those where the model holds light (median over exposures)")
for (obs, f), O in sorted(by.items(), key=lambda kv: (kv[0][1], tuple(int(x) for x in kv[0][0].split(":")))):
    print(f"  {f} {obs}: {len(O)} exp, all bright {med([o['chi2_bright'] for o in O]):.0f}, light in the model {med([o['chi2_n_light'] for o in O]):.1f}, no light {med([o['chi2_n_none'] for o in O]):.0f} (N {med([o['n_none'] for o in O]):.0f} of {med([o['n_bright'] for o in O]):.0f})")
