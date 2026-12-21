"""Per-observation table of the LMC fits from the residual jobs (diagnostics/train_resid.py run on each saved fit).
python os4_obs.py <scratch>/canfar/lmc
Metric: reduced chi-square chi2/N with the pipeline error on the bright pixels of each training exposure (data / error above 50), then the
median over the training exposures of the observation; also chi2/N over all valid pixels (median over exposures).
"""
import datetime
import json
import os
import sys

import numpy as np

C = sys.argv[1]
sp = json.load(open(C + "/splits_LMC.json"))
ex = {e["rootname"]: e for e in sp["exposures"]}
bad = "jw01476006003_05101_00002"
runs = [("free spectra, 200 min (23 Nov)", "train_resid.json"), ("control, 12 h", "train_resid_os4_lmc_ctrl.json"),
        ("4 latents + state, 12 h", "train_resid_os4_lmc_lat_state.json"), ("everything on, 12 h", "train_resid_os4_lmc_full.json")]
R = {lab: json.load(open(f"{C}/{f}"))["rows"] for lab, f in runs if os.path.exists(f"{C}/{f}")}
keys = sorted({(ex[r["root"]]["program"], ex[r["root"]]["observation"]) for r in next(iter(R.values()))})
for metric, title in [("chi2_n_bright", "bright pixels (data / error above 50)"), ("chi2_n", "all valid pixels")]:
    print(f"\nMedian over training exposures of chi2/N, {title}\n")
    print("| Observation | First date | Training files | " + " | ".join(R) + " |")
    print("|---|---|---|" + "---|" * len(R))
    for key in keys:
        cells, n = [], 0
        for lab, rows in R.items():
            x = [r for r in rows if r["split"] == "train" and bad not in r["name"] and (ex[r["root"]]["program"], ex[r["root"]]["observation"]) == key]
            b = np.array([r[metric] for r in x if r[metric] is not None])
            n = max(n, len(x))
            cells.append(f"{np.median(b):.3g}" if b.size else "–")
        mjd = min(e["mjd"] for e in ex.values() if (e["program"], e["observation"]) == key)
        day = (datetime.datetime(1858, 11, 17) + datetime.timedelta(days=mjd)).strftime("%d %b %Y").lstrip("0")
        print(f"| programme {int(key[0])}, observation {int(key[1])} | {day} | {n} | " + " | ".join(cells) + " |")
    allv = {lab: np.array([r[metric] for r in rows if r["split"] == "train" and bad not in r["name"] and r[metric] is not None]) for lab, rows in R.items()}
    print("| all training exposures | | | " + " | ".join(f"{np.median(v):.3g}" for v in allv.values()) + " |")
# paired: per training exposure, ratio of bright chi2/N to the control's
if "control, 12 h" in R:
    base = {r["name"]: r for r in R["control, 12 h"]}
    for lab, rows in R.items():
        if lab == "control, 12 h":
            continue
        q = np.array([r["chi2_n_bright"] / base[r["name"]]["chi2_n_bright"] for r in rows if r["split"] == "train" and r["name"] in base and r["chi2_n_bright"]
                      and base[r["name"]]["chi2_n_bright"] and bad not in r["name"]])
        print(f"\n{lab}: bright chi2/N of an exposure over the control's, median {np.median(q):.3f} (16 to 84%: {np.percentile(q, 16):.3f} to {np.percentile(q, 84):.3f}), N {q.size}")
