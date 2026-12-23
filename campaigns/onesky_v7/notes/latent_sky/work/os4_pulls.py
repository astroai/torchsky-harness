"""Pulls of the held-out pixels of the os4 fits, from the runner's side files (xpred/<name>.npz), on the pixels valid in every listed run.
python os4_pulls.py OUT.json label=RUN_DIR [label=RUN_DIR ...]
Per instrument and run: N, reduced chi-square chi2/N with the pipeline error, NMAD of the pulls (1.4826 x median |pull - median|),
median of the pulls, fraction of |pull| > 5; for a run fitted with its own noise model, the same three with that noise, and the median ratio of the fit's
noise to the pipeline error in classes of model signal over pipeline error.
"""
import glob
import json
import os
import sys

import numpy as np

out, runs = sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]]
data = {lab: {os.path.basename(f)[:-4]: f for f in glob.glob(os.path.join(d, "xpred", "*.npz"))} for lab, d in runs}
names = sorted(set.intersection(*(set(v) for v in data.values())))
acc = {}
for n in names:
    z = {lab: np.load(data[lab][n]) for lab, _ in runs}
    ref = z[runs[0][0]]
    inst = str(ref["instrument"])
    ok = np.ones(ref["data"].shape, bool)
    for lab, _ in runs:
        ok &= z[lab]["valid"] & np.isfinite(z[lab]["model"]) & (z[lab]["err"] > 0)
    for lab, _ in runs:
        d, e, m, s = (z[lab][k][ok].astype(np.float64) for k in ("data", "err", "model", "sigma"))
        a = acc.setdefault(inst, {}).setdefault(lab, {"p": [], "q": [], "r": [], "snr": []})
        a["p"].append((d - m) / e)
        a["q"].append((d - m) / s)
        a["r"].append(s / e)
        a["snr"].append(m / e)
res = {"exposures": len(names)}
for inst, by in acc.items():
    res[inst] = {}
    for lab, a in by.items():
        p, q, r, snr = (np.concatenate(a[k]) for k in ("p", "q", "r", "snr"))
        nmad = lambda x: float(1.4826 * np.median(np.abs(x - np.median(x))))
        row = {"n": int(p.size), "median_pull_pipeline_error": float(np.median(p)), "chi2_n_pipeline_error": float((p**2).mean()), "nmad_pipeline_error": nmad(p), "outliers5_pipeline_error": float((np.abs(p) > 5).mean()),
               "chi2_n_fit_noise": float((q**2).mean()), "nmad_fit_noise": nmad(q), "outliers5_fit_noise": float((np.abs(q) > 5).mean()),
               "noise_ratio_by_model_snr": {}}
        for lo, hi in [(-np.inf, 1), (1, 5), (5, 20), (20, 50), (50, 200), (200, np.inf)]:
            k = (snr >= lo) & (snr < hi)
            if k.sum() > 50:
                row["noise_ratio_by_model_snr"][f"{lo}-{hi}"] = {"n": int(k.sum()), "median_ratio": float(np.median(r[k])), "chi2_n_fit_noise": float((q[k] ** 2).mean()),
                                                                "chi2_n_pipeline_error": float((p[k] ** 2).mean())}
        res[inst][lab] = row
        print(f"{inst:8s} {lab:10s} N {row['n']:>9,} chi2/N(pipeline) {row['chi2_n_pipeline_error']:.3f} median {row['median_pull_pipeline_error']:+.3f} NMAD {row['nmad_pipeline_error']:.3f} out5 {row['outliers5_pipeline_error']:.4f} | "
              f"chi2/N(fit noise) {row['chi2_n_fit_noise']:.3f} NMAD {row['nmad_fit_noise']:.3f} out5 {row['outliers5_fit_noise']:.4f}")
json.dump(res, open(out, "w"), indent=1)
