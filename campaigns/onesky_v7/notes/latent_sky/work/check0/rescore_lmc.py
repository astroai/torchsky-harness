"""The held-out LMC scores again, with the cosmic-ray hits of the two-read exposures set apart (follow-up of check 0a).

    python rescore_lmc.py LMC_DIR CHECK0A.json OUT.json

LMC_DIR holds what score_common.py reads (heldout/ masks, xpred_lmc4_ks_direct_s0/ side files, pred_<method>/). The score is the one
of score_common.py: reduced chi-square with the protocol's error on the pixels common to every method, in classes of the official
mosaic's signal-to-noise, headline = 5 and above, 68% intervals from a bootstrap over dither groups.

A pixel of a held-out exposure is called a hit by a rule that uses the data and the OFFICIAL MOSAIC only, never a fit that is scored:

    (data - its median) / error > T    and    (official mosaic's prediction - its median) < F x (data - its median)

so the same pixels are set apart for every method. The official mosaic is made with outlier rejection across exposures, so a hit of
one exposure is not in it. T = 20 and F = 0.1 by default; other values are run to show how much the result depends on them.

Stated limits: the rule favours the official mosaic a little (it removes pixels where that method is far under the data). A hit
on top of a star as bright as itself is not caught. Exposure times and readout are from check0a.json (the headers).
"""

import json
import os
import sys

import numpy as np

C, A0, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
METHODS = [("official mosaic", "pred_stage3_blot"), ("control, 200 min", "pred_lmc5_ks_direct_s0"), ("control, 12 h", "pred_os4_lmc_ctrl"),
           ("4 latents + state, 12 h", "pred_os4_lmc_lat_state"), ("the same, weighted by the model's noise", "pred_os4_lmc_full_p3")]
BINS = [("<1", -np.inf, 1), ("1-5", 1, 5), ("5-20", 5, 20), ("20-50", 20, 50), ("50-200", 50, 200), (">200", 200, np.inf), ("headline >=5", 5, np.inf)]
RULES = [(20.0, 0.1), (50.0, 0.1), (10.0, 0.1), (20.0, 1 / 3), (5.0, 0.1)]
cards = {r["name"]: r for r in json.load(open(A0))["rows"]}
kept = os.path.join(C, "xpred_lmc4_ks_direct_s0")
roots = sorted(f[:-4] for f in os.listdir(kept) if f.endswith(".npz") and os.path.exists(os.path.join(C, "heldout", f)))


def boot(num, den, n=2000, seed=0):
    g = len(den)
    if g < 3:
        return None, None
    idx = np.random.default_rng(seed).integers(0, g, (n, g))
    v = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1)
    return float(np.percentile(v, 16)), float(np.percentile(v, 84))


rows = []
for r in roots:
    x, m = np.load(os.path.join(kept, r + ".npz")), np.load(os.path.join(C, "heldout", r + ".npz"))
    y0, x0 = int(x["y0"]), int(x["x0"])
    ny, nx = x["data"].shape
    sl = (slice(y0, y0 + ny), slice(x0, x0 + nx))
    d, sig, snr = x["data"].astype(np.float64), m["sigma"][sl].astype(np.float64), m["snr_ref"][sl]
    ok = m["valid"][sl] & (sig > 0) & np.isfinite(snr) & x["valid"].astype(bool) & np.isfinite(d)
    models = {}
    for lab, p in METHODS:
        z = np.load(os.path.join(C, p, r + ".npz"))
        models[lab] = z["model"][sl].astype(np.float64)
        ok &= np.isfinite(models[lab])
        if "model_valid" in z.files:
            ok &= z["model_valid"][sl]
    ref = models["official mosaic"]
    dd, rr = d - np.median(d[ok]), ref - np.median(ref[ok])
    sgood = np.where(sig > 0, sig, 1)
    hits = {f"{t:g}/{f:.2f}": (ok & (dd / sgood > t) & (rr < f * dd))[ok] for t, f in RULES}
    c = cards[r]["cards"]
    rows.append({"name": r, "group": str(x["group"]), "band": str(x["band"]), "short": float(c["EFFEXPTM"]) < 30, "groups": c["NGROUPS"],
                 "s": snr[ok], "r2": {lab: (((d - models[lab]) / sgood) ** 2)[ok] for lab, _ in METHODS}, "hits": hits})
print(f"{len(rows)} held-out exposures: {sum(x['short'] for x in rows)} read twice (21.5 s), {sum(not x['short'] for x in rows)} read five times (96.6 s); "
      f"{len({x['group'] for x in rows})} dither groups")


def score(sel, rule=None, lo=5, hi=np.inf):
    """chi2 / N per method over the exposures `sel`, pixels of class [lo, hi), without the hits of `rule` when given."""
    gl = sorted({x["group"] for x in sel})
    num = {lab: np.zeros(len(gl)) for lab, _ in METHODS}
    den = np.zeros(len(gl))
    for x in sel:
        msk = (x["s"] >= lo) & (x["s"] < hi)
        if rule:
            msk &= ~x["hits"][rule]
        gi = gl.index(x["group"])
        den[gi] += msk.sum()
        for lab, _ in METHODS:
            num[lab][gi] += x["r2"][lab][msk].sum()
    out = {"n": int(den.sum())}
    for lab, _ in METHODS:
        lo_, hi_ = boot(num[lab], den)
        out[lab] = {"value": float(num[lab].sum() / max(den.sum(), 1)), "lo": lo_, "hi": hi_}
    return out


def line(tag, res):
    cell = lambda v: f"{v['value']:.3f}" + (f" [{v['lo']:.2f}, {v['hi']:.2f}]" if v["lo"] is not None else "")
    print(f"| {tag} | {res['n']} | " + " | ".join(cell(res[lab]) for lab, _ in METHODS) + " |")


D0 = "20/0.10"
result = {"methods": [lab for lab, _ in METHODS], "exposures": [{"name": x["name"], "band": x["band"], "short": x["short"]} for x in rows], "rule": D0, "tables": {}}
short, deep = [x for x in rows if x["short"]], [x for x in rows if not x["short"]]
print("\nHeadline (official mosaic's signal-to-noise 5 and above): reduced chi-square, protocol error, common pixels\n")
print("| Held-out exposures | pixels | " + " | ".join(lab for lab, _ in METHODS) + " |")
print("|---|---|" + "---|" * len(METHODS))
for tag, sel, rule in (("all 20, as scored before", rows, None), ("all 20, hits set apart", rows, D0), ("the read-five-times ones", deep, None),
                       ("the read-twice ones, as scored before", short, None), ("the read-twice ones, hits set apart", short, D0)):
    if sel:
        res = score(sel, rule)
        result["tables"][tag] = res
        line(tag, res)
# where the hits fall, and what they hold
print("\nThe hits (rule T = 20, F = 0.1) by class of the official mosaic's signal-to-noise: how many, and the share of each method's chi-square they hold\n")
print("| Class | pixels | hits | " + " | ".join(lab for lab, _ in METHODS) + " |")
print("|---|---|---|" + "---|" * len(METHODS))
result["hits_by_class"] = {}
for name, lo, hi in BINS:
    n = sum(int(((x["s"] >= lo) & (x["s"] < hi)).sum()) for x in rows)
    nh = sum(int(((x["s"] >= lo) & (x["s"] < hi) & x["hits"][D0]).sum()) for x in rows)
    sh = {lab: sum(x["r2"][lab][(x["s"] >= lo) & (x["s"] < hi) & x["hits"][D0]].sum() for x in rows) / max(sum(x["r2"][lab][(x["s"] >= lo) & (x["s"] < hi)].sum() for x in rows), 1e-30)
          for lab, _ in METHODS}
    result["hits_by_class"][name] = {"n": n, "hits": nh, "share": sh}
    print(f"| {name} | {n} | {nh} | " + " | ".join(f"{100 * sh[lab]:.0f}%" for lab, _ in METHODS) + " |")
print(f"\nhits per exposure: read twice {np.median([x['hits'][D0].sum() for x in short]):.0f} (median), read five times {np.median([x['hits'][D0].sum() for x in deep]):.0f}")
# per class, all exposures, with and without hits
print("\nPer class, all 20 exposures: as scored before / hits set apart\n")
print("| Class | " + " | ".join(lab for lab, _ in METHODS) + " |")
print("|---|" + "---|" * len(METHODS))
result["classes"] = {}
for name, lo, hi in BINS:
    a, b = score(rows, None, lo, hi), score(rows, D0, lo, hi)
    result["classes"][name] = {"before": a, "after": b}
    print(f"| {name} | " + " | ".join(f"{a[lab]['value']:.3f} / {b[lab]['value']:.3f}" for lab, _ in METHODS) + " |")
# how much the result depends on the rule
print("\nHeadline, all 20 exposures, for other values of the rule (T: data above its median over the error; F: share of it the mosaic must hold)\n")
print("| T | F | hits in the headline class | " + " | ".join(lab for lab, _ in METHODS) + " |")
print("|---|---|---|" + "---|" * len(METHODS))
result["rules"] = {}
for t, f in RULES:
    k = f"{t:g}/{f:.2f}"
    res = score(rows, k)
    nh = sum(int(((x["s"] >= 5) & x["hits"][k]).sum()) for x in rows)
    result["rules"][k] = {"hits_headline": nh, **res}
    print(f"| {t:g} | {f:.2f} | {nh} | " + " | ".join(f"{res[lab]['value']:.3f}" for lab, _ in METHODS) + " |")
# paired differences from the control at 12 hours, hits set apart
print("\nPaired difference from the control at 12 hours, headline, hits set apart (method minus control; negative is better)\n")
gl = sorted({x["group"] for x in rows})
result["paired"] = {}
for lab, _ in METHODS:
    if lab == "control, 12 h":
        continue
    num, den = np.zeros(len(gl)), np.zeros(len(gl))
    for x in rows:
        msk = (x["s"] >= 5) & ~x["hits"][D0]
        num[gl.index(x["group"])] += (x["r2"][lab][msk] - x["r2"]["control, 12 h"][msk]).sum()
        den[gl.index(x["group"])] += msk.sum()
    lo_, hi_ = boot(num, den)
    result["paired"][lab] = {"value": float(num.sum() / den.sum()), "lo": lo_, "hi": hi_}
    print(f"  {lab}: {num.sum() / den.sum():+.3f} [{lo_:+.3f}, {hi_:+.3f}]")
json.dump(result, open(OUT, "w"), indent=1, default=float)
print("\nwrote", OUT)
