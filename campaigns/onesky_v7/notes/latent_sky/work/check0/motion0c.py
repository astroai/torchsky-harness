"""Check 0c: motion per source with its error, against how compact the source is.  python motion0c.py DIR SPLITS.json"""
import json, sys
import numpy as np
D, SP = sys.argv[1], sys.argv[2]
J = json.load(open(f"{D}/check0c.json")); labs = list(J["labels"]); rows = J["rows"]; PIX = 128.0
mjd = {e["rootname"]: e["mjd"] for e in json.load(open(SP))["exposures"]}
out = {}
for lab in labs:
    print(f"\n{lab}: source, exposures, size r2 [pixel^2], motion [mas/yr] in the base frame with its standard error, |motion| / error, share of the stamps' chi2")
    tot = sum(r[lab]["chi2"] for r in rows); res = []
    for s in sorted({r["source"] for r in rows if r["source"] is not None}):
        R = [r for r in rows if r["source"] == s and "shift_base_frame" in r[lab]]
        yrs = np.array([(mjd[r["exposure"]] - 59739.0) / 365.25 for r in R])
        if len(R) < 6 or np.ptp(yrs) < 1: continue
        S = np.array([r[lab]["shift_base_frame"] for r in R]) * PIX
        A = np.stack([np.ones(len(R)), yrs], 1)
        sol, *_ = np.linalg.lstsq(A, S, rcond=None)
        resid = S - A @ sol
        s2 = (resid**2).sum() / (2 * (len(R) - 2))
        ev = np.sqrt(s2 * np.linalg.inv(A.T @ A)[1, 1])
        v = np.hypot(*sol[1])
        res.append({"source": s, "n": len(R), "r2": float(np.median([r["r2"] for r in R])), "v": sol[1].tolist(), "speed": float(v), "err": float(ev),
                    "at_jwst": sol[0].tolist(), "chi2_share": sum(r[lab]["chi2"] for r in R) / tot, "scatter": float(np.sqrt(s2))})
        print(f"  {s:2d}: {len(R):2d}, r2 {res[-1]['r2']:5.2f}, ({sol[1][0]:+5.2f}, {sol[1][1]:+5.2f}) +- {ev:.2f}, {v / ev:5.1f}, {res[-1]['chi2_share']:.2f}; offset at the JWST epoch ({sol[0][0]:+.0f}, {sol[0][1]:+.0f}) mas; scatter about the line {np.sqrt(s2):.1f} mas per axis")
    out[lab] = res
json.dump(out, open(f"{D}/motion0c.json", "w"), indent=1)
