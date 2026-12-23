"""Check 0c, third part: is the shift of the data against the model, per source and exposure, a linear function of position in
the exposure (a rotation, scale or shear that a translation per held-out exposure cannot take out), or a linear function of time
per source (motion)?   python geom0c.py DIR SPLITS.json"""
import json, sys, collections
import numpy as np
D, SP = sys.argv[1], sys.argv[2]
J = json.load(open(f"{D}/check0c.json")); labs = list(J["labels"]); ref = labs[0]; rows = J["rows"]; PIX = 128.0
mjd = {e["rootname"]: e["mjd"] for e in json.load(open(SP))["exposures"]}
ep = {n: mjd.get(n) for n in sorted({r["exposure"] for r in rows})}
print("epochs [year] of the held-out WFC3/IR exposures:", {n: round(2000 + (m - 51544.5) / 365.25, 2) if m else None for n, m in ep.items()})
jw = [m for n, m in mjd.items() if n.startswith("jw")]
print(f"JWST exposures of the fit: {2000 + (min(jw) - 51544.5) / 365.25:.2f} to {2000 + (max(jw) - 51544.5) / 365.25:.2f}")
rms = lambda v: float(np.sqrt((np.asarray(v) ** 2).sum(-1).mean()))
print("\n(A) a linear map of position per exposure (six numbers), fitted to the shifts of its sources [own frame]")
print("| Fit | rms shift before [mas] | after a translation | after the linear map | exposures | implied rotation or scale, median |")
for lab in labs:
    b, t, a, n, mag = [], [], [], 0, []
    for e in sorted({r["exposure"] for r in rows}):
        R = [r for r in rows if r["exposure"] == e]
        if len(R) < 8: continue
        P = np.array([[r["ix"], r["iy"]] for r in R], float); S = np.array([[r[lab]["dx"], r[lab]["dy"]] for r in R]) * PIX
        w = np.array([1 / np.hypot(r[lab]["err"][1], r[lab]["err"][2]) ** 2 for r in R])
        A = np.hstack([P - P.mean(0), np.ones((len(R), 1))])
        sol, *_ = np.linalg.lstsq(A * np.sqrt(w)[:, None], S * np.sqrt(w)[:, None], rcond=None)
        dof = len(R) / max(len(R) - 3, 1)
        b.append(S); t.append((S - (S * w[:, None]).sum(0) / w.sum()) * np.sqrt(len(R) / (len(R) - 1))); a.append((S - A @ sol) * np.sqrt(dof)); n += 1
        mag.append(np.abs(sol[:2] / PIX).max())
    print(f"| {lab} | {rms(np.concatenate(b)):.1f} | {rms(np.concatenate(t)):.1f} | {rms(np.concatenate(a)):.1f} | {n} | {np.median(mag):.1e} |")
print("    (the rms after a fit is scaled by sqrt(N / (N - numbers fitted per axis)); weights 1 / error^2)")
print("\n(B) a constant plus a motion per source (four numbers), fitted to its shifts over the visits [base frame]")
print("| Fit | rms before [mas] | after a constant per source | after constant + motion | sources | median |motion| [mas/yr] |")
for lab in labs:
    b, c, m, n, sp = [], [], [], 0, []
    for s in sorted({r["source"] for r in rows if r["source"] is not None}):
        R = [r for r in rows if r["source"] == s and "shift_base_frame" in r[lab] and ep[r["exposure"]]]
        yrs = np.array([(ep[r["exposure"]] - 57754.0) / 365.25 for r in R])
        if len(R) < 6 or np.ptp(yrs) < 1: continue
        S = np.array([r[lab]["shift_base_frame"] for r in R]) * PIX
        A = np.stack([np.ones(len(R)), yrs - yrs.mean()], 1)
        sol, *_ = np.linalg.lstsq(A, S, rcond=None)
        b.append(S); c.append((S - S.mean(0)) * np.sqrt(len(R) / (len(R) - 1))); m.append((S - A @ sol) * np.sqrt(len(R) / (len(R) - 2))); n += 1
        sp.append(np.hypot(*sol[1]))
    print(f"| {lab} | {rms(np.concatenate(b)):.1f} | {rms(np.concatenate(c)):.1f} | {rms(np.concatenate(m)):.1f} | {n} | {np.median(sp):.1f} (max {max(sp):.1f}) |")
# source 1 in the base frame, by epoch
for s in (0, 1):
    R = sorted([r for r in rows if r["source"] == s and "shift_base_frame" in r[ref]], key=lambda r: ep[r["exposure"]] or 0)
    print(f"\nsource {s} ({ref}), base frame: " + "; ".join(f"{2000 + (ep[r['exposure']] - 51544.5) / 365.25:.1f} {r['band']} ({r[ref]['shift_base_frame'][0] * PIX:+.0f}, {r[ref]['shift_base_frame'][1] * PIX:+.0f})" for r in R))
