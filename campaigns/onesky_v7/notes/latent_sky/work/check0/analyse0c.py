"""Tables of check 0c from check0c.json (see check0c.py in the harness diagnostics). python analyse0c.py DIR"""
import json, sys, collections
import numpy as np
D = sys.argv[1]
J = json.load(open(f"{D}/check0c.json"))
labs = list(J["labels"]); ref = labs[0]
rows = J["rows"]
PIX = 128.0  # mas per WFC3/IR pixel, geometric mean of the two axes (from memory: 135 x 121)
print(f"{len(rows)} stamps in {len({r['exposure'] for r in rows})} held-out WFC3/IR exposures; reference = {ref}")
by_e = collections.defaultdict(list)
for r in rows: by_e[r["exposure"]].append(r)
share = {e: sum(r[ref]["chi2"] for r in v) / v[0]["chi2_exposure"] for e, v in by_e.items()}
npx = {e: sum(r["npix"] for r in v) for e, v in by_e.items()}
print(f"share of an exposure's chi2 inside its stamps: median {np.median(list(share.values())):.2f} (range {min(share.values()):.2f} to {max(share.values()):.2f}); pixels in stamps per exposure: median {int(np.median(list(npx.values())))}")
print("\nShare of the stamps' chi2 removed by one pattern alone, and by the three together (sum over all stamps):")
print("| Fit | chi2/N in stamps | scale alone | shift alone | width alone | all three |")
for lab in labs:
    c0 = sum(r[lab]["chi2"] for r in rows); n = sum(r["npix"] for r in rows)
    one = {k: 1 - sum(r[lab]["chi2_after_one"][k] for r in rows) / c0 for k in ("scale", "shift", "width")}
    print(f"| {lab} | {c0 / n:.1f} | {one['scale']:.2f} | {one['shift']:.2f} | {one['width']:.2f} | {1 - sum(r[lab]['chi2_after_all'] for r in rows) / c0:.2f} |")
print("\nCoefficients over stamps (median, and 16 to 84%):")
print("| Fit | scale a | |shift| [mas] | shift significance | width c [pixel^2] |")
for lab in labs:
    a = np.array([r[lab]["a"] for r in rows]); c = np.array([r[lab]["c"] for r in rows])
    sh = np.array([np.hypot(r[lab]["dx"], r[lab]["dy"]) for r in rows]) * PIX
    sig = np.array([np.hypot(r[lab]["dx"] / r[lab]["err"][1], r[lab]["dy"] / r[lab]["err"][2]) for r in rows])
    q = lambda x: f"{np.median(x):+.3f} ({np.percentile(x, 16):+.3f} to {np.percentile(x, 84):+.3f})"
    print(f"| {lab} | {q(a)} | {np.median(sh):.1f} ({np.percentile(sh, 16):.1f} to {np.percentile(sh, 84):.1f}) | {np.median(sig):.1f} | {q(c)} |")
# two-way split of the shift (base frame): exposure term + source term + rest
print("\nShift of the data against the model, in the frame of the base exposure [mas]: rms of each part")
print("| Fit | common to an exposure | common to a source | rest | measurement error (median) |")
for lab in labs:
    R = [r for r in rows if r["source"] is not None and "shift_base_frame" in r[lab]]
    es = sorted({r["exposure"] for r in R}); ss = sorted({r["source"] for r in R})
    X = np.full((len(es), len(ss), 2), np.nan)
    for r in R: X[es.index(r["exposure"]), ss.index(r["source"])] = np.array(r[lab]["shift_base_frame"]) * PIX
    E = np.zeros((len(es), 2)); Sv = np.zeros((len(ss), 2))
    for _ in range(50):
        E = np.nanmean(X - Sv[None], 1); E -= E.mean(0)
        Sv = np.nanmean(X - E[:, None], 0)
    rest = X - E[:, None] - Sv[None]
    err = np.median([np.hypot(r[lab]["err"][1], r[lab]["err"][2]) for r in R]) * PIX
    rms = lambda v: float(np.sqrt(np.nanmean((v**2).sum(-1))))
    print(f"| {lab} | {rms(E):.1f} | {rms(Sv - 0 * Sv.mean(0)):.1f} (mean {Sv.mean(0)[0]:+.1f}, {Sv.mean(0)[1]:+.1f}) | {rms(rest):.1f} | {err:.1f} |")
    if lab == ref: SRC, ES, SS = Sv.copy(), es, ss
# per source, reference fit
print(f"\nPer source ({ref}): exposures, peak signal-to-noise, size r2 [pixel^2], shift common to the source [mas], scale a per band, width c")
for j, s in enumerate(SS):
    R = [r for r in rows if r["source"] == s]
    a_band = collections.defaultdict(list)
    for r in R: a_band[r["band"]].append(r[ref]["a"])
    print(f"  source {s:2d}: {len(R):2d} exp, peak s {np.median([r['peak_s'] for r in R]):6.0f}, r2 {np.median([r['r2'] for r in R]):.2f}, shift ({SRC[j, 0]:+6.1f}, {SRC[j, 1]:+6.1f}) |{np.hypot(*SRC[j]):5.1f}|, "
          + ", ".join(f"{b} {np.median(v):+.3f}" for b, v in sorted(a_band.items())) + f", c {np.median([r[ref]['c'] for r in R]):+.3f}, chi2 share {sum(r[ref]['chi2'] for r in R) / sum(r[ref]['chi2'] for r in rows):.2f}")
# what changed between seeds
print("\nChange of the model between two fits, inside the stamps: share of its squared norm (in units of the error) that one pattern holds")
print("| Pair | squared change per pixel | scale | shift | width | all three |")
for lab in labs[1:]:
    n0 = sum(r[lab]["model_change"]["norm2"] for r in rows); n = sum(r["npix"] for r in rows)
    one = {k: 1 - sum(r[lab]["model_change"]["left_after_one"][k] for r in rows) / n0 for k in ("scale", "shift", "width")}
    print(f"| {lab} minus {ref} | {n0 / n:.2f} | {one['scale']:.2f} | {one['shift']:.2f} | {one['width']:.2f} | {1 - sum(r[lab]['model_change']['left_after_all'] for r in rows) / n0:.2f} |")
    sh = np.array([np.hypot(r[lab]["model_change"]["dx"], r[lab]["model_change"]["dy"]) for r in rows]) * PIX
    a = np.array([r[lab]["model_change"]["a"] for r in rows]); c = np.array([r[lab]["model_change"]["c"] for r in rows])
    print(f"    per stamp: |shift| median {np.median(sh):.1f} mas (84%: {np.percentile(sh, 84):.1f}), |scale| median {np.median(abs(a)):.3f} (84%: {np.percentile(abs(a), 84):.3f}), |width c| median {np.median(abs(c)):.3f} (84%: {np.percentile(abs(c), 84):.3f})")
# per band: scale
print("\nScale a per band (median over stamps):")
for lab in labs:
    bb = collections.defaultdict(list)
    for r in rows: bb[r["band"]].append(r[lab]["a"])
    print(f"  {lab}: " + ", ".join(f"{b} {np.median(v):+.3f} (N {len(v)})" for b, v in sorted(bb.items())))
