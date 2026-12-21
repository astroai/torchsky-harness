"""Check 0c, second part: is the part of the shift that is neither a source's nor an exposure's tied to where the source falls
inside a pixel (the kernel of an undersampled detector), or to the visit (an epoch: motion)?  python phase0c.py DIR"""
import json, sys, collections
import numpy as np
D = sys.argv[1]
J = json.load(open(f"{D}/check0c.json")); st = np.load(f"{D}/check0c_stamps.npz")
labs = list(J["labels"]); ref = labs[0]; rows = J["rows"]; PIX = 128.0
def phase(name, n):
    m = st[f"{name}__{n}__model_{ref}"].astype(float); c = m.shape[0] // 2
    w = m[c - 2:c + 3, c - 2:c + 3] - m[c - 2:c + 3, c - 2:c + 3].min()
    yy, xx = np.mgrid[-2:3, -2:3]
    return float((w * xx).sum() / w.sum()), float((w * yy).sum() / w.sum())
for lab in labs:
    R = [r for r in rows if r["n"] < 8]
    ph = np.array([phase(r["exposure"], r["n"]) for r in R]); sh = np.array([[r[lab]["dx"], r[lab]["dy"]] for r in R]) * PIX
    compact = np.array([r["r2"] < 2.5 for r in R])
    for sel, what in ((np.ones(len(R), bool), "all stamps"), (compact, "compact (r2 < 2.5 pixel^2)")):
        if sel.sum() < 6: continue
        cx = np.corrcoef(ph[sel, 0], sh[sel, 0])[0, 1]; cy = np.corrcoef(ph[sel, 1], sh[sel, 1])[0, 1]
        sx = np.polyfit(ph[sel, 0], sh[sel, 0], 1)[0]; sy = np.polyfit(ph[sel, 1], sh[sel, 1], 1)[0]
        print(f"{lab}, {what} (N {int(sel.sum())}): correlation of shift with the model's centre inside its pixel: x {cx:+.2f}, y {cy:+.2f}; slope {sx:+.0f}, {sy:+.0f} mas per pixel; rms shift {np.sqrt((sh[sel]**2).sum(1).mean()):.1f} mas")
# within a visit against between visits, per source, base frame
print()
for lab in labs:
    R = [r for r in rows if r["source"] is not None and "shift_base_frame" in r[lab]]
    g = collections.defaultdict(list)
    for r in R: g[(r["source"], r["exposure"][:6])].append(np.array(r[lab]["shift_base_frame"]) * PIX)
    within = np.concatenate([np.array(v) - np.mean(v, 0) for v in g.values() if len(v) > 1])
    nw = sum(len(v) - 1 for v in g.values() if len(v) > 1)
    s_within = np.sqrt((within**2).sum() / nw)
    src = collections.defaultdict(list)
    for (s, vis), v in g.items(): src[s].append(np.mean(v, 0))
    between = np.concatenate([np.array(v) - np.mean(v, 0) for v in src.values() if len(v) > 1])
    nb = sum(len(v) - 1 for v in src.values() if len(v) > 1)
    print(f"{lab}: shift of one source, rms about its mean over the exposures of one visit {s_within:.1f} mas (N {nw}); rms of visit means about the source's mean {np.sqrt((between**2).sum() / nb):.1f} mas (N {nb})")
vis = collections.Counter(r["exposure"][:6] for r in rows if r["n"] == 0)
print("exposures per visit prefix:", dict(vis))
# the two sources that carry most of the chi2
for s in (0, 1, 7):
    R = sorted([r for r in rows if r["source"] == s], key=lambda r: r["exposure"])
    print(f"\nsource {s} ({ref}): exposure, band, shift in its own frame [mas], scale a, width c, chi2/N of the stamp")
    for r in R:
        q = r[ref]
        print(f"  {r['exposure']} {r['band']}: ({q['dx'] * PIX:+6.1f}, {q['dy'] * PIX:+6.1f})  a {q['a']:+.3f}  c {q['c']:+.3f}  chi2/N {q['chi2'] / r['npix']:6.1f} -> {q['chi2_after_all'] / r['npix']:5.1f} after the three")
