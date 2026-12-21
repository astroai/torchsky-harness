"""Where does the fit weighted by its own noise model lose on faint pixels? Compare `full` with `lat_state` on held-out NIRCam exposures."""
import glob, os, sys, json
import numpy as np
C = sys.argv[1]
A, B = sys.argv[2], sys.argv[3]   # run dirs: reference (lat_state), test (full)
rows = []
tot = dict(n=0, dchi=0.0, pos=0, top=0.0)
ratio_all, ex_all = [], []
for f in sorted(glob.glob(os.path.join(A, "xpred", "*.npz"))):
    n = os.path.basename(f)
    a, b = np.load(f), np.load(os.path.join(B, "xpred", n))
    if str(a["instrument"]) != "NIRCAM":
        continue
    ok = a["valid"] & b["valid"] & np.isfinite(a["model"]) & np.isfinite(b["model"]) & (a["err"] > 0)
    d, e = a["data"].astype(float), a["err"].astype(float)
    ma, mb = a["model"].astype(float), b["model"].astype(float)
    faint = ok & (np.abs(ma - np.median(ma[ok])) / e < 1)
    pa, pb = ((d - ma) / e)[faint], ((d - mb) / e)[faint]
    dm = ((mb - ma) / e)[faint]
    ex = pb**2 - pa**2
    order = np.argsort(ex)[::-1]
    k = max(1, int(0.005 * ex.size))
    rows.append(dict(name=n[:-4], band=str(a["band"]), n=int(ex.size), chi_a=float((pa**2).mean()), chi_b=float((pb**2).mean()), med_a=float(np.median(pa)), med_b=float(np.median(pb)),
                     nmad_dm=float(1.4826 * np.median(np.abs(dm - np.median(dm)))), med_dm=float(np.median(dm)), top_share=float(ex[order[:k]].sum() / max(ex.sum(), 1e-9)),
                     top_pos=float((dm[order[:k]] > 0).mean()), sig_ratio=float(np.median((b["sigma"].astype(float) / e)[faint]))))
    ratio_all.append((b["sigma"].astype(float) / e)[faint]); ex_all.append(ex)
print(f"{'exposure':38s} band    N      chi2/N ref  test | median pull ref  test | (m_test-m_ref)/err: median  NMAD | share of excess in top 0.5% px, of which positive | sigma_fit/err")
for r in rows:
    print(f"{r['name']:38s} {r['band']:6s} {r['n']:7d} {r['chi_a']:6.3f} {r['chi_b']:6.3f} | {r['med_a']:+.3f} {r['med_b']:+.3f} | {r['med_dm']:+.3f} {r['nmad_dm']:.3f} | {r['top_share']:.2f} {r['top_pos']:.2f} | {r['sig_ratio']:.2f}")
ratio, ex = np.concatenate(ratio_all), np.concatenate(ex_all)
print("excess chi2 per pixel by sigma_fit/err bin:")
for lo, hi in [(0, 0.5), (0.5, 0.8), (0.8, 1.0), (1.0, 1.25), (1.25, 2), (2, 99)]:
    k = (ratio >= lo) & (ratio < hi)
    print(f"  ratio {lo}-{hi}: N {int(k.sum()):8d} ({k.mean():.3f})  mean excess {ex[k].mean() if k.any() else float('nan'):+.3f}  share of total excess {ex[k].sum()/ex.sum():.2f}")
