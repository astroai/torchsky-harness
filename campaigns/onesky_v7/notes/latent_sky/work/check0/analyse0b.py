"""Check 0b: the fitted kernel, alone and convolved with the floor on item sizes, against the official kernel, per filter; and the
sizes of the items that carry the brightest light.   python analyse0b.py DIR PSFLIB_DIR
Widths: FWHM of the azimuthal mean about the peak [mas]; r50: the radius that holds half of the light inside 0.4 arcsec [mas]."""
import json, sys
import numpy as np
D, L = sys.argv[1], sys.argv[2]
lib = {"NIRCAM": np.load(f"{L}/nircam_epsf.npz"), "WFC3_IR": np.load(f"{L}/wfc3ir_epsf.npz")}
RUNS = [("os4_lmc_ctrl", "LMC, 12 h (stars)"), ("os4_smacs_ctrl", "SMACS, 12 h, seed 0"), ("os4_smacs_ctrl_s1", "SMACS, 12 h, seed 1"),
        ("lib_direct_s0_400m", "SMACS, 400 min, kernel not started from the official one"), ("ks_direct_s0_400m", "SMACS, 400 min, kernel started from the official one"),
        ("lib_direct_floor02_s0", "SMACS, 200 min, floor halved")]

def official(band, g):
    """Mean official stamp of a filter (over detectors and positions), read at -u (point reflection, as the kernel start reads it)."""
    for z in lib.values():
        ks = [k for k in z.files if k.endswith("/" + band) or k == band]
        if not ks: continue
        tot = 0.0
        for k in ks:  # stamps of different detectors may differ in size: each is read on its own pitch, then they are averaged
            st = z[k].mean(0) if z[k].ndim == 3 else z[k]
            n = st.shape[0]; pitch = 4.0 / n; c = (n - 1) / 2
            X, Y = np.meshgrid(-g, -g)
            x, y = X / pitch + c, Y / pitch + c
            x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int); fx, fy = x - x0, y - y0
            v = st[y0, x0] * (1 - fx) * (1 - fy) + st[y0, x0 + 1] * fx * (1 - fy) + st[y0 + 1, x0] * (1 - fx) * fy + st[y0 + 1, x0 + 1] * fx * fy
            tot = tot + v / v.sum()
        return tot / len(ks)
    return None

def widths(k, g):
    step = g[1] - g[0]
    iy, ix = np.unravel_index(k.argmax(), k.shape)
    yy, xx = np.mgrid[:k.shape[0], :k.shape[1]]
    r = np.hypot(yy - iy, xx - ix) * step
    b = np.arange(0, 0.2, step); idx = np.digitize(r.ravel(), b)
    prof = np.array([k.ravel()[idx == i].mean() for i in range(1, len(b))]); rc = 0.5 * (b[:-1] + b[1:])
    below = np.nonzero(prof < 0.5 * prof[0])[0][0]
    fwhm = 2 * np.interp(0.5 * prof[0], [prof[below], prof[below - 1]], [rc[below], rc[below - 1]])
    order = np.argsort(r.ravel()); cum = np.cumsum(k.ravel()[order]); inside = r.ravel()[order] <= 0.4
    r50 = r.ravel()[order][np.searchsorted(cum, 0.5 * cum[inside][-1])]
    return 1e3 * fwhm, 1e3 * r50

def blur(k, g, sigma):
    step = g[1] - g[0]; f = np.fft.fftfreq(k.shape[0], step)
    FX, FY = np.meshgrid(f, f)
    return np.real(np.fft.ifft2(np.fft.fft2(k) * np.exp(-2 * np.pi**2 * sigma**2 * (FX**2 + FY**2))))

out = {}
for run, what in RUNS:
    z = np.load(f"{D}/check0b_{run}.npz"); g = z["grid"].astype(float); fl = float(z["floor"])
    w = z["widths"]; cs = z["coef_sum"]; top = np.argsort(cs)[::-1][:600]
    res = {"what": what, "floor_mas": 1e3 * fl, "items": {"all_minor_median": 1e3 * float(np.median(w.min(1))), "all_major_median": 1e3 * float(np.median(w.max(1))),
           "top_minor_median": 1e3 * float(np.median(w[top].min(1))), "top_major_median": 1e3 * float(np.median(w[top].max(1))),
           "top_at_floor": float((w[top].max(1) < 1.05 * fl).mean()), "all_at_floor": float((w.max(1) < 1.05 * fl).mean())}, "bands": {}}
    print(f"\n{what} ({run}); floor {1e3 * fl:.1f} mas (a Gaussian of that width has FWHM {2355 * fl:.1f} mas)")
    print(f"  items: all, median widths {res['items']['all_minor_median']:.0f} x {res['items']['all_major_median']:.0f} mas, {100 * res['items']['all_at_floor']:.1f}% at the floor; "
          f"the 600 with the most light, {res['items']['top_minor_median']:.0f} x {res['items']['top_major_median']:.0f} mas, {100 * res['items']['top_at_floor']:.1f}% at the floor")
    print("  | Filter | official FWHM | fitted FWHM | fitted convolved with the floor, FWHM | ratio to official | official r50 | fitted r50 | fitted with floor r50 |")
    for band in [str(b) for b in z["bands"]]:
        if f"k_{band}" not in z.files: continue
        k = z[f"k_{band}"].astype(float); k /= k.sum()
        off = official(band, g)
        kf = blur(k, g, fl)
        a, b_, c = widths(off, g) if off is not None else (np.nan, np.nan), widths(k, g), widths(kf, g)
        res["bands"][band] = {"official_fwhm": a[0], "fitted_fwhm": b_[0], "fitted_floor_fwhm": c[0], "official_r50": a[1], "fitted_r50": b_[1], "fitted_floor_r50": c[1]}
        print(f"  | {band} | {a[0]:.1f} | {b_[0]:.1f} | {c[0]:.1f} | {c[0] / a[0]:.2f} | {a[1]:.0f} | {b_[1]:.0f} | {c[1]:.0f} |")
    out[run] = res
json.dump(out, open(f"{D}/analyse0b.json", "w"), indent=1)
