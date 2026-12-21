"""Where a joint fit loses to a single-instrument fit: the held-out residual around each bright source, split into flux, shift and width.

    python diag_sources.py --reference alone=RUNS/lib_direct_s0_400m --runs joint=RUNS/x_joint_direct_400m \
        --cal-dir /arc/projects/ots/torchsky-data/SMACS --gaia gaia_dr3_smacs_box0.csv --epochs exposure_epochs_smacs_cross.csv \
        --out diag_sources_joint

Inputs are the runner's side files RUN/xpred/<rootname>.npz (data, err, valid, model, band, instrument, group, y0, x0 on the cut). Only
exposures held out by every run are read, and only pixels valid and predicted in all of them.

Per held-out exposure, the bright peaks of the REFERENCE run's model are found (local maxima of model - median above --snr-min times the
pipeline error, at least one window apart). Around each peak, on a (2 h + 1)^2 window, each run's residual r = d - m is regressed with
weights 1 / err^2 on templates made from the reference model m:

    r ~ a m + b_x dm/dx + b_y dm/dy + c lap(m) + k

a is a flux error (fraction of the source), b a shift [pixels] (light displaced by +b in the data relative to the model), c a width
error, k a local level. Recorded per source and run: the window chi-square and the part of it removed by the flux term alone, the shift
terms alone, the width term alone and all four together. A part removed by the shift alone that a run has and the reference has not is
a source the run misplaces.

With --cal-dir every peak gets a sky position (the exposure's own FITS WCS, read with torchfits, SIP included) and the shift is put on
the sky [mas]. With --gaia (a CSV: ra, dec, pmra, pmdec, phot_g_mean_mag, ...) peaks within --match-arcsec of a Gaia source are marked as
stars. With --epochs (a CSV: rootname, instrument, train, mjd) the expected motion of each star between the mean training epoch of every
other instrument and the held-out exposure is computed, and the summary gives the regression of each run's fitted sky shift on it.

Outputs: <out>.csv (one row per source and run) and <out>.json (sums per run and class: all sources, Gaia stars, other sources).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os

import numpy as np

TEMPLATES = ("flux", "shift", "width")


def load_side(run):
    d = os.path.join(run, "xpred") if os.path.isdir(os.path.join(run, "xpred")) else run
    return {os.path.basename(f)[:-4]: f for f in sorted(glob.glob(os.path.join(d, "*.npz")))}


def peaks(img, thr, h):
    """Local maxima of img above thr (array), at least 2h + 1 apart (greedy from the brightest), away from the border by h."""
    ny, nx = img.shape
    core = img[1:-1, 1:-1]
    is_max = np.ones_like(core, bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                is_max &= core >= img[1 + dy : ny - 1 + dy, 1 + dx : nx - 1 + dx]
    is_max &= core > thr[1:-1, 1:-1]
    yy, xx = np.nonzero(is_max)
    yy, xx = yy + 1, xx + 1
    ok = (yy >= h) & (yy < ny - h) & (xx >= h) & (xx < nx - h)
    yy, xx = yy[ok], xx[ok]
    order = np.argsort(-img[yy, xx])
    taken = np.zeros((ny, nx), bool)
    out = []
    for i in order:
        y, x = int(yy[i]), int(xx[i])
        if taken[y, x]:
            continue
        out.append((y, x))
        taken[max(0, y - 2 * h) : y + 2 * h + 1, max(0, x - 2 * h) : x + 2 * h + 1] = True
    return out


def templates(m):
    """Flux, d/dx, d/dy and Laplacian of m (central differences), on the same grid; the border row and column are NaN."""
    t = np.full((4,) + m.shape, np.nan)
    t[0] = m
    t[1, :, 1:-1] = 0.5 * (m[:, 2:] - m[:, :-2])
    t[2, 1:-1, :] = 0.5 * (m[2:, :] - m[:-2, :])
    t[3, 1:-1, 1:-1] = m[1:-1, 2:] + m[1:-1, :-2] + m[2:, 1:-1] + m[:-2, 1:-1] - 4 * m[1:-1, 1:-1]
    return t


def wls(r, w, cols):
    """Weighted least squares of r on the columns plus a constant: (coefficients, chi2 after)."""
    a = np.column_stack(cols + [np.ones_like(r)])
    sw = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(a * sw[:, None], r * sw, rcond=None)
    res = r - a @ coef
    return coef, float((w * res * res).sum())


def decompose(r, w, t):
    """Window chi2 of r and the chi2 left after each template set (with a constant in every fit). r, w (n,), t (4, n)."""
    out = {"chi2": float((w * r * r).sum())}
    _, out["left_level"] = wls(r, w, [])
    _, out["left_flux"] = wls(r, w, [t[0]])
    _, out["left_shift"] = wls(r, w, [t[1], t[2]])
    _, out["left_width"] = wls(r, w, [t[3]])
    coef, out["left_all"] = wls(r, w, [t[0], t[1], t[2], t[3]])
    # residual r = d - m. If the data are the model moved by +b, d = m(x - b) ~ m - b grad m, so the shift coefficient is -b
    out["a"], out["bx"], out["by"], out["c"] = float(coef[0]), float(-coef[1]), float(-coef[2]), float(coef[3])
    return out


def sky_frame(cal_dir, root):
    """(pixel -> (ra, dec)) of the exposure's SCI header, or None if no file is found."""
    hits = sorted(glob.glob(os.path.join(cal_dir, "**", root + "_*.fits"), recursive=True))
    if not hits:
        return None
    import torch
    import torchfits
    from torchsky.wcs import WCS

    hdr = None
    for hdu in ("SCI", 1):
        try:
            hdr = dict(torchfits.read_header(hits[0], hdu))
            if "CTYPE1" in hdr:
                break
        except Exception:
            hdr = None
    if hdr is None or "CTYPE1" not in hdr:
        return None
    wcs = WCS(hdr)

    def f(x, y):
        ra, dec = wcs.pixel_to_world_values(torch.as_tensor(np.asarray(x, float)), torch.as_tensor(np.asarray(y, float)), origin=0)
        return np.asarray(ra, float), np.asarray(dec, float)

    return f


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--reference", required=True, help="label=run directory (peaks and templates come from its model)")
    ap.add_argument("--runs", nargs="+", required=True, help="label=run directory")
    ap.add_argument("--snr-min", type=float, default=50.0)
    ap.add_argument("--half", type=int, default=4, help="window half-size h [pixels]")
    ap.add_argument("--min-valid", type=float, default=0.9, help="share of valid pixels a window needs")
    ap.add_argument("--instrument", default="", help="only held-out exposures of this instrument (default all)")
    ap.add_argument("--cal-dir", default="", help="folder searched (recursively) for <rootname>_*.fits, for the WCS")
    ap.add_argument("--gaia", default="")
    ap.add_argument("--match-arcsec", type=float, default=0.15)
    ap.add_argument("--epochs", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    runs = [t.split("=", 1) for t in [a.reference] + a.runs]
    labels = [lab for lab, _ in runs]
    sides = {lab: load_side(p) for lab, p in runs}
    roots = sorted(set.intersection(*[set(s) for s in sides.values()]))
    if not roots:
        raise SystemExit("no held-out exposure common to every run")

    gaia = read_csv(a.gaia) if a.gaia else []
    g_ra = np.array([float(r["ra"]) for r in gaia]) if gaia else np.zeros(0)
    g_dec = np.array([float(r["dec"]) for r in gaia]) if gaia else np.zeros(0)

    def num(row, key):
        try:
            v = float(row.get(key, "nan"))
        except ValueError:
            return float("nan")
        return v

    g_pm = np.array([[num(r, "pmra"), num(r, "pmdec")] for r in gaia]) if gaia else np.zeros((0, 2))
    g_mag = np.array([num(r, "phot_g_mean_mag") for r in gaia]) if gaia else np.zeros(0)

    epoch_of, train_mjd = {}, {}
    if a.epochs:
        for r in read_csv(a.epochs):
            epoch_of[r["rootname"]] = float(r["mjd"])
            if str(r.get("train", "")).lower() in ("1", "true", "train", "yes"):
                train_mjd.setdefault(r["instrument"], []).append(float(r["mjd"]))
    mean_train = {k: float(np.mean(v)) for k, v in train_mjd.items()}

    rows = []
    h = a.half
    for root in roots:
        z = {lab: np.load(sides[lab][root]) for lab in labels}
        z0 = z[labels[0]]
        inst = str(z0["instrument"])
        if a.instrument and inst != a.instrument:
            continue
        d = z0["data"].astype(np.float64)
        err = z0["err"].astype(np.float64)
        ok = z0["valid"].astype(bool) & np.isfinite(d) & (err > 0) & np.isfinite(err)
        models = {}
        for lab in labels:
            m = z[lab]["model"].astype(np.float64)
            if m.shape != d.shape:
                raise SystemExit(f"{root}: run {lab} has a cut of another shape")
            models[lab] = m
            ok &= np.isfinite(m)
        mref = models[labels[0]]
        level = float(np.median(mref[ok])) if ok.any() else 0.0
        thr = np.where(ok, a.snr_min * err + level, np.inf)
        t_all = templates(mref)
        frame = sky_frame(a.cal_dir, root) if a.cal_dir else None
        y0, x0 = int(z0["y0"]), int(z0["x0"])
        mjd = epoch_of.get(root, float("nan"))
        for (py, px) in peaks(np.where(ok, mref, -np.inf), thr, h):
            sl = (slice(py - h, py + h + 1), slice(px - h, px + h + 1))
            win_ok = ok[sl] & np.isfinite(t_all[(slice(None),) + sl]).all(0)
            if win_ok.mean() < a.min_valid:
                continue
            w = 1.0 / err[sl][win_ok] ** 2
            t = t_all[(slice(None),) + sl][:, win_ok]
            snr = float((mref[py, px] - level) / err[py, px])
            base = {"root": root, "band": str(z0["band"]), "instrument": inst, "group": str(z0["group"]), "x": px + x0, "y": py + y0,
                    "peak_snr": snr, "mjd": mjd}
            ra = dec = float("nan")
            jac = None
            if frame is not None:
                xs = np.array([px + x0, px + x0 + 1.0, px + x0])
                ys = np.array([py + y0, py + y0, py + y0 + 1.0])
                r_, d_ = frame(xs, ys)
                ra, dec = float(r_[0]), float(d_[0])
                cd = math.cos(math.radians(dec))
                # columns: sky offset [mas] (east, north) per pixel step in x and in y
                jac = np.array([[(r_[1] - r_[0]) * cd, (r_[2] - r_[0]) * cd], [d_[1] - d_[0], d_[2] - d_[0]]]) * 3.6e6
            star = {}
            if g_ra.size and math.isfinite(ra):
                sep = np.hypot((g_ra - ra) * math.cos(math.radians(dec)), g_dec - dec) * 3600.0
                j = int(np.argmin(sep))
                if sep[j] < a.match_arcsec:
                    star = {"gaia_index": j, "gaia_sep_arcsec": float(sep[j]), "gmag": float(g_mag[j]), "pmra": float(g_pm[j, 0]),
                            "pmdec": float(g_pm[j, 1])}
            base.update({"ra": ra, "dec": dec, "is_star": bool(star)} | star)
            for lab in labels:
                r = (d - models[lab])[sl][win_ok]
                dec_ = decompose(r, w, t)
                row = dict(base) | {"run": lab} | dec_
                if jac is not None:
                    e_mas, n_mas = jac @ np.array([dec_["bx"], dec_["by"]])
                    row["shift_east_mas"], row["shift_north_mas"] = float(e_mas), float(n_mas)
                rows.append(row)

    if not rows:
        raise SystemExit("no source passed the cuts")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(a.out + ".csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)

    def sums(sel):
        out = {}
        for lab in labels:
            rr = [r for r in rows if r["run"] == lab and sel(r)]
            if not rr:
                continue
            c = sum(r["chi2"] for r in rr)
            lvl = sum(r["left_level"] for r in rr)
            out[lab] = {"n_sources": len(rr), "chi2": c, "after_level": lvl}
            for k in TEMPLATES + ("all",):
                out[lab][f"removed_by_{k}"] = lvl - sum(r[f"left_{k}"] for r in rr)
        return out

    classes = {"all": lambda r: True, "gaia_stars": lambda r: r["is_star"], "other": lambda r: not r["is_star"]}
    for lo, hi in ((50, 200), (200, 1e9)):
        classes[f"snr_{lo}_{int(min(hi, 1e9))}"] = lambda r, lo=lo, hi=hi: lo <= r["peak_snr"] < hi
    summary = {"reference": labels[0], "runs": labels, "n_exposures": len(roots), "snr_min": a.snr_min, "half": h,
               "classes": {k: sums(f) for k, f in classes.items()}}

    # expected motion of each matched star between the other instruments' mean training epoch and the held-out exposure
    if mean_train and any(r["is_star"] for r in rows):
        reg = {}
        for lab in labels:
            xs, ys = [], []
            for r in rows:
                if r["run"] != lab or not r["is_star"] or "shift_east_mas" not in r or not math.isfinite(r["mjd"]):
                    continue
                others = [v for k, v in mean_train.items() if k != r["instrument"]]
                if not others:
                    continue
                dt_yr = (r["mjd"] - float(np.mean(others))) / 365.25
                if not (math.isfinite(r["pmra"]) and math.isfinite(r["pmdec"])):
                    continue
                xs.append([r["pmra"] * dt_yr, r["pmdec"] * dt_yr])
                ys.append([r["shift_east_mas"], r["shift_north_mas"]])
            if len(xs) >= 3:
                x, y = np.asarray(xs).ravel(), np.asarray(ys).ravel()
                slope = float((x * y).sum() / max((x * x).sum(), 1e-12))
                corr = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")
                reg[lab] = {"n_star_rows": len(xs), "slope_shift_on_motion": slope, "corr": corr,
                            "rms_motion_mas": float(np.sqrt((x * x).mean())), "rms_shift_mas": float(np.sqrt((y * y).mean()))}
        summary["shift_vs_proper_motion"] = reg
        summary["mean_training_mjd"] = mean_train

    with open(a.out + ".json", "w") as fh:
        json.dump(summary, fh, indent=1)
    for k, v in summary["classes"].items():
        for lab, s in v.items():
            print(f"{k:>14} {lab:>10}: {s['n_sources']:5d} sources  chi2 {s['chi2']:12.1f}  removed: flux {s['removed_by_flux']:10.1f} "
                  f"shift {s['removed_by_shift']:10.1f} width {s['removed_by_width']:10.1f} all {s['removed_by_all']:10.1f}")
    if "shift_vs_proper_motion" in summary:
        print(json.dumps(summary["shift_vs_proper_motion"], indent=1))


if __name__ == "__main__":
    main()
