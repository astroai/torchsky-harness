"""Check 0c of onesky.md 11.1: what moves the compact sources of held-out HST exposures between seeds: a shift, a width or a scale?

    python check0c.py RUNS_DIR OUT_DIR ref=RUN_A other=RUN_B [more=RUN_C ...]

Reads the runner's side files (RUNS_DIR/<run>/xpred/<name>.npz: data, err, valid, model) of held-out WFC3/IR exposures. Fits nothing
to the sky: per source and per run it only projects a small stamp of residual onto three patterns built from that run's own model.

For a stamp around a bright local maximum of the reference model m_ref, with r = data - model of a run:

    r  ~  a m  +  bx dm/dx + by dm/dy  +  c lap(m)        (weighted least squares, weights 1 / err^2, valid pixels)

* a: a fractional error of scale (flux in this filter: "colour");
* (dx, dy) = (-bx, -by): the displacement [pixel] of the data against the model ("motion", or registration);
* c: half the change of squared width [pixel^2] of the data against the model ("kernel"; c < 0: the data are sharper).

The same projection is made of the difference of two runs' models, m_other - m_ref: what changed between seeds.

Stated limits: first order in each pattern; the three are not orthogonal on a stamp (a blend moves all three); a stamp does not know
whether a displacement is the source's motion, a registration error or a position the fit chose. Matching of sources between
exposures is by rigid transforms found from the brightest maxima; exposures that do not match are left out of the per-source tables.
"""

import glob
import itertools
import json
import os
import sys

import numpy as np

HALF = 4  # stamps are 9 x 9 pixels (1.2 arcsec at 0.13 arcsec per pixel)
S_MIN = 20.0  # peak of (m_ref - median) / err


def load(run):
    out = {}
    for f in sorted(glob.glob(os.path.join(run, "xpred", "*.npz"))):
        z = np.load(f)
        if str(z["instrument"]) != "WFC3_IR":
            continue
        out[os.path.basename(f)[:-4]] = {k: z[k] for k in z.files}
    return out


def patterns(m):
    gx, gy, lap = np.zeros_like(m), np.zeros_like(m), np.zeros_like(m)
    gx[:, 1:-1] = (m[:, 2:] - m[:, :-2]) / 2
    gy[1:-1] = (m[2:] - m[:-2]) / 2
    lap[1:-1, 1:-1] = m[1:-1, 2:] + m[1:-1, :-2] + m[2:, 1:-1] + m[:-2, 1:-1] - 4 * m[1:-1, 1:-1]
    return gx, gy, lap


def project(r, w, cols):
    """Weighted least squares of r on the columns; returns coefficients, their covariance, chi2 before and after."""
    A = np.stack(cols, 1) * np.sqrt(w)[:, None]
    y = r * np.sqrt(w)
    cov = np.linalg.pinv(A.T @ A)
    coef = cov @ A.T @ y
    return coef, cov, float(y @ y), float(((y - A @ coef) ** 2).sum())


def peaks(m, s, ok):
    ny, nx = m.shape
    out = []
    for iy in range(HALF + 1, ny - HALF - 1):
        for ix in range(HALF + 1, nx - HALF - 1):
            if s[iy, ix] < S_MIN or not ok[iy, ix]:
                continue
            win = m[iy - 2:iy + 3, ix - 2:ix + 3]
            if m[iy, ix] < win.max():
                continue
            if ok[iy - HALF:iy + HALF + 1, ix - HALF:ix + HALF + 1].mean() < 0.9:
                continue
            out.append((iy, ix))
    return out


def rigid(pa, pb, tol=1.5):
    """Rotation and translation that send points pa onto pb (same scale), by trying pairs of the brightest points; returns
    (R, t, matches) with matches a list of (index in a, index in b), or None."""
    best = (0, None)
    na, nb = min(len(pa), 10), min(len(pb), 10)
    for i, j in itertools.permutations(range(na), 2):
        da = pa[j] - pa[i]
        la = np.hypot(*da)
        if la < 15:
            continue
        for k, l in itertools.permutations(range(nb), 2):
            db = pb[l] - pb[k]
            if abs(np.hypot(*db) - la) > tol:
                continue
            ang = np.arctan2(db[1], db[0]) - np.arctan2(da[1], da[0])
            R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
            t = pb[k] - R @ pa[i]
            q = pa @ R.T + t
            d = np.hypot(q[:, None, 0] - pb[None, :, 0], q[:, None, 1] - pb[None, :, 1])
            m = [(a, int(d[a].argmin())) for a in range(len(pa)) if d[a].min() < tol]
            if len(m) > best[0]:
                best = (len(m), (R, t, m))
    return best[1] if best[0] >= 4 else None


def affine(pa, pb, tol=1.5):
    """General linear map plus translation that sends pa onto pb: a rigid match with a loose tolerance, then least squares on
    its matches and a new match at the tight tolerance, three times. WFC3/IR pixels are not square (about 10% between the two
    axes), so two rolls of the detector are not related by a rotation. Returns (A, t, matches) or None."""
    got = rigid(pa, pb, tol=6.0)
    if got is None:
        return None
    R, t, match = got
    A = R
    for _ in range(3):
        if len(match) < 4:
            return None
        a, b = pa[[m[0] for m in match]], pb[[m[1] for m in match]]
        sol, *_ = np.linalg.lstsq(np.hstack([a, np.ones((len(a), 1))]), b, rcond=None)
        A, t = sol[:2].T, sol[2]
        q = pa @ A.T + t
        d = np.hypot(q[:, None, 0] - pb[None, :, 0], q[:, None, 1] - pb[None, :, 1])
        match = [(i, int(d[i].argmin())) for i in range(len(pa)) if d[i].min() < tol]
    used = {}
    for i, j in match:  # one maximum of b per maximum of a: keep the nearest
        if j not in used or d[i, j] < d[used[j], j]:
            used[j] = i
    match = [(i, j) for j, i in used.items()]
    return (A, t, match) if len(match) >= 5 else None


def main():
    runs_dir, out_dir = sys.argv[1], sys.argv[2]
    labels = dict(a.split("=", 1) for a in sys.argv[3:])
    data = {lab: load(os.path.join(runs_dir, run)) for lab, run in labels.items()}
    ref = next(iter(labels))
    names = sorted(set.intersection(*[set(d) for d in data.values()]))
    os.makedirs(out_dir, exist_ok=True)
    rows, pos, stamps = [], {}, {}
    for name in names:
        z = data[ref][name]
        d, e, mref = z["data"].astype(np.float64), z["err"].astype(np.float64), z["model"].astype(np.float64)
        ok = np.ones(d.shape, bool)
        for lab in labels:
            ok &= data[lab][name]["valid"] & np.isfinite(data[lab][name]["model"])
        ok &= np.isfinite(e) & (e > 0)
        s = np.where(ok, (mref - np.median(mref[ok])) / np.where(e > 0, e, 1), -np.inf)
        pk = sorted(peaks(mref, s, ok), key=lambda p: -mref[p])
        pos[name] = np.array([[p[1] + int(z["x0"]), p[0] + int(z["y0"])] for p in pk], float).reshape(-1, 2)
        zz = ((d - mref) / e)[ok]
        tot = float((zz**2).sum())
        for n, (iy, ix) in enumerate(pk):
            sl = (slice(iy - HALF, iy + HALF + 1), slice(ix - HALF, ix + HALF + 1))
            v = ok[sl].ravel()
            w = (1 / e[sl] ** 2).ravel()[v]
            yy, xx = np.mgrid[-HALF:HALF + 1, -HALF:HALF + 1]
            core = np.clip(mref[sl] - np.percentile(mref[sl], 10), 0, None)
            row = {"exposure": name, "band": str(z["band"]), "n": n, "iy": iy, "ix": ix, "peak_s": float(s[iy, ix]),
                   "r2": float((core * (yy**2 + xx**2)).sum() / core.sum()), "chi2_exposure": tot, "npix": int(v.sum())}
            for lab in labels:
                m = data[lab][name]["model"].astype(np.float64)
                gx, gy, lap = patterns(m)
                r = (d - m)[sl].ravel()[v]
                cols = [c[sl].ravel()[v] for c in (m, gx, gy, lap)]
                coef, cov, c0, c1 = project(r, w, cols)
                one = {"scale": project(r, w, cols[:1])[3], "shift": project(r, w, cols[1:3])[3], "width": project(r, w, cols[3:])[3]}
                row[lab] = {"a": coef[0], "dx": -coef[1], "dy": -coef[2], "c": coef[3], "err": np.sqrt(np.diag(cov)).tolist(),
                            "chi2": c0, "chi2_after_all": c1, "chi2_after_one": one}
                if lab != ref:
                    dm = (m - mref)[sl].ravel()[v]
                    gx0, gy0, lap0 = patterns(mref)
                    c_ref = [c[sl].ravel()[v] for c in (mref, gx0, gy0, lap0)]
                    cf, _, n0, n1 = project(dm, w, c_ref)
                    row[lab]["model_change"] = {"a": cf[0], "dx": -cf[1], "dy": -cf[2], "c": cf[3], "norm2": n0, "left_after_all": n1,
                                                "left_after_one": {"scale": project(dm, w, c_ref[:1])[3], "shift": project(dm, w, c_ref[1:3])[3],
                                                                   "width": project(dm, w, c_ref[3:])[3]}}
            rows.append(row)
            if n < 8:
                stamps[f"{name}__{n}__data"] = d[sl]
                stamps[f"{name}__{n}__err"] = e[sl]
                stamps[f"{name}__{n}__valid"] = ok[sl]
                for lab in labels:
                    stamps[f"{name}__{n}__model_{lab}"] = data[lab][name]["model"][sl]
    # the same source in several exposures: rigid transforms onto the exposure with the most maxima
    base = max(names, key=lambda k: len(pos[k]))
    ident = {(base, i): i for i in range(len(pos[base]))}
    rot = {base: np.eye(2)}
    for name in names:
        if name == base or len(pos[name]) < 4:
            continue
        got = affine(pos[name], pos[base])
        if got is None:
            print(f"{name}: no match onto {base}", flush=True)
            continue
        R, _, match = got
        rot[name] = R
        for a, b in match:
            ident[(name, a)] = b
        sv = np.linalg.svd(R, compute_uv=False)
        print(f"{name}: {len(match)} of {len(pos[name])} maxima matched onto {base}, rotation {np.degrees(np.arctan2(R[1, 0], R[0, 0])):+.1f} deg, "
              f"scales {sv[0]:.3f} and {sv[1]:.3f}", flush=True)
    for row in rows:
        row["source"] = ident.get((row["exposure"], row["n"]))
        R = rot.get(row["exposure"])
        for lab in labels:
            if R is not None:
                row[lab]["shift_base_frame"] = (R @ np.array([row[lab]["dx"], row[lab]["dy"]])).tolist()
    json.dump({"labels": labels, "reference": ref, "base_exposure": base, "rows": rows}, open(os.path.join(out_dir, "check0c.json"), "w"), indent=1,
              default=float)
    np.savez_compressed(os.path.join(out_dir, "check0c_stamps.npz"), **stamps)
    print(f"{len(names)} exposures, {len(rows)} stamps, {len({r['source'] for r in rows if r['source'] is not None})} matched sources", flush=True)


if __name__ == "__main__":
    main()
