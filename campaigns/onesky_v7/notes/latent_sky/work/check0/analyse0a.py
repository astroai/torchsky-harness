"""Check 0a of onesky.md 11.1: why three LMC observations do not fit. Tables from the outputs of check0a.py (harness diagnostics).

    python analyse0a.py DIR          (DIR holds check0a.json and check0a_stamps.npz; writes DIR/analyse0a.json)

Per exposure: how it was taken (readout pattern, groups, integrations, time) and the reduced chi-square of the saved fit on bright
pixels (data / error > 50). Per star (a bright local maximum of the model, the same stars in every exposure), in a 25 x 25 stamp:

* core: the 3 x 3 pixels at the maximum; wing: pixels 3 to 8 pixels from it;
* valid share: pixels the loader kept (every flagged pixel is dropped);
* fractional residual: sum(data - model) / sum(model - its level far from the star), over valid pixels;
* reduced chi-square: mean of ((data - model) / error)^2 over valid pixels.

Stated limits: residuals of training exposures are on pixels the fit saw. A star's level far from it is the median of the model
beyond 10 pixels, which holds neighbours in a crowded field. Nothing reads the ramps.
"""

import collections
import json
import sys

import numpy as np

D = sys.argv[1]
J = json.load(open(f"{D}/check0a.json"))
ST = np.load(f"{D}/check0a_stamps.npz")
rows = J["rows"]
H = 12
yy, xx = np.mgrid[-H:H + 1, -H:H + 1]
rr = np.hypot(yy, xx)
CORE, WING, FAR = (np.abs(yy) <= 1) & (np.abs(xx) <= 1), (rr >= 3) & (rr <= 8), rr >= 10
BITS = {0: "DO_NOT_USE", 1: "SATURATED", 2: "JUMP_DET"}


def card(r, k):
    v = r["cards"].get(k)
    return v.strip() if isinstance(v, str) else v


def obs_key(r):
    return f"{int(r['program'])}:{int(r['observation'])}"


# ---------------------------------------------------------------- 1. how each observation was taken, and how it fits
by_obs = collections.defaultdict(list)
for r in rows:
    by_obs[obs_key(r)].append(r)
obs_table = []
print("How each observation was taken, and the saved fit's reduced chi-square on bright pixels (median over its exposures)\n")
print("| Observation | Exposures | Readout | Groups | Integrations | Time [s] | chi2/N bright, F277W | chi2/N bright, all filters | "
      "pixels dropped | model light on dropped pixels | SATURATED | JUMP_DET |")
for key in sorted(by_obs, key=lambda k: tuple(int(x) for x in k.split(":"))):
    R = by_obs[key]
    med = lambda v: float(np.median(v)) if len(v) else None
    f277 = [r["chi2_n_bright"] for r in R if r["filter"] == "F277W" and r["chi2_n_bright"]]
    allb = [r["chi2_n_bright"] for r in R if r["chi2_n_bright"]]
    bit = lambda b: med([r["dq_bits_inbox"].get(str(b), 0) / r["n_inbox"] for r in R])
    row = {"observation": key, "n": len(R), "readout": sorted({str(card(r, "READPATT")) for r in R}), "groups": sorted({card(r, "NGROUPS") for r in R}),
           "ints": sorted({card(r, "NINTS") for r in R}), "time": sorted({round(float(card(r, "EFFEXPTM")), 1) for r in R}),
           "chi2_bright_F277W": med(f277), "chi2_bright": med(allb), "dropped": med([r["n_dropped"] / r["n_inbox"] for r in R]),
           "light_on_dropped": med([r["model_light_on_dropped"] for r in R if r["model_light_on_dropped"] is not None]),
           "saturated": bit(1), "jump": bit(2), "date": min(str(card(r, "DATE-OBS")) for r in R),
           "filters": dict(collections.Counter(r["filter"] for r in R))}
    obs_table.append(row)
    f = lambda v, n=0: "–" if v is None else f"{v:.{n}f}"
    print(f"| {key} | {row['n']} | {', '.join(row['readout'])} | {row['groups']} | {row['ints']} | {row['time']} | {f(row['chi2_bright_F277W'])} | "
          f"{f(row['chi2_bright'])} | {f(100 * row['dropped'], 1)}% | {f(100 * row['light_on_dropped'], 1)}% | {f(100 * row['saturated'], 2)}% | {f(100 * row['jump'], 2)}% |")

# ---------------------------------------------------------------- 2. the same stars in every exposure
def star_table(r):
    name = r["name"]
    pos = ST[f"{name}__pos"]
    d, m, s, v, dq = (ST[f"{name}__{k}"] for k in ("d", "m", "sig", "valid", "dq"))
    out = []
    for j in range(pos.shape[0]):
        if not np.isfinite(pos[j, 0]):
            continue
        dj, mj, sj, vj = d[j].astype(float), m[j].astype(float), s[j].astype(float), v[j] & np.isfinite(m[j])
        level = np.nanmedian(mj[FAR])
        star = mj - level
        res = {"X": float(pos[j, 2]), "Y": float(pos[j, 3]), "peak_model": float(star[H, H]), "peak_data": float(dj[H, H] - level),
               "centre_valid": bool(vj[H, H]), "centre_dq": int(dq[j][H, H])}
        for nm, sel in (("core", CORE), ("wing", WING)):
            ok = sel & vj
            res[f"{nm}_valid"] = float(ok.sum() / sel.sum())
            res[f"{nm}_frac"] = float((dj - mj)[ok].sum() / star[ok].sum()) if ok.sum() >= 3 and star[ok].sum() > 0 else None
            res[f"{nm}_chi2"] = float((((dj - mj) / sj)[ok] ** 2).mean()) if ok.sum() >= 3 else None
            res[f"{nm}_snr"] = float((star / sj)[ok].mean()) if ok.sum() >= 3 else None
        for b in BITS:
            res[f"core_{BITS[b]}"] = float((((dq[j] >> b) & 1)[CORE]).mean())
        out.append(res)
    return out


stars = {r["name"]: star_table(r) for r in rows}
# sign of the fit's translation that brings the stars of two exposures of different visits together
def sky(r, sgn):
    t = np.array(r["shift_mas"]) / 1000.0
    return np.array([[s["X"], s["Y"]] for s in stars[r["name"]]]) + sgn * t


lw = [r for r in rows if r["filter"] == "F277W" and len(stars[r["name"]]) >= 20]
best = {}
for sgn in (+1, -1, 0):
    dist = []
    for a, b in zip(lw[:-1], lw[1:]):
        if a["visit"] == b["visit"]:
            continue
        pa, pb = sky(a, sgn), sky(b, sgn)
        dd = np.hypot(pa[:, None, 0] - pb[None, :, 0], pa[:, None, 1] - pb[None, :, 1]).min(1)
        dist.append(np.median(dd))
    best[sgn] = float(np.median(dist)) if dist else np.inf
SGN = min(best, key=best.get)
print(f"\nmatching of stars between exposures: median nearest distance {best} arcsec for the sign of the translation; sign {SGN:+d} is used")

# master list per channel (long or short wavelength): the stars of the exposure with the most stars, then nearest match
LONG = {"F277W", "F356W", "F444W"}
measures = []
for chan, tol in (("long", 0.07), ("short", 0.04)):
    R = [r for r in rows if (r["filter"] in LONG) == (chan == "long") and stars[r["name"]]]
    if not R:
        continue
    ref = max((r for r in R if float(card(r, "EFFEXPTM")) > 30), key=lambda r: len(stars[r["name"]]), default=max(R, key=lambda r: len(stars[r["name"]])))
    master = sky(ref, SGN)
    for r in R:
        p = sky(r, SGN)
        dd = np.hypot(p[:, None, 0] - master[None, :, 0], p[:, None, 1] - master[None, :, 1])
        for i, s in enumerate(stars[r["name"]]):
            j = int(dd[i].argmin())
            if dd[i, j] > tol:
                continue
            measures.append({**s, "star": f"{chan}{j}", "chan": chan, "name": r["name"], "filter": r["filter"], "obs": obs_key(r), "split": r["split"],
                             "time": float(card(r, "EFFEXPTM")), "groups": card(r, "NGROUPS"), "short": float(card(r, "EFFEXPTM")) < 30})
print(f"{len(measures)} star measurements, {len({m['star'] for m in measures})} stars")

# ---------------------------------------------------------------- 3. short against deep exposures, per filter
def q(v):
    v = np.array([x for x in v if x is not None and np.isfinite(x)])
    return (float(np.median(v)), float(np.percentile(v, 16)), float(np.percentile(v, 84)), int(v.size)) if v.size else (None, None, None, 0)


summary = []
print("\nStars in short (under 30 s) and deep exposures, per filter: medians over star measurements (16 to 84% in brackets)\n")
print("| Filter | Exposures | N | core pixels kept | centre pixel kept | fractional residual, core | fractional residual, wing | chi2/N core | chi2/N wing |")
for filt in sorted({m["filter"] for m in measures}):
    for short in (True, False):
        M = [m for m in measures if m["filter"] == filt and m["short"] == short]
        if not M:
            continue
        cf, wf = q([m["core_frac"] for m in M]), q([m["wing_frac"] for m in M])
        row = {"filter": filt, "short": short, "n": len(M), "core_valid": float(np.mean([m["core_valid"] for m in M])),
               "centre_valid": float(np.mean([m["centre_valid"] for m in M])), "core_frac": cf, "wing_frac": wf,
               "core_chi2": q([m["core_chi2"] for m in M]), "wing_chi2": q([m["wing_chi2"] for m in M]),
               "core_saturated": float(np.mean([m["core_SATURATED"] for m in M])), "core_jump": float(np.mean([m["core_JUMP_DET"] for m in M]))}
        summary.append(row)
        g = lambda t, n=3: "–" if t[0] is None else f"{t[0]:+.{n}f} ({t[1]:+.{n}f} to {t[2]:+.{n}f})"
        c = lambda t: "–" if t[0] is None else f"{t[0]:.1f} ({t[1]:.1f} to {t[2]:.1f})"
        print(f"| {filt} | {'short' if short else 'deep'} | {len(M)} | {100 * row['core_valid']:.0f}% | {100 * row['centre_valid']:.0f}% | {g(cf)} | {g(wf)} | "
              f"{c(row['core_chi2'])} | {c(row['wing_chi2'])} |")

# ---------------------------------------------------------------- 4. the same star, short minus deep, against its brightness
paired = []
for star in sorted({m["star"] for m in measures}):
    for filt in sorted({m["filter"] for m in measures if m["star"] == star}):
        S = [m for m in measures if m["star"] == star and m["filter"] == filt and m["short"]]
        Dp = [m for m in measures if m["star"] == star and m["filter"] == filt and not m["short"]]
        if not S or not Dp:
            continue
        med = lambda v: float(np.median([x for x in v if x is not None])) if any(x is not None for x in v) else None
        paired.append({"star": star, "filter": filt, "n_short": len(S), "n_deep": len(Dp), "peak_model": med([m["peak_model"] for m in Dp + S]),
                       "wing_snr_short": med([m["wing_snr"] for m in S]), "wing_snr_deep": med([m["wing_snr"] for m in Dp]),
                       "core_valid_short": float(np.mean([m["core_valid"] for m in S])), "core_valid_deep": float(np.mean([m["core_valid"] for m in Dp])),
                       "core_frac_short": med([m["core_frac"] for m in S]), "core_frac_deep": med([m["core_frac"] for m in Dp]),
                       "wing_frac_short": med([m["wing_frac"] for m in S]), "wing_frac_deep": med([m["wing_frac"] for m in Dp]),
                       "core_chi2_short": med([m["core_chi2"] for m in S]), "core_chi2_deep": med([m["core_chi2"] for m in Dp]),
                       "wing_chi2_short": med([m["wing_chi2"] for m in S]), "wing_chi2_deep": med([m["wing_chi2"] for m in Dp])})
print(f"\n{len(paired)} pairs (star, filter) seen in both short and deep exposures; by brightness of the star (model peak above its surroundings, thirds):")
print("| Filter | Third | N | core kept, short | core kept, deep | core residual, short | core residual, deep | wing residual, short | wing residual, deep | chi2/N core, short | chi2/N core, deep |")
for filt in sorted({p["filter"] for p in paired}):
    P = sorted([p for p in paired if p["filter"] == filt], key=lambda p: p["peak_model"])
    for name, part in zip(("faintest", "middle", "brightest"), np.array_split(np.arange(len(P)), 3)):
        Q = [P[i] for i in part]
        if not Q:
            continue
        m_ = lambda k: np.median([p[k] for p in Q if p[k] is not None]) if any(p[k] is not None for p in Q) else float("nan")
        print(f"| {filt} | {name} | {len(Q)} | {100 * m_('core_valid_short'):.0f}% | {100 * m_('core_valid_deep'):.0f}% | {m_('core_frac_short'):+.3f} | {m_('core_frac_deep'):+.3f} | "
              f"{m_('wing_frac_short'):+.3f} | {m_('wing_frac_deep'):+.3f} | {m_('core_chi2_short'):.1f} | {m_('core_chi2_deep'):.1f} |")

json.dump({"observations": obs_table, "summary": summary, "paired": paired, "sign": SGN, "match": best}, open(f"{D}/analyse0a.json", "w"), indent=1, default=str)
print(f"\nwrote {D}/analyse0a.json")
