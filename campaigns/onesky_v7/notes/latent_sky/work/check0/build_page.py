"""Build the page of checks 0a to 0c (one HTML file) from the analysis files of this folder.

    python build_page.py OUT.html [SPLITS_SMACS.json]

Reads check0c.json, motion0c.json, analyse0b.json and, when present, a/analyse0a.json; embeds the PNG figures found here.
The style sheet and the chart code are those of the night report (work/summary), with signed axes allowed.
"""

import base64
import html
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]
SPLITS = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "canfar", "lmc", "splits_SMACS_cross.json")
PIX = 128.0
charts = {}


def load(name):
    p = os.path.join(HERE, name)
    return json.load(open(p)) if os.path.exists(p) else None


def fig(cid, title, sub, caption):
    return f"<figure data-chart='{cid}'><h3>{title}</h3><p class='sub'>{sub}</p><figcaption>{caption}</figcaption></figure>" if cid in charts else ""


def img(name, alt, title, caption):
    p = os.path.join(HERE, name)
    if not os.path.exists(p):
        return ""
    b64 = base64.b64encode(open(p, "rb").read()).decode()
    return (f"<figure class='image'><h3>{title}</h3><img src='data:image/png;base64,{b64}' alt='{html.escape(alt)}'>"
            f"<figcaption>{caption}</figcaption></figure>")


def table(caption, head, body, note=""):
    t = f"<p class='tcap'>{caption}</p><div class='wide-table'><table><thead><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>"
    for r in body:
        t += "<tr>" + "".join(f"<{'th' if i == 0 else 'td'}>{c}</{'th' if i == 0 else 'td'}>" for i, c in enumerate(r)) + "</tr>"
    return t + "</tbody></table></div>" + (f"<p class='sub'>{note}</p>" if note else "")


# ============================================================================================ check 0c
C = load("check0c.json")
M = load("motion0c.json")
labs = list(C["labels"])
ref = labs[0]
rows = C["rows"]
mjd = {e["rootname"]: e["mjd"] for e in json.load(open(SPLITS))["exposures"]}
year = lambda n: 2000 + (mjd[n] - 51544.5) / 365.25
exps = sorted({r["exposure"] for r in rows}, key=lambda n: mjd[n])
tot = sum(r[ref]["chi2"] for r in rows)
share_exp = np.median([sum(r[ref]["chi2"] for r in rows if r["exposure"] == e) / next(r["chi2_exposure"] for r in rows if r["exposure"] == e) for e in exps])
mot = {m["source"]: m for m in M[ref]}
compact = {s for s, m in mot.items() if m["r2"] < 2.5}
ext = [m for s, m in mot.items() if m["r2"] >= 2.5 and s != 2]
frame = np.mean([m["v"] for m in ext], 0)
s1, s2, s0 = mot[1], mot[2], mot[0]
span = year(exps[-1]) - year(exps[0])

# pattern table
pat_body = []
for lab in labs:
    c0 = sum(r[lab]["chi2"] for r in rows)
    n = sum(r["npix"] for r in rows)
    one = [1 - sum(r[lab]["chi2_after_one"][k] for r in rows) / c0 for k in ("scale", "shift", "width")]
    pat_body.append([lab, f"{c0 / n:.1f}"] + [f"{100 * v:.0f}%" for v in one] + [f"{100 * (1 - sum(r[lab]['chi2_after_all'] for r in rows) / c0):.0f}%"])
chg_body = []
for lab in labs[1:]:
    n0 = sum(r[lab]["model_change"]["norm2"] for r in rows)
    n = sum(r["npix"] for r in rows)
    one = [1 - sum(r[lab]["model_change"]["left_after_one"][k] for r in rows) / n0 for k in ("scale", "shift", "width")]
    chg_body.append([f"{lab} minus {ref}", f"{n0 / n:.2f}"] + [f"{100 * v:.0f}%" for v in one]
                    + [f"{100 * (1 - sum(r[lab]['model_change']['left_after_all'] for r in rows) / n0):.0f}%"])

# drift chart: shift along the second axis of the base frame, per exposure in order of date
def drift(src):
    out = []
    for e in exps:
        r = next((r for r in rows if r["exposure"] == e and r["source"] == src and "shift_base_frame" in r[ref]), None)
        out.append(None if r is None else round(r[ref]["shift_base_frame"][1] * PIX, 1))
    return out


charts["drift"] = {"aria": "Shift of three sources against the model, per held-out HST exposure in order of date", "signed": True,
                   "x": [f"{year(e):.1f}" for e in exps], "xTitle": "held-out HST exposure, in order of date [year]", "xPrefix": "year ",
                   "refs": [{"y": 0, "label": "no shift"}],
                   "series": [{"name": "source 1 (compact)", "short": "source 1", "color": "--c2", "values": drift(1)},
                              {"name": "source 2 (2.9 arcsec from source 1)", "short": "source 2", "color": "--c3", "values": drift(2)},
                              {"name": "source 0 (the brightest, compact)", "short": "source 0", "color": "--c1", "values": drift(0)}]}
def band_speed(src, band):
    """Speed [mas / yr] of one source from the exposures of one filter alone (a straight line through its shifts)."""
    R = [r for r in rows if r["source"] == src and r["band"] == band and "shift_base_frame" in r[ref]]
    t = np.array([year(r["exposure"]) for r in R])
    s = np.array([r[ref]["shift_base_frame"] for r in R]) * PIX
    return float(np.hypot(*np.polyfit(t, s, 1)[0])), float(t.min()), float(t.max())


v105, v160 = band_speed(1, "F105W"), band_speed(1, "F160W")
order = sorted(mot.values(), key=lambda m: -m["speed"])
charts["motion"] = {"kind": "interval", "aria": "Motion of each source against the model's frame, with its standard error",
                    "xTitle": "speed against the model's frame [milliarcsecond per year], with one standard error each side",
                    "families": [{"name": "compact (second moment under 2.5 pixel²)", "color": "--c2"}, {"name": "extended", "color": "--c1"}],
                    "rows": [{"label": f"source {m['source']}" + (", compact" if m["source"] in compact else ""), "value": round(m["speed"], 2),
                              "lo": round(max(0.0, m["speed"] - m["err"]), 2), "hi": round(m["speed"] + m["err"], 2),
                              "color": "--c2" if m["source"] in compact else "--c1",
                              "note": f"{m['n']} exposures; {100 * m['chi2_share']:.0f}% of the stamps' chi-square; scatter about the line {m['scatter']:.1f} mas per axis"}
                             for m in order]}

sec_c = f"""<section id="c0c">
  <h2>0c. What moves the compact sources of held-out HST exposures between seeds</h2>
  <p>The held-out HST score of a fit moves by 0.9 to 2.7 from one seed to the next, and a few compact bright sources carry most of it
  (appendix A.12). The question was which of three things is at work: a motion, the kernel, or the colour.</p>
  <div class="how">
    <p><strong>What was measured.</strong> 181 stamps of 9 × 9 pixels around the bright maxima of the model, in the 15 held-out WFC3/IR
    exposures of four saved fits (two models, two seeds). The stamps hold {100 * share_exp:.0f}% of an exposure's chi-square (median). In each
    stamp the residual was projected on three patterns built from the model itself: a scale (the flux in that filter), a shift, and a
    change of width. Nothing was fitted to the sky.</p>
  </div>
  {table("Share of the stamps' chi-square that one pattern removes when fitted alone, and the three together (sum over the 181 stamps)",
         ["Fit", "reduced chi-square in the stamps", "scale alone", "shift alone", "width alone", "all three"], pat_body,
         "A shift removes about a third; a scale and a width remove little. About half is none of the three.")}
  <h3>The shift is a motion</h3>
  <p>The HST exposures of this field were taken from {year(exps[0]):.1f} to {year(exps[-1]):.1f}, a span of {span:.1f} years; the JWST
  exposures are all from 2022.4. The model gives every item one fixed place. Three explanations of the shifts were tested:</p>
  {table("Root-mean-square shift of the data against the model [milliarcsecond], control fit, seed 0",
         ["Explanation tested", "before", "after", "verdict"],
         [["where the source falls inside a pixel (a kernel error of an undersampled detector)", "–", "correlation of shift with pixel phase: 0.12 at most", "no"],
          ["a rotation, scale or shear of each held-out exposure (six numbers per exposure)", "11.5", "12.4", "no"],
          ["a place and a steady motion per source (four numbers per source)", "11.6", "6.5", "yes: two thirds of the variance"]],
         "The values after a fit are scaled for the numbers fitted. The measurement error of one shift is 1.7 mas (median).")}
  {fig("drift", "Two sources drift steadily against the model",
       "Shift of the data against the model along one axis of a common detector frame [milliarcsecond], control fit, seed 0",
       f"Source 1 moves by {s1['speed']:.1f} ± {s1['err']:.1f} mas a year and source 2, 2.9 arcsec away, by {s2['speed']:.1f} ± {s2['err']:.1f}. "
       f"Over the {span:.1f} years that is {s1['speed'] * span:.0f} mas, a third of a WFC3/IR pixel. One filter alone shows the same motion, so it is "
       f"not an effect of colour: F105W from {v105[1]:.1f} to {v105[2]:.1f} gives {v105[0]:.1f} mas a year, F160W from {v160[1]:.1f} to {v160[2]:.1f} gives {v160[0]:.1f}.")}
  {img("fig0c_source1.png", "Stamps of source 1 at three dates: data, model, and residuals for two seeds",
       "Source 1 at three dates: the residual changes sign",
       "Each row is one held-out exposure in its own detector frame; a stamp is 1.2 arcsec wide. Grey: data and model. Red and blue: (data − model) / error. "
       "In 2017 the light is on one side of the model, in 2026 on the other; in 2022, the date of the JWST exposures, it nearly fits.")}
  {fig("motion", "Motion per source",
       "Speed of each source against the frame of the fit, from a straight line through its shifts over the dates, control fit, seed 0",
       f"Sources 1 and 2 hold {100 * (s1['chi2_share'] + s2['chi2_share']):.0f}% of the stamps' chi-square. The extended sources share a small "
       f"motion of ({frame[0]:+.1f}, {frame[1]:+.1f}) mas a year: each held-out exposure is placed by a translation solved on its own pixels, "
       "which the brightest sources dominate, so the frame follows them and the distant light appears to drift the other way.")}
  <h3>What is not a motion</h3>
  <ul class="plain">
    <li><strong>The brightest source</strong> (source 0, {100 * s0['chi2_share']:.0f}% of the stamps' chi-square) barely moves ({s0['speed']:.1f} mas a year).
    Its flux is 2% to 13% below the model, differently by filter and by date. Not explained by this check.</li>
    <li><strong>The width</strong> removes 5% to 8% of the chi-square when fitted alone: the kernel is not what these stamps show.</li>
  </ul>
  {table("What changes between two fits inside the stamps: squared change of the model per pixel, in units of the error, and the share of it that one pattern holds",
         ["Pair of fits", "squared change per pixel", "scale", "shift", "width", "all three"], chg_body,
         "Between two seeds of one model, a shift is the largest single part of the change.")}
  <p><strong>What it says about the target.</strong> Motion as part of the place, equation (F2), is needed as soon as exposures span
  years: here one moving star and its neighbour make half of the residual of the bright sources, and a fit that cannot move them
  settles differently from one seed to the next. The convention for the frame matters as well: a frame that follows the brightest
  sources makes the distant light drift (section 2.10 of the document takes the bulk of the light as still).</p>
  <p class="pending"><strong>Limits.</strong> One field, 15 exposures, 13 sources with enough dates. The patterns are first order and
  not independent on a stamp. Source 2 is extended and moves like source 1; why is not known. Dates are from the split file; no
  header was read.</p>
</section>"""

# ============================================================================================ check 0b
B = load("analyse0b.json")
NIR = ["F090W", "F150W", "F200W", "F277W", "F356W", "F444W"]


def fw(run, key):
    return [round(B[run]["bands"][b][key], 1) if b in B[run]["bands"] and np.isfinite(B[run]["bands"][b][key]) else None for b in NIR]


for cid, run, what in (("fwhm_lmc", "os4_lmc_ctrl", "the star field (LMC), 12-hour fit"), ("fwhm_smacs", "os4_smacs_ctrl", "the cluster field (SMACS), 12-hour fit, seed 0")):
    charts[cid] = {"aria": f"Width of the kernel per filter on {what}", "x": NIR, "xTitle": "NIRCam filter", "xPrefix": "",
                   "series": [{"name": "official kernel", "short": "official", "color": "--c-ctx", "values": fw(run, "official_fwhm")},
                              {"name": "fitted kernel convolved with the floor", "short": "fitted, with floor", "color": "--c1", "values": fw(run, "fitted_floor_fwhm")},
                              {"name": "fitted kernel", "short": "fitted", "color": "--c2", "values": fw(run, "fitted_fwhm")}]}
RUNS = ["os4_lmc_ctrl", "os4_smacs_ctrl", "os4_smacs_ctrl_s1", "ks_direct_s0_400m", "lib_direct_s0_400m", "lib_direct_floor02_s0"]
item_body = [[B[r]["what"], f"{B[r]['floor_mas']:.0f}", f"{B[r]['items']['top_minor_median']:.0f} × {B[r]['items']['top_major_median']:.0f}",
              f"{100 * B[r]['items']['top_at_floor']:.1f}%", f"{100 * B[r]['items']['all_at_floor']:.1f}%"] for r in RUNS]
ratio_body = [[B[r]["what"]] + [f"{B[r]['bands'][b]['fitted_floor_fwhm'] / B[r]['bands'][b]['official_fwhm']:.2f}" for b in NIR] for r in RUNS]
core_body = [[B[r]["what"]] + [f"{B[r]['bands'][b]['fitted_fwhm']:.0f}" for b in NIR] for r in RUNS]
core_body.insert(0, ["official kernel"] + [f"{B['os4_lmc_ctrl']['bands'][b]['official_fwhm']:.0f}" for b in NIR])
L = B["os4_lmc_ctrl"]
sec_b = f"""<section id="c0b">
  <h2>0b. Does the floor on sizes explain compact sources 0.10 arcsec wide</h2>
  <p>Every fit to date gave items a smallest width, 16 milliarcseconds (a Gaussian of that width is 38 mas wide at half maximum).
  An outside review argued that the kernel must then be the optics deconvolved by the floor. The check: the fitted kernel,
  convolved with the floor, against the official kernel, filter by filter.</p>
  <div class="how">
    <p><strong>What was measured.</strong> From seven saved fits: the mean kernel of each filter on a 2 mas grid, and the widths of
    the 60,000 items. Width of a kernel: full width at half maximum of its mean profile about the peak. A read-only job on CANFAR
    loaded the fits; nothing was fitted.</p>
  </div>
  {fig("fwhm_lmc", "On the star field the kernel is the official one deconvolved by the floor",
       "Full width at half maximum of the kernel [milliarcsecond], per filter; star field, 12-hour fit",
       f"{100 * L['items']['top_at_floor']:.0f}% of the 600 items that carry the most light sit at the floor. The fitted kernel is far sharper than "
       f"the official one (F090W: {L['bands']['F090W']['fitted_fwhm']:.0f} mas against {L['bands']['F090W']['official_fwhm']:.0f}); convolved with the floor it gives "
       "back the official width within 5% in all six filters.")}
  {fig("fwhm_smacs", "On the cluster field nothing pins the split between sky and kernel",
       "Full width at half maximum of the kernel [milliarcsecond], per filter; cluster field, 12-hour fit, seed 0",
       "Few sources are points here. The kernel's core is sharper than the floor asks for, and convolved with the floor it stays 14% to 16% narrower than "
       "the official one at F200W and F277W.")}
  {table("Items of each saved fit: the floor, the widths of the 600 items with the most light (median, minor × major axis), and the share of items within 5% of the floor on both axes",
         ["Fit", "floor [mas]", "widths of the 600 [mas]", "of the 600, at the floor", "of all items, at the floor"], item_body)}
  {table("Full width at half maximum of the fitted kernel [milliarcsecond], per filter", ["Fit"] + NIR, core_body,
         "Two seeds of one fit disagree: at F444W the core is 67 mas wide in one and 14 in the other, at F356W 73 and 48.")}
  {table("Ratio of the width of (fitted kernel convolved with the floor) to the width of the official kernel, per filter", ["Fit"] + NIR, ratio_body,
         "1.00 means the kernel is exactly the official one deconvolved by the floor.")}
  <p><strong>The answer.</strong> Not in the way the question supposed. The floor itself is 38 mas, well under 0.10 arcsec. What the
  floor does is make a point impossible, so the kernel has to take up the difference: on stars it becomes the official kernel
  deconvolved by the floor, a spike 9 mas wide at F090W. On the cluster field only 2% to 7% of the items that carry the most light
  sit at the floor; the rest are 7 to 12 times wider, the kernel's core is sharper than the floor asks for, and it differs between
  seeds. That is what a blur shared freely between kernel and sky looks like. With the floor halved, no bright item moves to the
  new floor. The widths of the compact sources themselves were not measured again here.</p>
  <p><strong>What it says about the target.</strong> Exact points, with a stated convention for the common blur, are a requirement
  if a kernel is to mean the instrument's kernel and a size a size. For prediction alone they are not: on the star field the
  product of the two is right. Section 2.10 of the document already takes this route (the sharpest light defines the kernel).</p>
  <p class="pending"><strong>Limits.</strong> The kernel is the mean one of a filter, with no exposure and no position on the detector;
  it is normalised inside 0.4 arcsec. A narrow spike on a broad body has a small width at half maximum: the radius holding half the
  light, in the record, moves much less (F090W on the star field: 41 mas official, 31 fitted with the floor). I assumed the renderer
  combines an item's width and the kernel by convolution; I did not read that in the code. HST filters are not compared (the
  official HST stamps are on another grid).</p>
</section>"""

# ============================================================================================ check 0a
RS = load("a/rescore_lmc.json")
A = load("a/analyse0a.json")
O = load("a/outliers0a.json")
J0 = load("a/check0a.json")
med = lambda v: float(np.median([x for x in v if x is not None])) if any(x is not None for x in v) else float("nan")
obs_rows = {o["observation"]: o for o in A["observations"]}
okey = lambda k: tuple(int(x) for x in k.split(":"))
per = {}
for o in O:
    per.setdefault((o["obs"], o["filter"]), []).append(o)
tab_a = []
for obs in sorted(obs_rows, key=okey):
    R = obs_rows[obs]
    cells = [f"programme {obs.split(':')[0]}, observation {obs.split(':')[1]}", f"{R['readout'][0]}, {R['groups'][0]} groups", f"{R['time'][0]:.1f}", str(R["n"])]
    for f in ("F277W", "F200W"):
        X = per.get((obs, f), [])
        cells += ([f"{med([x['chi2_bright'] for x in X]):,.0f}", f"{med([x['n_none'] for x in X]):.0f} of {med([x['n_bright'] for x in X]):.0f}",
                   f"{med([x['chi2_n_light'] for x in X]):.0f}"] if X else ["–", "–", "–"])
    tab_a.append(cells)
short_o = [o for o in O if o["time"] < 30]
share = {f: med([o["chi2_share_none"] for o in short_o if o["filter"] == f]) for f in ("F277W", "F200W")}
sharp = {f: (med([o["sharp_none"] for o in short_o if o["filter"] == f]), med([o["sharp_light"] for o in short_o if o["filter"] == f])) for f in ("F277W", "F200W")}
allv = {f: (med([o["chi2_all"] for o in short_o if o["filter"] == f]), med([o["chi2_all_without_none"] for o in short_o if o["filter"] == f])) for f in ("F277W", "F200W")}
n_none = {f: sum(o["n_none"] for o in short_o if o["filter"] == f) for f in ("F277W", "F200W")}
n_exp = {f: sum(1 for o in short_o if o["filter"] == f) for f in ("F277W", "F200W")}
jump = {s_: med([r["dq_bits_inbox"].get("2", 0) / r["n_inbox"] for r in J0["rows"] if (float(r["cards"]["EFFEXPTM"]) < 30) == s_]) for s_ in (True, False)}
charts["bright"] = {"kind": "interval", "aria": "Reduced chi-square on bright pixels where the model holds light, per observation, F277W",
                    "xTitle": "reduced chi-square on bright pixels where the model holds light, F277W (median over the exposures of an observation)",
                    "families": [{"name": "two groups, 21.5 s", "color": "--c2"}, {"name": "five groups, 96.6 s", "color": "--c1"}],
                    "rows": [{"label": f"programme {obs.split(':')[0]}, observation {obs.split(':')[1]}", "value": round(med([x["chi2_n_light"] for x in per[(obs, 'F277W')]]), 1),
                              "lo": None, "hi": None, "color": "--c2" if obs_rows[obs]["time"][0] < 30 else "--c1",
                              "note": f"all bright pixels: {med([x['chi2_bright'] for x in per[(obs, 'F277W')]]):,.0f}; {len(per[(obs, 'F277W')])} exposures"}
                             for obs in sorted(obs_rows, key=okey) if (obs, "F277W") in per]}
SUM = {(s_["filter"], s_["short"]): s_ for s_ in A["summary"]}
g3 = lambda t: "–" if t[0] is None else f"{100 * t[0]:+.1f}% ({100 * t[1]:+.1f} to {100 * t[2]:+.1f})"
c3 = lambda t: "–" if t[0] is None else f"{t[0]:.1f}"
star_body = []
for f in ("F090W", "F150W", "F200W", "F277W", "F356W", "F444W"):
    for short in (True, False):
        s_ = SUM.get((f, short))
        if s_:
            star_body.append([f, "two groups, 21.5 s" if short else "five groups, 96.6 s", str(s_["n"]), f"{100 * s_['core_valid']:.0f}%", f"{100 * s_['core_saturated']:.0f}%",
                              g3(s_["core_frac"]), g3(s_["wing_frac"]), c3(s_["core_chi2"]), c3(s_["wing_chi2"])])
P = A["paired"]
def third(f, key, top=True):
    Q = sorted([p for p in P if p["filter"] == f], key=lambda p: p["peak_model"])
    Q = Q[-(len(Q) // 3):] if top else Q
    return med([p[key] for p in Q])
f090 = SUM[("F090W", True)]
sec_a = f"""<section id="c0a">
  <h2>0a. Why three LMC observations do not fit</h2>
  <p>In every fit of the LMC field, the exposures of observations 1, 4 and 104 of programme 1476 had a reduced chi-square on bright
  pixels of 600 to 2,200, against about 30 for the others, and nothing tried improved it. The suspects were saturation and the
  ramps of bright stars.</p>
  <div class="how">
    <p><strong>What was measured.</strong> A read-only job on CANFAR rendered the saved 12-hour fit on each of its 232 exposures,
    read how each was taken from its header, and kept the residuals: whole cuts at F277W and F200W, and 25 × 25 pixel stamps around
    the 40 brightest stars of every exposure. Bright pixels are those with data above 50 times their error, as in the earlier
    tables.</p>
  </div>
  {table("Per observation: how it was taken; then, at two filters, the reduced chi-square on all bright pixels, how many bright pixels the model holds no light under, and the reduced chi-square on the bright pixels where it does hold light (medians over the exposures)",
         ["Observation", "readout", "time [s]", "exposures", "F277W: all bright", "F277W: no light / bright", "F277W: with light", "F200W: all bright", "F200W: no light / bright", "F200W: with light"], tab_a,
         "\"No light\": the model above its median is under a tenth of the data above its median. The model is one sky fitted to all exposures, so such a pixel is bright in this exposure only.")}
  <h3>The chi-square sits on cosmic-ray hits that two reads cannot flag</h3>
  <ul class="plain">
    <li><strong>The three observations were read twice per pixel</strong> (RAPID, two groups, 21.5 s); all the others five times (BRIGHT1, 96.6 s). The exposure
    times an outside review quoted from the programme file are confirmed from the headers.</li>
    <li><strong>About {med([o['n_none'] for o in short_o]):.0f} bright pixels per short exposure have no light under them in the model, and they carry
    {100 * share['F277W']:.0f}% of the bright chi-square</strong> at F277W and {100 * share['F200W']:.0f}% at F200W. Deep exposures have none.</li>
    <li><strong>They are sharper than the optics allow:</strong> such a pixel is {sharp['F277W'][0]:.0f} times its neighbours at F277W, against {sharp['F277W'][1]:.1f} for a bright pixel of a star.</li>
    <li><strong>No detector pixel is hit twice:</strong> {n_none['F277W']} such pixels in {n_exp['F277W']} short exposures at F277W and {n_none['F200W']} in {n_exp['F200W']} at F200W, all at different
    places on the detector. They are events, not defects.</li>
    <li><strong>The pipeline flags a jump in {100 * jump[False]:.1f}% of the pixels of a deep exposure and in {100 * jump[True]:.2f}% of a short one.</strong> A jump needs three reads
    to be seen; the loader drops every flagged pixel, so deep exposures arrive clean and short ones do not.</li>
  </ul>
  {img("fig0a_stamps.png", "A short and a deep F277W exposure: data, model and residual; bright pixels absent from the model are circled in the short one",
       "A short exposure and a deep one, at F277W",
       "Top: observation 1, two groups. The circles mark bright pixels with no light under them in the model; they are isolated and not on stars. "
       "Bottom: observation 3, five groups: none. The white dots at the centres of its bright stars are cores that the pipeline flagged and the loader dropped.")}
  {fig("bright", "With those pixels set aside, the three observations fit like the others",
       "Reduced chi-square on the bright pixels where the model holds light, F277W",
       "On all bright pixels the same three observations stood at 1,371, 2,167 and 593.")}
  <h3>The stars themselves</h3>
  {table("The 40 brightest stars of each exposure, by filter and depth: medians over star measurements, with the 16% to 84% range in brackets",
         ["Filter", "exposures", "N", "core pixels kept", "core pixels flagged saturated", "fractional residual, core", "fractional residual, wing", "chi2/N, core", "chi2/N, wing"], star_body,
         "Core: the 3 × 3 pixels at the star's maximum; wing: 3 to 8 pixels from it. Fractional residual: sum of (data − model) over sum of (model − its level far from the star), on kept pixels.")}
  <ul class="plain">
    <li><strong>Short exposures are the only view of the brightest cores.</strong> For the brightest third of the stars, deep exposures keep
    {100 * third('F150W', 'core_valid_deep'):.0f}% of the core pixels at F150W and {100 * third('F277W', 'core_valid_deep'):.0f}% at F277W; short ones keep {100 * third('F150W', 'core_valid_short'):.0f}% and {100 * third('F277W', 'core_valid_short'):.0f}%.</li>
    <li><strong>And they fit:</strong> from F150W to F444W the core of a star in a short exposure is within 2.5% of the model (median).</li>
    <li><strong>F090W has short exposures only,</strong> and there the data are sharper than the model: {100 * f090['core_frac'][0]:+.0f}% in the core, {100 * f090['wing_frac'][0]:+.0f}% in the wing.
    This is the floor of check 0b seen in the data.</li>
  </ul>
  <p><strong>What it says about the target.</strong> Saturation and ramps are not what failed here. Two things did. The score: a
  bright class chosen on the data selects cosmic rays, so it has to be chosen on the model. And the distribution of the data: an
  exposure read twice carries hits that no pipeline can flag, not even from the raw reads, because one difference of two reads
  cannot tell a hit from light. Only the other exposures of the same sky can. So the rare-event term of the noise in (F7), and the
  surprise map, are needed before any field that mixes such exposures.</p>
  <p class="pending"><strong>Limits.</strong> Whole cuts were kept at two of six filters; the other four have the star stamps only. These are
  residuals of exposures the fit saw, with a loss that already caps outliers. The held-out scores of the LMC held the same
  hits: they are scored again in the next section.</p>
</section>"""

n_hits = med([o["n_none"] for o in short_o])
findings = "".join(f"<li><div class='body'>{v}</div></li>" for v in (
    f"<strong>0a. The three LMC observations fit like the others.</strong> They were read twice per pixel, so cosmic-ray hits cannot be flagged and stay in the "
    f"calibrated images. About {n_hits:.0f} such pixels per exposure carry {100 * share['F277W']:.0f}% of the chi-square of the bright class. Set aside, these "
    "observations score 17 to 23 on bright pixels at F277W, the others 29 to 39. It was not saturation. Scored again with the hits set apart, "
    f"the held-out LMC headline of the 12-hour control goes from {RS['tables']['all 20, as scored before']['control, 12 h']['value']:.2f} to "
    f"{RS['tables']['all 20, hits set apart']['control, 12 h']['value']:.2f}; differences between fits do not change.",
    "<strong>0b. A floor on sizes makes the kernel a deconvolution.</strong> On the star field the fitted kernel, convolved with the floor, gives back "
    "the official width within 5% in all six filters; alone it is a spike 9 mas wide at F090W. On the cluster field nothing pins the split between sky "
    "and kernel, and two seeds disagree. The floor itself (38 mas) is not what makes compact sources 0.10 arcsec wide.",
    f"<strong>0c. A star moves.</strong> One compact source drifts by {s1['speed']:.1f} mas a year against the model over the {span:.1f} years of HST exposures, and a "
    f"neighbour with it. They hold {100 * (s1['chi2_share'] + s2['chi2_share']):.0f}% of the residual of the bright sources in held-out HST exposures. It is not the "
    "kernel, and one filter alone shows it."))
sec_next = """<section id="next">
  <h2>What follows from the three</h2>
  <ul class="plain">
    <li><strong>The score.</strong> Choose brightness classes on the model, never on the data, and report the pixels the model holds no light under apart.</li>
    <li><strong>Rare events in the distribution of the data</strong> (F7), before any field with exposures of two reads.</li>
    <li><strong>Exact points and a stated convention for the common blur</strong> (section 2.10): with a floor, a kernel is not the instrument's kernel.</li>
    <li><strong>Motion as part of the place</strong> (F2), and a frame that the brightest sources do not drag, before any field whose exposures span years.</li>
    <li><strong>Not done:</strong> the flux of the brightest HST source; the width of the compact sources themselves; the headers of the cluster field's exposures.</li>
  </ul>
  <p>Nothing was fitted and nothing else is launched. Tests 1 to 7 of the order of work wait on a decision.</p>
</section>"""

# ============================================================================================ the LMC scored again
sec_r = ""
if RS:
    T = RS["tables"]
    fits = [m for m in RS["methods"] if m != "official mosaic"]
    cell = lambda v: f"{v['value']:.3f}" + (f" [{v['lo']:.2f}, {v['hi']:.2f}]" if v["lo"] is not None else "")
    order_t = ["all 20, as scored before", "all 20, hits set apart", "the read-twice ones, as scored before", "the read-twice ones, hits set apart", "the read-five-times ones"]
    names_t = {"all 20, as scored before": "all 20 held-out exposures, as scored before", "all 20, hits set apart": "all 20, hits set apart",
               "the read-twice ones, as scored before": "the 18 read twice, as scored before", "the read-twice ones, hits set apart": "the 18 read twice, hits set apart",
               "the read-five-times ones": "the 2 read five times (no interval: two exposures)"}
    head_body = [[names_t[k], f"{T[k]['n']:,}"] + [cell(T[k][m]) for m in RS["methods"]] for k in order_t]
    cls_names = {"<1": "under 1", "1-5": "1 to 5", "5-20": "5 to 20", "20-50": "20 to 50", "50-200": "50 to 200", ">200": "over 200", "headline >=5": "headline: 5 and above"}
    H = RS["hits_by_class"]
    cls_body = [[cls_names[c], f"{H[c]['n']:,}", str(H[c]["hits"]), f"{100 * H[c]['share']['control, 12 h']:.0f}%"]
                + [f"{RS['classes'][c]['before'][m]['value']:.2f} → {RS['classes'][c]['after'][m]['value']:.2f}" for m in ("control, 12 h", "4 latents + state, 12 h", "official mosaic")]
                for c in cls_names]
    rule_body = [[k.split("/")[0], k.split("/")[1], str(v["hits_headline"])] + [f"{v[m]['value']:.3f}" for m in RS["methods"]] for k, v in RS["rules"].items()]
    rows_c = []
    for m in fits:
        for k, col, tag in (("all 20, as scored before", "--c-ctx", "as scored before"), ("all 20, hits set apart", "--c1", "hits set apart")):
            v = T[k][m]
            rows_c.append({"label": f"{m}, {tag}", "value": round(v["value"], 3), "lo": round(v["lo"], 3), "hi": round(v["hi"], 3), "color": col, "note": f"{T[k]['n']:,} pixels"})
    charts["lmc"] = {"kind": "interval", "aria": "Held-out LMC headline score per fit, as scored before and with the cosmic-ray hits set apart",
                     "xTitle": "reduced chi-square on held-out exposures, protocol error, mosaic signal-to-noise 5 and above, with its 68% interval",
                     "families": [{"name": "as scored before", "color": "--c-ctx"}, {"name": "hits set apart", "color": "--c1"}], "rows": rows_c}
    hb, ha = T["all 20, as scored before"], T["all 20, hits set apart"]
    nh = H["headline >=5"]["hits"]
    pr = RS["paired"]["4 latents + state, 12 h"]
    sec_r = f"""<section id="lmc">
  <h2>The LMC scored again, with the hits set apart</h2>
  <p>Check 0a left one thing unchecked: whether the held-out scores of the LMC fits hold the same cosmic-ray hits. They do.</p>
  <div class="how">
    <p><strong>What was done.</strong> The same score as before (reduced chi-square with the protocol's error, on the pixels common to every
    method, classes by the official mosaic's signal-to-noise), read from the saved predictions. A pixel is set apart as a hit when
    the data stand more than 20 errors above their median and the official mosaic holds less than a tenth of that. The rule uses the
    data and the official mosaic only, so the same pixels are set apart for every fit.</p>
  </div>
  <ul class="plain">
    <li><strong>18 of the 20 held-out exposures of this field were read twice.</strong> The held-out score of the LMC was almost entirely a score on such exposures.</li>
    <li><strong>{nh} pixels of {hb['n']:,} in the headline class are hits</strong> ({100 * nh / hb['n']:.2f}%), and they held {100 * H['headline >=5']['share']['control, 12 h']:.0f}% of the chi-square of the 12-hour control.</li>
    <li><strong>The headline of the control goes from {hb['control, 12 h']['value']:.2f} to {ha['control, 12 h']['value']:.2f}</strong>, and blank sky (class under 1) from
    {RS['classes']['<1']['before']['control, 12 h']['value']:.2f} to {RS['classes']['<1']['after']['control, 12 h']['value']:.2f}.</li>
    <li><strong>Differences between fits do not change,</strong> since the same pixels leave every fit: latents + state minus control is
    {pr['value']:+.3f} [{pr['lo']:+.3f}, {pr['hi']:+.3f}], as before.</li>
  </ul>
  {fig("lmc", "Held-out LMC headline, per fit", "Reduced chi-square on the 20 held-out exposures, as scored before and with the hits set apart",
       f"The official mosaic goes from {hb['official mosaic']['value']:.2f} to {ha['official mosaic']['value']:.2f}; it is left off the chart to keep the scale.")}
  {table("Headline (official mosaic's signal-to-noise 5 and above): reduced chi-square with the protocol's error, common pixels, 68% interval from a bootstrap over dither groups",
         ["Held-out exposures", "pixels"] + RS["methods"], head_body)}
  {table("Per class of the official mosaic's signal-to-noise, all 20 exposures: pixels, hits, the share of the control's chi-square the hits held, and the reduced chi-square before → after",
         ["Class", "pixels", "hits", "share of the control's chi-square", "control, 12 h", "4 latents + state, 12 h", "official mosaic"], cls_body,
         "The bright classes barely move: there the misfit is the fit's own, at the cores of bright stars.")}
  {table("How much the headline depends on the rule: T is how far the data must stand above their median, in errors; F is the share of it the official mosaic must hold",
         ["T", "F", "hits in the headline class"] + RS["methods"], rule_body,
         "From T = 20 down the headline of the control moves by 0.03. At T = 50 many hits are still in.")}
  <p class="pending"><strong>Limits.</strong> The rule sets apart pixels where the official mosaic is far under the data, which favours that
  method a little. A hit on top of a star as bright as itself is not caught. Two exposures read five times are too few for an
  interval. The cluster field (SMACS) was not scored again: no exposure of its split is of this kind that I know of, and I did
  not check its headers.</p>
</section>"""

toc = [("summary", "Summary"), ("c0a", "0a. Three LMC observations"), ("lmc", "The LMC scored again"), ("c0b", "0b. The floor on sizes"), ("c0c", "0c. HST sources between seeds"), ("next", "What follows")]
page = f"""<title>One Sky Checks</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600&display=swap">
<style>
{open(os.path.join(HERE, "page.css")).read()}
</style>
<div class="page">
  <header class="top">
    <div class="eyebrow">One sky · checks 0a to 0c of the order of work · {time.strftime("%d %b %Y, %H:%M UTC", time.gmtime())}</div>
    <h1>Three checks on saved fits, with nothing fitted</h1>
    <p class="lede">Three questions from section 11.1 of the design document, put to fits and exposures that already exist. Each says
    what the next model must hold before any wide field.</p>
    <nav class="toc" aria-label="Sections">{''.join(f'<a href="#{i}">{t}</a>' for i, t in toc)}</nav>
  </header>
  <section id="summary">
    <h2>Summary</h2>
    <ol class="findings">{findings}</ol>
  </section>
  {sec_a}
  {sec_r}
  {sec_b}
  {sec_c}
  {sec_next}
  <footer>Read-only jobs on CANFAR: <code>check0a_os4_lmc_ctrl</code> and <code>check0b_fits</code>. Scripts: <code>check0a.py</code>,
  <code>check0b.py</code>, <code>check0c.py</code> in the harness diagnostics; analysis and this page in
  <code>notes/onesky_latent_sky/work/check0/</code>. Record: <code>onesky.md</code>, appendix A.13.</footer>
</div>
<script>window.REPORT = {json.dumps({"charts": charts})};</script>
<script>
{open(os.path.join(HERE, "page.js")).read()}
</script>
"""
open(OUT, "w").write(page)
print("written", OUT, len(page), "bytes; charts:", sorted(charts))
