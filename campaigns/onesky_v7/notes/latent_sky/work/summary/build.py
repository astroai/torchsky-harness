"""Build the morning report (one HTML page) from the score files written by collect.py.
    python build.py "status line shown under the title"
Text that depends on a result is written by a small function of the data, so a run that finishes later only needs collect.py + build.py.
"""
import html
import json
import os
import sys
import time

S = "/private/tmp/claude-502/-Users-fabbros-src-astroai-torchsky/6d0d5800-ed99-4132-ac31-f3c3496330ea/scratchpad"
C, OUT = S + "/canfar", S + "/summary"
J = json.load(open(OUT + "/jwst_all.json"))
F = json.load(open(OUT + "/jwst_F150W.json"))
HST = json.load(open(C + "/scores/cross_hst_base.json"))
HSTD = json.load(open(C + "/scores/cross_hst_direct.json"))
HSTK = json.load(open(C + "/scores/cross_hst_k.json")) if os.path.exists(C + "/scores/cross_hst_k.json") else None
HSTKS = json.load(open(C + "/scores/cross_hst_ks.json")) if os.path.exists(C + "/scores/cross_hst_ks.json") else None
NOTES = json.load(open(OUT + "/notes.json")) if os.path.exists(OUT + "/notes.json") else {}
if os.path.exists(OUT + "/os4_notes_auto.json"):  # sentences of the 12-hour fits, written from the score files by os4_notes.py
    NOTES["os4"] = {**json.load(open(OUT + "/os4_notes_auto.json")), **NOTES.get("os4", {})}
LMC = json.load(open(C + "/lmc/common_lmc4.json")) if os.path.exists(C + "/lmc/common_lmc4.json") else None
LMC_RESID = json.load(open(C + "/lmc/train_resid.json")) if os.path.exists(C + "/lmc/train_resid.json") else None
HEAD = "headline >=5"
CLS = ["1-5", "5-20", "20-50", "50-200", ">200"]
CLS_LAB = ["1–5", "5–20", "20–50", "50–200", "over 200"]


def has(m):
    return m in J["all"][HEAD]


def val(m, c=HEAD, src=J):
    r = src["all"].get(c, {}).get(m)
    return None if r is None else r["value"]


def ci(m, c=HEAD, src=J):
    r = src["all"].get(c, {}).get(m)
    return (None, None) if r is None else (r["lo"], r["hi"])


def diff(m, ref="pipeline", c=HEAD):
    r = J["all"].get(c, {}).get(f"{m}-{ref}")
    return None if r is None else (r["value"], r["lo"], r["hi"])


def f2(v):
    return "–" if v is None else (f"{v:.0f}" if abs(v) >= 100 else f"{v:.1f}" if abs(v) >= 10 else f"{v:.2f}")


def f3(v):
    return "–" if v is None else f"{v:.3f}"


def series(m, name, color, short=None, src=J, classes=CLS):
    s = {"name": name, "short": short or name, "color": color, "values": [val(m, c, src) for c in classes]}
    s["lo"] = [ci(m, c, src)[0] for c in classes]
    s["hi"] = [ci(m, c, src)[1] for c in classes]
    return s


charts = {}
X_TITLE = "Brightness class: signal-to-noise of the pixel in the official mosaic"
Y_NOTE = "Held-out score, χ²/N; 1 is ideal. Logarithmic scale."

# ---- 1. the fits on JWST alone
s1 = [series("pipeline", "Official pipeline mosaic", "--c-ctx", "Pipeline"), series("base0", "Our baseline, 200 min", "--c1", "Baseline, 200 min"),
      series("direct0_400", "Our new renderer, 400 min", "--c3", "New renderer, 400 min")]
charts["fits"] = {"kind": "line", "log": True, "x": CLS_LAB, "xTitle": X_TITLE, "series": s1, "refs": [{"y": 1.0, "label": "ideal"}],
                  "aria": "Held-out score by brightness class for the official pipeline and two of our fits"}

# ---- 1b. the second field (LMC), scored on common pixels
LMC_ROWS = [("pipeline", "Official pipeline mosaic", "--c-ctx"), ("prototype", "Harness prototype", None), ("renderer", "Our new renderer, generic start", "--c1"),
            ("renderer_kernel_start", "Our new renderer, official kernel start", "--c3")]
LMC_SHORT = {"pipeline": "Pipeline", "renderer": "Generic start", "renderer_kernel_start": "Official start"}
if LMC:
    charts["lmc"] = {"kind": "line", "log": True, "x": CLS_LAB, "xTitle": X_TITLE, "refs": [{"y": 1.0, "label": "ideal"}],
                     "series": [series(m, lab, col, LMC_SHORT[m], src=LMC) for m, lab, col in LMC_ROWS if col],
                     "aria": "Held-out score by brightness class on the LMC field for the official pipeline and two of our fits"}

# ---- 2. headline of every run
ROWS = [("pipeline", "Official pipeline mosaic", "--c-ctx", ""), ("proto0", "Prototype, seed 0", "--c-ctx", "The harness prototype the library was moved from"),
        ("proto1", "Prototype, seed 1", "--c-ctx", ""),
        ("base0", "Baseline, 200 min, seed 0", "--c1", ""), ("base1", "Baseline, 200 min, seed 1", "--c1", ""), ("base0_400", "Baseline, 400 min, seed 0", "--c1", ""),
        ("ks_base0", "Baseline, official kernel start, seed 0", "--c1", "Kernel started from the official point-spread function"),
        ("ks_base1", "Baseline, official kernel start, seed 1", "--c1", ""),
        ("direct0", "New renderer, 200 min, seed 0", "--c3", ""), ("direct1", "New renderer, 200 min, seed 1", "--c3", ""),
        ("dfloor02", "New renderer, item floor halved", "--c3", "200 minutes, seed 0"), ("direct0_400", "New renderer, 400 min, seed 0", "--c3", ""),
        ("ks_direct0", "New renderer, official kernel start, seed 0", "--c3", "200 minutes"),
        ("ks_direct1", "New renderer, official kernel start, seed 1", "--c3", "200 minutes"),
        ("ks_direct2", "New renderer, official kernel start, seed 2", "--c3", "200 minutes"),
        ("ks_direct0_400", "New renderer, official start, 400 min", "--c3", ""),
        ("ks_aff", "New renderer, official start, position matrix held", "--c3", "200 minutes, seed 0; the per-exposure matrix held within 0.5 mas at 10 arcsec"),
        ("ssf200", "Survey Fusion, 200 min", "--c2", "Background = median of each cut (my first adaptation, unfair to it on faint pixels)"),
        ("ssf4_200", "Survey Fusion, 200 min, fitted background", "--c2", "One background constant per exposure fitted with the field"),
        ("ssf11", "Survey Fusion, 11 passes as published", "--c2", "Median background"),
        ("joint_base", "Joint with HST, baseline", "--c1", "JWST and HST fitted together; scored on JWST"),
        ("joint_k24", "Joint with HST, baseline, 24 bumps", "--c1", "24 spectral bumps per item instead of 12"),
        ("joint_k36", "Joint with HST, baseline, 36 bumps", "--c1", "36 spectral bumps per item instead of 12"),
        ("joint_direct", "Joint with HST, new renderer", "--c3", ""),
        ("joint_direct_ks", "Joint with HST, new renderer, official start", "--c3", "")]
rows = []
for m, lab, col, note in ROWS:
    if has(m):
        lo, hi = ci(m)
        rows.append({"label": lab, "value": val(m), "lo": lo, "hi": hi, "color": col, "note": note})
charts["headline"] = {"kind": "interval", "rows": rows, "xTitle": "Headline score: χ²/N over pixels at signal-to-noise 5 and above; lower is better",
                      "refs": [{"x": val("pipeline")}],
                      "families": [{"name": "Reference", "color": "--c-ctx"}, {"name": "Ours, baseline renderer", "color": "--c1"},
                                   {"name": "Ours, new renderer", "color": "--c3"}, {"name": "Survey Fusion (competing method)", "color": "--c2"}],
                      "aria": "Headline held-out score with 68% interval for every fit"}

# ---- 3. against the competing method
ssf_key = "ssf4_200" if has("ssf4_200") else "ssf200"
ssf_name = "Survey Fusion, 200 min" + (", fitted background" if ssf_key == "ssf4_200" else "")
best = min([m for m in ("direct0_400", "base0_400", "ks_direct0_400", "ks_base0", "ks_base1", "ks_direct0", "ks_direct1", "ks_direct2", "base0") if has(m)], key=val)
BEST_NAME = dict(ROWS_ := [(m, lab) for m, lab, _, _ in ROWS])[best]
s3 = [series("pipeline", "Official pipeline mosaic", "--c-ctx", "Pipeline"), series(best, "Ours, best so far: " + BEST_NAME.lower(), "--c1", "Ours, best so far"),
      series(ssf_key, ssf_name, "--c2", "Survey Fusion")]
charts["versus"] = {"kind": "line", "log": True, "x": CLS_LAB, "xTitle": X_TITLE, "series": s3, "refs": [{"y": 1.0, "label": "ideal"}],
                    "aria": "Held-out score by brightness class: ours against the competing method"}

# ---- 4. kernel start (only when a run is in)
ks_pairs = [(a, b) for a, b in (("base0", "ks_base0"), ("direct0", "ks_direct0"), ("direct0_400", "ks_direct0_400")) if has(b)]
if ks_pairs:
    a, b = ("direct0", "ks_direct0") if ("direct0", "ks_direct0") in ks_pairs else ks_pairs[0]
    charts["kernel"] = {"kind": "line", "log": True, "x": CLS_LAB, "xTitle": X_TITLE, "refs": [{"y": 1.0, "label": "ideal"}],
                        "series": [series(a, "Generic round start (new renderer, 200 min, seed 0)", "--c-ctx", "Generic start"),
                                   series(b, "Official point-spread function as start (same fit otherwise)", "--c1", "Official start"),
                                   series(ssf_key, ssf_name + " (given the official function)", "--c2", "Survey Fusion")],
                        "aria": "Held-out score by brightness class with and without the official kernel start"}

# ---- 5. held-out HST
HC, HL = ["<1", "1-5", "5-20", "20-50", "50-200"], ["below 1", "1–5", "5–20", "20–50", "50–200"]
charts["hst"] = {"kind": "line", "log": True, "x": HL, "xTitle": "Brightness class: signal-to-noise of the pixel as HST's own fit predicts it",
                 "refs": [{"y": 1.0, "label": "ideal"}],
                 "series": [series("HST alone", "Sky fitted from HST alone", "--c1", "HST alone", HST, HC), series("joint", "Sky fitted from HST and JWST together", "--c3", "Joint", HST, HC),
                            series("JWST sky", "Sky from JWST, only HST's response fitted", "--c2", "JWST sky", HST, HC)],
                 "aria": "Held-out HST score by brightness class for three ways of making the sky"}

# ---- 6. held-out JWST F150W, including the HST sky
charts["f150"] = {"kind": "line", "log": True, "x": CLS_LAB[:4], "xTitle": X_TITLE + " (F150W only)", "refs": [{"y": 1.0, "label": "ideal"}],
                  "series": [series("pipeline", "Official pipeline mosaic", "--c-ctx", "Pipeline", F, CLS[:4]), series("base0", "Sky fitted from JWST alone", "--c1", "JWST alone", F, CLS[:4]),
                             series("joint_base", "Sky fitted from HST and JWST together", "--c3", "Joint", F, CLS[:4]),
                             series("h2jk_base", "Sky from HST, only JWST's response fitted", "--c2", "HST sky", F, CLS[:4])],
                  "aria": "Held-out JWST F150W score by brightness class, including a sky made from HST alone"}

# ---- 7. few latents (protocol table of the baseline fit: differences matter, not levels)
def prot(name, c):
    d = json.load(open(f"{C}/scores/{name}.json"))
    by = {b["snr_ref"]: b for b in d["levels"]["field"]["all"]["without_offset"]["bins"]}
    return by[c]["chi2_per_pixel"] if c in by else None


LAT_D = [1, 2, 3, 4, 6]
lat = {}
for fit_name in ("lat_base_s0", "lat_direct_s0"):
    lat[fit_name] = {"none": {c: prot(fit_name, c) for c in ("5-20", "20-50")}}
    for kind, ds in (("pca", [1, 2, 3, 4, 6]), ("ae", [1, 2, 3, 4]), ("aeshape", [2, 3, 4])):
        lat[fit_name][kind] = {c: [prot(f"{fit_name}_{kind}{d}", c) if d in ds else None for d in LAT_D] for c in ("5-20", "20-50")}
L = lat["lat_base_s0"]
charts["latents"] = {"kind": "line", "log": False, "x": [str(d) for d in LAT_D], "xPrefix": "latents per item: ", "xTitle": "Number of latents that replace an item's 12 spectral coefficients",
                     "refs": [{"y": L["none"]["20-50"], "label": "uncompressed"}],
                     "series": [{"name": "Principal directions (linear)", "short": "Linear", "color": "--c2", "values": L["pca"]["20-50"]},
                                {"name": "Learned bottleneck (non-linear)", "short": "Learned", "color": "--c1", "values": L["ae"]["20-50"]},
                                {"name": "Learned, widths in the same latents", "short": "Learned + widths", "color": "--c3", "values": L["aeshape"]["20-50"]}],
                     "aria": "Held-out score at signal-to-noise 20 to 50 against the number of latents per item"}

# ---- 8. a filter never seen in training (protocol table, which includes the pixels the loader masked)
def prot_bins(name):
    d = json.load(open(f"{C}/scores/{name}.json"))
    w = d["levels"]["field"]["all"]["without_offset"]
    h = w["headline_chi2_snr_ref_ge5"]
    return {b["snr_ref"]: b["chi2_per_pixel"] for b in w["bins"]}, h.get("chi2_per_pixel", h.get("value"))


F2 = {k: prot_bins(n) for k, n in (("base", "lib_base_noF200W"), ("direct", "lib_direct_noF200W"), ("ks", "ks_direct_noF200W"), ("ssf", "ssf4_200m_noF200W")) if os.path.exists(f"{C}/scores/{n}.json")}
if "ssf" in F2:
    charts["f200"] = {"kind": "line", "log": True, "x": CLS_LAB[:4], "xTitle": X_TITLE + " (F200W, never fitted)", "refs": [{"y": 1.0, "label": "ideal"}],
                      "series": [{"name": "Ours, generic kernel start", "short": "Ours, generic", "color": "--c3", "values": [F2["direct"][0].get(c) for c in CLS[:4]]},
                                 {"name": "Ours, official kernel start", "short": "Ours, official", "color": "--c1", "values": [F2[("ks" if "ks" in F2 else "base")][0].get(c) for c in CLS[:4]]},
                                 {"name": "Survey Fusion, fitted background", "short": "Survey Fusion", "color": "--c2", "values": [F2["ssf"][0].get(c) for c in CLS[:4]]}],
                      "aria": "Held-out score by brightness class for a filter that was never fitted"}

# ---- per-filter table
BANDS = ["F090W", "F150W", "F200W", "F277W", "F356W", "F444W"]
tab_rows = [(m, lab) for m, lab, _, _ in ROWS if has(m) and not m.startswith("joint")]
best_band = {b: min(J["bands"][b][m]["value"] for m, _ in tab_rows) for b in BANDS}
band_table = "<div class='wide-table'><table><thead><tr><th>Fit</th>" + "".join(f"<th>{b}</th>" for b in BANDS) + "</tr></thead><tbody>"
for m, lab in tab_rows:
    band_table += f"<tr><th>{html.escape(lab)}</th>" + "".join(
        f"<td class='{'best' if J['bands'][b][m]['value'] == best_band[b] else ''}'>{J['bands'][b][m]['value']:.2f}</td>" for b in BANDS) + "</tr>"
band_table += "</tbody></table></div>"

# ---------------------------------------------------------------------------------------------------- text
def fig(cid, title, sub, caption):
    if cid not in charts:
        return ""
    return (f"<figure data-chart='{cid}'><h3>{title}</h3><p class='sub'>{sub}</p><figcaption>{caption}</figcaption></figure>")


d_base0 = diff("base0")
d_400 = diff("direct0_400")
n_common = J["headline_pixels_common"]

# findings, most important first; numbers come from the score files
KS = [m for m in ("ks_direct0", "ks_direct1", "ks_direct2") if has(m)]
ks_vals = " and ".join(f3(val(m)) for m in KS) if len(KS) > 1 else f3(val(KS[0])) if KS else ""
k0 = KS[0] if KS else None
findings = []
if k0:
    lo, hi = ci(k0)
    findings.append(
        f"<span class='tag for'>for us</span><strong>Started from the official point-spread function, our new renderer is the best fit of all.</strong> "
        f"Headline {f3(val(k0))} [{f2(lo)}, {f2(hi)}] in 200 minutes" + (f" (seeds: {ks_vals})" if len(KS) > 1 else " (one seed so far; two more are running)") +
        f", against {f3(val('direct0'))} for the same fit with the generic start, {f3(val('direct0_400'))} for our previous best and {f3(val(ssf_key))} for the competing method. "
        f"On bright pixels it goes from {f2(val('direct0', '50-200'))} to {f2(val(k0, '50-200'))} at signal-to-noise 50–200. "
        + (f"Given 400 minutes it reaches {f3(val('ks_direct0_400'))}, with every filter between 1.03 and 1.18. " if has("ks_direct0_400") else "") +
        "The kernel is free after the start, and it stayed near "
        "the official shape (correlation of the diffraction pattern 0.61 to 0.94; without the start our fits never find it, 0.0 to 0.5).")
    findings.append(
        f"<span class='tag'>mixed</span><strong>Against the competing method at equal time, we now lead except on the very brightest pixels.</strong> "
        f"Ours / Survey Fusion: 5–20: {f2(val(k0, '5-20'))} / {f2(val(ssf_key, '5-20'))}; 20–50: {f2(val(k0, '20-50'))} / {f2(val(ssf_key, '20-50'))}; "
        f"50–200: {f2(val(k0, '50-200'))} / {f2(val(ssf_key, '50-200'))}; above 200: {f2(val(k0, '>200'))} / {f2(val(ssf_key, '>200'))}. "
        "It still adds components on bright cores and we do not. Its score here includes a background constant per exposure that I added for it; without it, it scored 2.73.")
else:
    findings.append(f"<span class='tag against'>against us</span><strong>The competing method beats us in the headline, through the bright pixels.</strong> {f3(val(ssf_key))} against {f3(val(best))}.")
if LMC:
    _l = lambda m, c=HEAD: val(m, c, LMC)
    findings.append(
        "<span class='tag for'>for us</span><strong>The result holds on a second field, a crowded star field in the Large Magellanic Cloud.</strong> "
        f"Headline on the same pixels: official pipeline {f2(_l('pipeline'))}, our new renderer {f2(_l('renderer'))}, and {f2(_l('renderer_kernel_start'))} with the "
        f"official kernel start; at signal-to-noise 50–200: {f2(_l('pipeline', '50-200'))}, {f2(_l('renderer', '50-200'))} and {f2(_l('renderer_kernel_start', '50-200'))}. "
        "We are below the pipeline in every brightness class and every filter. But no method is near 1 on this field, 15% of the headline pixels are saturated and "
        "left out, and our noise term sits at its upper bound: we model bright stars to 14 to 20%, no better. One seed. "
        "Details in the section on the second field.")
if "ssf" in F2:
    findings.append(
        f"<span class='tag for'>for us</span><strong>A filter never seen in training: we predict it eleven times better.</strong> With every F200W exposure left out, our "
        f"headline on F200W is {f2(F2['direct'][1])} (new renderer) and {f2(F2['base'][1])} (baseline)" + (f", and {f2(F2['ks'][1])} with the official kernel start" if "ks" in F2 else "") +
        f"; Survey Fusion's is {f2(F2['ssf'][1])}. Its own paper reports 28 to 603 for this test. The kernel start changes little here, so what limits an unseen filter is the spectrum, not the kernel. "
        "It fits what it has seen closely and generalises in wavelength far worse.")
findings.append(
    f"<span class='tag for'>for us</span><strong>The library reproduces the prototype and beats the official pipeline on faint pixels.</strong> "
    f"Below signal-to-noise 50 every one of our fits agrees with every other and is 0.08 to 0.12 below the pipeline, with intervals that exclude zero. "
    f"Headline with the generic start: baseline {f3(val('base0'))} and {f3(val('base1'))} (two seeds), pipeline {f3(val('pipeline'))}.")
if has("ks_base0") and has("ks_base1"):
    findings.append(
        f"<span class='tag against'>caution</span><strong>With the old renderer the official start helps one seed and hurts the other.</strong> "
        f"{f3(val('base1'))} → {f3(val('ks_base1'))} and {f3(val('base0'))} → {f3(val('ks_base0'))}. The fit that got worse lost the official shape (correlation 0.0 to 0.4); in it the rule that keeps the kernel from being sharper "
        "than the sky grid widened the kernel by up to 2.3, which I take to be the cause, from this one case. The new renderer has no such rule.")
if has("base0_400"):
    findings.append(
        f"<span class='tag'>not separated</span><strong>New renderer against old at equal time, generic start.</strong> At 400 minutes each: {f3(val('direct0_400'))} against "
        f"{f3(val('base0_400'))}. The difference is smaller than the spread between two seeds (0.13), so on its own it is not a finding; the official start is what separates them.")
kj = (f" More spectral bumps did not help: with 24 and 36 bumps instead of 12 the joint fit scores {f2(val('joint24', HEAD, HSTK))} and {f2(val('joint36', HEAD, HSTK))} on HST "
      f"(12 bumps: {f2(val('joint', HEAD, HSTK))}) and {f3(val('joint_k24'))} and {f3(val('joint_k36'))} on JWST ({f3(val('joint_base'))}). So the cause I suspected, a spectrum too stiff "
      "between filters, is not supported as tested.") if HSTK and has("joint_k24") else ""
if has("joint_direct_ks") and HSTKS:
    kj += (f" The official kernel start for NIRCam did not help the joint fit either: {f3(val('joint_direct'))} → {f3(val('joint_direct_ks'))} on JWST and "
           f"{f2(val('joint', HEAD, HSTKS))} → {f2(val('joint ks', HEAD, HSTKS))} on HST. Starting HST's kernel from its published images as well recovers part of it "
           f"(JWST {f3(val('joint_direct_ks2')) if has('joint_direct_ks2') else '1.58'}, HST 8.5), and so does doubling the time (baseline renderer, JWST 1.94 → 1.69, HST 8.0 → 7.5). "
           "Neither closes the gap. HST alone fits its own bright pixels badly with or without the start (reduced chi-square about 90 to 100 at signal-to-noise 50–200), "
           "and in a joint fit that error enters the shared sky. Why HST's bright pixels are so badly fitted is the open question.")
findings.append(
    "<span class='tag against'>against us</span><strong>Two instruments together do worse than each alone.</strong> The joint JWST and HST fit predicts held-out HST worse than "
    f"HST alone ({f2(val('joint', HEAD, HST))} against {f2(val('HST alone', HEAD, HST))}) and held-out JWST worse than JWST alone ({f3(val('joint_base'))} against "
    f"{f3(val('base0'))}). A sky from JWST predicts HST ten times worse than HST's own." + kj)
findings.append(
    "<span class='tag against'>against us</span><strong>A sky fitted from HST alone holds nothing usable below HST's resolution.</strong> Even with the registration "
    f"given, it predicts JWST at F150W with {f2(val('h2jk_base', HEAD, F))} against {f2(val('base0', HEAD, F))} for JWST's own fit, and the kernel the JWST data choose on it is as "
    "wide as HST's (81 mas against 25 to 36). The fit places sharp items anyway and does not say that it does not know.")
findings.append(
    f"<span class='tag'>first look</span><strong>An item's spectrum compresses to a few learned latents at small cost on faint pixels.</strong> Four learned latents instead "
    f"of twelve coefficients cost 0.03 at signal-to-noise 5 to 20 and {L['ae']['20-50'][3] - L['none']['20-50']:.2f} at 20 to 50; one learned latent does as well as three "
    "linear ones. This is a pessimistic bound: nothing was refitted.")

# ---- the owner's questions of 23 Nov, each with what the model does today and what was measured
import base64
DIAG = json.load(open(OUT + "/diag.json")) if os.path.exists(OUT + "/diag.json") else None
SHIFT = json.load(open(OUT + "/diag_shift.json")) if os.path.exists(OUT + "/diag_shift.json") else None


def img(name, alt, caption):
    path = f"{OUT}/{name}"
    if not os.path.exists(path):
        return ""
    b64 = base64.b64encode(open(path, "rb").read()).decode()
    return f"<figure class='image'><img src='data:image/png;base64,{b64}' alt='{html.escape(alt)}'><figcaption>{caption}</figcaption></figure>"


questions = ""
if DIAG:
    DM = [("pipeline", "Official pipeline"), ("direct0", "Ours, generic start"), ("ks_direct0", "Ours, official kernel start"), ("ssf4_200", "Survey Fusion")]
    DM = [(k, n) for k, n in DM if k in DIAG["classes"]["5-20"]]
    def metric_table(key, fmt_):
        t = "<div class='wide-table'><table><thead><tr><th>Brightness class</th><th>Pixels</th>" + "".join(f"<th>{n}</th>" for _, n in DM) + "</tr></thead><tbody>"
        for c, lab in zip(CLS, CLS_LAB):
            r = DIAG["classes"][c]
            t += f"<tr><th>{lab}</th><td>{r['n']:,}</td>" + "".join(f"<td>{fmt_(r[k][key])}</td>" for k, _ in DM) + "</tr>"
        return t + "</tbody></table></div>"

    t1 = ("<p class='sub'><strong>Metric: reduced chi-square, χ²/N</strong> = mean of the squared pulls, pull = (data − prediction) / noise. Expected value 1.</p>"
          + metric_table("chi2", lambda v: f"{v:.2f}")
          + "<p class='sub'><strong>Metric: NMAD of the pulls</strong> = normalised median absolute deviation, 1.4826 × median(|pull − median(pull)|). "
            "It estimates the standard deviation of the bulk and ignores the tails. Expected value 1.</p>"
          + metric_table("pull_width", lambda v: f"{v:.3f}")
          + "<p class='sub'><strong>Metric: outlier fraction</strong> = share of pixels with |pull| &gt; 5. Expected value 5.7 × 10⁻⁷ for a Gaussian.</p>"
          + metric_table("tail5", lambda v: f"{100 * v:.2f}%"))
    FM = [("pipeline", "Official pipeline"), ("base0", "Ours, baseline"), ("ks_direct0_400", "Ours, official start, 400 min"), ("ssf4_200", "Survey Fusion")]
    FM = [(k, n) for k, n in FM if k in DIAG["flux"][BANDS[0]]]
    t2 = "<div class='wide-table'><table><thead><tr><th>Method</th>" + "".join(f"<th>{b}</th>" for b in BANDS) + "</tr></thead><tbody>"
    for k, n in FM:
        t2 += f"<tr><th>{n}</th>" + "".join(f"<td>{DIAG['flux'][b][k]:.3f}</td>" for b in BANDS) + "</tr>"
    t2 += "</tbody></table></div>"
    sx = DIAG["sigma"]
    questions = f"""
<section id="questions">
  <h2>Your questions of this morning, each with what was measured</h2>
  <p>Every table below names its metric. Where I only read the code or have not looked, it says so.</p>

  <h3>1. Is χ²/N even expected to be 1 on bright pixels?</h3>
  <p>With this noise, yes: the protocol's noise already contains the Poisson noise of the source (its median is {sx['sigma_over_blank_sky_sigma[50-200]']:.1f} times the
  blank-sky value at signal-to-noise 50–200 and {sx['sigma_over_blank_sky_sigma[>200]']:.1f} times above 200). But χ²/N on bright pixels turns out to be a statistic of the tails, not of the bulk.</p>
  <p class="sub">Three metrics, one table each. Held-out JWST exposures of SMACS, common pixels, protocol noise.</p>
  {t1}
  <ul class="plain">
    <li>Up to signal-to-noise 200 the bulk of our residuals is at the noise: NMAD of the pulls 1.00 to 1.09. The χ²/N of 2 to 7 there is made by 0.5% to 1.2% of the pixels.</li>
    <li>Above 200 the bulk itself is off: NMAD 1.8, and an outlier fraction of 6% to 10%. That is real mis-modelling of the brightest cores, for every method.</li>
    <li>On faint pixels the NMAD is 0.96 to 0.98, so the protocol's noise is about 3% too large there.</li>
  </ul>
  {img("diag_pulls.png", "Histograms of the pulls in four brightness classes for four methods against a unit Gaussian",
       "Metric: distribution of the pulls, (data − prediction) / noise, on a logarithmic scale, against a unit Gaussian (dotted). Grey: pipeline. Green: ours, generic start. Blue: ours, official kernel start. Orange: Survey Fusion.")}

  <h3>2. Residual images</h3>
  {img("diag_residual_maps.png", "Residual maps of three held-out exposures for four methods",
       "Metric: residual / noise, (data − prediction) / noise, colour scale ±6. One held-out exposure in each of F090W, F200W and F444W; white is masked or outside the detector.")}
  {img("diag_stamps.png", "Residual stamps around the brightest source of three held-out exposures",
       "Metric: residual as a fraction of the source's peak, colour scale ±5%. 41 × 41 pixels around the brightest scored source of each exposure. Note the pairs of red and blue lobes: a position offset, not a wrong width.")}

  <h3>3. Geometry: are the bad cores position errors?</h3>
  <p><strong>Today</strong> (from the code): the header solution plus six numbers per exposure (a shift and a 2 × 2 matrix). No distortion field, no proper motions, no term in wavelength.</p>
  <p class="sub"><strong>Metric:</strong> the shift of the prediction that best explains data − prediction on pixels at signal-to-noise 20 and above, per held-out exposure, in milliarcseconds (a short-wavelength pixel is 31).</p>
  {{SHIFT_TABLE}}
  <ul class="plain">
    <li>The exposure as a whole is registered well: 1.2 to 1.5 mas. Removing that shift changes χ²/N by 2%.</li>
    <li>But inside one exposure our offset varies by 2.4 mas between the four quarters of the cut, against 0.5 mas for Survey Fusion, which uses the header solution untouched. Our fitted matrices have an rms of 2 × 10⁻⁴, which is 2 mas at 10 arcseconds. I inferred that our own matrix adds position noise and tested it with a fit that holds the matrix within 0.5 mas: the scatter between quarters fell only from 2.5 to 1.8 mas and the score did not move (reduced chi-square 1.134 against 1.138). So the matrix is a small part of it; most of the position scatter comes from somewhere else, which I have not found.</li>
    <li>Proper motions and residual distortion between HST's epochs (2017 to 2026) and JWST's: not modelled and not examined. The LMC field has two epochs (2022 and later); proper motions were not examined there either.</li>
  </ul>

  <h3>4. Flux conservation</h3>
  <p>You are right that nothing is resampled, so no flux is lost in an interpolation. Flux can still be put in the wrong place (sky, background, kernel wings), so I measured it.</p>
  <p class="sub"><strong>Metric:</strong> flux ratio on sources, Σ(prediction − its sky level) / Σ(data − its sky level) over pixels at signal-to-noise 20 and above, the sky level being the median of the faintest fifth of each exposure. 1 is exact.</p>
  {t2}
  <p>Our best fit is within 0.7% in every filter. The pipeline's mosaic over-predicts by 2% in three filters.</p>

  <h3>5. The other suspects</h3>
  <ul class="plain">
    <li><strong>Point-spread function not resolved finely enough.</strong> Confirmed as the main cause on JWST: giving our kernel the official function as a start removed most of the bright-pixel loss. HST's published function as a start helps the joint fit on JWST (1.75 → 1.58) but not HST's own bright pixels, which stay unexplained. <em>Fields:</em> only SMACS so far. The LMC field (crowded stars) has no valid result yet: three attempts failed, the last because 70 of its 220 exposures sit farther from the reference visit than the 1.5 arcsec the registration searched (the 2022 commissioning visits are 1.84 arcsec off). The fourth attempt, with a 3 arcsec search, is running. COSMOS is not started.</li>
    <li><strong>Are Gaussians and spectral bumps the right structure?</strong> For: we predict an unseen filter eleven times better than the competing method, and flux is conserved. Against: above signal-to-noise 200 the competing method, which adds components where the residual is, is still twice better; and the joint-fit loss is unexplained.</li>
    <li><strong>Background degeneracy.</strong> Not at the 1% level on sources (table above). Not examined: diffuse cluster light against the per-exposure background, which the model separates by a convention only.</li>
    <li><strong>Spatial variation of the instrument.</strong> Kernel and throughput: none across the detector (from the code; those terms were removed when everything was tested on 20-arcsecond boxes). Background: a quadratic surface per exposure, plus row and column stripes for NIRCam. A full detector is needed to test this.</li>
    <li><strong>Overfitting.</strong> Every score is on exposures never fitted. Not examined: the gap between fitted and held-out exposures per class, and a half-split test. The only regularisation is on per-exposure terms; the number of items is fixed at 60,000.</li>
    <li><strong>HST against JWST treatment</strong> (from the code). Same forward model and same form of noise (pipeline error × a learned factor per detector and filter, plus a learned floor proportional to the signal). Per instrument: which flagged pixels are dropped; HST counts converted to surface brightness with one factor from the header; HST starts from its guide-star astrometry (hence visits 0.65 arcseconds apart, handled by registration); stripes for NIRCam only. Not handled and possibly needed for WFC3/IR: persistence, the time-variable helium background, and its error arrays, which I measured to be 10% to 25% too large.</li>
    <li><strong>Non-linearities</strong> (charge-transfer losses, brighter-fatter, saturation). None modelled, in any instrument; the pipelines' corrections are trusted and saturated-flagged pixels are dropped.</li>
    <li><strong>Time drifts.</strong> Not modelled. Each exposure has its own gain, kernel code, position terms and background; the sky is static.</li>
  </ul>
</section>"""
    if SHIFT:
        import numpy as np
        PIXM = {"F090W": 31.0, "F150W": 31.0, "F200W": 31.0, "F277W": 63.0, "F356W": 63.0, "F444W": 63.0}
        st = "<div class='wide-table'><table><thead><tr><th>Method</th><th>Whole exposure, median</th><th>Whole exposure, largest</th><th>Scatter between quarters, median</th><th>χ²/N there, before → after removing the shift</th></tr></thead><tbody>"
        for k, n in (("pipeline", "Official pipeline"), ("direct0", "Ours, generic start"), ("ks_direct0", "Ours, official kernel start"), ("ks_direct0_400", "Ours, official start, 400 min"), ("ks_aff", "Ours, official start, matrix held within 0.5 mas"), ("ssf4_200", "Survey Fusion")):
            rows_ = SHIFT.get(k)
            if not rows_:
                continue
            sh = np.array([np.array(r["shift"]) * PIXM[r["band"]] for r in rows_]); mag = np.hypot(sh[:, 0], sh[:, 1])
            qs = np.array([np.hypot(*(np.array(r["quad_scatter"]) * PIXM[r["band"]])) for r in rows_ if r["quad_scatter"]])
            nn = np.array([r["n"] for r in rows_]); cb = np.array([r["chi_before"] for r in rows_]); ca = np.array([r["chi_after"] for r in rows_])
            st += f"<tr><th>{n}</th><td>{np.median(mag):.1f} mas</td><td>{mag.max():.1f} mas</td><td>{np.median(qs):.1f} mas</td><td>{(cb * nn).sum() / nn.sum():.2f} → {(ca * nn).sum() / nn.sum():.2f}</td></tr>"
        st += "</tbody></table></div>"
        questions = questions.replace("{SHIFT_TABLE}", st)
    else:
        questions = questions.replace("{SHIFT_TABLE}", "")

INV = json.load(open(OUT + "/diag_invented.json")) if os.path.exists(OUT + "/diag_invented.json") else {}
inv_table = ""
if INV:
    inv_table = ("<div class='wide-table'><table><thead><tr><th>Pair of fits compared</th><th>Unreproduced fraction, no blur</th><th>Unreproduced fraction, 160 mas blur</th>"
                 "<th>Unmatched-peak fraction, peaks above 5σ</th><th>above 10σ</th><th>Unmatched flux fraction</th></tr></thead><tbody>")
    for lab, r in INV.items():
        bs = r["bands"]
        rng = lambda v, f: f"{f(min(v))} to {f(max(v))}"
        inv_table += (f"<tr><th>{html.escape(lab[0].upper() + lab[1:])}</th><td>{rng([r['U'][b][0] for b in bs], lambda x: f'{100 * x:.1f}%')}</td>"
                      f"<td>{rng([r['U'][b][4] for b in bs], lambda x: f'{100 * x:.1f}%')}</td><td>{rng([r['F'][b]['5'] for b in bs], lambda x: f'{100 * x:.1f}%')}</td>"
                      f"<td>{rng([r['F'][b]['10'] for b in bs], lambda x: f'{100 * x:.1f}%')}</td><td>{rng([r['unmatched_flux'][b] for b in bs], lambda x: f'{100 * x:.2f}%')}</td></tr>")
    inv_table += "</tbody></table></div>"

REVIEW = """
<section id="review">
  <h2>The formulation against the code: your suspicion is right</h2>
  <p>The general formulation is still the one in <code>onesky.md</code>, section 2: a sky measure, and an instrument operator whose every part (geometry, kernel,
  throughput, background, noise) is a learned field of position on the detector, wavelength and time, each entering as <em>base + learned scale × field</em>.
  The code I have been fitting is a restriction of it. On 18 November most of those fields were removed after tests on 20-arcsecond boxes of one field, and since
  then I worked inside that restricted model (renderer, kernel start, comparisons) instead of re-opening it. The table says what is left of each part.</p>
  <div class="wide-table"><table>
    <thead><tr><th>Part of the operator</th><th>In the formulation</th><th>In the code today</th><th>What today's results say</th></tr></thead>
    <tbody>
      <tr><th>Geometry</th><td>any smooth map of detector position,<br>wavelength and time</td><td>header solution + six numbers per exposure;<br>the distortion field was removed; no wavelength term;<br>no proper motions</td><td>about 2 mas of position scatter inside an<br>exposure; holding our matrix tight removed<br>a quarter of it and did not change the score</td></tr>
      <tr><th>Kernel</th><td>implicit: one network of the offset,<br>conditioned on position, wavelength, time</td><td>implicit and kept, but conditioned only on<br>filter, instrument and exposure; evaluated at<br>the filter's pivot wavelength; same over the detector</td><td>from a generic start it never found the<br>diffraction pattern; SPHEREx needs the<br>dependence on position</td></tr>
      <tr><th>Throughput</th><td>a field of pixel, wavelength and time</td><td>published curve × a learned smooth correction<br>in wavelength (5 nodes per filter) + one gain<br>per exposure; nothing per pixel or position</td><td>flux conserved within 0.7% on SMACS;<br>SPHEREx needs a bandpass per pixel</td></tr>
      <tr><th>Background</th><td>a foreground field that passes<br>through the throughput</td><td>explicit: a quadratic surface per exposure,<br>added after the response; row and column<br>offsets for NIRCam's 1/f noise</td><td>the competing method's faint score moved<br>by more than a factor of two on the<br>background alone</td></tr>
      <tr><th>Noise</th><td>a predicted distribution of the datum</td><td>pipeline error × one learned factor per detector<br>and filter, plus a learned term proportional to<br>the model's signal; Huber loss</td><td>that learned term is 8% and 4% of the signal:<br>the fit excuses itself on bright pixels</td></tr>
      <tr><th>Time</th><td>sky and instrument may vary</td><td>static sky; per-exposure numbers only</td><td>not examined</td></tr>
    </tbody>
  </table></div>
  <h3>The formulation you asked for: one instrument state, not one field at a time</h3>
  <p>Written as a proposal in <code>onesky.md</code>, section 2.10, for your criticism. In words:</p>
  <ul class="plain">
    <li><strong>Coordinates.</strong> Every datum has a position on the focal plane (one frame for the whole camera), a readout unit (detector and amplifier) with its pixel and read time, a wavelength and a time.</li>
    <li><strong>The skeleton is explicit: the order of the light path.</strong> Geometry, then the kernel on the sky, then throughput per wavelength with an additive foreground, then the flat field per pixel, then the detector's non-linear response, then additive electronics (bias, dark, 1/f pattern), then the noise distribution with its variance taken from the model. Multiplicative, additive and non-linear terms each sit where the physics puts them, and each is only allowed to depend on the coordinates it can depend on.</li>
    <li><strong>The content is implicit: one latent state of the instrument.</strong> All those factors are read by small decoders from one state, which is a sum of smooth random fields over subsets of the coordinates (focal plane; focal plane and wavelength; readout unit; pixel; read time; time; exposure), each at several resolutions and each with its own learned amplitude.</li>
    <li><strong>Flexibility follows the data.</strong> A component the data do not support has zero amplitude and costs nothing. Dithers and rotations open the focal-plane components, sources of several colours open the wavelength ones, epochs open time, many exposures per pixel open the pixel ones. More data resolve finer scales.</li>
    <li><strong>What is known is the base and the start:</strong> header geometry, published curves and point-source images, flats. Never a constraint.</li>
    <li><strong>Where the code is:</strong> it has two levels of this state (instrument and filter; exposure). Everything on the focal plane, the readout unit and time is missing, and so are the foreground, the flat, the non-linear response and the model-based variance.</li>
  </ul>
  <p>Four questions are open for you there: one shared state or one per factor; how the amplitudes are learned; whether the foreground passes through part of the kernel; and whether the focal-plane frame is the right home for a filter that sits in a pupil.</p>
</section>

<section id="questions2">
  <h2>Your four questions on noise, metrics, masks and invented items</h2>
  <h3>1. How the noise is computed</h3>
  <ul class="plain">
    <li><strong>In the fit</strong> (from the code): σ² = (pipeline error × a learned factor per detector and filter)² + (a learned fraction × the <em>model's</em> source signal)². The pipeline error is computed by the STScI pipeline from the data (Neyman). The second term uses the model (Pearson), is recomputed at every step, and its gradient is kept, with the log σ term of the Gaussian likelihood. The loss is Huber beyond 3σ.</li>
    <li><strong>We do not predict a noise distribution</strong> beyond that, and we do not assume a gain, a read noise or a sky value ourselves. The blank-sky level is measured only through the learned factor, which comes out at 0.96 to 1.05 in our best fit, except 1.19 for F277W.</li>
    <li><strong>The learned fraction is 8% (short wavelength) and 4% (long)</strong> of the signal in our best fit, and 10%, 6% and 9% in the joint fit with HST. Above a signal-to-noise of about 12 (short) or 25 (long) it dominates the weights, so the fit down-weights exactly the bright pixels where it does badly.</li>
    <li><strong>1/f noise:</strong> one offset per row and per column of each NIRCam exposure, fitted with a quadratic penalty. It is treated as a pattern to subtract, not as correlated noise.</li>
    <li><strong>In the scores:</strong> the protocol's noise is the pipeline error times one factor per exposure, so it is data-based too.</li>
  </ul>
  <h3>1b. Your noise experiment: result</h3>
  <p>Three fits that differ only in the weights (new renderer, official kernel start, seed 0, 200 minutes), all scored on the same held-out pixels.</p>
  <div class="wide-table"><table>
    <thead><tr><th>Weights used in the fit</th><th>Relative flux residual, 1–5</th><th>5–20</th><th>20–50</th><th>NMAD of the pulls, 5–20</th><th>Reduced chi-square, headline</th></tr></thead>
    <tbody>
      <tr><th>Pipeline error (data-based) + learned signal term</th><td>+1.31%</td><td>+1.06%</td><td>+0.24%</td><td>0.984</td><td>1.138</td></tr>
      <tr><th>Pipeline error (data-based), no signal term</th><td>+1.23%</td><td>+1.07%</td><td>+0.28%</td><td>0.989</td><td>1.166</td></tr>
      <tr><th>Blank-sky noise only, one value per exposure</th><td>−1.54%</td><td>+0.32%</td><td>+0.25%</td><td>1.029</td><td>1.341</td></tr>
    </tbody>
  </table></div>
  <p class="sub"><strong>Metrics.</strong> Relative flux residual = Σ(data − prediction) / Σ(signal) per brightness class, the signal taken from the official mosaic; positive means the prediction is too low; it does not use any error model.
  NMAD of the pulls and reduced chi-square use the protocol's noise, which is itself data-based.</p>
  <ul class="plain">
    <li><strong>You were right about the bias.</strong> With data-based weights our prediction is about 1% too low on faint source pixels (classes 1–5 and 5–20). With blank-sky weights it falls to 0.3% at 5–20.</li>
    <li><strong>But blank-sky weights cost precision here.</strong> The scatter of the residuals rises at every brightness (NMAD 0.98 to 1.03 at 5–20), the faintest class flips to 1.5% too high, and the headline goes from 1.14 to 1.34. Our cores are still wrong at the few-percent level, and without any down-weighting they pull the fit.</li>
    <li><strong>Removing only the learned signal term</strong> changes little (1.14 to 1.17), so that term was not what protected the faint pixels.</li>
    <li><strong>What this points to:</strong> a variance taken from the model rather than the data (no bias from the data's own fluctuations, and bright pixels still weighted by their real noise), which is the first item of the formulation in section 2.10. Not built yet.</li>
  </ul>
  <h3>2. Metric names</h3>
  <p>Corrected above: the tables now give the reduced chi-square, the NMAD of the pulls and the outlier fraction separately, each under its own name.</p>
  <h3>3. The white pixels in the cut-outs</h3>
  <p>Yes. Inside the sky box they are pixels the STScI pipeline flagged for any reason (cosmic-ray jumps with their grown neighbours, saturated, bad, do-not-use): our loader drops a NIRCam pixel if any flag bit is set. That is 10% to 13% of the pixels in the box (measured per filter). Outside the box, white is simply outside the cut. Saturated cores stay dropped, as you decided.</p>
  <h3>4. Invented items: metrics</h3>
  <p class="sub"><strong>Metrics,</strong> between two fits of the same sky, on the sky grid (40 mas), per filter, range over the filters. <strong>Unreproduced fraction</strong> = Σ(A − B)² / Σ(A² + B²).
  <strong>Unmatched-peak fraction</strong> = share of the local maxima of one sky above k times the noise of the comparison for which the other sky has less than 30% of the peak within 120 mas.
  <strong>Unmatched flux fraction</strong> = flux above 5σ in one sky where the other has less than a third, over the flux above 5σ.</p>
  __INV_TABLE__
  <ul class="plain">
    <li><strong>No gross invention.</strong> Between seeds, between instrument models, and between HST alone and HST with JWST, 97% to 100% of the peaks above 5σ have a counterpart and less than 0.2% of the bright flux is unmatched.</li>
    <li><strong>The disagreement is at small scales:</strong> the unreproduced fraction falls by a factor of 3 to 6 when both skies are blurred by 160 mas. It is largest (1% to 2% of the power) between fits that differ in their kernel.</li>
    <li><strong>Independent halves of the exposures</strong> (the pair with independent noise). In the three long-wavelength filters, where both halves cover the box equally, they agree as well as two seeds do: 98.4% to 99.8% of the peaks above 5σ are matched, all but 0.6% above 10σ, and 0.02% to 0.12% of the bright flux is unmatched. In the short-wavelength filters the test is confounded: each detector covers only part of the box, the halves do not cover it equally, and one half fits F150W and F200W badly (reduced chi-square 3.9 and 7.1 on held-out exposures). Where a half has no data in a filter, its sky there is a prediction from the other filters, and 2% to 4% of the power is not reproduced.</li>
    <li><strong>Limits of these numbers.</strong> They are weighted by power, so bright extended light dominates, and the grid hides anything below 40 mas. A split that equalises coverage is needed for the short-wavelength filters.</li>
    <li><strong>Control today:</strong> positive fluxes, a fixed count of items placed from the data, a smallest width. No pruning and no sparsity prior.</li>
  </ul>
</section>"""

import os4_section  # the nine 12-hour fits of 24 November (one latent sky)

OS4_HTML, OS4_FINDINGS = os4_section.build(OUT, C, NOTES, charts, fig, img)
findings = OS4_FINDINGS + findings
sections = []
sections.append(f"""
<section id="summary">
  <h2>What is known this morning, most important first</h2>
  <ol class="findings">{''.join(f"<li><div class='body'>{t}</div></li>" for t in findings)}</ol>
</section>""")

if OS4_HTML:
    sections.append(OS4_HTML)
sections.append(questions)
sections.append(REVIEW.replace("__INV_TABLE__", inv_table))
sections.append(f"""
<section id="reading">
  <div class="how">
    <h3>How to read every number here</h3>
    <p><strong>The test.</strong> SMACS 0723, one box of 20 arcseconds. 111 JWST NIRCam exposures (six filters) are fitted; 24 others, never seen, are predicted. The score is
    χ²/N between the held-out pixels and the prediction, with the protocol's noise; 1.0 is ideal, and no offset is fitted.</p>
    <p><strong>Brightness classes.</strong> Pixels are grouped by their signal-to-noise in the official mosaic. The <em>headline</em> is every pixel at 5 and above
    ({n_common:,} pixels). Most pixels are faint, so the headline mostly measures the 5–20 class; the bright classes hold few pixels and large values.</p>
    <p><strong>Common pixels.</strong> Every method is scored on the same pixels: those the protocol scores, minus the 0.33% that our loader masks (saturated cores flagged by a
    newer calibration). Without this, our fits are scored on pixels they never saw.</p>
    <p><strong>Intervals</strong> are 68%, from resampling the 12 dither groups. Two seeds of the same method differ by about 0.13 in the headline, so differences
    smaller than that between single runs are not findings.</p>
  </div>
</section>""")

sections.append(f"""
<section id="fits">
  <h2>Our fits on JWST alone</h2>
  <p>These are the fits with the generic kernel start, as they stood before the kernel-start test. All learned fits sit together on faint pixels and separate only
  above signal-to-noise 50, where few pixels carry large values. The new renderer needs more time per step (5.0 to 5.7 s against 3.3).</p>
  {fig("fits", "Score by brightness class", Y_NOTE, "The pipeline line is the official JWST mosaic projected back onto each held-out exposure. Seed 0 of each of our fits is shown.")}
  {fig("headline", "Headline score of every fit, with its interval", "The vertical line marks the official pipeline. Each row is one fit; hover or tab to a row for its interval.",
       "Rows of the same colour differ by seed, time or one setting. The joint fits at the bottom are scored on the same JWST pixels.")}
  <h3>Headline per filter</h3>
  <p>The best value in each filter is in bold. F444W is unstable from seed to seed in several fits; I have not looked into why.</p>
  {band_table}
</section>""")

sections.append(f"""
<section id="versus">
  <h2>Against the competing method</h2>
  <p>Survey Fusion (arXiv:2611.21798) is re-implemented from its authors' settings and run on the same exposures. It is given the instrument: the official
  point-spread function as 40 Gaussians, header astrometry and a background. It grows from 60,000 to 120,000 components. Shown: {html.escape(ssf_name.lower())}.</p>
  {fig("versus", "Ours against Survey Fusion, by brightness class", Y_NOTE,
       "Equal time on the same GPU slice. In 200 minutes Survey Fusion completes 3.4 to 3.7 of its 11 published passes.")}
  {fig("f200", "A filter never seen in training (F200W)", Y_NOTE,
       "All 32 F200W exposures are left out of the fit and then predicted. Protocol table, which still includes the pixels our loader masks; that affects the brightest class only, not shown.")}
  <ul class="plain">
    <li><strong>Its strength is real.</strong> On bright pixels its intervals are nowhere near ours. This is the largest gap on the board.</li>
    <li><strong>What we took from it:</strong> the official point-spread function as the start of our kernel, which closed most of the gap (next section). What is left to take: an adaptive population that adds items on bright cores.</li>
    <li><strong>Its full published schedule</strong> (11 passes, 16 hours here; with my first, flawed background, so only the bright classes count): reduced chi-square 1.83 at signal-to-noise 50–200 and 6.4 above 200, against 2.17 and 5.9 at 200 minutes. Our official-start fit reaches 1.81 and 10.6 in 400 minutes. On the unseen filter its full schedule scores 33, still ten times ours.</li>
    <li><strong>Cost.</strong> Its step time rises from 1.1 to more than 7 seconds as components pile up on bright cores: 16 hours for its schedule, 3.5 to 7 for ours.</li>
  </ul>
</section>""")

if ks_pairs:
    kernel_body = fig("kernel", "With and without the official start, by brightness class", Y_NOTE,
                      "Same renderer, same seed, same 200 minutes; only the start of the kernel differs. Survey Fusion is given the official function and holds it fixed.") + """
  <ul class="plain">
    <li><strong>Did the kernel stay?</strong> Yes with the new renderer: after the fit its diffraction pattern still correlates 0.61 to 0.94 with the official one, and its core differs by 25% to 54% rms in density. It moved, but from the right place.</li>
    <li><strong>Where it left, the score suffered.</strong> One fit with the old renderer lost the official shape (correlation 0.0 to 0.4) and is the only kernel-start fit that got worse.</li>
    <li><strong>What it cost.</strong> 190 seconds of warm start on the GPU, and no constraint: the kernel is as free as before.</li>
    <li><strong>Not done yet.</strong> For WFC3/IR see the cross-instrument section; one stamp per filter ignores the detector and the position; the gap above signal-to-noise 200 remains.</li>
  </ul>"""
else:
    kernel_body = ("<p class='pending'>No run has finished yet. What will decide: the classes above signal-to-noise 50 on the common pixels, and whether the learned kernel stays near the "
                   "official one or leaves it.</p>")
sections.append(f"""
<section id="kernel">
  <h2>The kernel started from the official point-spread function</h2>
  <p>You asked for this test. Our kernel is a small neural field that used to start from a generic round profile. It can now start from an image of a point source
  per filter (here the official JWST model), after which it is as free as before. Left to itself, our kernel never found the diffraction pattern: the kernel of the
  joint fit correlates 0.04 to 0.26 with the official one, which fits the size of the gap we had on bright pixels.</p>
  {kernel_body}
</section>""")

if LMC:
    lmc_cls = ["<1", "1-5", "5-20", "20-50", "50-200", ">200", HEAD]
    lmc_lab = ["below 1", "1–5", "5–20", "20–50", "50–200", "over 200", "5 and above (headline)"]
    lmc_tab = ("<div class='wide-table'><table><thead><tr><th>Signal-to-noise class</th>" + "".join(f"<th>{html.escape(lab)}</th>" for _, lab, _ in LMC_ROWS) +
               "</tr></thead><tbody>")
    for c_, l_ in zip(lmc_cls, lmc_lab):
        best_ = min(val(m, c_, LMC) for m, _, _ in LMC_ROWS)
        lmc_tab += f"<tr><th>{l_}</th>" + "".join(
            f"<td class='{'best' if val(m, c_, LMC) == best_ else ''}'>{f2(val(m, c_, LMC))}" +
            (f" <small>[{f2(ci(m, c_, LMC)[0])}, {f2(ci(m, c_, LMC)[1])}]</small>" if c_ == HEAD else "") + "</td>" for m, _, _ in LMC_ROWS) + "</tr>"
    lmc_tab += "</tbody></table></div>"
    lmc_band = "<div class='wide-table'><table><thead><tr><th>Fit</th>" + "".join(f"<th>{b}</th>" for b in BANDS) + "</tr></thead><tbody>"
    for m, lab, _ in LMC_ROWS:
        lmc_band += f"<tr><th>{html.escape(lab)}</th>" + "".join(
            f"<td class='{'best' if LMC['bands'][b][m]['value'] == min(LMC['bands'][b][k]['value'] for k, _, _ in LMC_ROWS) else ''}'>"
            f"{f2(LMC['bands'][b][m]['value'])}</td>" for b in BANDS) + "</tr>"
    lmc_band += "</tbody></table></div>"
    dk = LMC["all"][HEAD]["renderer_kernel_start-pipeline"]
    dr = LMC["all"][HEAD]["renderer-pipeline"]
    lmc_drop = 100.0 * (1 - LMC["headline_pixels_common"] / LMC["headline_pixels_protocol"])
    lmc_resid_html = ""
    if LMC_RESID:
        import datetime
        import numpy as _np
        _sp = json.load(open(C + "/lmc/splits_LMC.json"))
        _ex = {e["rootname"]: e for e in _sp["exposures"]}
        _bad = "jw01476006003_05101_00002"
        _tr = [r for r in LMC_RESID["rows"] if r["split"] == "train" and _bad not in r["name"]]
        _badrows = [r for r in LMC_RESID["rows"] if _bad in r["name"]]
        _all = _np.array([r["chi2_n"] for r in _tr])
        _rows = []
        for key in sorted({(_ex[r["root"]]["program"], _ex[r["root"]]["observation"]) for r in _tr}):
            x = [r for r in _tr if (_ex[r["root"]]["program"], _ex[r["root"]]["observation"]) == key]
            b = _np.array([r["chi2_n_bright"] for r in x if r["chi2_n_bright"] is not None])
            mjd = min(_ex[r["root"]]["mjd"] for r in x)
            day = (datetime.datetime(1858, 11, 17) + datetime.timedelta(days=mjd)).strftime("%d %b %Y").lstrip("0")
            _rows.append({"label": f"Programme {int(key[0])}, observation {int(key[1])}", "value": float(_np.median(b)), "lo": float(_np.percentile(b, 16)),
                          "hi": float(_np.percentile(b, 84)), "color": "--c1" if key[0] == "01476" else "--c3", "note": f"{len(x)} files, {day}"})
        charts["lmc_obs"] = {"kind": "interval", "rows": _rows, "xTitle": "χ²/N on bright pixels (data / error above 50): median over the observation's training exposures; lower is better",
                             "families": [{"name": "Programme 1476", "color": "--c1"}, {"name": "Programme 4447", "color": "--c3"}],
                             "aria": "Bright-pixel reduced chi-square per observation of the LMC field"}
        lmc_resid_html = f"""
  <h3>The exposure the registration placed oddly is a bad exposure</h3>
  <p>One exposure (<code>{_bad}</code>, two detector files in this box) was placed 2.7 arcsec from the rest of its visit. I rendered every one of the 234 exposure
  files from the saved fit and computed χ²/N on its own pixels. The training exposures have a median of {_np.median(_all):.2f} (16 to 84%: {_np.percentile(_all, 16):.2f} to
  {_np.percentile(_all, 84):.2f}). This one has {max(r["chi2_n"] for r in _badrows):.1f} and {min(r["chi2_n"] for r in _badrows):.1f}, the two worst of all; the next worst has
  {sorted(_all)[-1]:.1f}. It has no pixel with data / error above 50, where the exposure taken three minutes before it has 949 and 525. So it holds no sharp bright star, which is
  what a trailed image would give. I have not looked at its pixels. It was in both fits (about 1% of the training pixels). </p>
  <p><strong>Removing it barely changes the held-out score.</strong> Two more fits of 200 minutes, scored on the same common pixels
  (reduced chi-square, headline pixels, 20 held-out exposures): 2.41 [2.19, 2.73] with the bad exposure (the fit above), 2.45 [2.22, 2.80]
  for a second seed with it, 2.40 [2.18, 2.71] without it. The paired difference from removing it is &minus;0.01 [&minus;0.03, +0.01],
  smaller than the difference between the two seeds, +0.04 [+0.01, +0.07]. Only the brightest class (signal-to-noise above 200, 16,265
  pixels) improves: 28.9 against 32.1, a difference of &minus;3.2 [&minus;4.8, &minus;1.8], where the two seeds differ by 0.06
  (interval about &plusmn;1.1). The spread between seeds is one difference between two fits, not a distribution.</p>
  <h3>Three observations are fitted several times worse on bright pixels</h3>
  {fig("lmc_obs", "Bright-pixel misfit per observation, training exposures", "Median χ²/N on pixels with data / error above 50; bars span the 16 to 84% range over exposures. From the saved fit with the official kernel start.",
       "Observations 1, 4 and 104 of programme 1476 are an order of magnitude above the other five.")}
  <p>On held-out exposures, at the same signal-to-noise, the fractional residual on bright pixels has an rms of 0.39 to 0.67 in observation 1 against 0.12 in the well-fitted
  observations. It is not the detector module, not the date alone, and not the roll angle in any simple way. Those three observations have far fewer bright pixels per
  exposure, which suggests short exposures whose bright pixels are the cores of stars that are saturated, and so dropped, in the deeper exposures. That is a guess:
  I did not read the exposure times. It matters for the headline: 14 of the 20 held-out exposures belong to observation 1, the worst-fitted group.</p>"""
    sections.append(f"""
<section id="lmc">
  <h2>A second field: the Large Magellanic Cloud</h2>
  <p>A crowded star field, to see whether the result on the galaxy cluster holds elsewhere. One 20-arcsecond box, NIRCam only, six filters, 234 exposure
  files from 28 visits of two programmes (2022 and later); 214 train, 20 held out. Same code and settings as on the cluster, 200 minutes each, one seed.
  The fourth attempt is the first valid one: every exposure was placed (220 of 220), with visits up to 1.84 arcsec from the reference.</p>
  {fig("lmc", "Held-out score by brightness class, LMC", Y_NOTE + " Same pixels for every method.",
       "Our fits are below the official pipeline in every class; the gap opens above signal-to-noise 20. The harness prototype is in the table only.")}
  <h3>Reduced chi-square χ²/N per brightness class (no offset fitted; 68% interval over 17 dither groups on the headline)</h3>
  {lmc_tab}
  <p>Paired difference from the pipeline on the headline: {dk['value']:+.2f} [{dk['lo']:+.2f}, {dk['hi']:+.2f}] with the official kernel start and
  {dr['value']:+.2f} [{dr['lo']:+.2f}, {dr['hi']:+.2f}] without. Both intervals exclude zero.</p>
  <h3>Headline χ²/N per filter</h3>
  {lmc_band}
  <h3>What limits this result</h3>
  <ul class="plain">
    <li><strong>No method is near 1.</strong> Below signal-to-noise 5 every method scores 1.8 to 2.2, where the cluster field gave 1.0 to 1.2. Either the
    pipeline's errors are too small here by a factor near 1.4, or a crowded field has no blank pixels and every method misses unresolved stars. Not examined.</li>
    <li><strong>{lmc_drop:.0f}% of the protocol's headline pixels are left out</strong> (0.3% on the cluster): the loader drops pixels flagged as saturated, and
    this field is full of bright stars. Every method is scored on the same remaining pixels, so the comparison is fair, but it says nothing about saturated cores
    and their surroundings.</li>
    <li><strong>The learned noise term proportional to the signal sits at or near its upper bound of 20%</strong> (14% and 20% with the official start; 20% in both
    channels without; 8% and 4% on the cluster). The fit is saying it cannot model bright stars to better than that, and it down-weights them accordingly.
    The score is not affected, since it uses the pipeline's errors, but the bright classes show it: 32 and 58 above signal-to-noise 200.</li>
    <li><strong>One seed, 200 minutes, about 2,100 steps</strong> (2,200 on the cluster) for five times more data: 214 training exposures and 17,300 patches here against 99 and 3,300 there, so the fit is likely less converged. The
    seed-to-seed spread on this field is unknown, so the 0.57 between our two fits is not yet a finding about the kernel start here.</li>
    <li>F090W is poor for every method (12 to 28), on 35,000 pixels from three exposure files. F356W and F444W have fewer than three dither groups each, hence no interval.</li>
    <li>The prototype's predictions are from the folder <code>fieldop</code> of the protocol; I could not identify which prototype version wrote it, and
    it has no row in the protocol's own table.</li>
  </ul>
  __LMC_RESID__
</section>""")
    sections[-1] = sections[-1].replace("__LMC_RESID__", lmc_resid_html)

sections.append(f"""
<section id="cross">
  <h2>Two instruments: HST and JWST</h2>
  <p>74 HST WFC3/IR exposures of the same box (four filters between 1.05 and 1.6 micrometres), 15 of them held out. Three ways of making the sky are compared on each
  instrument's held-out exposures.</p>
  {fig("hst", "Predicting held-out HST exposures", Y_NOTE,
       "Registration of the JWST-sky arm agrees with the joint fit to 7 mas, so its loss is not a position error. Its loss is largest at F105W and F125W, between JWST's F090W and F150W.")}
  {fig("f150", "Predicting held-out JWST exposures at F150W", Y_NOTE,
       "F150W is the one JWST filter wholly inside HST's wavelengths. The HST-sky arm uses the registration found by the joint fit, so its loss is not a position error either.")}
  <ul class="plain">
    <li><strong>Joint is worse than alone, on both instruments.</strong> The prototype had shown this on JWST; the library reproduces it.</li>
    <li><strong>Four attempts at the joint loss, none closes it.</strong> More spectral bumps: no. The official kernel start for NIRCam alone: no. HST's kernel started from its published images too: part (held-out JWST 1.75 → 1.58; JWST alone 1.14). Twice the time: part (1.94 → 1.69 with the baseline renderer).</li>
    <li><strong>HST alone is the weak point.</strong> Its own bright pixels score a reduced chi-square of about 90 to 100 at signal-to-noise 50–200, with or without the published kernel start (JWST alone: about 2). In a joint fit that error enters the shared sky. HST's pixels are 130 mas for a kernel about one pixel wide, so sub-pixel position and the pixel response matter far more than for JWST; I have not yet examined which it is.</li>
    <li><strong>No resolution gain from HST alone.</strong> On faint pixels the HST sky predicts JWST slightly better than the official JWST mosaic (1.05 against 1.08), but it fails from signal-to-noise 20 upward.</li>
    <li><strong>HST alone fits its own bright pixels poorly</strong> (88 at 50–200, where JWST alone has 5 to 12). Not examined.</li>
  </ul>
</section>""")

sections.append(f"""
<section id="latents">
  <h2>How few numbers per item</h2>
  <p>After a fit, every item's 12 spectral coefficients were rebuilt from a few latents and the held-out exposures predicted again, with nothing refitted.
  The uncompressed score at this class is {L['none']['20-50']:.2f}.</p>
  {fig("latents", "Score at signal-to-noise 20 to 50 against the number of latents", "Held-out score, χ²/N; lower is better. Linear scale.",
       "Baseline fit, protocol table. The same test on the new renderer's fit gives the same pattern. The real test is a bottleneck inside the fit, which is not built.")}
</section>""")

sections.append(f"""
<section id="spherex">
  <h2>SPHEREx: a first look at real files</h2>
  <p>You asked for the data to be understood before anything is built. A small sample was read at the centre of the Groth Strip cell: 18 cut-outs,
  one full frame and the calibration files (445 MB). Everything below was measured on those files unless it says documented.</p>
  {img("spherex_fig1.png", "A SPHEREx cut-out: image, flags and square root of the variance",
       "One cut-out of 0.25 degree at about 2.34 micrometres: the image (which includes the zodiacal light), its flags grouped by kind, and the square root of its variance.")}
  <ul class="plain">
    <li><strong>Coverage.</strong> 426 images cover the cell centre, in three seasons. Together they sample each detector's wavelength range at a spacing of 0.16 to 0.33 of a bandwidth: the spectrum of a fixed sky position.</li>
    <li><strong>A cut-out is not one wavelength.</strong> Wavelength runs along the detector rows, so the bandpass belongs to the pixel, not to the exposure. Our model has one bandpass per exposure today.</li>
    <li><strong>The variance is right in size and wrong as a weight.</strong> It matches the blank-sky scatter to 3% and includes the source's photon noise, but it is computed from each pixel's own noisy value. Weighting by it biases the sky low by 1% to 3%. The variance has to come from the model.</li>
    <li><strong>The image includes the zodiacal light,</strong> and the model shipped with it leaves a pedestal and misses the helium airglow line, aurora and shuttle glow. A free smooth background per exposure is needed; we have one.</li>
    <li><strong>Geometry.</strong> Third-order distortion of up to 12 pixels, and a pixel solid angle that varies by 2.4% across a frame. Not yet tested against torchsky's own coordinate code.</li>
    <li><strong>Point-spread function.</strong> Given as 441 zones per detector, 1.1 to 1.25 pixels wide: heavily undersampled and varying over the detector. Our kernel does not vary over the detector today, so that has to be re-opened; the stamps can feed the kernel start that just worked on JWST.</li>
    <li><strong>Flags.</strong> One bit marks sources (30% of pixels); the others remove 3% to 8%. About 0.03% of unflagged pixels are still beyond 5σ.</li>
  </ul>
  <p>Not done: a check against an external catalogue, and the variance formula on detectors other than one. The full notes are in <code>onesky_spherex_data_notes.md</code> in the torchsky folder (local only).</p>
</section>""")

sections.append("""
<section id="corrections">
  <h2>What I got wrong along the way</h2>
  <ul class="plain">
    <li><strong>Scoring.</strong> The first library scores (1.97 and 2.16) were worse than the pipeline only because the protocol scored pixels our loader had masked. On common pixels they are 1.44 and 1.56.</li>
    <li><strong>HST sky → JWST.</strong> I first blamed registration. The control with registration given changed the score from 5.3 to 4.9, so registration was a minor part.</li>
    <li><strong>The comparator's background.</strong> My choice (the median of each cut) contradicted itself across cuts of a cluster and ruined its faint classes. Fixed with a fitted constant per exposure.</li>
    <li><strong>The comparator's memory.</strong> Its first three runs died at about 115,000 components. Fixed by cutting heavy chunks of pixels in halves; results unchanged to rounding.</li>
    <li><strong>Latents.</strong> I said five latents would be lossless on six filters. That holds only for a bottleneck trained on what the data see, not for the one I built.</li>
  </ul>
</section>""")

sections.append(f"""
<section id="state">
  <h2>Running, and waiting for you</h2>
  <h3>Still running</h3>
  <ul class="plain">{''.join(f"<li>{x}</li>" for x in NOTES.get("running", ["Nothing recorded."]))}</ul>
  <h3>The repository: what I suggest</h3>
  <ul class="plain">
    <li><strong>A branch cannot be private.</strong> GitHub has no private branches, and a fork of a public repository is always public.</li>
    <li><strong>So keep two repositories under your name.</strong> Rename today's private <code>sfabbro/torchsky</code> to something like <code>sfabbro/torchsky-lab</code> (renaming keeps its history and settings; deleting loses them). Then make the official public fork <code>sfabbro/torchsky</code> from <code>astroai/torchsky</code>, for your work on <code>main</code>.</li>
    <li><strong>One local clone, three remotes:</strong> <code>upstream</code> (astroai), <code>origin</code> (the public fork), <code>lab</code> (private). The one-sky work lives on a branch pushed only to <code>lab</code>; a small pre-push hook can refuse to send that branch anywhere else.</li>
    <li><strong>When a piece is ready:</strong> the branch goes to your fork's <code>main</code>, then by pull request to astroai <code>main</code>, as you described.</li>
    <li><strong>The harness campaign</strong> (the competing method's re-implementation and the runner) is as sensitive as the library code and sits uncommitted next to a public fork. It should go to the private side too.</li>
  </ul>
  <h3>Your decisions so far</h3>
  <ul class="plain">
    <li>SPHEREx on the Groth Strip: yes; first look done.</li>
    <li>Saturated-flagged cores stay dropped.</li>
    <li>Noise: no data-based (Neyman) Poisson term in the weights.</li>
  </ul>
  <p>The full record, with every number and every shortcut, is in <code>onesky.md</code>, appendices A.6 to A.8.</p>
</section>""")

toc = [("summary", "Summary"), ("latent", "Latent sky: 12-hour fits"), ("questions", "First questions"), ("review", "Formulation against code"), ("questions2", "Noise, masks, invented items"), ("fits", "Our fits"), ("versus", "Competing method"), ("kernel", "Kernel start"), ("cross", "Two instruments"), ("latents", "Latents"), ("spherex", "SPHEREx"),
       ("corrections", "Corrections"), ("state", "Running and decisions")]
status = sys.argv[1] if len(sys.argv) > 1 else ""
page = f"""<title>One Sky Night Report</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600&display=swap">
<style>
{open(OUT + "/page.css").read()}
</style>
<div class="page">
  <header class="top">
    <div class="eyebrow">One sky · SMACS 0723 · results as of {time.strftime("%d %b %Y, %H:%M UTC", time.gmtime())}</div>
    <h1>Where the one-sky model stands after the night's runs</h1>
    <p class="lede">{html.escape(status)}</p>
    <nav class="toc" aria-label="Sections">{''.join(f'<a href="#{i}">{t}</a>' for i, t in toc)}</nav>
  </header>
  {''.join(sections)}
  <footer>Built from the score files of {len(json.load(open(OUT + "/available.json"))["available"])} finished fits. Scores: <code>score_common.py</code> and <code>score_cross.py</code> in the harness campaign folder.</footer>
</div>
<script>window.REPORT = {json.dumps({"charts": charts})};</script>
<script>
{open(OUT + "/page.js").read()}
</script>
"""
open(OUT + "/onesky-night-report.html", "w").write(page)
print("written", OUT + "/onesky-night-report.html", len(page), "bytes; charts:", sorted(charts))
