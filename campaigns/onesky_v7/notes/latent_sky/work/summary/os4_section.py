"""The report's section on the nine 12-hour fits of 24 November 2026: one latent sky rendered through each exposure's environment
(onesky.md 2.11 and A.12). Reads the score files written by score_os4.sh, os4_pulls.py and the residual jobs; the sentences that state
a result are in notes.json under "os4", written after reading the numbers.
"""
import datetime
import html
import json
import os

import numpy as np

HEAD = "headline >=5"
CLS = ["1-5", "5-20", "20-50", "50-200", ">200"]
CLS_ALL0 = ["<1"] + CLS
LAB = {"<1": "below 1", "1-5": "1–5", "5-20": "5–20", "20-50": "20–50", "50-200": "50–200", ">200": "over 200"}
CLS_LAB = [LAB[c] for c in CLS]
X_TITLE = "Brightness class: signal-to-noise of the pixel in the official mosaic"
X_TITLE_HST = "Brightness class: signal-to-noise of the pixel in the control fit's own prediction"
Y_NOTE = "Held-out reduced chi-square χ²/N with the pipeline's error; 1 is ideal. Logarithmic scale."

SM = [("ctrl", "Control: 12 free coefficients per item", "--c1", "Free spectra"),
      ("state", "Free spectra + instrument state", "--c1", "Free + state"),
      ("lat", "6 latents per item", "--c3", "6 latents"),
      ("lat11", "11 latents per item", "--c3", "11 latents"),
      ("lat_state", "6 latents + instrument state", "--c3", "6 latents + state"),
      ("full", "6 latents + state + noise from the model", "--c2", "Everything on")]
LM = [("ctrl", "Control: 12 free coefficients per item", "--c1", "Free spectra"),
      ("lat_state", "4 latents + instrument state", "--c3", "4 latents + state"),
      ("full", "4 latents + state + noise from the model", "--c2", "Everything on")]
FAMS = [{"name": "Reference", "color": "--c-ctx"}, {"name": "Free spectra", "color": "--c1"}, {"name": "Latent spectra", "color": "--c3"},
        {"name": "Latent spectra, noise from the model", "color": "--c2"}]


def f2(v):
    return "–" if v is None else (f"{v:.0f}" if abs(v) >= 100 else f"{v:.1f}" if abs(v) >= 10 else f"{v:.2f}")


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def series(src, m, name, color, short=None):
    A = src["all"]
    return {"name": name, "short": short or name, "color": color, "values": [A[c][m]["value"] for c in CLS], "lo": [A[c][m]["lo"] for c in CLS],
            "hi": [A[c][m]["hi"] for c in CLS]}


def interval_rows(src, rows):
    A = src["all"][HEAD]
    return [{"label": lab, "value": A[m]["value"], "lo": A[m]["lo"], "hi": A[m]["hi"], "color": col, "note": note} for m, lab, col, note in rows if m in A]


def table(src, rows, ref_label):
    """One metric: reduced chi-square per class; the headline with its interval and its paired difference from the reference."""
    A, ref = src["all"], src["reference"]
    CLS_ALL = [c for c in CLS_ALL0 if c in A]
    t = ("<div class='wide-table'><table><thead><tr><th>Fit</th><th>Headline (5 and above)</th><th>Difference from " + ref_label + "</th>"
         + "".join(f"<th>{LAB[c]}</th>" for c in CLS_ALL) + "</tr></thead><tbody>")
    best = {c: min(A[c][m]["value"] for m, _ in rows if m in A[c]) for c in CLS_ALL + [HEAD]}
    for m, lab in rows:
        if m not in A[HEAD]:
            continue
        h, d = A[HEAD][m], A[HEAD].get(f"{m}-{ref}")
        ds = "reference" if d is None else f"{d['value']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]".replace("-", "−")
        t += (f"<tr><th>{html.escape(lab)}</th><td class='{'best' if h['value'] == best[HEAD] else ''}'>{h['value']:.3f} [{f2(h['lo'])}, {f2(h['hi'])}]</td><td>{ds}</td>"
              + "".join(f"<td class='{'best' if A[c][m]['value'] == best[c] else ''}'>{f2(A[c][m]['value'])}</td>" for c in CLS_ALL) + "</tr>")
    t += ("<tr><th>Pixels</th><td>" + f"{A[HEAD]['n']:,}" + "</td><td></td>" + "".join(f"<td>{A[c]['n']:,}</td>" for c in CLS_ALL) + "</tr>")
    return t + "</tbody></table></div>"


def build(OUT, C, NOTES, charts, fig, img):
    """Returns (html of the section, list of findings) or ("", []) when the scores are not there."""
    J, JA = load(OUT + "/os4_smacs_jwst.json"), load(OUT + "/os4_smacs_jwst_vs_alone.json")
    H, HA = load(OUT + "/os4_smacs_hst.json"), load(OUT + "/os4_smacs_hst_vs_alone.json")
    L = load(OUT + "/os4_lmc.json")
    T = load(OUT + "/os4_traj.json")
    PS, PL = load(OUT + "/os4_pulls_smacs.json"), load(OUT + "/os4_pulls_lmc.json")
    N = NOTES.get("os4", {})
    if not (J and H and L):
        return "", []
    # ---- charts
    refs = [("pipeline", "Official pipeline mosaic", "--c-ctx", ""), ("jwst_alone_400", "JWST alone, free spectra, 400 minutes", "--c-ctx", "Fitted on 23 November"),
            ("joint_200", "JWST + HST, free spectra, 200 minutes", "--c-ctx", "The joint fit of 23 November")]
    charts["os4_jwst_head"] = {"kind": "interval", "rows": interval_rows(J, refs + [(m, lab + ", 12 hours", col, "JWST + HST together") for m, lab, col, _ in SM]),
                               "xTitle": "Headline: χ²/N over held-out JWST pixels at signal-to-noise 5 and above; lower is better", "families": FAMS,
                               "refs": [{"x": J["all"][HEAD]["ctrl"]["value"]}], "aria": "Headline held-out score on JWST for the six 12-hour fits and three references"}
    charts["os4_jwst_cls"] = {"kind": "line", "log": True, "x": CLS_LAB, "xTitle": X_TITLE, "refs": [{"y": 1.0, "label": "ideal"}],
                              "series": [series(J, "pipeline", "Official pipeline mosaic", "--c-ctx", "Pipeline"), series(J, "ctrl", "Free spectra, 12 hours", "--c1", "Free spectra"),
                                         series(J, "lat_state", "6 latents + state, 12 hours", "--c3", "6 latents + state"),
                                         series(J, "full", "Everything on, 12 hours", "--c2", "Everything on")],
                              "aria": "Held-out score on JWST by brightness class for the pipeline and three 12-hour fits"}
    hrefs = [("hst_alone_200", "HST alone, free spectra, 200 minutes", "--c-ctx", "Fitted on 23 November"), ("joint_200", "JWST + HST, free spectra, 200 minutes", "--c-ctx", "")]
    charts["os4_hst_head"] = {"kind": "interval", "rows": interval_rows(H, hrefs + [(m, lab + ", 12 hours", col, "JWST + HST together") for m, lab, col, _ in SM]),
                              "xTitle": "Headline: χ²/N over held-out HST pixels at signal-to-noise 5 and above in the control's prediction; lower is better", "families": FAMS,
                              "refs": [{"x": H["all"][HEAD]["ctrl"]["value"]}], "aria": "Headline held-out score on HST for the six 12-hour fits and two references"}
    charts["os4_lmc_cls"] = {"kind": "line", "log": True, "x": CLS_LAB, "xTitle": X_TITLE, "refs": [{"y": 1.0, "label": "ideal"}],
                             "series": [series(L, "pipeline", "Official pipeline mosaic", "--c-ctx", "Pipeline")] + [series(L, m, lab + ", 12 hours", col, short) for m, lab, col, short in LM],
                             "aria": "Held-out score on the LMC field by brightness class for the pipeline and three 12-hour fits"}
    # ---- tables
    t_j = table(J, [("pipeline", "Official pipeline mosaic"), ("jwst_alone_400", "JWST alone, free spectra, 400 min"), ("joint_200", "JWST + HST, free spectra, 200 min")]
                + [(m, lab) for m, lab, _, _ in SM], "the control")
    t_h = table(H, [("hst_alone_200", "HST alone, free spectra, 200 min"), ("joint_200", "JWST + HST, free spectra, 200 min")] + [(m, lab) for m, lab, _, _ in SM], "the control")
    t_l = table(L, [("pipeline", "Official pipeline mosaic"), ("ctrl_200", "Free spectra, 200 min")] + [(m, lab) for m, lab, _, _ in LM], "the control")

    def alone(src, ref_lab):
        if not src:
            return ""
        A, ref = src["all"], src["reference"]
        CLS_ALL = [c for c in CLS_ALL0 if c in A]
        t = "<div class='wide-table'><table><thead><tr><th>Fit</th>" + "".join(f"<th>{LAB[c]}</th>" for c in CLS_ALL) + "<th>Headline</th></tr></thead><tbody>"
        for m, lab, _, _ in SM:
            t += f"<tr><th>{html.escape(lab)}</th>" + "".join(
                f"<td>{A[c][f'{m}-{ref}']['value']:+.2f} [{A[c][f'{m}-{ref}']['lo']:+.2f}, {A[c][f'{m}-{ref}']['hi']:+.2f}]</td>".replace("-", "−") for c in CLS_ALL + [HEAD]) + "</tr>"
        return t + "</tbody></table></div>"

    # ---- the state's amplitudes at the end of each fit
    t_tau = ""
    if T:
        names = {"os4_smacs_state": "Cluster, free spectra + state", "os4_smacs_lat_state": "Cluster, 6 latents + state", "os4_smacs_full": "Cluster, everything on",
                 "os4_lmc_lat_state": "LMC, 4 latents + state", "os4_lmc_full": "LMC, everything on"}
        t_tau = ("<div class='wide-table'><table><thead><tr><th>Fit</th><th>Kernel field (start 0.30)</th><th>Per-exposure kernel scale, for comparison</th>"
                 "<th>Throughput field (start 2.0%)</th><th>Per-exposure throughput scale</th><th>Displacement field (start 5 mas)</th></tr></thead><tbody>")
        for r, lab in names.items():
            tau = T[r][-1]["tau"]
            t_tau += (f"<tr><th>{lab}</th><td>{tau['s_k']:.3f}</td><td>{tau['k_exp']:.3f}</td><td>{100 * tau['s_g']:.2f}%</td><td>{100 * tau['g_exp']:.2f}%</td>"
                      f"<td>{1e3 * tau['s_d']:.2f} mas</td></tr>")
        t_tau += "</tbody></table></div>"

    # ---- pulls
    def pulls(P, rows, insts):
        if not P:
            return ""
        t = ("<div class='wide-table'><table><thead><tr><th>Fit</th><th>Instrument</th><th>Pixels</th><th>NMAD of the pulls, pipeline error</th><th>Fraction beyond 5σ, pipeline error</th>"
             "<th>NMAD of the pulls, fit's own noise</th><th>Fraction beyond 5σ, fit's own noise</th></tr></thead><tbody>")
        for inst, ilab in insts:
            for m, lab, _, _ in rows:
                r = P.get(inst, {}).get(m)
                if r:
                    t += (f"<tr><th>{html.escape(lab)}</th><td>{ilab}</td><td>{r['n']:,}</td><td>{r['nmad_pipeline_error']:.3f}</td><td>{100 * r['outliers5_pipeline_error']:.2f}%</td>"
                          f"<td>{r['nmad_fit_noise']:.3f}</td><td>{100 * r['outliers5_fit_noise']:.2f}%</td></tr>")
        return t + "</tbody></table></div>"

    t_pulls = pulls(PS, SM, [("NIRCAM", "NIRCam"), ("WFC3_IR", "WFC3/IR")])
    t_pulls_l = pulls(PL, LM, [("NIRCAM", "NIRCam")])

    # ---- LMC, per observation, from the residual jobs
    obs_html = ""
    R = {m: load(f"{C}/lmc/train_resid_os4_lmc_{m}.json") for m, _, _, _ in LM}
    R0 = load(C + "/lmc/train_resid.json")
    sp = load(C + "/lmc/splits_LMC.json")
    if sp and R["ctrl"] and R["lat_state"]:
        ex = {e["rootname"]: e for e in sp["exposures"]}
        bad = "jw01476006003_05101_00002"
        keys = sorted({(ex[r["root"]]["program"], ex[r["root"]]["observation"]) for r in R["ctrl"]["rows"]})
        rows = []
        tab = ("<div class='wide-table'><table><thead><tr><th>Observation</th><th>Training files</th><th>Free spectra, 200 min (23 Nov)</th>"
               + "".join(f"<th>{short}, 12 hours</th>" for m, _, _, short in LM if R[m]) + "</tr></thead><tbody>")
        for key in keys:
            def med(src):
                if not src:
                    return None, None, None, 0
                x = [r for r in src["rows"] if r["split"] == "train" and bad not in r["name"] and (ex[r["root"]]["program"], ex[r["root"]]["observation"]) == key]
                b = np.array([r["chi2_n_bright"] for r in x if r["chi2_n_bright"] is not None])
                return (float(np.median(b)), float(np.percentile(b, 16)), float(np.percentile(b, 84)), len(x)) if b.size else (None, None, None, len(x))
            lab = f"Programme {int(key[0])}, observation {int(key[1])}"
            mjd = min(e["mjd"] for e in ex.values() if (e["program"], e["observation"]) == key)
            day = (datetime.datetime(1858, 11, 17) + datetime.timedelta(days=mjd)).strftime("%d %b %Y").lstrip("0")
            cells = [med(R0)] + [med(R[m]) for m, _, _, _ in LM if R[m]]
            tab += f"<tr><th>{lab}</th><td>{cells[1][3]}</td>" + "".join(f"<td>{f2(c[0])}</td>" for c in cells) + "</tr>"
            for (m, _, col, short), c in zip([x for x in LM if R[x[0]]], cells[1:]):
                if m in ("ctrl", "lat_state") and c[0] is not None:
                    rows.append({"label": f"{lab}: {short.lower()}", "value": c[0], "lo": c[1], "hi": c[2], "color": col, "note": f"{c[3]} files, {day}"})
        tab += "</tbody></table></div>"
        charts["os4_lmc_obs"] = {"kind": "interval", "rows": rows, "families": [{"name": "Free spectra", "color": "--c1"}, {"name": "4 latents + state", "color": "--c3"}],
                                 "xTitle": "χ²/N on bright pixels (data / error above 50): median over the observation's training exposures; lower is better",
                                 "aria": "Bright-pixel reduced chi-square per LMC observation for the control and the latent fit"}
        obs_html = f"""
  <h3>Per observation: do the three badly fitted ones improve?</h3>
  {fig("os4_lmc_obs", "Bright-pixel misfit per observation, training exposures", "Median χ²/N on pixels with data / error above 50; bars span the 16 to 84% range over exposures.",
       "Each observation has one row per fit. Observations 1, 4 and 104 of programme 1476 were the badly fitted ones on 23 November.")}
  <p class='tcap'>Median over training exposures of χ²/N on bright pixels (data / error above 50), pipeline error</p>
  {tab}
  <p>{N.get("lmc_obs", "")}</p>"""

    # ---- second seed of two cluster fits (26 November)
    seeds_html = ""
    SJ, SJ1, SJL, SH = (load(OUT + f"/os4_seeds_{n}.json") for n in ["jwst", "jwst_s1", "jwst_vs_lat_state", "hst"])
    if SJ and SJ1 and SJL and SH:
        SROWS = [("ctrl", "Free spectra, seed 0", "--c1"), ("ctrl_s1", "Free spectra, seed 1", "--c1"), ("lat_state", "6 latents + state, seed 0", "--c3"),
                 ("lat_state_s1", "6 latents + state, seed 1", "--c3")]
        SF = [{"name": "Reference", "color": "--c-ctx"}, {"name": "Free spectra", "color": "--c1"}, {"name": "6 latents + state", "color": "--c3"}]
        charts["os4_seeds_jwst"] = {"kind": "interval", "families": SF,
                                    "rows": interval_rows(SJ, [("jwst_alone_400", "JWST alone, free spectra, 400 minutes", "--c-ctx", "One seed")]
                                                          + [(m, lab, col, "12 hours, JWST + HST together") for m, lab, col in SROWS]),
                                    "xTitle": "Headline: χ²/N over held-out JWST pixels at signal-to-noise 5 and above; lower is better",
                                    "aria": "Headline held-out score on JWST for two seeds of the control and of the fit with latents and state"}
        charts["os4_seeds_hst"] = {"kind": "interval", "families": SF,
                                   "rows": interval_rows(SH, [("hst_alone_200", "HST alone, free spectra, 200 minutes", "--c-ctx", "One seed")]
                                                         + [(m, lab, col, "12 hours, JWST + HST together") for m, lab, col in SROWS]),
                                   "xTitle": "Headline: χ²/N over held-out HST pixels at signal-to-noise 5 and above in the first-seed control's prediction; lower is better",
                                   "aria": "Headline held-out score on HST for two seeds of the control and of the fit with latents and state"}

        def cell(src, key):
            r = src["all"][HEAD].get(key)
            return "–" if r is None else f"{r['value']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]".replace("-", "−")

        def head(src, m, nd=3):
            r = src["all"][HEAD][m]
            return f"{r['value']:.{nd}f} [{f2(r['lo'])}, {f2(r['hi'])}]"

        t_seed = ("<div class='wide-table'><table><thead><tr><th>Fit</th><th>Held-out JWST, seed 0</th><th>Held-out JWST, seed 1</th><th>JWST: seed 1 − seed 0, paired</th>"
                  "<th>Held-out HST, seed 0</th><th>Held-out HST, seed 1</th></tr></thead><tbody>"
                  f"<tr><th>Control, free spectra</th><td>{head(SJ, 'ctrl')}</td><td>{head(SJ, 'ctrl_s1')}</td><td>{cell(SJ, 'ctrl_s1-ctrl')}</td>"
                  f"<td>{head(SH, 'ctrl', 2)}</td><td>{head(SH, 'ctrl_s1', 2)}</td></tr>"
                  f"<tr><th>6 latents + state</th><td>{head(SJ, 'lat_state')}</td><td>{head(SJ, 'lat_state_s1')}</td><td>{cell(SJL, 'lat_state_s1-lat_state')}</td>"
                  f"<td>{head(SH, 'lat_state', 2)}</td><td>{head(SH, 'lat_state_s1', 2)}</td></tr>"
                  f"<tr><th>JWST: latents + state − control, same seed, paired</th><td>{cell(SJ, 'lat_state-ctrl')}</td><td>{cell(SJ1, 'lat_state_s1-ctrl_s1')}</td><td></td><td></td><td></td></tr>"
                  "</tbody></table></div>")
        seeds_html = f"""
  <h3>A second seed of two fits (26 November): what holds and what does not</h3>
  <p>The control and the fit with six latents and the state were run again on the cluster with another seed and nothing else changed: same held-out exposures, same code, 12 hours. The seed sets where the items start, the order of the mini-batches and the start of the networks. Two seeds give a range, not a variance.</p>
  {fig("os4_seeds_jwst", "Two seeds of two fits, 24 held-out JWST exposures", "Each row is one fit with its 68% interval over dither groups.",
       "Same pixels for every row. The two seeds of the fit with latents nearly coincide; the two seeds of the control differ by 0.045.")}
  <p>{N.get("seeds_jwst", "")}</p>
  {fig("os4_seeds_hst", "Two seeds of two fits, 15 held-out HST WFC3/IR exposures", "Each row is one fit with its 68% interval over dither groups.",
       "Classes from the first-seed control's own prediction; pipeline error rescaled per exposure on blank sky.")}
  <p>{N.get("seeds_hst", "")}</p>
  <p class='tcap'>Reduced chi-square χ²/N at signal-to-noise 5 and above, pipeline error, with 68% intervals over dither groups</p>
  {t_seed}
  {img("os4_seeds_hst_resid.png", "Residual maps of two held-out HST exposures for two seeds of two fits",
       "Two held-out HST exposures (F140W above, F125W below). Left to right: the data; then (data − model) / error for the control with seed 0 and seed 1, and for six latents with the state with seed 0 and seed 1. The misfit sits on a few compact bright sources and changes with the seed.")}"""

    sec = f"""
<section id="latent">
  <h2>One latent sky: the nine 12-hour fits</h2>
  <p>{N.get("intro", "")}</p>
  <div class="how">
    <h3>What each fit is</h3>
    <p><strong>Control.</strong> Every item has 12 free spectral coefficients; kernel and throughput have one small correction per exposure. This is the model of the earlier sections, given 12 hours.</p>
    <p><strong>Latents.</strong> Every item has a few latent numbers and one amplitude; one small network, shared by all items, decodes them into the item's spectrum. Nothing in the sky table refers to a filter or an exposure.</p>
    <p><strong>Instrument state.</strong> One learned function of detector, position on the detector, wavelength and time gives 16 numbers; three linear maps read from them a correction to the kernel, to the throughput and a displacement. Each has an amplitude the fit learns; an amplitude that falls to zero means the data did not ask for that correction.</p>
    <p><strong>Noise from the model.</strong> The weights are the blank-sky noise of each exposure plus photon noise computed from the model's own signal, never from the data. The scores below still use the pipeline's error, for every fit.</p>
    <p>Each fit: one 20-arcsecond box, 12 hours on one GPU, about 7,000 to 8,000 steps, one seed (two for the control and for six latents with the state on the cluster, next block). A difference between two single fits is not a finding unless it is well outside the seed-to-seed range.</p>
  </div>
  {seeds_html}
  <h3>Cluster field, held-out JWST exposures</h3>
  {fig("os4_jwst_head", "Headline score on 24 held-out JWST exposures", "Each row is one fit with its 68% interval; the vertical line marks the 12-hour control.",
       "All six 12-hour fits use JWST and HST together. Same pixels for every row.")}
  <p>{N.get("jwst", "")}</p>
  {fig("os4_jwst_cls", "Score by brightness class, held-out JWST", Y_NOTE, "Same pixels for every method.")}
  <p class='tcap'>Reduced chi-square χ²/N per brightness class, pipeline error, no offset fitted (headline with its 68% interval over dither groups)</p>
  {t_j}
  <p class='tcap'>Paired difference in χ²/N from JWST fitted alone for 400 minutes (negative is better than alone)</p>
  {alone(JA, "JWST alone")}
  <h3>Cluster field, held-out HST exposures</h3>
  {fig("os4_hst_head", "Headline score on 15 held-out HST WFC3/IR exposures", "Each row is one fit with its 68% interval; the vertical line marks the 12-hour control.",
       "HST has no protocol mask, so the classes come from the control's own prediction and the noise is the pipeline's error rescaled per exposure on blank sky.")}
  <p>{N.get("hst", "")}</p>
  <p class='tcap'>Reduced chi-square χ²/N per brightness class of the control's prediction, rescaled pipeline error</p>
  {t_h}
  <p class='tcap'>Paired difference in χ²/N from HST fitted alone for 200 minutes (classes from that fit's prediction; negative is better than alone)</p>
  {alone(HA, "HST alone")}
  <h3>LMC field</h3>
  {fig("os4_lmc_cls", "Score by brightness class, 20 held-out LMC exposures", Y_NOTE, "Same pixels for every method. The bad exposure is out of all three 12-hour fits.")}
  <p>{N.get("lmc", "")}</p>
  <p class='tcap'>Reduced chi-square χ²/N per brightness class, pipeline error, no offset fitted</p>
  {t_l}
  {obs_html}
  <h3>Which corrections of the instrument state the data kept</h3>
  <p>{N.get("state", "")}</p>
  <p class='tcap'>Amplitude of each field of the state at the end of the fit (root mean square of the correction)</p>
  {t_tau}
  <h3>Is the noise right?</h3>
  <p>{N.get("noise", "")}</p>
  <p class='tcap'>Pulls of the held-out pixels valid in every fit: NMAD (1 is ideal) and fraction beyond 5σ, cluster field</p>
  {t_pulls}
  <p class='tcap'>The same on the LMC field</p>
  {t_pulls_l}
  <h3>The fit weighted by its own noise: a fault in my prediction step, found and fixed</h3>
  <p>{N.get("stripes", "")}</p>
  {img("os4_stripes_lmc.png", "Residual maps of two held-out LMC exposures for two fits",
       "Two held-out LMC exposures. Left to right: the data; the pulls of the fit with latents and state; the pulls of the fit weighted by its own noise, as first predicted; the difference of the two models over the pipeline error. The lines follow detector rows and columns through bright stars.")}
  <h3>What limits these results</h3>
  <ul class="plain">{''.join(f"<li>{x}</li>" for x in N.get("limits", []))}</ul>
</section>"""
    return sec, N.get("findings", [])
