"""One page for the decision of 30 November: what rules births, every metric, images.

Run (Pixi, test environment):  python -I make_page.py
Reads fit_session.log (the running fit), ../render_smacs_v4_static1/metrics.json, fig/, and
../varfix_check/check_varfix.json; writes births_decision_30nov.html beside this script.
"""

from __future__ import annotations

import base64
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent

# ------------------------------------------------------------------ the running fit, per round
pat = re.compile(
    r"\[stage1 r=\s*(\d+)\] atoms=(\d+) \(pts=(\d+)\) \+(\d+)/-(\d+) excess=([+\-\d.]+) minL=([\d.]+) "
    r"2nll=([\d.]+) kkt=([\d.e+\-]+) dt=([\d.]+)s \| peaks=(\d+) new=(\d+) undone=(\d+) old_removed=(\d+)(.*)"
)
rounds = []
for line in (HERE / "fit_session.log").read_text().splitlines():
    m = pat.search(line)
    if m:
        g = m.groups()
        rounds.append(
            dict(r=int(g[0]), atoms=int(g[1]), pts=int(g[2]), excess=float(g[5]), minl=float(g[6]), nll=float(g[7]) / 1e9,
                 kkt=float(g[8]), dt=float(g[9]), peaks=int(g[10]), new=int(g[11]), undone=int(g[12]), old=int(g[13]),
                 conv="not-converged" not in g[14])
        )
total_h = sum(r["dt"] for r in rounds) / 3600.0

# ------------------------------------------------------------------ small multiples, inline SVG
SER = ("var(--s1)", "var(--s2)", "var(--s3)")


def chart(title, unit, series, log=False, w=330, h=200):
    """series: list of (name, [values]). One axis; direct labels at the line ends; a title per point."""
    L, R, T, B = 46, 92, 30, 26
    xs = [r["r"] for r in rounds]
    vals = [v for _, vs in series for v in vs if v is not None and (v > 0 or not log)]
    lo, hi = (min(vals), max(vals)) if vals else (0, 1)
    if log:
        lo, hi = math.log10(lo) - 0.08, math.log10(hi) + 0.08
    else:
        lo, hi = 0.0, hi * 1.08

    def X(i):
        return L + (w - L - R) * (i - xs[0]) / max(xs[-1] - xs[0], 1)

    def Y(v):
        t = math.log10(v) if log else v
        return T + (h - T - B) * (1 - (t - lo) / max(hi - lo, 1e-12))

    def fmt(v):
        if v >= 1000:
            return f"{v:,.0f}"
        return f"{v:.3g}"

    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{title}"><text x="{L}" y="14" class="ct">{title}</text>']
    ticks = [10 ** k for k in range(math.floor(lo), math.ceil(hi) + 1)] if log else [hi / 1.08 * f for f in (0, 0.5, 1.0)]
    for tv in ticks:
        if log and not (lo <= math.log10(tv) <= hi):
            continue
        y = Y(tv)
        out.append(f'<line x1="{L}" x2="{w - R}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/><text x="{L - 6}" y="{y + 3:.1f}" class="tk" text-anchor="end">{fmt(tv)}</text>')
    for i in xs:
        out.append(f'<text x="{X(i):.1f}" y="{h - 8}" class="tk" text-anchor="middle">{i}</text>')
    out.append(f'<text x="{w - R}" y="{h - 8}" class="tk" text-anchor="start" dx="8">round</text>')
    ends = []
    for k, (name, vs) in enumerate(series):
        pts = [(X(i), Y(v), v, i) for i, v in zip(xs, vs) if v is not None and (v > 0 or not log)]
        if not pts:
            continue
        out.append(f'<polyline fill="none" stroke="{SER[k]}" stroke-width="2" stroke-linejoin="round" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts)}"/>')
        for x, y, v, i in pts:
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{SER[k]}" stroke="var(--card)" stroke-width="2"><title>{name}, round {i}: {fmt(v)} {unit}</title></circle>')
        ends.append([pts[-1][1], name, k])
    ends.sort()
    for j in range(1, len(ends)):
        if ends[j][0] - ends[j - 1][0] < 12:
            ends[j][0] = ends[j - 1][0] + 12
    for y, name, k in ends:
        out.append(f'<rect x="{w - R + 8}" y="{y - 4:.1f}" width="8" height="8" rx="2" fill="{SER[k]}"/><text x="{w - R + 20}" y="{y + 3:.1f}" class="lb">{name}</text>')
    out.append("</svg>")
    return "".join(out)


charts = "".join(
    f'<div class="chart">{c}</div>'
    for c in (
        chart("Atoms at the end of the round", "atoms", [("all", [r["atoms"] for r in rounds]), ("points", [r["pts"] for r in rounds])]),
        chart("Peaks above threshold", "peaks", [("peaks", [r["peaks"] for r in rounds])]),
        chart("Births and removals", "atoms", [("born", [r["new"] for r in rounds]), ("undone", [r["undone"] for r in rounds]), ("older removed", [r["old"] for r in rounds])]),
        chart("Training objective, 2nll (billions), log scale", "billion", [("2nll", [r["nll"] for r in rounds])], log=True),
        chart("Worst weight from its optimum (its own sigma), log scale", "sigma", [("distance", [r["kkt"] for r in rounds])], log=True),
        chart("Time of a round (minutes)", "min", [("time", [r["dt"] / 60.0 for r in rounds])]),
    )
)
round_rows = "".join(
    f"<tr><th>{r['r']}</th><td>{r['peaks']:,}</td><td>{r['new']:,}</td><td>{r['undone']:,}</td><td>{100 * r['undone'] / max(r['new'], 1):.0f}%</td>"
    f"<td>{r['old']:,}</td><td>{r['atoms']:,}</td><td>{r['pts']:,}</td><td>{r['atoms'] - r['pts']:,}</td><td>{r['excess']:,.0f}</td>"
    f"<td>{r['minl']:.2f}</td><td>{r['nll']:.2f}</td><td>{r['kkt']:,.0f}</td><td>{'yes' if r['conv'] else 'no'}</td><td>{r['dt'] / 60:.0f}</td></tr>"
    for r in rounds
)

# ------------------------------------------------------------------ the rendered capped fit
met = json.loads((RES / "render_smacs_v4_static1" / "metrics.json").read_text())
exp_rows = ""
for e in met["exposures"]:
    exp_rows += (
        f"<tr><th>{'training' if e['split'] == 'train' else 'held out'}</th><td class='l'>{e['instrument'].replace('_', ' ')} {e['filter']}</td><td class='l'><code>{e['rootname']}</code></td>"
        f"<td>{e['n']:,}</td><td>{e['red_chi2']:,.1f}</td><td>{e['pull_nmad']:.2f}</td><td>{100 * e['frac_abs_pull_gt5']:.2f}%</td><td>{100 * e['top_0p1pct_share']:.0f}%</td>"
        f"<td>{e['shift_pix_norm']:.2f}</td><td>{e['red_chi2_after_shift_and_level']:,.1f}</td></tr>"
    )
classes = ("<1", "1-5", "5-20", "20-50", "50-200", ">200")
cls_rows = ""
for split, sname in (("train", "training"), ("tune", "held out")):
    for inst in ("NIRCAM", "WFC3_IR"):
        cells = ""
        n_exp = 0
        for c in classes:
            n = s = 0.0
            for e in met["exposures"]:
                if e["split"] == split and e["instrument"] == inst and c in e["classes"]:
                    n += e["classes"][c]["n"]
                    s += e["classes"][c]["n"] * e["classes"][c]["red_chi2"]
            cells += f"<td>{s / n:,.1f} <span class='sub'>({int(n):,})</span></td>" if n else "<td>none</td>"
        n_exp = sum(1 for e in met["exposures"] if e["split"] == split and e["instrument"] == inst)
        cls_rows += f"<tr><th>{inst.replace('_', ' ')}, {sname} ({n_exp} exposures)</th>{cells}</tr>"

figs = json.loads((HERE / "fig" / "figures.json").read_text())
atoms_by_root = {f["root"]: f for f in figs if f["kind"] == "atoms"}


def img(name):
    return "data:image/png;base64," + base64.b64encode((HERE / "fig" / name).read_bytes()).decode()


def figure(root, kind, caption, narrow=False):
    style = ' style="max-width:820px"' if narrow else ""
    return f'<figure{style}><img alt="{caption[:80]}" src="{img(f"{root}_{kind}.png")}"><figcaption>{caption}</figcaption></figure>'


NJ, NH, WT = "jw02736001001_02101_00003_nrcblong", "jw02736001001_02101_00007_nrcblong", "iczgz4kjq"
a_n, a_w = atoms_by_root[NJ], atoms_by_root[WT]

vf = json.loads((RES / "varfix_check" / "check_varfix.json").read_text())
held_rows = ""
for key, name in (("<1", "below 1"), ("1-5", "1 to 5"), ("5-20", "5 to 20"), ("20-50", "20 to 50"), ("headline >=5", "5 and above")):
    c = vf["table"][key]
    held_rows += (
        f"<tr><th>{name}</th><td>{c['v3_ctrl']['n']:,}</td><td>{c['v3_ctrl']['mean_lpd_fix']:.3f} <span class='sub'>({c['v3_ctrl']['red_chi2_fix']:.2f})</span></td>"
        f"<td>{c['v7_v4_s1']['mean_lpd_fix']:.3f} <span class='sub'>({c['v7_v4_s1']['red_chi2_fix']:.2f})</span></td></tr>"
    )

last = rounds[-1]
html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>What rules the births</title>
<style>
:root {{ --bg:#fbfaf7; --fg:#0b0b0b; --mut:#52514e; --line:#dcd7cd; --card:#fcfcfb; --acc:#9a3b1f; --ctl:#f1eee6; --s1:#2a78d6; --s2:#eb6834; --s3:#1baf7a; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#141413; --fg:#f0efec; --mut:#c3c2b7; --line:#3a3936; --card:#1a1a19; --acc:#e58b6a; --ctl:#242422; --s1:#3987e5; --s2:#d95926; --s3:#199e70; }} }}
:root[data-theme="dark"] {{ --bg:#141413; --fg:#f0efec; --mut:#c3c2b7; --line:#3a3936; --card:#1a1a19; --acc:#e58b6a; --ctl:#242422; --s1:#3987e5; --s2:#d95926; --s3:#199e70; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--fg); font:16px/1.55 Georgia, 'Iowan Old Style', serif; }}
main {{ max-width:1120px; margin:0 auto; padding:28px 16px 64px; }}
h1 {{ font-size:1.75rem; line-height:1.2; margin:0 0 6px; }}
h2 {{ font-size:1.22rem; margin:40px 0 8px; padding-top:14px; border-top:1px solid var(--line); }}
h3 {{ font-size:1.02rem; margin:22px 0 6px; }}
p, li {{ max-width:76ch; }}
.lead {{ font-size:1.08rem; }}
.meta, .sub, .note, figcaption {{ color:var(--mut); }}
.meta, .note, figcaption {{ font-size:.9rem; }}
.wrap {{ overflow-x:auto; background:var(--card); border:1px solid var(--line); border-radius:8px; margin:12px 0; }}
table {{ border-collapse:collapse; width:100%; font:13.5px/1.4 ui-sans-serif, system-ui, sans-serif; font-variant-numeric:tabular-nums; }}
th, td {{ padding:7px 10px; border-bottom:1px solid var(--line); text-align:right; vertical-align:top; }}
thead th {{ color:var(--mut); font-weight:600; vertical-align:bottom; }}
tbody th, td.l, thead th.l {{ text-align:left; font-weight:500; }}
td.t {{ text-align:left; white-space:normal; min-width:16ch; }}
tr:last-child td, tr:last-child th {{ border-bottom:0; }}
.hand {{ color:var(--acc); font-weight:600; }}
.charts {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(300px, 1fr)); gap:10px; margin:12px 0; }}
.chart {{ background:var(--card); border:1px solid var(--line); border-radius:8px; padding:6px; }}
svg {{ width:100%; height:auto; display:block; }}
svg text {{ font:11px ui-sans-serif, system-ui, sans-serif; fill:var(--mut); }}
svg .ct {{ font-size:12px; font-weight:600; fill:var(--fg); }}
svg .lb {{ fill:var(--fg); }}
svg .grid {{ stroke:var(--line); stroke-width:1; }}
figure {{ margin:16px 0; }}
figure img {{ width:100%; height:auto; border:1px solid var(--line); border-radius:8px; background:#fff; }}
.opts li {{ margin-bottom:6px; }}
code {{ font-size:.86em; }}
</style></head><body><main>
<h1>What rules the births, and what the fits look like</h1>
<p class="meta">30 November 2026 · SMACS 0723, NIRCam F277W and WFC3 F160W · the running fit <code>gd1azzip</code>, and the last saved fit rendered on full detectors (<code>onhy3tag</code>) · local only</p>
<p class="lead">Births follow one principled test, the gain of a trial atom against a threshold, wrapped in about ten rules set by hand. On real data three of those rules decide where atoms go: the largest gain is served first, nothing can be born outside the first exposure's footprint, and the kernel is fixed. The images show the result: 100 to 250 atoms around a bright star, sources in the WFC3 frames that no atom may reach, and faint galaxies left unborn.</p>
<p>The images are of the last <em>saved</em> fit, the capped one of 28 November (4,861 atoms), because the running fit saves nothing until it ends. The per-round numbers are of the running fit.</p>

<h2>1. What rules a birth</h2>
<p>Section 2.6 gives one test. For a trial atom at a place, with a size, in a band: push the residual back onto it, <i>g</i>; take its information, <i>I</i>; the atom is born if its gain max(<i>g</i>, 0)² / <i>I</i> exceeds the square of the threshold. Everything else below is the code's.</p>
<div class="wrap"><table><thead><tr><th class="l">Rule in the code</th><th class="l">Where it comes from</th><th class="l">Its numbers</th><th class="l">What it does on these data</th></tr></thead><tbody>
<tr><th>The gain against the threshold</th><td class="t">section 2.6, (F11)</td><td class="t">threshold 5.5, <span class="hand">typed</span>; meant to follow from a measured rate of false births</td><td class="t">at 5.5 noise alone gives about 0.02 false point per detector (calculated, not measured): every birth answers real misfit, of the sky or of the instrument</td></tr>
<tr><th>The trial atoms</th><td class="t">section 2.6 asks for the cells of a tree on the sky, at every order</td><td class="t"><span class="hand">six sizes typed</span> (a point, and 0.75 × 1, 2, 4, 8, 16 pixels), round, on the pixel grid of the first exposure</td><td class="t">a size between two of the grid loses up to 6% of its signal-to-noise (calculated); <b>nothing is born outside the first exposure's footprint</b></td></tr>
<tr><th>Peaks</th><td class="t">section 2.6 says "at its peaks"</td><td class="t"><span class="hand">3 × 3 pixels</span>, per size</td><td class="t">a bright star's rings and spikes give peaks of their own</td></tr>
<tr><th>Which peak first</th><td class="t">not in section 2.6</td><td class="t">largest gain first, ties to the widest</td><td class="t">with a cap, the births of a round go to the surroundings of the brightest stars</td></tr>
<tr><th>Two births of one round</th><td class="t">not in section 2.6, which proves "a birth is never undone" for one birth at a time</td><td class="t">kept apart by <span class="hand">max(3, 2.2 × the larger size)</span> pixels; thousands are born at once</td><td class="t">14% to 42% of a round's births are undone in the same round</td></tr>
<tr><th>Against atoms that exist</th><td class="t">section 2.6: the test "may be taken on the gain itself", neighbours free; which form where "is to be measured"</td><td class="t">none within <span class="hand">max(0.75, half the size)</span> pixels of an atom born at the same size; no test against other atoms</td><td class="t">atoms pile up around bright stars; the largest peak stays where an atom already sits</td></tr>
<tr><th>A second band of an atom</th><td class="t">not in section 2.6</td><td class="t">born at <span class="hand">half</span> the squared threshold</td><td class="t">not measured</td></tr>
<tr><th>A cap per round</th><td class="t">not in section 2.6</td><td class="t">512 in the saved fits; none in the running fit</td><td class="t">with it: 4,861 atoms and faint galaxies unborn; without it: {last['atoms']:,} atoms after {last['r']} rounds</td></tr>
<tr><th>After the birth</th><td class="t">section 2.6: weights fitted, places and shapes slid, weights below the threshold removed "the least first, the others refitted after each"</td><td class="t">fits stopped at <span class="hand">50, 140 and 35</span> iterations; a point opens into an extended atom on a score above <span class="hand">20</span>; removals in batches, on a kernel cut at <span class="hand">25 × 25</span> pixels, with <span class="hand">12</span> neighbours and <span class="hand">8</span> exposures at most</td><td class="t">the weight fit has not converged in any round of the running fit</td></tr>
<tr><th>The variance</th><td class="t">section 2.3: it "holds the model's own error", so the threshold rises on a bright core</td><td class="t">model error <span class="hand">1.5%</span> of the light above the sky, typed; the kernel itself is fixed</td><td class="t">not enough around saturated stars: residuals of 6 sigma and more along every spike</td></tr>
</tbody></table></div>
<p><b>What is principled in it:</b> the gain test, the removal by the gain, and no cost in the weight fit. <b>What is not:</b> the family of trial atoms, how births of one round are kept from overlapping, the test against existing atoms, the half threshold, and every number in red. The threshold is principled in form and uncalibrated in value.</p>

<h2>2. The running fit, round by round</h2>
<p>SMACS, 20 training exposures, static, seed 1, the fixed variance law, no cap. {len(rounds)} rounds are done in {total_h:.1f} hours; 12 at most. One seed.</p>
<div class="charts">{charts}</div>
<div class="wrap"><table><thead><tr><th>Round</th><th>Peaks above threshold</th><th>Atoms born</th><th>Births undone in the round</th><th>Share undone</th><th>Older atoms removed</th><th>Atoms at the end</th><th>Points</th><th>Extended</th><th>Largest peak over the threshold (sigma)</th><th>Smallest surviving gain (sigma)</th><th>2nll, training (billions)</th><th>Worst weight from its optimum (sigma)</th><th>Weights converged</th><th>Minutes</th></tr></thead><tbody>
{round_rows}</tbody></table></div>
<ul>
<li>Peaks fall from round 3 on, by a half and then less. Births fall with them, and the share undone rises: by the last round shown most of a round's births do not stay.</li>
<li>The training objective stopped falling near 70 billion. Section 3 shows why: it is held by pixels no birth can reach.</li>
<li>The largest peak has stayed between 1,300 and 1,800 since round 4 while thousands of atoms were born elsewhere. That is what a peak on an existing atom of the same size does, since a duplicate cannot be born; where it is has not been looked at.</li>
</ul>

<h2>3. The last saved fit on full detectors</h2>
<p>The capped fit of 28 November (4,861 atoms) rendered on all 25 exposures under the fixed variance law. One level per exposure is fitted and nothing else. Exposures are placed by cross-correlation, since that fit did not save its own shifts; the last two columns say what a displacement would account for.</p>
<p class="note">Metric: reduced chi-square over the valid pixels of the whole detector (1.00 expected); pull NMAD (1.00 expected); share of pixels more than 5 sigma from the model; share of the chi-square held by the worst 0.1% of pixels.</p>
<div class="wrap"><table><thead><tr><th class="l">Set</th><th class="l">Instrument</th><th class="l">Exposure</th><th>Pixels</th><th>Reduced chi-square</th><th>Pull NMAD</th><th>Beyond 5 sigma</th><th>Chi-square in the worst 0.1%</th><th>Displacement (pixels)</th><th>Reduced chi-square after a displacement and a level</th></tr></thead><tbody>
{exp_rows}</tbody></table></div>
<p>The spread of the pulls is close to 1 on every exposure (1.13 to 1.16 on NIRCam, 0.93 to 1.00 on WFC3): most pixels are fitted. The chi-square is in a few pixels: the worst 0.1% hold half to all of it.</p>
<p class="note">Metric: reduced chi-square by class of the model's own signal over noise, pooled over exposures; pixels in brackets.</p>
<div class="wrap"><table><thead><tr><th class="l">Exposures</th>{''.join(f'<th>{c}</th>' for c in ("below 1", "1 to 5", "5 to 20", "20 to 50", "50 to 200", "above 200"))}</tr></thead><tbody>
{cls_rows}</tbody></table></div>

<h3>NIRCam, a training exposure</h3>
{figure(NJ, "overview", f"Whole detector. The model reproduces the field. Of the {a_n['n_inside']:,} atoms on this detector, {a_n['n_extended']:,} are extended (half of them between {a_n['size_pix_quartiles_extended'][0]:.1f} and {a_n['size_pix_quartiles_extended'][2]:.1f} pixels in size) and {100 * a_n['share_of_atoms_in_densest_5pct_of_64px_cells']:.0f}% sit in the densest 5% of the detector, around the bright stars.")}
{figure(NJ, "zooms", "Four windows chosen by rule. Rows 1 to 3: saturated stars. The core is masked, and 100 to 250 atoms tile the wings and the spikes; the residual alternates along every spike. Row 4: empty sky, fitted to 1.3.", narrow=True)}

<h3>NIRCam, a held-out exposure</h3>
{figure(NH, "overview", "Whole detector of an exposure the fit never saw: reduced chi-square 57, with 94% of it in the worst 0.1% of pixels.")}
{figure(NH, "zooms", "Row 1: near the detector's edge the model's galaxies are displaced and stretched against the data. Rows 2 and 3: the same saturated star, about 245 atoms. Row 4: faint galaxies plainly in the data and no atom on them. Under the cap, births went to star wings before these.", narrow=True)}

<h3>WFC3, a training exposure</h3>
{figure(WT, "overview", f"Whole detector, reduced chi-square 7,672. The atoms (right) cover only part of the frame: outside the footprint of the first NIRCam exposure nothing may be born. The residual is positive almost everywhere (median 1.4 sigma): the level is a mean that sets aside only the pixels far above the model, and 5,054 pixels where the model is far above the data (267 sigma on average) pull it down. Points hold {100 * a_w['flux_share_points']:.0f}% of the model's light here, against {100 * a_n['flux_share_points']:.0f}% on NIRCam.")}
{figure(WT, "zooms", "Row 1: a bright star and galaxies in the data, no atom, mean square near a million: this is what holds the training objective. Rows 2 and 3: a bright star with 155 atoms; the spikes of the data are not in the model and stay in the residual. Row 4: sources at the frame's edge, no atom.", narrow=True)}

<h2>4. Held-out scores so far</h2>
<p>The same capped fit on the 20-arcsecond box, two held-out exposures, against the earlier control fit. One seed, no interval. The running fit has no score yet.</p>
<p class="note">Metric: mean log predictive density, nats per pixel (higher is better); in brackets the reduced chi-square (1.00 expected). Fixed variance law.</p>
<div class="wrap"><table><thead><tr><th class="l">Class (model over noise)</th><th>Pixels</th><th>Earlier control</th><th>Capped fit of 28 November</th></tr></thead><tbody>
{held_rows}</tbody></table></div>

<h2>5. What a principled rule would be</h2>
<ol>
<li><b>One criterion for every move.</b> An atom exists if it lowers minus twice the log-likelihood plus one squared threshold per weight, at refitted weights. Births within a round are accepted largest first, and each accepted birth lowers the gain of the peaks it overlaps by the exact amount (the same algebra as the removal). That one rule replaces the 3 × 3 peak, the separation radius, the duplicate radius and the half threshold.</li>
<li><b>Trial atoms on the sky, over every exposure.</b> The cells of the tree at every order, so that a source seen only by WFC3 can be born.</li>
<li><b>The instrument before the atoms.</b> A kernel that is wrong by more than the variance admits asks for atoms, and the criterion grants them. Either the kernel is learned with the sky (the code has that arm), or its error enters the variance where it is known to be large (saturated stars, spikes), measured on tuning visits and not typed.</li>
<li><b>A threshold from a measured rate.</b> False births per area and per size on pure noise, counted before removal.</li>
</ol>
<p>None of this is built. Items 1 and 2 are changes to the births step; item 3 is the larger one.</p>

<h2>6. The decision</h2>
<ul class="opts">
<li><b>Let the running fit end.</b> About {(12 - last['r']) * last['dt'] / 3600:.0f} more hours at the present rate. It gives the atoms and the held-out scores of an uncapped fit. The images above say what most of its {last['atoms']:,} atoms are likely to be.</li>
<li><b>Stop it now.</b> Its atoms are lost (it saves at the end). The per-round numbers above are kept.</li>
</ul>

<h2>7. Not known, not checked</h2>
<ul>
<li>Where the atoms of the running fit are. The images are of the capped fit.</li>
<li>Why the model is displaced near the detector's edge on the held-out exposure: one shift per exposure where a rotation or a scale is needed, or too few exposures there.</li>
<li>Whether births undone in a round come from overlapping births or from weights that have not converged.</li>
<li>The WFC3 kernel: whether it holds the spikes was read from the images, not from the kernel file.</li>
<li>The level of an exposure is fitted the same way inside the held-out prediction of every saved fit of this solver; how the fit itself sets its levels was not read again.</li>
<li>The LMC is not in this page; its fits had 10 of 25 training exposures unregistered.</li>
</ul>
<p class="note">Files: <code>notes/onesky_latent_sky/work/s2_results/decision_30nov/</code> (this page, its figures and scripts), <code>render_smacs_v4_static1/</code> (metrics and rendered pixels).</p>
</main></body></html>
"""
out = HERE / "births_decision_30nov.html"
out.write_text(html)
print("wrote", out, f"{out.stat().st_size / 1e6:.2f} MB;", len(rounds), "rounds;", f"{total_h:.2f} h")
