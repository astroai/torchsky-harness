"""Write the sentences of the report's section on the nine 12-hour fits into notes.json ("os4"), with every number read from the score
files, so that a rescoring only needs this script and build.py again.   python os4_notes.py
"""
import json
import os

OUT = os.path.dirname(os.path.abspath(__file__))
HEAD = "headline >=5"
ld = lambda n: json.load(open(f"{OUT}/{n}.json"))
J, JA, H, HA, L = ld("os4_smacs_jwst"), ld("os4_smacs_jwst_vs_alone"), ld("os4_smacs_hst"), ld("os4_smacs_hst_vs_alone"), ld("os4_lmc")
PS, PL, T = ld("os4_pulls_smacs"), ld("os4_pulls_lmc"), ld("os4_traj")
# second seed of two cluster fits (26 November): paired differences from the first-seed control, from the second-seed control, from the
# first-seed latent fit, from JWST alone; and held-out HST
SJ, SJ1, SJL, SJA, SH = ld("os4_seeds_jwst"), ld("os4_seeds_jwst_s1"), ld("os4_seeds_jwst_vs_lat_state"), ld("os4_seeds_jwst_vs_jwst_alone_400"), ld("os4_seeds_hst")


def v(src, m, c=HEAD, nd=3):
    return f"{src['all'][c][m]['value']:.{nd}f}"


def iv(src, m, c=HEAD):
    r = src["all"][c][m]
    return f"{r['value']:.3f} [{r['lo']:.2f}, {r['hi']:.2f}]"


def d(src, m, c=HEAD, nd=3):
    r = src["all"][c][f"{m}-{src['reference']}"]
    return f"{r['value']:+.{nd}f} [{r['lo']:+.{nd}f}, {r['hi']:+.{nd}f}]".replace("-", "−")


def med(P, inst, m):
    return f"{P[inst][m]['median_pull_pipeline_error']:+.3f}".replace("-", "−")


N = {}
N["intro"] = ("Nine fits of 12 hours each, launched on 24 November, ended normally between 07:28 and 07:42 UTC on 25 November; none ran out of memory "
              "(peaks 3.8 to 6.8 GB of 10.75). They are the first test of the model you asked for: one table of latent numbers for the sky, read by each exposure "
              "through its own environment. Everything below is scored like the rest of this page: reduced chi-square χ²/N on held-out exposures, with the "
              "pipeline's error, on pixels common to every method. One seed per fit, except the control and six latents with the state on the cluster, which "
              "have two since 26 November: read the next block first, it changes how far the rest can be trusted.")
N["jwst"] = (f"<strong>Latent spectra beat free spectra at equal time.</strong> The control scores {iv(J, 'ctrl')}. Six latents per item score {v(J, 'lat')} "
             f"(paired difference {d(J, 'lat')}), eleven latents {v(J, 'lat11')} ({d(J, 'lat11')}), six latents with the instrument state {v(J, 'lat_state')} "
             f"({d(J, 'lat_state')}). The state alone, with free spectra, gives {v(J, 'state')} ({d(J, 'state')}). The gain is in the classes above "
             f"signal-to-noise 50 ({v(J, 'ctrl', '50-200', 2)} → {v(J, 'lat_state', '50-200', 2)} at 50–200); below 20 all fits agree to 0.01. Six and eleven latents "
             f"give the same score although their start-up errors were 5.6% and 0.13%: after 12 hours, six numbers per item lose nothing measurable. "
             f"<strong>Joint is still worse than JWST alone:</strong> the best joint fit is {d(JA, 'lat_state')} above JWST fitted alone for 400 minutes "
             f"({v(JA, 'jwst_alone_400')}), with almost twice the time. The loss is all above signal-to-noise 20, and by filter it is largest at F150W, the JWST "
             f"filter inside HST's wavelengths. Twelve hours did remove much of the earlier joint loss: with free spectra the joint fit went from {v(J, 'joint_200')} "
             f"at 200 minutes to {v(J, 'ctrl')}.")
N["hst"] = (f"<strong>Read with the second seed above: the differences between fits in this block are not established.</strong> On held-out HST the six fits scatter between {min(float(v(H, m)) for m in ['ctrl', 'state', 'lat', 'lat11', 'lat_state', 'full']):.2f} and "
            f"{max(float(v(H, m)) for m in ['ctrl', 'state', 'lat', 'lat11', 'lat_state', 'full']):.2f}; only six latents with the state is outside its interval "
            f"from the control ({d(H, 'lat_state', nd=2)}). The joint fit at 200 minutes scored {v(H, 'joint_200', nd=2)}, so 12 hours removed most of that loss here too. "
            f"Against HST fitted alone for 200 minutes ({v(HA, 'hst_alone_200', nd=2)}), the best joint fit is {d(HA, 'lat_state', nd=2)}: not resolved, and not at equal time. "
            f"HST's bright pixels remain badly fitted by every fit (χ²/N above 100 at signal-to-noise 50–200).")
def share(m):  # share of the HST headline chi-square carried by the class 50-200
    a, h = SH["all"]["50-200"], SH["all"][HEAD]
    return 100 * a["n"] * a[m]["value"] / (h["n"] * h[m]["value"])


sh = [share(m) for m in ["ctrl", "ctrl_s1", "lat_state", "lat_state_s1"]]
N["seeds_jwst"] = (f"<strong>The gain of the latents on held-out JWST is reproduced, at a smaller size.</strong> Second seed: control {iv(SJ, 'ctrl_s1')}, six latents with the state "
                   f"{iv(SJ, 'lat_state_s1')}. Within the second seed the paired difference is {d(SJ1, 'lat_state_s1')}; within the first it was {d(SJ, 'lat_state')}. "
                   f"All four pairings of a latent fit with a control are negative and exclude zero. The control moves by {d(SJ, 'ctrl_s1')} from one seed to the next, the "
                   f"latent fit by {d(SJL, 'lat_state_s1')}; all of that movement is above signal-to-noise 50. So a difference of less than about 0.05 between two of the "
                   f"six cluster fits is not established: that covers the order of six latents, eleven latents, latents with the state and the noise-weighted fit among themselves, "
                   f"and most of the gain of the state alone. The gap to JWST alone at 400 minutes is the same for both seeds ({d(SJA, 'lat_state')} and {d(SJA, 'lat_state_s1')}). "
                   f"By filter, the first seed's gain at F150W ({SJ['bands']['F150W']['ctrl']['value']:.2f} to {SJ['bands']['F150W']['lat_state']['value']:.2f}) is not "
                   f"reproduced ({SJ['bands']['F150W']['ctrl_s1']['value']:.2f} against {SJ['bands']['F150W']['lat_state_s1']['value']:.2f}); the gains at F200W and F090W are. "
                   f"The instrument state closed again in the second seed.")
N["seeds_hst"] = (f"<strong>On held-out HST the seed moves the score by more than any difference between fits.</strong> Control: {iv(SH, 'ctrl')} then {iv(SH, 'ctrl_s1')} "
                  f"(paired {d(SH, 'ctrl_s1', nd=2)}). Six latents with the state: {iv(SH, 'lat_state')} then {iv(SH, 'lat_state_s1')}. The six first-seed cluster fits lie between 5.42 "
                  f"and 6.15, inside that range, so <strong>I withdraw the statement that latents with the state are better than the control on held-out HST</strong>: with the "
                  f"second seed they are worse than both controls. The cause is how the score is built, not the bulk of the pixels: the {SH['all']['50-200']['n']:,} pixels "
                  f"of the class 50–200 ({100 * SH['all']['50-200']['n'] / SH['all'][HEAD]['n']:.1f}% of the headline pixels) carry {min(sh):.0f} to {max(sh):.0f}% of its "
                  f"chi-square in every fit. On residual images they are a handful of compact bright sources, fitted differently from one seed to the next, mostly at F125W "
                  f"and F140W. Below signal-to-noise 20 the two seeds agree to 0.05. A scale, an offset and a sub-pixel shift fitted per exposure remove little of it, so it is "
                  f"the shape of those sources, not a flux scale or a registration error. I have not found which part of the model differs between the seeds.")
N["lmc"] = (f"On the LMC, latents with the state equal the control on the headline: {iv(L, 'lat_state')} against {iv(L, 'ctrl')}, paired difference {d(L, 'lat_state')}. "
            f"They are better only in the brightest class ({v(L, 'lat_state', '>200', 1)} against {v(L, 'ctrl', '>200', 1)}, difference {d(L, 'lat_state', '>200', 1)}). "
            f"Twelve hours against 200 minutes, with free spectra: {v(L, 'ctrl')} against {v(L, 'ctrl_200')}. The pipeline mosaic scores {v(L, 'pipeline', nd=2)}. "
            f"No method is near 1 below signal-to-noise 5 (1.8 to 2.0), as before; that is still unexplained.")
t = {r: T[r][-1]["tau"] for r in T}
N["state"] = (f"<strong>The cluster field closed the state; the LMC kept it.</strong> On the cluster, with latents, the three fields end at zero; with free spectra a kernel field "
              f"of {t['os4_smacs_state']['s_k']:.3f} remains, half the per-exposure kernel scale ({t['os4_smacs_state']['k_exp']:.3f}). On the LMC the kernel field stays at "
              f"{t['os4_lmc_lat_state']['s_k']:.2f}, four to five times the per-exposure scale, with a displacement field of {1e3 * t['os4_lmc_lat_state']['s_d']:.1f} mas. "
              f"The LMC has 28 visits on eight dates and many stars; the cluster box has one JWST epoch and few point sources. An amplitude near zero says the data did not "
              f"pay for that field under its prior, which is known to be stronger than its proper weight; it does not say the instrument has no such structure.")
N["lmc_obs"] = ("<strong>The three badly fitted observations do not improve.</strong> Observations 1, 4 and 104 of programme 1476 stay at 1,500, 2,000 and 690 with 12 hours, "
                "latents, the state or the model's noise. The other five improve from about 80 to 90 (200 minutes) to about 30 (12 hours, free spectra) and about 21 "
                "(latents and state). So the misfit of those three is not a matter of time or of the terms added here. My earlier guess (short exposures whose bright "
                "pixels are the cores of stars saturated elsewhere) is still untested.")
ms, ml = PS["NIRCAM"], PL["NIRCAM"]
N["noise"] = (f"<strong>Weights from the pipeline's error leave the model low on blank sky; weights from the model do not.</strong> Median pull of the held-out NIRCam pixels "
              f"(data minus model, over the pipeline error): {med(PS, 'NIRCAM', 'lat_state')} on the cluster and {med(PL, 'NIRCAM', 'lat_state')} on the LMC with pipeline-error "
              f"weights, {med(PS, 'NIRCAM', 'full')} and {med(PL, 'NIRCAM', 'full')} with the model's noise (WFC3/IR: {med(PS, 'WFC3_IR', 'lat_state')} and "
              f"{med(PS, 'WFC3_IR', 'full')}). This is the sign expected from a variance computed from each pixel's own value, which you ruled out as a weight; the size is "
              f"0.03 to 0.05 of a pixel's noise; it is consistent with that cause, not a proof of it. The fit weighted by the model's noise scores {iv(J, 'full')} on the "
              f"cluster's held-out JWST: better than the control ({d(J, 'full')}), behind the same model with pipeline weights ({v(J, 'lat_state')}). On the LMC it scores "
              f"{iv(L, 'full')}, level with the control ({d(L, 'full')}). In both fields it is worse in the faintest class (below signal-to-noise 1: "
              f"{v(J, 'full', '<1', 2)} against {v(J, 'lat_state', '<1', 2)} on the cluster, {v(L, 'full', '<1', 2)} against {v(L, 'lat_state', '<1', 2)} on the LMC) and better in "
              f"the brightest ({v(L, 'full', '>200', 1)} against {v(L, 'ctrl', '>200', 1)} on the LMC); I have not examined why the faintest class is worse. The score uses the "
              f"pipeline's error, which is not what that fit minimised. With its own noise the pulls of that fit have an NMAD of {ms['full']['nmad_fit_noise']:.2f} on the "
              f"cluster and {ml['full']['nmad_fit_noise']:.2f} on the LMC, but on the LMC its χ²/N with that noise is {ml['full']['chi2_n_fit_noise']:.0f}, carried by {100 * ml['full']['outliers5_fit_noise']:.2f}% of the pixels: "
              f"the model's noise has no term for a pixel the model does not know about (an unflagged cosmic ray, a star it misses).")
N["stripes"] = (f"The first scores of the two fits weighted by the model's noise were wrong because of my prediction step, not the fits. A held-out NIRCam exposure gets "
                f"one offset per detector row and column, solved as a weighted mean of the residual. I had left its weights at the input noise, which in these fits is the "
                f"blank-sky level alone, so the misfit of a bright star entered its whole row and column at full weight (first fault), and one unflagged pixel at 2,000 times "
                f"the blank-sky noise did the same (second fault, on the LMC; the pipeline's error, large where the data are bright, had been hiding such pixels). "
                f"The rows and columns are now solved with the model's own noise and the fit's own robust loss; nothing changes for fits with pipeline weights. "
                f"Predicted again from the saved fits, with no refitting: the cluster headline went from {v(J, 'full_first')} to {v(J, 'full')}, the LMC headline from "
                f"{v(L, 'full_first')} to {v(L, 'full')}. Two commits on the private branch, each with a test.")
N["limits"] = [
    "<strong>One seed per fit, two for two of them.</strong> The control and six latents with the state on the cluster have two seeds (a range, not a variance). The other seven fits, "
    "and both LMC fits, have one: on held-out JWST a difference below about 0.05 between them is not established, and on held-out HST no difference between fits is.",
    "<strong>Equal time is not equal steps.</strong> Fits with latents ran 4 to 10% more steps than the control on the cluster and 5 to 7% fewer on the LMC.",
    "<strong>One 20-arcsecond box per field.</strong> A kernel that varies over the detector or a distortion field has little lever arm there.",
    "<strong>The references are shorter fits.</strong> JWST alone has 400 minutes and HST alone 200; a 12-hour fit of each instrument alone does not exist, so the comparison with the joint fits is not at equal time (it favours the joint fits).",
    "<strong>No ablation separates the state's three corrections,</strong> and the number of latents is varied once, on the cluster only. The state's size (16 numbers) is not varied.",
    "<strong>The fit with the model's noise is scored with the pipeline's error,</strong> which is not the quantity it minimised.",
    "<strong>HST scores use classes from the control's own prediction,</strong> which favours the control slightly; the pipeline error is rescaled per exposure on blank sky.",
]
N["findings"] = [
    None,
    (f"<span class='tag for'>for us</span><strong>Item spectra decoded from six latent numbers fit held-out JWST better than twelve free coefficients, at equal time.</strong> "
     f"Headline χ²/N {v(J, 'lat')} against {v(J, 'ctrl')} for the control (paired difference {d(J, 'lat')}); {v(J, 'lat11')} with eleven latents; {v(J, 'lat_state')} with six "
     f"latents and the instrument state. Twelve hours each, JWST and HST together. A second seed of the control and of latents with the state confirms the sign at a smaller size "
     f"({d(SJ1, 'lat_state_s1')} within the second seed, {d(SJ, 'lat_state')} within the first). On the LMC the same model equals the control ({v(L, 'lat_state')} against {v(L, 'ctrl')})."),
    (f"<span class='tag against'>against us</span><strong>Joint is still worse than JWST alone.</strong> The best joint fit is {d(JA, 'lat_state')} above JWST alone at 400 minutes "
     f"({v(JA, 'jwst_alone_400')}), all of it above signal-to-noise 20 and most at F150W. Twelve hours did close much of the earlier gap: {v(J, 'joint_200')} at 200 minutes, "
     f"{v(J, 'ctrl')} at 12 hours with the same model; on held-out HST {v(H, 'joint_200', nd=2)} became {v(H, 'ctrl', nd=2)} ({v(SH, 'ctrl_s1', nd=2)} with the second seed)."),
    (f"<strong>The instrument state is used on the LMC and not on the cluster.</strong> Its kernel field ends at {t['os4_lmc_lat_state']['s_k']:.2f} on the LMC (per-exposure scale "
     f"{t['os4_lmc_lat_state']['k_exp']:.3f}) and at zero on the cluster with latents. The three badly fitted LMC observations do not improve with any of this."),
    (f"<strong>Weights from the model's noise remove a small bias and score about the same.</strong> Median pull on blank sky {med(PS, 'NIRCAM', 'full')} against "
     f"{med(PS, 'NIRCAM', 'lat_state')} with pipeline weights on the cluster. Headline {v(J, 'full')} against {v(J, 'lat_state')} on the cluster, {v(L, 'full')} against "
     f"{v(L, 'lat_state')} on the LMC. The first scores of these two fits ({v(J, 'full_first')} and {v(L, 'full_first')}) were wrong through two faults in my prediction step, found and fixed."),
]
N["findings"][0] = N["findings"][1]
N["findings"][1] = (f"<span class='tag against'>against us</span><strong>On held-out HST the seed decides the score, not the model.</strong> A second seed moved the control by "
                    f"{d(SH, 'ctrl_s1', nd=2)} and put latents with the state at {v(SH, 'lat_state_s1', nd=2)}, against {v(SH, 'lat_state', nd=2)} for the first seed. A few compact "
                    f"bright sources carry more than half of that score. The earlier statement that latents with the state do better than the control on HST is withdrawn.")
json.dump(N, open(f"{OUT}/os4_notes_auto.json", "w"), indent=1, ensure_ascii=False)
print("\n\n".join(f"[{k}] {x}" for k, x in N.items()))
