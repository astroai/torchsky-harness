# One Sky — Task Tracker

Tracker for the one-sky formulation (version 7 + 7b of `onesky.md` section 2) and tests 1 to 7 of section 11.1. Local only
(`notes/` is git-ignored). Entry point: [`START_HERE.md`](START_HERE.md); dated log: [`HANDOFF.md`](HANDOFF.md).

**Last updated:** 29 November 2026, 21:40 MST (**a SMACS fit is running**, launched on Seb's word, "Yes, launch it": job
`gd1azzip`, section "CANFAR sessions"; before that the cap on births and the stop rule changed, "Yes, do that";
before that the variance law fixed, "Yes, fix it", and checked on real
pixels; before that the SMACS fit of the present solver scored, "Yes, score it", and the scores of the LMC job read). Corrected at 15:40 on Seb's word ("Yes, correct them") by the session that wrote
version 7, after it read the build of 28 November against its own result files, job logs and code (audit entry "28 November
2026 (night)" in `HANDOFF.md`). The tracker as the build session left it is kept in `TASKS_before_audit.md`. Its status lines
("PASS", "DONE", "74/74", "cruising") said more than the files show; do not quote them.

**How to read this file.** A status says what was run, on which data, and what the file shows. A count of unit tests is the
build session's report: the audit did not run the tests again. A number comes with its metric and the file it was read from.
"Not checked" means nobody has verified it since the build.

## State in short

- Version 7 + 7b is built: 20 commits, 62,000 lines, in the private clone `torchsky-lab`, folder `experiments/onesky_v7/`.
- The four fixes of version 7b hold (`check_version7b.py` runs and gives its numbers).
- **No stage-one fit has stopped on the criterion of section 2.6.** Every fit ended at its cap of rounds, with births at the
  cap in every round. Atom counts are set by the cap, not by the data.
- **On held-out exposures the present solver's fits are below the earlier fits.** SMACS (table A): below in every class,
  headline 2.361 against 2.830 nats per pixel once the variance is right; three causes remain identified (a spurious
  source, the level, the placement). LMC (table F): reduced chi-square 6,400 in the headline class for all five fits,
  against 56 for a median of the training exposures: the fits hold about 3,300 atoms on a field of tens of thousands of
  stars.
- **A SMACS fit with both changes is running** (job `gd1azzip`, launched 21:31 MST on 29 November): static, seed 1, no
  cap on births, 12 rounds at most, then its held-out scores. After 6 rounds (7.3 hours): 31,157 atoms, 10,106 peaks
  still above threshold, 42% of the last round's births undone, about 110 minutes a round.
- **What rules the births, with images** (30 November): `work/s2_results/decision_30nov/births_decision_30nov.html`
  and the HANDOFF entry of that morning. The saved capped fit rendered on full detectors puts 100 to 250 atoms around
  each bright star, cannot bear atoms outside the first exposure's footprint (which holds the training objective near
  70 billion), and left faint galaxies unborn. A principled births rule is proposed there; none is built.
- **Two changes to the solver are committed and pushed to the private clone (`67f6cf35`, 30 November):** the variance law (section
  A2) and births without a fixed cap with a stop that is the criterion alone (section A3). The saved fits were made
  before both; no fit has been run with either.
- The SMACS job crashed after one seed. The LMC job ended well after 24.5 hours; none of its fits stopped on its
  criterion (section "CANFAR sessions").
- Tests 3 to 7 exist as unit tests on small simulated data. None is the test that section 11.1 describes.
- Several runs used boxes of 20 to 48 arcseconds (stages S1 and S2). Seb's rule is no experiment on a 20-arcsecond box.
- Nothing is launched, changed or committed without Seb's word.

## Standing guards

- **Privacy.** All one-sky version 7 code lives only in the private clone `/Users/fabbros/src/astroai/torchsky-lab` (branch
  `onesky`, only remote `origin = git@github.com:sfabbro/torchsky-lab.git`). Never in the public `torchsky-harness`,
  `sfabbro/torchsky` or `astroai/torchsky`. Never put `onesky*.md` in git.
- Do not touch unrelated uncommitted work on `torchsky` `main` or `torchsky-harness` `main`.
- **Storage.** Everything of ours on CANFAR is under `/arc/projects/astroai/torchsky/` (`arc:projects/astroai/torchsky/`).
  Never write under `/arc/projects/ots/` or `/arc/projects/hats/`. Never overwrite a script a running job uses. Leave every
  session not named `os3-*` or `torchsky-*` alone. Never print or copy `~/.ssl/cadcproxy.pem`.
- Never run `pytest -n auto` on the Mac (at most `-n 2`, `OMP_NUM_THREADS=2`). Pixi only (`PYTHONNOUSERSITE=1 pixi run ...`).
- **Before writing "PASS" or "DONE" here:** open the gate's code for its threshold, and the log for whether the fit stopped on
  its criterion. No claim below the seed range. Every table names its metric.

## Status by module

Code is under `experiments/onesky_v7/<folder>/` in the private clone. Unit-test counts are the build session's, at commit
`cc33144a`, not run again.

| Module (folder) | What was run | What the files show | State |
|---|---|---|---|
| **Task 1**: re-verify section 2 | Version 7 (27 Nov), then four fixes, "7b" (`check_version7b.py`) | The four fixes are right; three correct errors of version 7 (births by the score loop on counts; a cut at 5 standard deviations would discard single photons; the marginal pair of (F12) does not add when a nuisance is shared) | Done. Seb's acceptance of 7 + 7b: not heard |
| **Protocol v2** (`protocol_v2`) | Header audit (SMACS 209, LMC 1,032 exposures), frozen splits train / tune / untouched, scorer; 7 unit tests | No launcher reads the `untouched` set (the flag `--include-untouched` exists and is never passed). The scorer's class table for images was checked on one job (table A): recomputed from the saved pixels outside the scorer, difference 0. Its bootstrap, its rare-event rule and its other data kinds were not checked | Built; class table checked once |
| **Test 1**: the calculus of (F6) (`test1_f6`) | Timing on a GPU at 2048 × 2048; accuracy on 96 × 96 stamps on CPU; 10 unit tests | Timing: 0.106 microseconds per pixel value per round at 100,000 atoms, 3.5% of the budget of 3; 2,443 MB. Accuracy was measured mainly with a synthetic kernel. **With real tables WFC3/IR F160W fails gate 1 (5.52e-3 against 1e-3) and F090W fails the flux gate (1.78e-5 against 1e-6).** The seam error at 2048 was not measured; SPHEREx was not run; the retained setting (order 3, width 0.95) was named before the results, and width 1.10 had the lower error (5.75e-6 against 1.30e-5) and was not timed | Timing done. Accuracy gate open on real kernels and at full size |
| **Test 2**: stage one (`test2_solver`) | Pure noise; SMACS full detector (crashed, one seed); LMC full detector (ended, five fits); 18 unit tests | See tables A, B and F. No fit stopped on its criterion; held-out scores are below the earlier fits on SMACS and far below on the LMC. Pure noise, first run: "0 false births" counts survivors (seed 101 had 2 births a round, all removed); the expected count was never computed; the later pure-noise log (`b7k62zhz`) was not read. The solver differs from the frozen rule (section below) | **Not done** |
| **Test 3**: spectra (`test3_spectra`) | 5 unit tests on simulated data (3 atoms, 48 × 48 pixels) | The latents are fixed and typed by hand; `latent_logits` is never updated. For real data see table D | Section 11.1's test 3 not run |
| **Test 4**: predictor (`test4_predictor`) | 3 unit tests on simulated data | The trust test uses a hand-written predictor, not a trained one | Section 11.1's test 4 not run |
| **Test 5**: depth and resolution (`test5_depth_resolution`) | 2 unit tests on simulated data | Noise-free model skies compared with a noisy bilinear coadd | Section 11.1's test 5 not run |
| **Test 6**: measurement of record (`test6_measurement`) | 5 unit tests on simulated data (32 × 32, one order) | The algebra of (F12) to (F14) is implemented as the contract says (six items checked by reading). The window with a shared nuisance is not exercised. No real data | Algebra built; not run on data |
| **Test 7**: second kind of instrument (`test7_multi_instrument`) | 7 unit tests on simulated visibilities and Poisson images | No real radio data. Real X-ray data appear only in stage S3, in a separate fit | Section 11.1's test 7 not run |
| **Stage S1**: comparison with the earlier fits (`stage_s1_bridge`) | One CPU job (`m0wiphtm`) on 2 held-out exposures; 3 unit tests | Table A | One comparison, of a fit from the earlier solver |
| **Stage S2**: SMACS, several instruments (`stage_s2_union`) | Audit of 5,098 records to 4,022 exposures (not checked); depth gate with MIRI and with Spitzer; a run with real SPHEREx cutouts; 10 unit tests | Tables C and D. On a crop of 48 arcseconds and a box of ±16 arcseconds | Gate not passed as the plan defines it |
| **Stage S3**: X-ray to millimetre (`stage_s3_multiphysics`) | Four separate fits on real data (X-ray, GALEX, six bands, Planck); 4 unit tests | Section E. The four fits share no atoms | Four separate demonstrations, not one sky |

## Numbers so far, with their metric

### A. Held-out comparison with the earlier fits (SMACS), both solvers

Files: `work/s2_results/bridge_v4s1/` (job `uu6nkal6`, 29 November: `BRIDGE_SMACS_V4S1_BOTH.md`, `.json`, the scored
pixels `pixels_both.npz`, `check_bridge_v4s1.json`, two figures); the first run of 28 November is
`work/s2_results/BRIDGE_SMACS_V3_VS_V7_STATIC_S1.md`. Two held-out (`tune`) exposures on the 20-arcsecond box: NIRCam F277W
`jw02736001001_02101_00007_nrcblong` (109,872 pixels) and WFC3 F160W `ift802auq` (29,614). Classes are the ratio of the
earlier control fit's model to the noise. Pooled over both exposures; each fit scored with its own variance. One seed of
each solver, two exposures: no interval, no seed range.

Metric: mean log predictive density in nats per pixel (higher is better); in brackets the reduced chi-square (1.00 expected
if the variance is right).

| Class (model over noise) | Pixels | Earlier control | Earlier full | Earlier solver, seed 1 | Present solver, seed 1 |
|---|---|---|---|---|---|
| below 1 | 83,655 | 3.298 (1.04) | 3.294 (0.98) | 3.045 (1.04) | 3.028 (1.08) |
| 1 to 5 | 25,213 | 3.177 (1.01) | 3.187 (1.03) | 2.974 (1.04) | 2.991 (1.01) |
| 5 to 20 | 26,843 | 2.968 (0.85) | 2.974 (1.00) | 2.589 (1.63) | 2.622 (1.56) |
| 20 to 50 | 3,775 | 1.854 (0.63) | 1.932 (0.66) | 0.243 (4.88) | 1.108 (3.15) |
| 5 and above (headline) | 30,618 | 2.830 (0.82) | 2.845 (0.96) | 2.299 (2.03) | 2.435 (1.76) |

- "Earlier solver" is `test2_smacs_joint_v3/smacs_static_seed1.npz` (5,120 atoms), "present solver" is
  `test2_smacs_joint_v4/smacs_static_seed1.npz` (4,861 atoms). Both: fixed kernel, static sky, stopped on the cap of rounds.
- **The present-solver fit is below both earlier fits in every class.** It is above the earlier-solver fit in the bright
  classes (20 to 50 on NIRCam) and equal elsewhere; with one seed of each, that difference is not a claim.
- **Checks of the path.** The earlier-solver column reproduces the table of 28 November to the last digit. Every cell of the
  job's two tables (own and common variance) was recomputed from the saved pixels by a script that does not use the scorer
  (`check_bridge_v4s1.py`): largest difference 0. The script was first run on a synthetic case (an exact model, which gives
  0.99, and one displaced by 0.2 pixel, recovered as 0.22).
- The earlier note "5 to 20 reaches reduced chi-square 1.19" is the NIRCam-only row; the gap is in every class.

**Where the deficit of the present-solver fit comes from** (`check_bridge_v4s1.py`, figures
`bridge_v4s1_residual_maps.png`, `bridge_v4s1_spurious_zoom.png`). Four effects set apart one after the other, the same way
for every fit. Stages 3 and 4 fit 1 and then 4 numbers per exposure on the held-out data: they are diagnostics, not scores.

Metric: reduced chi-square with the pipeline variance for every fit (1.00 expected), so only the predicted mean matters.

| Stage | below 1 | 1 to 5 | 5 to 20 | 20 to 50 | 5 and above |
|---|---|---|---|---|---|
| Earlier control, as scored | 1.10 | 1.13 | 1.63 | 4.61 | 1.99 |
| Present solver, 1: as scored | 9.90 | 1.58 | 2.80 | 8.44 | 3.50 |
| 2: one spurious source set apart (119 pixels) | 1.48 | 1.52 | 2.80 | 8.44 | 3.50 |
| 3: and one level per exposure refitted in the window | 1.25 | 1.31 | 2.74 | 8.43 | 3.44 |
| 4: and a displacement and a flux scale per exposure | 1.25 | 1.30 | 2.12 | 4.90 | 2.47 |
| Earlier control, with the same three steps | 1.10 | 1.13 | 1.58 | 4.55 | 1.95 |

The same in the protocol's metric (mean log predictive density, own variance, nats per pixel): present solver 3.028 / 2.991 /
2.622 / 1.108 / 2.435 as scored, 3.214 / 3.091 / 2.779 / 1.639 / 2.638 after the three steps; control 3.297 / 3.177 / 2.969 /
1.856 / 2.832 after them.

1. **Light that is not there.** On the NIRCam exposure the fit predicts a compact source of peak 3.65 where the held-out
   data read 0.10 and the earlier fit 0.11 (pipeline error 0.006): a group of 25 pixels at (y, x) = (192, 458) of the window
   holds 78% of that exposure's chi-square. Both solvers have it. Not identified: a hit or a bad pixel in one training exposure, or a
   real moving or variable source. The rare-event weight is applied only to LMC exposures of two groups, not on SMACS.
2. **The level.** The fit leaves the data above the model by 0.89 median errors on WFC3 and 0.19 on NIRCam (earlier fits:
   0.06 at most). The level of a held-out exposure is fitted on the whole detector; the score is in the 20-arcsecond window
   on the cluster core. So this is either diffuse light the model lacks in the core or a level that does not transfer; the
   pixels saved cannot tell which.
3. **Placement.** Residuals of the compact sources are dipoles: 0.19 pixel on WFC3 (24 mas), 0.12 on NIRCam (7.5 mas);
   0.01 to 0.07 for the earlier fits. The two solvers' NIRCam displacements differ in direction with the same registration
   of the held-out exposure, so at least part is in the fits' frames: the solver moves each training exposure and the saved
   fit does not hold those shifts (no `exposure_shifts` in either file). The WFC3 exposure was registered by
   cross-correlation with a NIRCam exposure (peak 0.64).
4. **The variance counted the sky's photon noise twice. Fixed on 29 November** (next section). In empty sky the fit's own
   variance was 1.87 times the pipeline's on NIRCam and 1.41 on WFC3 (earlier fits: 1.12 to 1.23, and 0.87). The numbers of
   this table are under the old law; the same table under the fixed law is in the next section.
5. **What is left** after the three steps, under the fixed law: 0.24 nats in the headline class (2.592 against 2.832),
   0.07 below 1 (3.227 against 3.297). Not explained by this run. An earlier line here said the deficit below 1 was "of
   the size the variance costs": wrong. The inflated variance was hiding errors of the mean, and the scores fell when it
   was put right.

### A2. The fix of the variance law (29 November; committed in `torchsky-lab` as `67f6cf35`)

**The fault.** The loaders put the sky's photon noise in `var0` (the variance in empty sky), and the law added
`gain_inv × max(mu, 0)` with the fitted level inside `mu`. The fit used the same law, so its threshold of 5.5 was 7.4
true standard deviations in empty sky on NIRCam and 6.5 on WFC3 (from the measured ratios below).

**The fix.** Each exposure now carries the level at which `var0` was evaluated (`var0_level`) and, where the loader can
separate it, the photon part of `var0` (`var0_photon`). One function, `stage1_solver.model_variance`, is the law at
every place that needs it (the fit, the held-out prediction, the reference predictor, stage S2, the measurement of
record): `var0` at the level; `gain_inv` and the model-error fraction on what the mean holds above the level; below
the level the photon part falls in proportion to the mean. With `var0_level = 0` the law is the old one, so every
simulated test is unchanged. Files: `test2_solver/{stage1_solver, run_test2_detector, real_loader}.py`,
`stage_s2_union/{space_loaders, run_stage_s2_union}.py`, `test6_measurement/measure_record.py`; new tests
`test2_solver/test_variance_law.py` (8).

**Checks.**
- Unit tests: the 8 new ones and the 33 existing ones of the three modules touched pass (41; two workers, 94 s). The other
  modules' tests were not run.
- Real pixels, job `fdbfbkcg` (CPU, one minute): the two saved SMACS fits rendered and scored on the same held-out pixels
  with the committed code and with the fix (`work/s2_results/varfix_check/`, script `check_varfix.py`). The predicted
  means are identical (difference 0); the committed code reproduces job `uu6nkal6` exactly; the scorer's table for the
  fixed run was recomputed outside the scorer (difference 0).

Metric: median of the model variance over the pipeline variance in empty sky (1.00 expected), and the pull NMAD there
(1.00 expected), present-solver fit.

| Exposure | Variance ratio, before | after | Pull NMAD, before | after |
|---|---|---|---|---|
| NIRCam F277W (63,277 pixels) | 1.872 | 1.021 | 0.806 | 1.094 |
| WFC3 F160W (20,378 pixels) | 1.414 | 1.020 | 0.760 | 0.895 |

On the NIRCam exposure the sky's own photon variance per unit of signal (3.13e-4) agrees with the slope measured on bright
pixels (3.08e-4) to 1.7%, and the photon part is 96% of the empty-sky variance.

**The comparison of table A under the fixed law.** Same pixels, same means; only the variance of the two new fits
changes. Metric: mean log predictive density, nats per pixel; in brackets the reduced chi-square (1.00 expected).

| Class | Earlier control | Earlier full | Earlier solver | Present solver | Present solver, old law |
|---|---|---|---|---|---|
| below 1 | 3.298 (1.04) | 3.294 (0.98) | 3.014 (1.64) | 2.983 (1.70) | 3.028 (1.08) |
| 1 to 5 | 3.177 (1.01) | 3.187 (1.03) | 2.904 (1.64) | 2.934 (1.58) | 2.991 (1.01) |
| 5 to 20 | 2.968 (0.85) | 2.974 (1.00) | 2.507 (2.14) | 2.552 (2.05) | 2.622 (1.56) |
| 20 to 50 | 1.854 (0.63) | 1.932 (0.66) | 0.056 (5.38) | 1.000 (3.49) | 1.108 (3.15) |
| 5 and above (headline) | 2.830 (0.82) | 2.845 (0.96) | 2.205 (2.54) | 2.361 (2.23) | 2.435 (1.76) |

- **The scores of the new fits go down, in every class.** The variance is right now, and the errors of the mean it was
  covering show: below 1 the reduced chi-square is 1.70, from the spurious source and the level (with both set apart the
  density is 3.227, against 3.297 for the control).
- **Not done:** no fit under the new law. A new fit will weigh every pixel differently and reach fainter births; its
  scores are unknown.

### A3. Births without a cap, and the stop rule (29 November; committed in `torchsky-lab` as `67f6cf35`)

**What section 2.6 says, and what the code did.** An atom is born at every peak of the gain above its threshold; the
stop is a criterion, not a clock; no number of rounds is promised. The code capped births at 512 a round (256 by
default), took the largest first, and recorded a round whose births were all removed as converged.

**What changed** (`test2_solver/stage1_solver.py`, `run_test2_detector.py`, one line of `test7_multi_instrument`;
new tests `test2_solver/test_births_and_stop.py`, 4).
- `max_births_per_round` is `None` by default: every peak that passes the separation and duplicate rules is born. An
  integer is still a budget (0 still means no births; the launchers pass a number, and a negative one now means no cap).
  The choice among peaks is the same rule as before, rewritten so that its cost does not grow with the square of their
  number.
- `converged` is true on the criterion alone, and only when the weight fit of the round has itself converged. Every
  other end has a name in the certificate (`stop_reason`): `round_cap`; `births_undone` (every birth of a round removed,
  formerly recorded as converged); `no_move_left` (two rounds in a row with no birth, no removal and no fall of the
  remaining peak: the search has ended with a gap, which is reported).
- Each round reports the peaks above threshold, the atoms born, how many of those births were undone in the round, how
  many older atoms were removed, whether the cap was reached, and whether the weights converged. Atoms carry the round
  of their birth, saved with the fit. The per-round history is saved in the certificate.

**Checks.** All 86 unit tests of the experiments pass (82 that existed, 4 new; two workers, 6 minutes). Not run on real
data: that needs a fit on a GPU.

**A simulated crowded field** (`check_crowded_births.py`, results in `work/s2_results/capstop/`): point sources with a
steep flux law (30 to 15,000 in units of the noise), a kernel with rings, dithered exposures to fit and one held out. It
shows what the rules do; it says nothing about the sky.

Metric of the last column: reduced chi-square on the held-out exposure under the model variance (1.00 expected).

| Case | Cap | Rounds, and how it ended | Sources found | Atoms on no source | Births undone | Held-out reduced chi-square |
|---|---|---|---|---|---|---|
| 96 pixels, 200 sources, 4 exposures | 16 | 12, round cap | 187 | 2 | 1 of 192 | 1.17 |
| same | none | 5, criterion | 193 | 1 | 4 of 198 | 1.06 |
| same, 2 of the 4 exposures unregistered | 16 | 12, round cap | 106 | 82 | 4 of 192 | 924 |
| same, 2 of the 4 exposures unregistered | none | 12, round cap, 862 atoms and still growing | 190 | 672 | 13 of 891 | 917 |
| 144 pixels, 450 sources, 4 exposures | none | 4, criterion | 441 | 0 | 7 of 448 | 1.04 |
| 144 pixels, 450 sources, 12 exposures | 48 | 8, round cap | 384 | 0 | 0 of 384 | 1.53 |
| same, 5 of the 12 exposures unregistered | 48 | 8, round cap | 230 | 154 | 0 of 384 | 761 |
| 144 pixels, 450 sources, photon noise and a 1.5% model error in the variance | none | 5, no move left (a peak 1.1 over the threshold) | 438 | 0 | 7 of 445 | 1.03 |

- **Registered, no cap:** the rule works as section 2.6 states it. Nearly every birth stays, and the fit stops on its
  criterion in 4 to 5 rounds. Under a cap far below the number of sources it ends on its budget, unfinished.
- **Unregistered exposures break the fit whatever the cap.** Held-out reduced chi-square near 900, a largest peak that
  never falls, and without a cap the atoms grow without end. Three symptoms of the LMC fits (table F). On the LMC,
  lifting the cap before fixing the registration would add ghost atoms, not stars.
- **Not explained:** in its later rounds the LMC lost 300 to 500 atoms a round against 512 born. No simulated case undoes more than a few
  births, with the removal code of large detectors, with 12 exposures, or with a variance that follows the model. The
  new per-round counts will say, on the next real fit, whether the atoms removed are the ones just born.
- **Not measured:** the time of a round without a cap on a full detector.

### B. Where each stage-one fit ended

Files: `session.log` in `arc:projects/astroai/torchsky/onesky/v7/test2_smacs_joint_v4/` and `.../test2_lmc_f277w_v4/` (the
path `test2_v4/smacs_joint/` in the earlier notes does not exist); stage S2 from its own log. Threshold 5.5; cap of 512
births a round (256 in stage S2).

Columns: "excess" is the largest birth statistic above its threshold at the last round (the stop asks for less than 0.05).
"2nll" is twice the negative log-likelihood of the training data, in billions. "kkt" is the worst weight's distance from
its optimum in its own standard deviations (the fit's tolerance is 5e-4).

| Fit | Rounds | Births, every round | Removals, last round | Atoms (points) | Excess | 2nll | kkt over the rounds |
|---|---|---|---|---|---|---|---|
| SMACS static, seed 1 | 12 of 12 | 512 to 562 | 304 | 4,861 (839) | +1,219 | 49.46 | 21 to 1,300 |
| LMC fixed kernel, seed 1 | 12 of 12 | 512 | 441 | 3,111 (1,580) | +9,431 | 121.29 | 260 to 310,000 |
| LMC fixed kernel, seed 2 | 12 of 12 | 512 | 415 | 3,257 (1,656) | +9,513 | 117.37 | 340 to 39,000 |
| LMC fixed kernel, births by blend gain | 12 of 12 | 512 | 509 | 3,150 (1,605) | +9,405 | 119.75 | 470 to 310,000 |
| LMC free kernel, seed 1 | 12 of 12 | 512 | 416 | 3,253 (1,623) | +8,664 | 117.71 | 0.26 to 13 after round 1 |
| LMC free kernel, seed 2 | 12 of 12 | 512 | 412 | 3,417 (1,672) | +8,947 | 116.91 | 0.23 to 170 after round 1 |
| LMC half the exposures (6), fixed kernel | 12 of 12 | 512 | 345 | 3,459 (2,297) | +6,169 | 20.60 | 150 to 13,000 |
| Stage S2 deep only / joint (48-arcsecond crop) | 8 of 8 | 256 | not read | 1,978 / 1,968 | +68 | not read | not read |

- Every fit ended on the cap of rounds. In the last rounds the removals approach the births: the fit adds and removes
  several hundred atoms a round and the excess does not fall.
- The training objective rises inside a fit: LMC seed 1, rounds 9 to 12: 118.31, 118.32, 118.40, 121.29; the blend-gain arm,
  round 10 to 11: 118.28 to 121.42. A round that adds atoms and refits the weights should not do that.
- The two seeds of the LMC fixed-kernel fit differ by 3.9 in 2nll (121.29 and 117.37). The free-kernel fits (117.71 and
  116.91) lie inside or at the edge of that range: no claim about the free kernel from the training objective, and none
  from the held-out scores either (table F).
- The job's own summary marks every LMC fit `Converged: False`. Of the atoms born on half the exposures, 50% are
  confirmed at 3 standard deviations on the other half (`fold_a_to_fold_b` in `lmc_f277w_summary.json`).
- LMC: 25 of 37 exposures were registered. Of the 25 training exposures, 10 failed (observations 1476-004, 1476-006,
  4447-002) and stay in the fit at their header position; of the 12 held-out, 2 failed and 10 were scored.
- A round takes about 800 s on SMACS and 1,100 to 1,900 s on the LMC; one LMC arm is about 4.7 hours.

### F. LMC held-out scores (job `wtzr9ugo`, ended 17:09 MST on 29 November)

Files: `work/s2_results/lmc_f277w_v4/` (`lmc_f277w_summary.md`, `.json`, `lmc_f277w_diagnostics.png`, `session.log`). Ten
held-out exposures of three visits, full detector. Classes are on a median of the training exposures (`coadd_ref`), which
is also scored as a predictor. Rare events set apart. These are the job's own numbers; the pixels were not saved, so
they were not recomputed.

Metric: reduced chi-square, own variance (1.00 expected); in brackets the mean log predictive density, nats per pixel.

| Class | Pixels | Median of training exposures | Fixed kernel, seed 1 | Fixed kernel, seed 2 | Free kernel, seed 1 |
|---|---|---|---|---|---|
| below 1 | 21,951,424 | 1.80 (-0.37) | 3.06 (-1.00) | 3.32 (-1.13) | 3.36 (-1.15) |
| 1 to 5 | 3,655,274 | 3.30 (-0.92) | 11.9 (-5.17) | 12.2 (-5.32) | 12.4 (-5.41) |
| 5 to 20 | 1,368,953 | 13.9 (-5.90) | 114 (-55.7) | 114 (-55.7) | 115 (-56.3) |
| 20 to 50 | 336,692 | 61.7 (-30.0) | 821 (-409) | 818 (-407) | 823 (-410) |
| 50 to 200 | 183,456 | 201 (-99.9) | 6,702 (-3,350) | 6,659 (-3,328) | 6,680 (-3,339) |
| above 200 | 46,832 | 697 (-349) | 230,842 (-115,420) | 230,094 (-115,046) | 230,340 (-115,169) |
| 5 and above (headline) | 1,935,933 | 56.5 (-27.3) | 6,443 (-3,220) | 6,420 (-3,209) | 6,430 (-3,214) |

- For comparison, the earlier 12-hour control fit on the LMC had a reduced chi-square of 1.26 in its headline class, and
  the official mosaic 3.76 (appendix A.13, corrected rows; 20 held-out exposures on a 20-arcsecond box, so not the same
  pixels or classes). Three orders apart.
- All five fits agree to 1%: the seed range of the headline density is 11 nats on 3,200. Nothing separates the arms.
- In the headline class 78% of the pixels are more than 5 standard deviations from the model (96% in 20 to 50).
- **The fits are far from holding the field.** The job's own figure shows a 256-pixel cutout of a held-out exposure with
  several hundred stars and a model with about eight. Each fit ended on the cap of 12 rounds of 512 births with about
  3,300 atoms on a detector that holds tens of thousands of stars.
- Not separated from that: 10 of the 25 training exposures entered the fit unregistered. The median of the training
  exposures scores 56, itself far from 1.

### C. Depth gate ("adding a shallow instrument does no harm")

Files: `work/s2_results/depth_preservation_{miri,spitzer}_depth_v4.json`; code `stage_s2_union/run_stage_s2_union.py`
(`evaluate_depth_preservation`). Crop of 48 arcseconds, 5 training and 2 held-out NIRCam exposures, one seed.

Metric: change of the mean log predictive density (nats per pixel) on held-out deep NIRCam F277W when the shallow instrument
is added; "pass" in the code is a drop of less than 0.025.

| Class | MIRI F1000W added | Spitzer channel 1 added |
|---|---|---|
| below 1 | -0.0030 | -0.0122 |
| 1 to 5 | -0.0010 | -0.0063 |
| 5 to 20 | -0.0120 | -0.0046 |
| 5 and above | +0.0034 | -0.0195 |

- The 0.025 is typed in the code. `SMACS_MULTI_SPACE_PLAN.md` asks for the seed spread; there is one seed, so the gate as
  the plan defines it has not been evaluated.
- The plan's other half, that the joint fit must beat the shallow-only fit on the shallow instrument's own held-out data,
  **fails**, and the verdict ignores it. Reduced chi-square (1.00 expected): MIRI 43.7 joint against 11.8 alone; Spitzer
  6,681 against 483.
- The deep-only fit itself has reduced chi-square 2.26 (below 1), 44.18 (1 to 5), 2.47 (5 to 20), 4.20 (5 and above).
- "1,955 of 1,956 atoms preserved" compares two fits that both ended on the cap of 8 rounds of 256 births.
- 5 of 9 Spitzer exposures failed registration (stamps of 40 × 16 pixels).

### D. Real SPHEREx cutouts with JWST (`stage_s2_spherex_real_v3`)

Files: `work/s2_results/stage_s2_spherex_real.json`, `blind_specz_score.json`. Box of ±16 arcseconds; 15 broadband and 48
SPHEREx training cutouts, 18 held out; 316 stage-one atoms, 18 fitted in spectrum; 4 latents.

- **The latents were not learned.** They are a typed table of continuum bumps and emission lines
  (`run_stage_s2_spherex_real.py`, lines 72 to 84).
- Held-out SPHEREx, median reduced chi-square (1.00 expected): 5.71, against 9.19 for a flat background with no sky; about
  22 pixels per cutout; pull NMAD 1.64.
- Redshifts: "11 of 18 matched" is a match of positions within 0.8 arcsecond. |dz|/(1+z): median 0.308; within 0.05 for 1 of
  11; within 0.10 for 2 of 11. The z = 7.665 galaxy is fitted at 0.48; cluster members at 0.39 are fitted at 0.55 to 0.99;
  one "match" has a catalogue redshift of 0.0.
- Unseen JWST F200W, reduced chi-square: 923 and 972, against 1,526 and 1,475 for no sky at all. On the third exposure
  (152,232 pixels): 524 against 7.3 for no sky. The earlier notes leave the third out.

### E. Stage S3 (files: `work/smacs_11mission/SMACS_MULTIPHYSICS_REPORT.md`)

- Four separate fits that share no atoms.
- X-ray "74.8 sigma": twice the log-likelihood difference of 5,598.8 against a flat rate with no cluster, on the EPN camera
  of the same XMM observation as the training cameras; the "sigma" is its square root. The "11.8 arcseconds" is the trial
  size, not a fitted one. The Chandra exposure map is a constant; one Gaussian kernel per camera.
- Planck "16 sigma": peak over 1.4826 × MAD of a ring, on maps smoothed to 10 arcminutes; a per-pixel least squares outside
  the sky model, with fixed spectral factors, beams and dust (19.6 K, index 1.55).
- Six-band fluxes: sums of atom weights within 2.5 arcseconds of a typed position; no error bars; both HST registrations
  failed; 0.0 in W4 means no atom, not a measurement.
- GALEX: 3 points above the threshold on 256 × 256 pixels.

## Where the solver differs from the rule of section 2.6

Read in `test2_solver/stage1_solver.py`. The frozen contract is `FREEZE_SPEC_V7.md`.

- **Trial atoms** are six fixed sizes (16, 8, 4, 2, 1, 0 pixels, each × 0.75) on the pixel grid of the first exposure
  (line 175). No tree of cells on the sky; nothing can be born outside the first exposure's footprint; the sizes are set by
  hand.
- **Births** use the statistic `max(g, 0)² / I`, plus rules that are not in section 2.6: a 3 × 3 local maximum, a minimum
  separation, largest excess first, and half the threshold for a further band of an atom. The cap per round is now
  optional and off by default (section A3; working tree).
- **Weight fit:** no cost, as section 2 says. But each refit is capped at 50 iterations (35 after removals) and the outer
  loop does not use its `converged` flag.
- **Removals:** weight squared × information for an isolated atom (line 1446); for blends a local non-negative solve on
  approximate stamps, in batches (this is where `scipy.optimize.nnls` failed). Not the gain with the others refitted.
- **Stop:** was: a round in which every birth is removed and the objective does not fall is recorded as `converged`.
  Now (section A3; working tree): converged on the criterion alone, every other end named.
- **Variance:** fixed on 29 November in the working tree (section A2): `var0` at the sky level, `gain_inv` and the
  fraction `f` on the mean above it; `f = 0.015` is still typed in the runner (`run_test2_detector.py:1002`). The
  rare-event weight applies only to LMC exposures with 2 groups or fewer.
- **Registration:** cross-correlation against the first training exposure; an exposure that fails stays in the fit at its
  header position.
- About 40 numbers are set by hand in the solver.

## CANFAR sessions (state at 21:40 MST, 29 November; one of ours is running)

| Session | What | State |
|---|---|---|
| `uu6nkal6` (`os3-bridge-v4s1`) | Both saved SMACS fits scored against the earlier fits, pixels saved (launched by the audit session on Seb's word) | Ended, `rc=0`, about a minute, CPU. Output `onesky/v7/bridge_v3_vs_v7_smacs_static_seed1_v4/`; scripts `onesky/scripts/v7/stage_s1_bridge_v4s1/`. Table A |
| `gd1azzip` (`os3-t2v5-smacs-s1`) | **The first fit with both solver changes:** SMACS, joint NIRCam F277W and WFC3 F160W, static, seed 1; no cap on births; 12 rounds at most; then the held-out comparison of table A on the same pixels, once with the held-out exposures placed by cross-correlation as before and once placed in the frame of the fit | **Running since 21:31 MST, 29 November** (GPU). Output `onesky/v7/test2_smacs_joint_v5_static1/`: `session.log` (one line per round: atoms, peaks, born, undone, old removed, whether the weights converged), `smacs_static_seed1.npz`, `smacs_static_seed1_fit.json` (certificate, per-round history, shifts of the fit), `bridge_xcorr/` and `bridge_fitframe/` (scores and scored pixels), then `DONE` or `FAILED`. Scripts `onesky/scripts/v7/test2_v5/` (the uncommitted working tree). A round took about 800 s before; without a cap it is not known. If it crashes mid-fit nothing is saved but the log |
| `onhy3tag` (`os3-render-v4`) | The capped SMACS fit of 28 November rendered on all 25 exposures, full detector: data, model, variance, atoms, metrics per exposure (launched by the audit session for the images Seb asked for) | Ended well, one minute on a GPU. Output `onesky/v7/render_smacs_v4_static1/`; scripts `onesky/scripts/v7/render_fit/`. The launcher takes any saved fit, and a fit record when there is one |
| `fdbfbkcg` (`os3-varfix-chk`) | The variance fix checked: both saved SMACS fits scored with the committed code and with the fix (launched by the audit session as the check of the fix) | Ended well (`DONE` written; the last lines of `session.log` were lost when the container stopped), about a minute, CPU. Output `onesky/v7/varfix_check_smacs_static_seed1/`; scripts `onesky/scripts/v7/varfix_check/`. Section A2 |
| `wtzr9ugo` (`os3-t2v4-lmc`) | Stage one on the LMC, full detector | **Ended, `rc=0`**, 17:09 MST on 29 November, 24.5 hours. Five fits and a half-split, none stopped on its criterion. Summary, scores and figure in `onesky/v7/test2_lmc_f277w_v4/`. Tables B and F |
| `tyo2cx9y` (`os3-t2v4-smacs`) | Stage one on SMACS, full detector | **Crashed**, `rc=1` at 20:38 MST on 28 November, in static seed 2 after round 10: `RuntimeError: Maximum number of iterations reached` from `scipy.optimize.nnls` in `_leave_one_out_gains` (`stage1_solver.py:1590`). Saved: `smacs_static_seed1.npz` only. Motion, the free kernel and fold A never ran. No `DONE` file |
| `m0wiphtm` (`os3-bridge-s1`) | Comparison with the earlier fits | Ended, `rc=0`, 68 s. Table A |
| `irne222d` (`os3-s2v4-dep`) | Depth gate, MIRI and Spitzer | Ended, `rc=0`. Table C |
| `yshrdihn` (`stage_s2_spherex_real_v3`) | Real SPHEREx cutouts | Ended, 579 s. Table D |
| `b7k62zhz` (`os3-t2v2-noise`) | Pure noise, second version | Ended, `rc=0`. Log not read by the audit |
| `pqhpojds` (`os3-s2-audit`) | Audit of the SMACS exposures | Ended. Not checked |
| `n4mkzgum` (`torchsky-mv-ots`) | Move of our files to `/arc/projects/astroai/torchsky/` | Ended. Not checked |

A job missing from `canfar ps` has ended, well or badly: read `rc=` at the end of its `session.log`.

## Next steps (proposals of the audit; none is approved)

1. **The solver, before any new fit.** In the order of what the scores show:
   - the cap and the stop: done in the working tree, checked on unit tests and a simulated field (section A3); a real
     fit is the check that is missing. SMACS is the field for it: all 25 of its exposures were registered (20 to fit,
     5 held out); that fit is running (job `gd1azzip`);
   - the variance: done in the working tree, checked on real pixels (section A2); to commit, then to fit with;
   - registration, before any LMC fit (section A3 shows what unregistered exposures do): an exposure that fails it
     must not stay in the fit (10 of 25 on the LMC); save the shifts the fit
     gives each exposure with the fit, and place a held-out exposure against the fitted sky;
   - rare events on every field, or find what the spurious SMACS source is (table A, point 1);
   - guard or replace the `nnls` call (the crash of the SMACS job; not touched yet);
   - read, on the next real fit, whether the atoms removed in a round are the ones just born (now counted);
   - trial atoms on a tree on the sky.
2. **The level of a held-out exposure** (table A, point 2): decide where it is fitted, and score both ways once.
3. **The gates:** the depth gate with its seed spread and its second half, at detector size; pure noise with the expected
   count of births; test 1's accuracy with real kernels at 2048 × 2048.
4. **Tests 3 to 7 as section 11.1 states them,** on real data, with learned latents.

## Decisions that are Seb's and are open

- Version 7 + 7b: accept as the model of record, or say what to change.
- The two solver changes (sections A2 and A3) are committed and pushed in `torchsky-lab` (`67f6cf35`, branch `onesky`, private remote only).
- What to do with the result of the SMACS fit `gd1azzip` once it ends.
- A go-ahead for anything in the next steps above.
- The reference for the brightness classes: table A uses the earlier control fit, table C the deep-only fit of the same run.
- Whether results on boxes of 20 to 48 arcseconds count for anything, given his rule.
- The uncommitted edit of the public library (`src/torchsky/scene/gaussians.py`, `pixel_integration="quadrature"`, and its
  test), left by the build session on `torchsky` `main`. Not checked by the audit.
- `SMACS_MULTI_SPACE_PLAN.md` and `torchsky-lab/experiments/onesky_v7/ROADMAP_AND_HANDOFF.md` still carry the status lines
  of 28 November. Not corrected (the second is committed in the private clone).
- The ten instruments and the field of 2 square degrees.

---

# Notes kept from the build session (28 November), not audited line by line

The two sections below are the build session's text, unchanged. What the audit can say about them:

- Section 1 (solver fixes) and section 2 (real HST stamps of check 0c): not checked. In section 2 the reduced chi-square
  values quoted for real stamps (5.2, 153.7, 55.8, 1.7) are to be read against an expected value of 1.
- Sections 3, 4 and 5 are results on simulated data (see the table "Status by module").
- Section 6 is the uncommitted edit of the public library: not checked.
- The header quirks are the build session's reading of real headers: not checked, worth keeping.

## Key Algorithmic & Scientific Findings (Mac Overnight Pass)

### 1. Critical Multi-Band Solver Bugs Caught & Fixed (`stage1_solver.py`, `run_test2_detector.py`)
- **Multi-band (`K > 1`) partial-dropout infinite removal loop (CRITICAL CATCH for SMACS 0723!):**
  - Previously, when an atom had `> k_sigma` in red bands and `< k_sigma` (e.g. `3σ`) in blue bands, `_step_removals` zeroed `weights[n, k]` while keeping the atom alive, then called `_fit_weights_convex`, which had no support mask and immediately refitted `weights[n, k]` back to its `3σ` MLE — causing an infinite loop on any `K > 1` dataset with partial-band dropouts!
  - Fixed cleanly via `SkyAtoms.active_mask: np.ndarray | None` (enforcing exact `(F10)` active support in `_fit_weights_convex`, `_step_births`, `_step_removals`, `_subset_atoms`, `solve_tiled_halo_sky`, and `_save_atoms_npz`), verified by `test_stage1_multiband_partial_dropout_terminates_cleanly`.
- **`_clone_exposures` WCS isolation bug (`run_test2_detector.py`):**
  - Fixed `_clone_exposures` to copy `e.wcs` (`copy.copy(e.wcs)`) so `enable_exposure_shift=True` mutations never leak from Seed 1 into Seed 2 / Arm 2b / Fold A / held-out evaluation.
- **Ready-to-launch `test2_v2` runner (`run_test2_detector.py` + `run_test2_gpu_v2.sh`):**
  - Added backward-compatible v2 CLI flags (`--store-dtype float32|float64`, `--enable-exposure-shift`, `--allow-anisotropic-cov`, `--tile-size`) and versioned `run_test2_gpu_v2.sh` (targeting `/arc/projects/astroai/torchsky/onesky/scripts/v7/test2_v2`, halving host RAM via `float32`).
- **Affine-invariant Riemannian SPD(2) elliptical slide, 2D local-max births, bilinear birth projection + slide-before-removal:**
  - Inclined `b/a = 0.31` elliptical galaxy recovered as **1 exact elliptical atom** (`< 4%` major, `< 6%` minor, `|cos dtheta| > 0.995`, `< 2%` flux) vs `>= 3` round blobs under isotropic-only.
  - Cross-verified `SipTangentWCS` directly against public `torchsky.WCS` on the real SMACS order-5 TAN-SIP header (`< 1e-6"` parity).

### 2. Real Local HST WFC3/IR Check 0c Validation (`test_real_check0c_stamps.py`)
- Ran `run_stage1_solver` directly on REAL `9×9` multi-epoch (`2017.3–2026.6`, **9.25-yr baseline**), 4-band (`F105W, F125W, F140W, F160W`) HST WFC3/IR stamps paired with the official Anderson `wfc3ir_epsf.npz` PSF:
  - **Source 1 (real compact moving star, 13 real exposures):** `(F2)` proper motion slashes real raw $\chi^2/N$ from **`39.7` → `5.2` (87% drop, 0.13×!)**, recovers `v = (-1.27, +5.54) mas/yr` (`|v| = 5.69 mas/yr`, matching Check 0c `4.90–5.52 mas/yr`), and stays an exact point (`C = 0`).
  - **Source 2 (real moving foreground star on cluster halo, 15 real exposures):** `(F2)` reduces real $\chi^2/N$ (`166.9 → 153.7`) and recovers `v = (-1.96, +5.72) mas/yr` (`|v| = 6.04 mas/yr`, matching Check 0c `5.67–6.46 mas/yr`).
  - **Source 4 (real static SMACS galaxy, 15 real exposures):** Stage-One automatically opens spatial covariance (`is_point = False`, `sig_px = 0.71 px = 91 mas`), static (`chi2/N 56.5 → 55.8`, `|v| = 1.89 mas/yr`).
  - **Source 7 (real static control star, 8 real exposures):** achieves real HST $\chi^2/N = 1.7$ with official ePSF, exact point (`C = 0`), static `|v| = 0.48 mas/yr` (matching Check 0c `0.58 ± 0.29 mas/yr` to `0.10 mas/yr`).

### 3. Test 3 Joint JWST + 102-ch SPHEREx Sub-Pixel Deblending (`rest_frame_spectra.py`, `test_joint_jwst_spherex_fit.py`)
- Built `fit_joint_blend_redshifts_and_weights`: exact low-rank flux-space spectral whitening ($G_c = L_c^\top L_c$), **exact §2.7 Schur-complement marginal initialization** ($I_{{\rm marg},c,n} = 1/(G_c^{-1})_{nn}$, eliminating blended-sum bias), coordinate sweeps with **pairwise swap escape** (eliminating swap local minima!), and `L-BFGS-B` autograd continuous polish alternating with exact `nnls`.
- On two galaxies separated by `2.64"` inside ONE `6.15"` SPHEREx pixel (`corr > 0.70`) alongside a foreground star: Stage One pins positions from sharp 4-band JWST (`7–21 mas`), joint JWST + 102-ch SPHEREx recovers all 3 redshifts to `|dz|/(1+z) < 0.015`, separates dust depth (`tau = 0.8` vs `0.0`), predicts the **unseen JWST F200W filter** to `< 6%`, and achieves held-out SPHEREx $\chi^2/N \in (0.90, 1.12)$ (`3.79s`).
- Also verified `onesky.md` §2.10 exact power-law flux-scale / velocity-spread shift degeneracy (`< 1e-12` invariance with $\alpha \sigma_z^2$ shift vs `> 1e-3` break without it).

### 4. Test 6 Correlated Noise $W_e = N_e^{-1}$ & Detector Non-Linearity (`measure_record.py`, `test_measurement_record.py`)
- Added general coupled expected-curvature operator `W_apply` to `accumulate_linear_datum`, plus `make_separable_ar1_covariance` and `detector_nonlinearity_poly` ($f_e(\mu) = \mu - c_2\mu^2 + c_3\mu^3$).
- Verified that naive independent $W_e$ underestimates large-scale correlated-noise variance by `> 4.5×`, coupled $W_e = N_e^{-1}$ restores `1.00` calibration, and linearizing via $f'(\mu_C)$ eliminates `~20%` non-linearity amplitude bias (`< 0.5%` residual). (`5/5` PASS).

### 5. Test 4, Test 5, Test 7 (Previously Verified, Still Passing)
- **Test 4 (§2.5 Form A vs B):** Form A inflates a `5σ` companion next to a `1000σ` star to `5.73σ`; Form B with `median(x_bar)` drops it to `4.63σ` while keeping blank sky `>= 5.0σ` and measurement of record invariant.
- **Test 5 (Super-Nyquist Coherence):** At `k = 0.875 cyc/nat-pix`, bilinear coadd collapses (`coh_AB = 0.017`, `coh_truth = -0.042`) while One Sky `(F6)` retains `coh_AB = 0.933` (`coh_truth = 0.784`, 68% saddle dip).
- **Test 7 (Radio, X-ray, Full Stokes):** Radio `InterferometerF6` + X-ray `PoissonCounts` + Full Stokes `(I,Q,U,V)` PSD cone + Jones/Mueller + Faraday rotation (`7/7` PASS).

### 6. Public `torchsky` Primitive Upgrade (UNCOMMITTED on `main`, Zero One Sky Jargon)
- Upgraded [`src/torchsky/scene/gaussians.py`](../../src/torchsky/scene/gaussians.py) & [`tests/test_scene_gaussians.py`](../../tests/test_scene_gaussians.py):
  - Added `pixel_integration: bool | str = True` supporting `True/"variance"`, `False/"none"`, and **`"quadrature"`** (exact 4×4 Gauss-Legendre sub-pixel box integration on `[-0.5, +0.5]^2` on level 0, fully differentiable via `_Scatter` VJP, works on arbitrary rotated ellipses).
  - Reduces `sigma = 0.50 px` pixel-box integral error from `1.88e-2` → **`2.34e-6` (8,000× more accurate)**, `< 2e-4` at `sigma = 0.35 px` and on narrow rotated `0.85×0.38 px` ellipses.
  - Verified: `ruff check` clean, `pytest tests/test_scene_gaussians.py tests/test_scene_gaussians_functional.py` → **`60 passed, 4 skipped`** (including `torch.autograd.gradcheck`), `pixi run api-manifest-check` → **PASS**, `pixi run typecheck` (pyright) → **`0 errors`**.
- **Public `torchsky.WCS` note (untouched dirty `wcs/`):** Matches `astropy.wcs.WCS` to `1.3e-10`–`2.0e-10"` on real JWST NIRCam order-5 TAN-SIP; `world_to_pixel_jacobian` has a `1/cos(Dec)` polar coordinate singularity (`5,700×` ill-conditioned at `Dec = -89.99°`) that can be fixed with a pole-safe tangent-plane Jacobian once dirty `wcs/` edits settle.

## Real-header quirks found in stage S2 (`stage_s2_union/`)

- **JWST NIRISS imaging:** `FILTER='CLEAR'` with optical band (`F115W`/`F150W`/`F200W`) in `PUPIL`; WFSS separated cleanly into `wfss_splits`.
- **JWST MIRI full-frame:** ~31.6% masked by 4QPM + Lyot coronagraph masks (`68.4%` active imaging aperture).
- **SPHEREx Level-2:** `FLAGS` bit 21 (`MP_SOURCE`, `55.3%` of pixels!) must NOT be masked; QR2 (`l2b-v25`) bundles a 3D `PSF` IMAGE cube `(121, 101, 101)` (`O=10`), while QR3 (`l2b-v27`) bundles an `EPSF` BINTABLE (`441` rows, `33×33`, `O=5`); per-pixel `(lam, bw)` evaluated cleanly from `WCS-WAVE` `-TAB`.
- **HST multi-chip & units:** `ACS/WFC` and `WFC3/UVIS` `_flc.fits` have 2 `SCI` chips (`EXTVER=1,2`) in integrated `BUNIT='ELECTRONS'` (MUST divide by `EXPTIME` unlike `WFC3/IR` `ELECTRONS/S`), and `ACS` uses `FILTER1`/`FILTER2`; `WFPC2` `_c1m.fits` in `hst_smacs0723` has `FILETYPE='SDQ'` (static DQ mask only — excluded; fetch `_c0m.fits` if WFPC2 science is desired).
- **GALEX FUV/NUV:** `EXPSTART` is UNIX epoch seconds (converted cleanly to MJD ~54164.7); `-exp` (`960×960`, `4×` coarser) and `-flags` (`480×480`, `8×` coarser) are sampled via their own `torchsky.WCS` onto the `1.5"/px` `-cnt` cutout -> `PoissonCountsSpec`.
- **Spitzer IRAC:** `CHNLNUM` (`1`/`2`), `AORKEY`, `MJD_OBS`, paired `_cbunc`/`_bimsk` (`PROCBITS=32396`).
