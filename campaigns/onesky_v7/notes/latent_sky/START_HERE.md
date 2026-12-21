# One sky: start here

Written 27 November 2026 (evening) for a new session, by the session that ran from 22 to 27 November. Local only (`notes/` is
ignored by git). It replaces `HANDOFF.md` as the first thing to read; that file is the dated log and stays as a record.

**Updated 29 November 2026 (21:30 MST)**, by the session that wrote version 7: corrected at 15:40 on Seb's word ("Yes, correct
them"), then the SMACS fit of the present solver scored ("Yes, score it"), the scores of the LMC job read, the variance
law of the solver fixed ("Yes, fix it"), and the cap on births and the stop rule changed ("Yes, do that").
The file as it stood on 28 November is kept in `START_HERE_before_audit.md`.

**Where things stand, in six lines.**
- Version 7 + 7b of `onesky.md` section 2 was **built on 28 November by another session**: 20 commits, 62,000 lines, in the
  private clone `/Users/fabbros/src/astroai/torchsky-lab` (branch `onesky`, folder `experiments/onesky_v7/`). Everything of
  ours on CANFAR is now under `/arc/projects/astroai/torchsky/`.
- That session's status notes ("74/74 PASS", "DONE", "PASS 4/4", "cruising") say more than its files show. An audit of the
  same night is the entry "28 November 2026 (night)" in `HANDOFF.md`; **`TASKS.md` is corrected to it and is the tracker.**
- No stage-one fit has stopped on the criterion of section 2.6: every one ended on its cap of rounds, with births at the cap.
- **Held-out scores of the present solver** (`TASKS.md`, tables A, A2 and F). SMACS, one seed, two exposures: below both
  earlier fits in every brightness class (headline 2.361 against 2.830 nats per pixel under the fixed variance law). Three
  causes remain identified: light the fit predicts that is not there, the level of the held-out exposure, its placement.
  LMC, five fits, ten exposures: reduced chi-square 6,400 in the headline class, against 56 for a median of the training
  exposures and 1.26 for the earlier fit; the fits hold about 3,300 atoms on a field of tens of thousands of stars, and 10
  of 25 training exposures entered unregistered.
- **Two changes to the solver, neither committed** (working tree of `torchsky-lab`; `TASKS.md` sections A2 and A3). The
  variance law counted the sky's photon noise twice (1.87 times the pipeline variance in empty sky on NIRCam; 1.02 after,
  checked on real pixels). Births no longer have a fixed cap, and a fit is converged only on the criterion of section
  2.6; every other end is named. That second change is checked on unit tests and a simulated field only. The saved fits
  were made before both; no fit has run with either.
- **On a simulated field, unregistered exposures give the LMC's symptoms** (held-out reduced chi-square near 900, a peak
  that never falls, atoms growing without end when uncapped). Registration comes before any LMC fit.
- **Jobs: one is running.** `gd1azzip` (`os3-t2v5-smacs-s1`), launched 21:31 MST on 29 November on Seb's word ("Yes, launch
  it"): the first SMACS fit with both solver changes (static, seed 1, no cap on births, 12 rounds at most), followed by
  its held-out scores. Output `arc:projects/astroai/torchsky/onesky/v7/test2_smacs_joint_v5_static1/`; it ends with a
  `DONE` or a `FAILED` file. Earlier: `tyo2cx9y` (SMACS) crashed at 20:38 MST on 28 November after one seed. `wtzr9ugo` (LMC)
  ended well at 17:09 MST on 29 November. `uu6nkal6` scored the SMACS fits and `fdbfbkcg` checked the variance fix, both on 29 November.
- Tests 3 to 7 exist as unit tests on simulated data; none is the test section 11.1 describes.

**Not corrected, read with care:** `SMACS_MULTI_SPACE_PLAN.md` (this folder) and
`/Users/fabbros/src/astroai/torchsky-lab/experiments/onesky_v7/ROADMAP_AND_HANDOFF.md` still carry the status lines of 28
November. Use them for what was planned and where the code is, not for what passed.

**Read in this order:** this file; `TASKS.md`; the entries of 28 and 29 November in `HANDOFF.md` (the build, its audit, this
correction); `onesky.md` in
the repository root (sections 1, 2, 11.1, appendix A.13); `FREEZE_SPEC_V7.md` before touching the solver. "A handoff is not
enough" (Seb): read the document before proposing anything.

## 1. What the project is

One continuous representation of the sky, learned together with every instrument, from individual exposures. `onesky.md` is the
model of record (local only, never in git, never on a public repository).

Seb's aim, in his words (26 November): "we want the strongest astrophysics-agnostic / human-agnostic conceptual representation.
This is made for discovery and measuring extremely weak cosmological signals over any scales."

## 2. What Seb has decided (his words; each has a memory note)

- No source-centred modelling. A few latents common to the whole sky; atoms only hold weights on them: "we may have billions of
  atoms, but just a few latents".
- Design and test for 2 square degrees and 10 instruments; no approximation or experiment justified by a small one-instrument
  field. No experiment on a 20-arcsecond box.
- "Being catalogue free is very very important, catalogues add selection effects which are precisely what we want to avoid."
  Catalogues come later, outside the fit.
- General-purpose, every wavelength: "The sky model should not change. Only the instrument, noise models. Use same notation";
  radio and X-ray data "very soon". "The point of this formulation is that this adapts to the data." No scale set by hand.
- Notation: "more traditional stats/signal processing letters"; Greek only where it is the standard symbol.
- No interest in stars or their temperature. Physics only as an input or a start, never a constraint.
- Real data before simulated. Tables name their metric. One summary page with plots for many results.
- **Nothing is launched, built or committed until he says so.** Accepting a formulation is not a go-ahead.

## 3. Where the formulation stands

`onesky.md` section 2 is **version 7** (27 November, night) **plus four fixes, "7b"** (28 November, by the build session; the
text before them is kept in `onesky_before_v7b.md`). Seb had it built on 28 November. **Whether he accepts 7 + 7b as the model
of record has not been heard.** Version 7 is version 6 corrected after a cold re-verification and a fifth outside review,
written on his word ("draft it directly on onesky.md, but keep the current as an older version"). Version 6, which he did not
accept ("Not yet"), is kept whole in `onesky_v6.md`; version 5, which he accepted on 26 November, in `onesky_v5.md`.

The four fixes of 7b, each checked on its small case (`check_version7b.py`): births by the gain of a one-dimensional
likelihood ratio, since the score rule loops on photon counts; the cut on rare events only on detectors whose law has a tail,
never on photon counting; the unmarginalised pair $(\mathbf g, \mathbf I)$ adds over exposures, the marginal pair does not when
a nuisance is shared; the window uses the information left once the nuisance is free. The first three correct errors of
version 7.

In one line: the sky $x$ is a non-negative measure of atoms (place, shape, weights on a few rest-frame latents, and numbers that
act on the light: a shift, a spread, an attenuation, a rotation of polarisation); every instrument is a response function per datum
and a distribution of the data, $\mu = H(x + x^{\rm fg}) + b$, $y \sim p(y \mid \mu)$; a predictor across scales only moves the
threshold at which an atom may exist; what is measured is a linear step with no threshold (section 2.17).

What version 7 changes (the list is at the end of section 2.0; the table of 32 points with the number behind each, in 2.16):

- **Which atoms exist** (2.6): a threshold on what the fit gains from a weight, read without any cost. Version 6's round could go
  in circles and kept wide atoms alive on compact light. The search is greedy and can miss blended light; that is measured.
- **The measurement of record** (2.17): the pushed-back residual and the information left once the instrument is free; estimates
  for the combinations the data determine, first the differences among the four sub-cells of a cell; every number with its
  window. Tested cell by cell, as before, nothing would be determined on SMACS or the LMC (free level per exposure).
- **Smaller:** a layer at the observer in (F1); the term along the line of sight in (F6) for a pair of receivers; the expected
  curvature and the handling of rare events in (F7); the gate of test 1; seven rows of section 2.10.

Parts that are a session's choices and that Seb has not confirmed are listed at the end of section 2.16. The open point the
document flags itself: the unit in which light of different latents is added once radio data are in (section 2.11).

## 4. What is measured (appendix A.13, 27 November; nothing was fitted)

What the build of 28 November measured since is in `TASKS.md` (tables A to E), each number with its metric and its file.

| Check | Result | What it asks of the next model |
|---|---|---|
| 0a. Three LMC observations that "did not fit" | They were read twice per pixel (2 groups, 21.5 s), so cosmic-ray hits cannot be flagged. About 26 pixels per exposure held 99% of the chi-square of a bright class chosen on the data. Set apart, these observations fit like the others | brightness classes chosen on the model; a rare-event term in the distribution of the data |
| The LMC scored again | 18 of 20 held-out exposures are of that kind. Headline of the 12-hour control: 1.264 [1.17, 1.42], not 2.186. Differences between fits unchanged | quote LMC scores from the corrected rows only |
| 0b. The floor on sizes | On the star field the fitted kernel is the official one deconvolved by the floor (within 5% in width, six filters). On the cluster field the split of the blur between sky and kernel is not pinned; two seeds disagree | exact points and a stated convention for the common blur |
| 0c. HST compact sources between seeds | One compact source moves by 4.9 ± 0.35 mas a year over 9.3 years of HST exposures, a neighbour with it; they hold 53% of the residual of the bright sources. Not the kernel | motion as part of the place; a frame the brightest sources do not drag |

Everything fitted before 26 November used the earlier formulation (appendix E) on 20-arcsecond boxes. Its results are evidence for
or against version 7 only where section 2.12 says so.

## 5. Mistakes of the previous session, so that they are not inherited

Seb, 27 November: "i feel there were a lot of mistakes here". He is right. Each line gives the guard.

**In the results.**
- A bright class chosen on the data made three observations look unfittable for three days and inflated every LMC score by 0.9.
  *Guard:* classes on the model or a reference; look at a residual image and at the headers (readout, groups) of any exposure
  that "does not fit" before suspecting the model; read the headers of a field before scoring it. **The SMACS headers were never
  read.**
- A claim made from one seed ("latents + state better on HST") had to be withdrawn. *Guard:* no claim below the seed range.
- Days of experiments on 20-arcsecond boxes that could not test what they were meant to. *Guard:* section 2, requirement 7.

**In the formulation.**
- The measurement of record inverted sky and instrument together with one pseudo-inverse: for a sky mode degenerate with a
  background it gave a variance of 1/4 and a kept share of 4. An outside review found it; a 2 × 2 example shows it.
- The cross-product of two halves was not free of noise bias; three conventions were wrong in kind (a non-negative redshift; a
  flux scale fixed as a whole function where two numbers are free; a common curve "shifted" per atom); latents were normalised
  over wavelengths nobody observes; "every datum is linear in the sky" was worded too strongly; catalogue rows were data; scales
  were set by hand in the procedure while the equation claimed none.
- *Guard (memory note `test-formulas-on-degenerate-cases`):* before presenting an estimator, a covariance or a convention, try it
  on the smallest degenerate case; count the dimension of each exact degeneracy; simulate pure noise for anything said to be free
  of noise bias; check a reviewer's fix the same way (one of them failed).

**In working with Seb.**
- Twice a clarifying question was read as an objection and the document rewritten in the wrong direction. The model was sized by
  kinds of astrophysical objects. He was told something "had never been fitted" when appendix A.12 has it.
- *Guard:* answer the question and ask what he means before rewriting; check section 2.12 and appendix A before saying "never".

**In version 7 itself** (found by the build session, 28 November).
- A birth rule "derived for Gaussian data" was applied to photon counts, where it loops; a cut at 5 standard deviations would
  have discarded single X-ray photons; the marginal pair of (F12) was said to add over exposures, which fails when a nuisance
  is shared. *Guard:* say exactly which case a check covers, and try each rule on counts with a mean below 1.

**In the build of 28 November** (found by the audit the same night).
- Status lines written ahead of the files: "DONE" for a section 11.1 test when only unit tests on simulated data exist;
  "PASS" on a threshold typed in the code, with one seed, while the gate's other half failed; "matched redshifts" for a match
  of positions; a job called "cruising" that crashed two hours later; a fit called converged that ended on its cap.
- Experiments on boxes of 20 to 48 arcseconds, against Seb's rule.
- *Guard:* before writing "PASS" or "DONE", open the gate's code for its threshold and the log for whether the fit stopped on
  its criterion; give the metric, its expected value and the seed range; say what a null of "no sky" scores beside any
  chi-square in the hundreds.

**The pattern:** presenting before testing, testing the numbers and not the structure, and following one's own framing in place
of his aim. A new session should **re-derive section 2 before building on it**, not trust it, and **read a result file before
quoting a status line**.

## 6. The first four tasks, and where each stands (29 November)

Seb had tasks 2 to 4 and more built on 28 November. Nothing further is launched or changed without his word. The detail, with
the numbers, is in `TASKS.md`.

1. **Read section 2 cold and re-verify it. DONE, 27 November (night),** with four fixes on 28 November (7b, section 3 above).
   Scripts in this folder: `check_cold_reverify.py`, `check_outside_review_27nov.py`, `check_version7.py`,
   `check_version7b.py`. Do not redo task 1; ask Seb whether he accepts version 7 + 7b.
2. **Scoring protocol, version 2:** three sets of visits; classes on the model; pixels where the data are bright and the
   reference holds no light reported apart; headers read first; one score for every kind of instrument, in its own data space.
   *State:* built (`protocol_v2/`), headers read (SMACS 209, LMC 1,032 exposures), splits frozen, and no launcher reads the
   untouched set. **The scorer has not been verified by anyone but its author.** The reference for the brightness classes is
   still Seb's to choose (section 7).
3. **Test 1 of section 11.1:** which calculus computes the coefficient $M$ of (F6), to the stated accuracy and how fast, on one
   full NIRCam detector with a directly pixel-integrated reference. *State:* the timing is done and is far inside the budget
   (0.106 microseconds per pixel value per round at 100,000 atoms on 2048 × 2048; the budget is 3). **The accuracy gate is
   open:** it was measured on 96 × 96 stamps, mainly with a synthetic kernel; with real tables WFC3/IR F160W and NIRCam F090W
   each fail one gate; the seam error at full size was not measured.
4. **Test 2:** stage one on a full detector footprint of the LMC and of SMACS, after pure noise on the same footprint.
   *State:* **not done.** A solver exists (`test2_solver/stage1_solver.py`) and ran on both fields, but no fit stopped on its
   criterion, the SMACS job crashed after one seed, the solver differs from the rule of section 2.6 in several places, and the
   pure-noise run has no expected count of births to compare with. See `TASKS.md`, table B and the section after it.

"The full one sky" is seven tests in section 11.1, not one. Tests 3 to 7 exist as unit tests on small simulated data
(`test3_spectra/` to `test7_multi_instrument/`); none has run as section 11.1 states it. Test 3 needs learned latents and the
Groth Strip cell of SPHEREx (the run of 28 November used SMACS cutouts and a typed table of latents). Test 7 needs real radio
data; real X-ray data were fitted on SMACS, apart from the rest of the sky.

**What a new session does first:** look for `DONE` or `FAILED` in the output folder of job `gd1azzip` (above). If it
ended, read `session.log` (one line per round), `smacs_static_seed1_fit.json` (how it stopped, the per-round counts) and
the two `BRIDGE.md` tables, and report: how the fit ended, how many births were undone, the held-out scores beside those
of `TASKS.md` section A2 (same pixels), with the metric named. One seed, two exposures: no interval, no seed range. Then
ask Seb what he wants next. Nothing else is approved.

## 7. Decisions that are Seb's and are open

- Version 7 + 7b: accept, or say what to change. In it, three choices are his to confirm: no cost in any fit, with a greedy
  search for which atoms exist; the differences among sub-cells as the default report of the measurement; the official mosaic
  or a frozen fit of ours as the common reference for brightness classes in protocol version 2 (the build used a frozen fit of
  ours in one place and the deep-only fit of the same run in another).
- A go-ahead for any of the next steps proposed in `TASKS.md` (the solver first: the cap on births, the variance, the
  registration; then the gates; tests 3 to 7 on real data). He gave a go-ahead for the build of 28 November to another session;
  that is not a go-ahead for what follows.
- Whether results on boxes of 20 to 48 arcseconds (stages S1 and S2 of the build) count, given his rule.
- The ten instruments and the field of 2 square degrees (COSMOS is not downloaded); calibrated or raw inputs first.
- Which radio data. For X-ray, the build used Chandra and XMM on SMACS; whether that is his choice has not been heard.
- The uncommitted edit of the public library left by the build session (`src/torchsky/scene/gaussians.py`,
  `pixel_integration="quadrature"`); whether the harness runner's uncommitted changes may be pushed (that fork is public).

## 8. Where things are, and how to run (updated 29 November 2026)

- **Documents (local-only, git-ignored):** `torchsky/onesky.md` (excluded from git by `.git/info/exclude`), plus `notes/onesky_latent_sky/{START_HERE.md, TASKS.md, SMACS_MULTI_SPACE_PLAN.md, FREEZE_SPEC_V7.md, HANDOFF.md}` and local downloaded results in `notes/onesky_latent_sky/work/{s2_results, smacs_11mission}/`. The two notes as they stood before the correction of 29 November: `TASKS_before_audit.md`, `START_HERE_before_audit.md`.
- **One Sky v7 Code (PRIVATE ONLY):** `/Users/fabbros/src/astroai/torchsky-lab` (branch `onesky`, ONLY remote `origin = git@github.com:sfabbro/torchsky-lab.git`, last commit `38722934`), under `experiments/onesky_v7/` (74 unit tests reported passing by the build session; not run again by the audit). `experiments/onesky_v7/ROADMAP_AND_HANDOFF.md` has the module table and the commands; its status lines are those of 28 November, uncorrected. NEVER push One Sky code to public `torchsky` or `torchsky-harness`.
- **Public `torchsky` / `torchsky-harness`:** Left on `main` with unrelated uncommitted work (plus uncommitted `pixel_integration="quadrature"` in `torchsky/src/torchsky/scene/gaussians.py` awaiting Seb's review). Do NOT commit/push unrelated changes.
- **CANFAR & ARC Storage:** client `canfar`, storage `vls`/`vcp` or `rclone`; **ALL torchsky/One Sky data, calibrations, scripts, and outputs live strictly under `/arc/projects/astroai/torchsky/`** (migrated cleanly out of `/arc/projects/ots/`; never write under `/arc/projects/ots/` or `/arc/projects/hats/`). Sessions named `os3-*` / `torchsky-*` are ours; leave every other session untouched. Never overwrite scripts of running jobs. Never print/copy `~/.ssl/cadcproxy.pem`.
- **Jobs (29 November, 21:40 MST): `gd1azzip` is running** (the SMACS fit above). Outputs under `arc:projects/astroai/torchsky/onesky/v7/`: `test2_smacs_joint_v5_static1/` (running), `test2_lmc_f277w_v4/` (ended well; summary, scores, five saved fits), `test2_smacs_joint_v4/` (crashed; one saved fit), `bridge_v3_vs_v7_smacs_static_seed1_v4/` and `varfix_check_smacs_static_seed1/` (the scorings of 29 November, with the scored pixels). Local copies in `work/s2_results/`. A launcher that ends well writes `DONE`; the last lines of `session.log` can be lost when the container stops.
- **Python:** Pixi only (`PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 pixi run --manifest-path /Users/fabbros/src/astroai/torchsky/pixi.toml -e test -- ...`). Never `pytest -n auto` on the Mac.

## 9. A first message for the next session

> Read `notes/onesky_latent_sky/START_HERE.md`, then `TASKS.md`, then the entries of 28 and 29 November in `HANDOFF.md`, then `onesky.md`
> sections 1, 2 and 11.1. Do not build, launch or change anything yet.
> Check whether the CANFAR job `gd1azzip` (`os3-t2v5-smacs-s1`) has ended: look for `DONE` or `FAILED` in
> `arc:projects/astroai/torchsky/onesky/v7/test2_smacs_joint_v5_static1/`. Tell me how the fit ended, the per-round
> counts, and its held-out scores beside the earlier ones, with the metric named and the expected value beside any
> chi-square.
> Then tell me which of the next steps proposed in `TASKS.md` you would do first and why, and wait for my word.
