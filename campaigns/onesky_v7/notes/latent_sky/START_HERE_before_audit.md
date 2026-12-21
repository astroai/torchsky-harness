# One sky: start here

Written 27 November 2026 (evening) for a new session, by the session that ran from 22 to 27 November. Local only (`notes/` is
ignored by git). It replaces `HANDOFF.md` as the first thing to read; that file is the dated log and stays as a record.

**Updated 28 November 2026 (evening):** One Sky **version 7 + v7b** is now **built, tested (`74/74 PASS`), and running on CANFAR H100 GPUs** inside private `sfabbro/torchsky-lab` (`onesky`, `/Users/fabbros/src/astroai/torchsky-lab/experiments/onesky_v7/`), with all CANFAR data/outputs migrated strictly to `/arc/projects/astroai/torchsky/`.
- **Live tracker:** `TASKS.md` (this folder)
- **Multi-space SMACS plan (`0.5 keV → 3 mm`):** `SMACS_MULTI_SPACE_PLAN.md` (this folder)
- **Versioned private repo handoff & roadmap:** `/Users/fabbros/src/astroai/torchsky-lab/experiments/onesky_v7/ROADMAP_AND_HANDOFF.md`
- **Active CANFAR H100 jobs:** `tyo2cx9y` (`os3-t2v4-smacs`, PBB `v4` Static S1 Rd 10/12 `kkt=36`) and `wtzr9ugo` (`os3-t2v4-lmc`, PBB `v4` Arm 2a S1 Rd 5/12 `1,045` sharp stars).

**Read in this order:** this file; `TASKS.md`; `/Users/fabbros/src/astroai/torchsky-lab/experiments/onesky_v7/ROADMAP_AND_HANDOFF.md`; `onesky.md` in the repository root (sections 1, 2, 11.1, appendix A.13). "A handoff is not enough" (Seb): read the document before proposing anything.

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

`onesky.md` section 2 is **version 7** (27 November, night): a design. Nothing of it is built or run. **Seb has not read it.**
It is version 6 corrected after a cold re-verification and a fifth outside review, written on his word ("draft it directly on
onesky.md, but keep the current as an older version"). Version 6, which he did not accept ("Not yet"), is kept whole in
`onesky_v6.md`; version 5, which he accepted on 26 November, in `onesky_v5.md`.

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

**The pattern:** presenting before testing, testing the numbers and not the structure, and following one's own framing in place
of his aim. A new session should **re-derive section 2 before building on it**, not trust it.

## 6. First tasks for a new session, in order

None is launched. Each needs Seb's word before any GPU job.

1. **Read section 2 cold and re-verify it. DONE, 27 November (night).** What did not hold is in the table of section 2.16 and is
   corrected in version 7 (plus four surgical follow-up fixes in `check_version7b.py`: 1D likelihood-ratio births on Poisson
   counts, rare-event cut scoped off X-ray photon counting, additivity of unmarginalized $(\mathbf g,\mathbf I)$, and
   marginalized cross-window $\mathbf I_{{\rm marg},sf}$). Scripts in this folder: `check_cold_reverify.py`,
   `check_outside_review_27nov.py`, `check_version7.py`, `check_version7b.py`. Live progress tracker: `TASKS.md`. Do not redo
   task 1; ask Seb whether he accepts version 7.
2. **Scoring protocol, version 2,** before any new fit (section 2.7 and 11.1 ask for it): three sets of visits; classes on the
   model; pixels where the data are bright and the reference holds no light reported apart; headers read first; one score for
   every kind of instrument, in its own data space. *Known since:* SMACS with NIRCam is one visit (nine dither positions per
   filter), so its unit is a dither position; the split files hold no readout pattern; the scorer exists in the harness, with
   classes on the official mosaic.
3. **Test 1 of section 11.1:** which calculus computes the coefficient $M$ of (F6), to the stated accuracy and how fast, on one
   full NIRCam detector with a directly pixel-integrated reference. It decides the cost of everything after it. *Known since:*
   the gate is corrected (flux constant; centroid and enclosed light against the reference); neither calculus exists in the code
   in the form of (F6), and there is no pixel-integrated reference.
4. **Test 2:** stage one (one population of atoms tried at every order, exact points, births and removals by (F11), weights on
   the likelihood alone) on a full detector footprint of the LMC and of SMACS, after pure noise on the same footprint. It is new
   code: the present solver has no births, no removal and no information per atom.

A plan for tasks 2 to 4, with what each tells about the target, was given to Seb in chat on 27 November (night); the gist is in
`HANDOFF.md`. He said he may have the build done by another model: before any build, the corrected equations, the gates with
their metrics, and the small cases of the three scripts as tests that must pass are to be frozen.

"The full one sky" is seven tests in section 11.1, not one. Tests 1, 2 and 6 need no new data. Test 3 needs the Groth Strip cell
of SPHEREx. Test 7 (a second kind of instrument) needs radio and X-ray data that are not chosen.

## 7. Decisions that are Seb's and are open

- Version 7: accept, or say what to change. In it, three choices are his to confirm: no cost in any fit, with a greedy search
  for which atoms exist; the differences among sub-cells as the default report of the measurement; the official mosaic or a
  frozen fit of ours as the common reference for brightness classes in protocol version 2.
- A go-ahead to build and to launch GPU jobs for tests 1 and 2.
- The ten instruments and the field of 2 square degrees (COSMOS is not downloaded); calibrated or raw inputs first.
- Which radio and X-ray data.
- Whether the harness runner's uncommitted changes may be pushed (that fork is public); the public and private line of torchsky.

## 8. Where things are, and how to run (Updated 2026-11-28)

- **Documents (local-only, git-ignored):** `torchsky/onesky.md` (excluded from git by `.git/info/exclude`), plus `notes/onesky_latent_sky/{START_HERE.md, TASKS.md, SMACS_MULTI_SPACE_PLAN.md, FREEZE_SPEC_V7.md, HANDOFF.md}` and local downloaded results in `notes/onesky_latent_sky/work/{s2_results, smacs_11mission}/`.
- **One Sky v7 Code (PRIVATE ONLY):** `/Users/fabbros/src/astroai/torchsky-lab` (branch `onesky`, ONLY remote `origin = git@github.com:sfabbro/torchsky-lab.git`), under `experiments/onesky_v7/` (**74/74 tests PASS**, `ruff check` clean). See `experiments/onesky_v7/ROADMAP_AND_HANDOFF.md` for the full module table and exact next commands. NEVER push One Sky code to public `torchsky` or `torchsky-harness`.
- **Public `torchsky` / `torchsky-harness`:** Left on `main` with unrelated uncommitted work (plus uncommitted `pixel_integration="quadrature"` in `torchsky/src/torchsky/scene/gaussians.py` awaiting Seb's review). Do NOT commit/push unrelated changes.
- **CANFAR & ARC Storage:** client `canfar`, storage `vls`/`vcp` or `rclone`; **ALL torchsky/One Sky data, calibrations, scripts, and outputs live strictly under `/arc/projects/astroai/torchsky/`** (migrated cleanly out of `/arc/projects/ots/`; never write under `/arc/projects/ots/` or `/arc/projects/hats/`). Sessions named `os3-*` / `torchsky-*` are ours; leave every other session untouched. Never overwrite scripts of running jobs. Never print/copy `~/.ssl/cadcproxy.pem`.
- **Live GPU jobs (2026-11-28 evening):** `tyo2cx9y` (`os3-t2v4-smacs`, H100 MIG) and `wtzr9ugo` (`os3-t2v4-lmc`, H100 MIG) running `test2_v4` PBB.
- **Python:** Pixi only (`PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 pixi run --manifest-path /Users/fabbros/src/astroai/torchsky/pixi.toml -e test -- ...`). Never `pytest -n auto` on the Mac.

## 9. A first message for the next session

> Read `notes/onesky_latent_sky/START_HERE.md`, `notes/onesky_latent_sky/TASKS.md`, and `/Users/fabbros/src/astroai/torchsky-lab/experiments/onesky_v7/ROADMAP_AND_HANDOFF.md`.
> Check CANFAR sessions `tyo2cx9y` (`os3-t2v4-smacs`) and `wtzr9ugo` (`os3-t2v4-lmc`). If finished, harvest their `summary_*.json`, run `run_v3_v7_bridge_v2.sh` for full `v3` ↔ `v4` (Static + Motion F2 + Arm 2b) scoring and `build_test2_report.py`, then report the results before starting the next roadmap item (per-band birth quota, learned `(F1)` spectral templates on SPHEREx, or calibrated `WFC3_UVIS` split).
