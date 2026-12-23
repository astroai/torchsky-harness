# onesky_v3: the torchsky library path and the comparators on real exposures

Design and plan: `torchsky/onesky.md` (kept out of git on purpose). This folder holds what runs on CANFAR.

| File | Role |
|---|---|
| `run_library_fit.py` | torchsky `load_exposures -> fit_sky -> predict_exposure`, protocol-v1 predictions (`--internal key:value` sets a private setting; `--load-fit` predicts from a saved fit and also saves the model's noise) |
| `comparators/ssf.py` | the representation and recipe of Spectro-Spatial Survey Fusion (arXiv:2611.21798), re-implemented for calibrated exposures |
| `run_job_v2.sh` | job script: builds the torchsky wheel from a working-tree tarball, runs `PY` (default the library runner), scores with `protocol/v1/code/score.py` |
| `collect_scores.py` | markdown table of scores across runs |
| `conformal.py` | calibrated intervals on held-out exposures (split conformal within brightness classes, leave one dither group out) |

On CANFAR the scripts are copies under `/arc/projects/ots/adass2026/scripts/onesky_v3/` with versioned names (a file a running job uses is
never overwritten). Runs write to `/arc/projects/ots/adass2026/onesky_v3/<RUN>/`.

Launch, one GPU (an env value must not contain `=`: the launcher drops it):

    canfar create headless images.canfar.net/astroai/base:latest -n os3-<name> -c 8 -m 64 -g 1 -e RUN=<run> -e TSKY_SRC=<tarball> \
      -e SPLIT=dither -e PY=run_library_fit_v2.py -e "ARGS=--budget-min 200 --seed 0 --internal direct_compact:1" \
      -- bash /arc/projects/ots/adass2026/scripts/onesky_v3/run_job_v2.sh

Checks made here: the comparator's renderer against a separately written dense sum (8e-5 of the peak); the library runner end to end on
24 and on 123 SMACS exposures (22 Nov 2026).

## Cross-instrument test and latent compression (22 Nov 2026, evening)

- `make_cross_splits.py`: the joint JWST + HST WFC3/IR list with 15 HST exposures held out (`splits_SMACS_cross.json`, passed with `--splits`).
- `run_library_fit.py` (on the cluster as `run_library_fit_v5.py`): `--instruments` (keep some instruments), `--sky-from DIR` (response-only
  fit against the sky of a saved fit, torchsky's private `_fit_response_to_sky`), `--latents kind:d,...` with `--load-fit` (every item rebuilt
  from d latents, held-out exposures predicted again under `<method>_<kind><d>`), side files `<run>/xpred/` for every held-out exposure.
- `run_job_v3.sh`: as `run_job_v2.sh`, and scores the variants `<METHOD>_*` as well.
- `score_common.py`: protocol scores of several methods on identical pixels that every library fit saw (the protocol's pixels minus those the
  loader dropped), with bootstrap intervals and paired differences. Use it, not the protocol's table, to compare library fits with anything.
- `score_cross.py`: paired scores of held-out exposures from the `xpred` side files (HST has no protocol mask); classes from a reference
  method's own prediction, one noise factor per exposure from blank sky.
- `gate.py`: the diversity gate. From the two scripts above, each run with an instrument's alone fit as reference, it says per class
  whether each joint fit is worse, level or better on that instrument, and passes a joint fit when no instrument is worse in the
  headline. With the runs' `fit.log` it also reports how many patch draws each instrument got in the joint fit relative to its alone fit.
- `run_gate_job.sh`: the two scorers, the gate and optionally `diag_sources.py` for one round, as a CANFAR CPU job (env: run and
  prediction folders as `label:path`; see its header). Outputs `gate_jwst`, `gate_hst`, `gate` and `diag_sources` (`.json`, `.md`).
- Runs: `x_hst_*` (HST alone), `x_joint_*` (both), `x_h2j_*` (HST sky, JWST response fitted), `x_j2h_*` (JWST sky, HST response fitted),
  `lat_*` (latent variants of the JWST fits); `_base` = reference renderer, `_direct` = compact items at exact positions.
- Comparator on arc: `ssf_v3.py` (22 Nov, 23:30 UTC) bounds the (pixel, component) pairs per piece (`--max-pairs`); `ssf_v2.py` ran out of GPU
  memory near 115,000 components. Runs: `ssf3_11ep`, `ssf3_200m`, `ssf3_11ep_noF200W`.
- `run_library_fit.py --shifts-from JOINT_FIT` (on arc: `run_library_fit_v6.py`, tarball `torchsky-wt-45fc2a44-4d7276da.tar.gz`): with `--sky-from`, every
  exposure starts at the translation a joint fit found for it (cards `TSSHIFTX`, `TSSHIFTY`); no search. Runs `x_h2jk_*`: the control for
  `x_h2j_*`, whose JWST exposures ended a median 59 mas from where the joint fit puts them.
- Comparator `ssf_v4.py` (23 Nov): `--fit-background 1` fits one constant per exposure (the median of a cut is not one level across cuts of a
  cluster box). Runs `ssf4_200m`, `ssf4_200m_noF200W`. `score_common.py --bands F150W` scores one filter. `lib_base_s0_400m`: the baseline at the
  new renderer's 400 minutes.

## Kernel start, noise and coverage tests, a second field (23 Nov 2026)

- `run_library_fit.py` (on the cluster as `run_library_fit_v12.py`, through `torchsky.map.exposure_fit.experimental`): `--kernel-start NPZ`
  and `--kernel-start-wfc3ir NPZ` (the kernel starts from point-source images), `--flat-noise 1` (the pipeline error of an exposure replaced
  by one number, its blank-sky median), `--noise-floor-max`, `--train-half 0|1` (every second training exposure of each filter and detector),
  `--train-filters`, `--spectral-k`.
- `mask_check.py`: share of in-box pixels the loader drops, per flag.
- Job script: `FIELD=LMC` runs the second field; `SCORE=0` skips scoring.
- A field with several visits needs `--internal coarse_reg:xcorr --internal coarse_reg_reference:visit` and a search radius that covers the
  offsets between visits. LMC box 0: up to 1.84 arcsec (the 2022 commissioning visits), so `coarse_reg_radius:3`. A probe job
  (`--budget-min 1 --no-predict`, `SCORE=0`) logs every visit's offset in about ten minutes. Runs `lmc3_*` (radius 1.5) left 70 of 220
  exposures unplaced and are invalid; `lmc4_*` place all 220.
- `diagnostics/`: the analysis scripts behind the recorded numbers (see its README).

## Past the 20.48" box: a grid of boxes (21 Dec 2026)

Protocol v1 scores one 20.48" box, about a third of a NIRCam detector, so the response sees little of each detector and a fit of more sky
cannot be scored. torchsky's `fit_sky` now fits observations cut for several boxes (one sky per box under one response; torchsky PR 12).

- `make_grid_splits.py`: the v1 splits widened to an n x n grid of boxes centred on box 0 (box 0 unchanged, so its pixels and scores stay
  comparable with every v1 run). Held-out units are the base's (NIRCam dither positions, HST exposures), with every image of them that
  overlaps a box; cover fractions by the header WCS on 21 x 21 points per box, as v1. Prints and stores, per (filter, box), the training and
  held-out units that cover it. Only the base's images are considered (SMACS v1 lists every module-B NIRCam image; an HST image that misses
  box 0 is not in it).
- `run_library_fit.py --boxes all|ids`: loads every selected box (`load_exposures` once per box), fits them together, predicts each held-out
  cut from its own box's sky, and merges an exposure's cuts into one protocol file (a pixel takes the box whose square holds its centre).
  Side files: `xpred/<root>.npz` for box 0 (paired with one-box runs), `xpred/<root>__b<id>.npz` for the others, each holding only the pixels
  its box owns.
- `run_job_v5.sh`: `run_job_v4.sh` with the protocol root as a choice (env `PR`), for a grid protocol root.
- `run_grid_protocol.sh`: a CPU job that writes a grid protocol root (`protocol/v1g<n>`: grid splits, reference mosaics that cover the grid,
  held-out masks with v1's aligned WCS and noise factors, and the zero method's scores). It writes only that new folder. v1's mosaics are
  36.5" cut-outs about box 0, so the job makes new ones with `protocol/official_align.py --wcs-from v1/align_SMACS --cutout-arcsec <n x 20.48>`:
  v1's alignment (no new tweakreg), v1's jwst version when v1's pip freeze names it, and a pixel lattice that contains box 0's, so box 0's
  reference S/N is drizzled onto the same pixels as v1's. `box0_vs_v1.json` checks that box 0's valid pixels and box ids equal v1's and how
  far its `snr_ref` moved.
- First grid root, `protocol/v1g3` (21 Dec, job jccm9npn): 9 boxes, 209 images (dither: 164 training, 45 held-out, of which 30 NIRCam with
  masks), 58 masks. Box 0's pixels are the same as v1's for all 50 common exposures, but `valid` differs in all 50 and `snr_ref` moves
  (median per-exposure p99 of |change|/S/N 0.13). Cause: v1's masks (9 Nov) and mosaics were made from `_cal` files downloaded before
  13 Nov; the files on arc now (and read by the grid and by every torchsky run since) are a full re-download from MAST on 13 Nov
  (`jwst_cal/fetch_cal.log`), and the earlier files are gone. On three exposures checked: short wave, about 1% of box 0's pixels change
  validity in both directions (faint pixels, v1 S/N 3 to 5) and `snr_ref` away from the cores moves by 5% (p99 11%); long wave, 0.4%, and
  the pixels v1 kept and v1g3 drops are brighter (median S/N 36). So v1 and v1g3 scores are not comparable, and v1's sigma (old ERR) was
  paired with the new data in every run since 13 Nov (the same for every method, so paired differences stand). Noise factors are still
  v1's. One-box runs are compared with grid runs inside v1g3, e.g. `score_common.py --heldout v1g3/heldout/SMACS --kept <grid run>/xpred
  --methods onebox=v1/pred/SMACS/<one-box run>/dither grid=v1g3/pred/SMACS/<grid run>/dither --boxes 0` (`--boxes all` scores every box
  of the grid run and adds a headline per box). Zero method on v1g3: dither 101 [90, 112] over 30 exposures, filter_F200W 67.8.

`run_grid_score_job.sh` runs both scores on CANFAR (box 0 paired with one-box fits, then every box of the grid run) into one new folder.

## Checkpoints and resuming (22 Dec 2026)

A CANFAR outage at 23:40 UTC on 21 Dec killed every GPU session, among them the six gate fits and the first 3 x 3 grid fit, 20 to 30% into
their 400-minute budgets, with nothing saved. torchsky's `fit_sky(..., checkpoint=path)` (sfabbro/torchsky PR 16) now saves the main fit's
state every 30 minutes and at its end, and a run of the same fit resumes from it (bit for bit on the CPU).

- `run_library_fit.py --checkpoint FILE`: passes it to `fit_sky` (and to the kernel-start variant); refuses a torchsky without it.
- `run_job_v6.sh`: v5 with `--checkpoint $OUT/checkpoint/fit.pt` added (CKPT=0 leaves it out, as do comparator scripts,
  `--load-fit` and `--sky-from`) and `RESUME=1` to relaunch a run whose folder
  exists, with the same RUN and env: the fit resumes from the checkpoint, the logs are appended, and the launch's provenance goes to
  `$OUT/provenance_resume_<UTC time>`. Without `RESUME=1` an existing run folder is refused, as before.

## The 3 x 3 grid fit (22 Dec 2026): no score

One GPU fit of the nine boxes of v1g3 under one response (`grid3_d400_8d67d56_r2`, torchsky 8d67d56, 400 minutes, 748 cuts) was run after
the 21 Dec outage killed its first attempt. Its main fit ended, then the session died about 50 minutes into the second of the three held-out
passes. Neither the log nor CANFAR gives a reason (no traceback; 64 GB requested; the first pass ran in the same memory). The run
predates checkpoints, so the fitted sky is lost and there are no predictions. What its log shows:

| | grid fit | one-box fit `lib_direct_s0_400m` |
|---|---|---|
| steps | 4850 at 4.95 s | 4249 at 5.65 s |
| steps per box | 450 to 650 | 4249 |
| registration pre-pass | 9 boxes x 150 steps, about 16 to 19 minutes per iteration | |
| GPU memory (peak) | 13.5 GB | |
| blur dilation, maximum and final | 2.54, 1.57 | |
| learned noise floor, final (per channel) | 0.121, 0.061 (the first at its bound of 0.2 at step 1475) | |

- The number of boxes hardly changes the cost of a step or the GPU memory, so nine boxes need about nine times the time for equal training
  per box: a field of N boxes costs N one-box fits, and sharing the response does not change that. A score of this fit would mostly have
  measured too few steps per box.
- The pipeline works from fit to predictions: the CPU runs `grid3_smoke_cpu_nircam` (124 steps) and `grid3_smoke_cpu_nircam_fast` (34 steps)
  predicted all 30 held-out exposures (165 cuts). They are far too short to score.
- The held-out stage took 50 minutes per pass on the GPU (three passes) and logs nothing until a pass ends.
- Six 20.48 arcsec gate fits (JWST alone; HST alone, with and without motion; the joint fit plain, with sky groups, and with groups and
  motion) were cancelled in the queue on 22 Dec: no scores.

The fit was not rerun. One Sky's main line is now one record per exposure with one learned rule, so no new per-box fits start, and
`lib_direct_s0_400m` (one box, 400 minutes) stays the baseline of the per-box fits. To get the missing scores, launch the fit again with
`run_job_v6.sh` (it saves a checkpoint) and score it with `run_grid_score_job.sh`.
