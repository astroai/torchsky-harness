# Sky record: one small record per band, a small API on top, and a learned rule

A prototype for the proposal "One Sky and the torchsky API: what limits us, and a stronger design" (21 December 2026).
It is not a torchsky API. It exists so that every number in the proposal can be checked.

| File | What it holds |
| --- | --- |
| `sky_record.py` | The small API: `Exposure`, `Response`, `Record`, `Sky`; `gather`, `infer`, `calibrate`, `predict`; the reads `coadd`, `detect`, `measure`, `residual`; the priors `Positive` and `Around` |
| `rule.py` | The learned rule, and `Learned`, which makes it a prior for `infer` |
| `test_sky_record.py`, `test_rule.py` | Seventeen checks on synthetic exposures: rotated, dithered, undersampled, masked, saturated, with a blur that varies, and with wrong pointing |
| `tasks_smacs.py`, `tasks_smacs_today.py` | Everyday tasks on nine full JWST exposures, with the record and with torchsky's current functions |
| `exactness.py` | Chi-square differences between skies on the same exposures, from the pixels and from the record |
| `two_epochs.py`, `two_epochs_motion.py`, `two_epochs_picture.py` | What changed and what moved in a deep field in a year, with the small API |
| `rule_scripts/` | The scripts that prepared the data, trained the rule and scored it, as they ran. Only the paths were changed: they read `$SKY_RECORD_DATA` |
| `results/` | The scores and timings behind the proposal's tables and chart |

## The model in three steps

1. **Record.** Every exposure adds to a data map and a weight map per band. The blur stays outside.
2. **Rule.** One small network, with the same weights for every place, scale, band and telescope, predicts a prior from
   coarse cells to fine ones. The record updates it exactly at each level. It is trained to predict exposures it was
   not given.
3. **One exact solve with the blur**, about the rule's sky and with its variance.

```python
first = infer(gather(exposures, grid, order=2), Learned(rule, bands))
sky = infer(gather(exposures, grid, sky=first), Around(first, iterations=20))
sky = infer(gather(exposures, grid, sky=sky), Around(first, start=sky, iterations=20))  # removes most of what is left
```

## Results

One cluster field, SMACS 0723. The blur is the official table averaged over the detector, one per band, except in the
everyday tasks, which use one detector position. All times are for CPU cores of a small cloud machine.

**The kept-out strip.** 45 by 126 arcseconds, never read in training. `err2` is the squared error of the sky in units of
the noise variance of one exposure, from the product of the residuals of two held-out exposures, so it holds no noise.
F277W, by signal-to-noise per cell:

| Sky from | Exposures | below 1 | 1 to 3 | 3 to 10 | 10 to 50 | 50 to 200 | above 200 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Best coadd | 1 | 0.041 | 0.155 | 0.689 | 5.63 | 78.1 | 1567 |
| Positive deconvolution | 1 | 0.141 | 0.261 | 0.944 | 7.67 | 91.9 | 2696 |
| Rule alone | 1 | 0.028 | 0.139 | 0.706 | 5.89 | 99.0 | 2967 |
| Rule and solve | 1 | 0.028 | 0.131 | 0.618 | 5.11 | 63.6 | 1297 |
| Best coadd | 2 | 0.024 | 0.071 | 0.162 | 0.863 | 21.6 | 536 |
| Positive deconvolution | 2 | 0.084 | 0.114 | 0.178 | 0.764 | 14.7 | 1309 |
| Rule alone | 2 | 0.013 | 0.067 | 0.173 | 0.772 | 19.8 | 689 |
| Rule and solve | 2 | 0.013 | 0.058 | 0.120 | 0.388 | 5.77 | 118 |
| Best coadd | 4 | 0.016 | 0.041 | 0.089 | 0.688 | 19.8 | 483 |
| Positive deconvolution | 4 | 0.056 | 0.059 | 0.098 | 0.535 | 12.2 | 1265 |
| Rule alone | 4 | 0.008 | 0.042 | 0.092 | 0.342 | 7.56 | 286 |
| Rule and solve | 4 | 0.008 | 0.033 | 0.066 | 0.150 | 1.36 | 28.5 |
| Best coadd | 7 | 0.011 | 0.027 | 0.059 | 0.629 | 21.8 | 478 |
| Positive deconvolution | 7 | 0.045 | 0.036 | 0.064 | 0.440 | 13.1 | 1276 |
| Rule alone | 7 | 0.006 | 0.031 | 0.057 | 0.226 | 7.79 | 245 |
| Rule and solve | 7 | 0.005 | 0.023 | 0.041 | 0.071 | 2.43 | 29.9 |

The coadd's smoothing and the deconvolution's number of iterations were picked afterwards, per class, to favour them.
`results/strip_scores.json` holds every setting, with the paired changes and their 68% intervals:

- With F444W and HST F160W added, F277W from four exposures changes by -4.1%, -4.2%, -4.3%, -2.9%, -1.6% and -1.0% from
  the faintest to the brightest class, and F444W by -25%, -24%, -11%, -4%, -13% and -18%.
- One F277W exposure with deep F444W and F160W has 1.2 to 3.3 times less squared error than that exposure alone.
- F356W was never in the training. From 1, 4 and 7 exposures its squared error is 1.05 to 31 times lower than the best
  coadd's.
- **It fails** on a band with no exposure at a place: errors near 40% of the signal, no better than a power law between
  the neighbouring bands (`baseline_interpolated_*.json`), and worse when the band was never in training.
- **Its stated variance is wrong**: six times too small in blank sky, four times too large at signal-to-noise 10 to 50.

**The One Sky box.** Protocol v1, 20 arcseconds, six held-out long-wave exposures, 491,561 pixels above signal-to-noise
5. The rule of this row was trained without reading a pixel of the box. Pointing, gain and background of each held-out
exposure are cross-fitted. One Sky's own prediction also cross-fits a blur code and stripes.

| Sky | Score, 68% interval | Paired difference from One Sky, JWST alone | 5 to 20 | 20 to 50 | 50 to 200 | above 200 |
| --- | --- | --- | --- | --- | --- | --- |
| Official pipeline (stage 3, blotted back) | 1.640 [1.532, 1.755] | +0.560 [+0.446, +0.680] | 1.097 | 1.089 | 3.115 | 45.985 |
| Survey Fusion, 200 GPU-minutes | 1.355 [1.290, 1.420] | +0.275 [+0.219, +0.324] | 1.239 | 1.381 | 1.629 | 5.434 |
| One Sky, JWST and HST, 12 GPU-hours | 1.154 [1.134, 1.173] | +0.073 [+0.067, +0.080] | 1.036 | 1.019 | 1.483 | 11.253 |
| One Sky, JWST alone, 400 GPU-minutes | 1.081 [1.064, 1.097] |  | 1.036 | 0.998 | 1.207 | 6.260 |
| Rule alone, 0.4 CPU-minutes | 1.118 [1.094, 1.140] | +0.037 [+0.025, +0.049] | 1.033 | 1.011 | 1.334 | 9.238 |
| Rule and solve, 0.8 CPU-minutes | 1.068 [1.048, 1.084] | -0.013 [-0.019, -0.008] | 1.045 | 1.018 | 1.155 | 3.588 |

**What remains at bright pixels is not the blur of each exposure.** With one, three or five blur numbers cross-fitted
per held-out exposure, the score is 1.074, 1.075 and 1.073 instead of 1.068. Pixels at signal-to-noise 5 to 50 get
slightly better, and those above 200 get worse, from 3.59 to 5.19 (`box_blur_test.json`).

**The record.** Nine full F277W exposures of 2048 by 2048 pixels, two threads.

| Check | Pixels, or today's function | Record |
| --- | --- | --- |
| Change of chi-square, 1% ripple of all fluxes | 34,194 | 34,177 (gathered about a zero sky: 33,547) |
| Change of chi-square, 200 new points | 336,094 | 336,826 (gathered about a zero sky: 336,884) |
| Change of chi-square, everything moved by 0.6 milliarcseconds | 27,112 | 26,843 (gathered about a zero sky: 27,036) |
| One chi-square, box of 49 arcseconds, three threads | 0.87 s | 0.011 s |
| Coadd of the nine exposures | 151 s (`torchsky.map.coadd`) | 18.1 s to gather once, then 2.44 s |
| 18 blended sources solved together | 1.94 s (`torchsky.catalogs.profile_crowded_field`) | 0.03 s, equal to 0.2 sigma |
| All 28,176 peaks above signal-to-noise 10 solved together | not run | 33 s |

On one core, in millions per second: 1.1 pixels gathered, 0.21 cells of one band for the rule with three bands together (0.48 with
one band alone), and 0.19 cells for the last solve (`speed_one_core.json`).

**What changed in a year.** Two visits of the NGDEEP parallel field, 2 February 2023 and 1 February 2024, each gathered into
one record per filter, and subtracted. Six exposures per visit and filter, a square of 61 arcseconds. The archive positions
of the visits differ by 0.69 arcseconds in F277W, which `calibrate` solves. The list of known transients (Transient Name
Server, reported by the NGDEEP team) was read after the search.

| Source | Reported magnitude | Change in F277W: magnitude, signal-to-noise | Change in F356W | Distance from the reported place |
| --- | --- | --- | --- | --- |
| AT 2024aihq | 25.92 (F200W) | 26.29, 303 | 26.43, 201 | 0.02 arcsec |
| AT 2024aihy | 27.89 (F200W) | 28.15, 58 | 28.10, 44 | 0.02 |
| AT 2024aiia | 28.12 (F200W) | 28.26, 51 | 28.26, 37 | 0.03 |
| AT 2024aihz | 29.39 (F200W) | 28.79, 32 | 28.82, 23 | 0.01 |
| AT 2024aihu | 28.81 (F200W) | 28.97, 26 | 29.53, 12 | 0.04 |
| AT 2023aefb, faded | 29.04 (F200W) | 29.96, -11 | 29.49, -13 | 0.02 |
| AT 2023aefa, faded | 29.88 (F277W) | 30.02, -10 | not found | 0.05 |
| Nucleus at 53.237258, -27.815222 | not on the list | 28.60, 37 | 28.36, 36 |  |

- Signal alone does not select them. 530 places change by more than 8 sigma in F277W and 278 in F356W, mostly in the
  spikes of bright stars and the cores of bright galaxies. Six changes in F277W are explained by a point source to more
  than 60%, and all six repeat in F356W. The two that faded are too faint for this cut.
- **Two stars moved.** At 53.247195, -27.810856 (308 nJy in F277W, 206 in F356W): 16.7 milliarcseconds east and 5.3 south.
  At 53.246313, -27.810790 (147 and 332 nJy): 15.9 east and 5.2 south. The two filters differ by 0.5 and 3.3. Of the 44
  other sources above 100 nJy, half moved by less than 0.9 and none by more than 4.8.

## Run

From a torchsky checkout next to this repository:

```sh
OMP_NUM_THREADS=2 pixi run -e test -- pytest -q ../torchsky-harness/campaigns/sky_record
```

The steps on real data, in order. Those in `rule_scripts/` take `SKY_RECORD_DATA`, a folder with the public `_cal.fits` files of JWST program
2736 (visits 02101, 02103 and 02105, NIRCam long-wave), the `_flt.fits` files of the HST bands, and the STScI
point-spread tables.

| Step | Scripts |
| --- | --- |
| Prepare the exposures: background, positions, masks, maps | `prep_jwst.py`, `register_jwst.py`, `clean_jwst.py`, `maps_jwst.py`, `prep_hst.py` |
| Train | `train_bands.py` (one HST and two JWST bands), `train_box.py` (never reads the One Sky box) |
| Score on the kept-out strip | `score_final.py`, and the classical answers `baseline_coadd_all.py`, `baseline_interpolate.py` |
| Head to head in the One Sky box | `box_predict.py`, then `box_score.py` against the archived One Sky predictions |
| Pictures of the box, and the test of the blur | `box_picture.py`, `box_picture_one_exposure.py`, `box_blur_test.py` |
| Speed on one core | `speed_one_core.py` |
| Two epochs of a deep field | `two_epochs.py` per filter, then `two_epochs_motion.py` and `two_epochs_picture.py`. They read the public `_cal.fits` files of program 2079: visits 004002 and 001002 (F277W), 004003 and 001003 (F356W), module b |
| Check that the small API gives the same sky | `api_check.py` |
