# Sky record: one small record per band, a small API on top, and a learned rule

The record and its small API are now `torchsky.experimental.record`. This folder holds what tests them on real data, and
the learned rule. It started as a prototype for the proposal "One Sky and the torchsky API: what limits us, and a stronger
design" (21 December 2026), and it keeps every number of the proposal checkable.

| File | What it holds |
| --- | --- |
| `many_fields/` | The learned rule, trained on 106 public NIRCam fields and tested on 18 others, with the library's record |
| `tasks_smacs.py`, `tasks_smacs_today.py` | Everyday tasks on nine full JWST exposures, with the library's record and with torchsky's current functions |
| `exactness.py` | Chi-square differences between skies on the same exposures, from the pixels and from the record |
| `two_epochs.py`, `two_epochs_motion.py`, `two_epochs_picture.py` | What changed and what moved in a deep field in a year, with the library's record |
| `sky_record.py`, `test_sky_record.py` | The prototype of the record, which only the first rule still uses, and its checks |
| `rule.py`, `test_rule.py` | The first rule, trained on one to three fields, and its checks |
| `rule_scripts/` | The scripts that prepared the data, trained the first rule and scored it, as they ran. Only the paths were changed: they read `$SKY_RECORD_DATA` |
| `rule_scripts/fields/` | The same steps on two other fields, each described by one small file (`deep.json`, `group.json`) |
| `rule_scripts/errors/`, `rule_scripts/colour/` | Two later networks for the first rule: one states the error of the final sky, one predicts a band with no exposure |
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

The tables come from one cluster field, SMACS 0723, unless they say otherwise. The blur is the official table averaged over the
detector, one per band, except in the everyday tasks, which use one detector position. All times are for CPU cores of a small cloud machine.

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

**The record.** Nine full F277W exposures of 2048 by 2048 pixels, two threads. The first three rows compare skies on the four
that cover a square of 49 arcseconds.

| Check | Pixels, or today's function | Library's record |
| --- | --- | --- |
| Change of chi-square, 200 new points | 334,738 | 334,702 (gathered without a sky: 334,690) |
| Change of chi-square, everything moved by 0.6 milliarcseconds | 12,794 | 12,411 (gathered without a sky: 11,786) |
| Change of chi-square, 1% ripple of all fluxes | 696 | 669 (gathered without a sky: 2,032) |
| One chi-square of that square | 10.8 s | 0.050 s |
| Coadd of the nine exposures | 151 s (`torchsky.map.coadd`) | 33.7 s to gather once, then 6.8 s |
| 18 sources solved together | 1.69 s (`torchsky.catalogs.profile_crowded_field`) | 0.30 s; the fluxes differ by 0.04 sigma, with a scatter of 0.19 |
| 135 sources, in the crowded middle of the field | 14.1 s | 0.33 s; 0.08 sigma, with a scatter of 0.23 |
| All 28,662 peaks above signal-to-noise 10 solved together | not run | 36 s |

On one core, in millions per second: 1.1 pixels gathered, 0.21 cells of one band for the rule with three bands together (0.48 with
one band alone), and 0.19 cells for the last solve (`speed_one_core.json`).

**Two other fields.** The NGDEEP parallel field (program 2079, blank sky, 6,614 s per F277W exposure, noise three times lower
than in the cluster field) and Stephan's Quintet (program 2732, nearby galaxies, 236 s, noise 2.2 times higher). Each field was
split into two halves. All scores below come from the half that no training read. A new field is read in the noise units of
the cluster field, so a deeper exposure is a larger weight. Three sets of the same 40,018 weights are compared: those of the
tables above, the same after 1,200 more steps on the cluster field, and the same after 1,200 more steps on all three fields.
`err2` of F277W from F277W alone, in units of each field's own noise. The classical sky is the best of six coadds and three
positive deconvolutions, picked afterwards for each class:

| Field | Exposures | Sky | below 1 | 1 to 3 | 3 to 10 | 10 to 50 | 50 to 200 | above 200 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NGDEEP | 1 | Best classical sky | 0.072 | 0.239 | 0.453 | 1.15 | 10.8 | 590 |
| NGDEEP | 1 | Weights of the first field | 0.037 | 0.224 | 0.405 | 0.903 | 7.03 | 474 |
| NGDEEP | 1 | Trained longer on the first field | 0.036 | 0.211 | 0.376 | 0.837 | 6.87 | 467 |
| NGDEEP | 1 | Trained on three fields | 0.030 | 0.225 | 0.410 | 0.901 | 6.72 | 451 |
| NGDEEP | 4 | Best classical sky | 0.031 | 0.091 | 0.142 | 0.389 | 2.23 | 297 |
| NGDEEP | 4 | Weights of the first field | 0.017 | 0.082 | 0.114 | 0.242 | 1.35 | 82.3 |
| NGDEEP | 4 | Trained longer on the first field | 0.019 | 0.086 | 0.111 | 0.232 | 1.29 | 82.1 |
| NGDEEP | 4 | Trained on three fields | 0.014 | 0.088 | 0.115 | 0.243 | 1.34 | 80.0 |
| Stephan's Quintet | 1 | Best classical sky | 0.049 | 0.151 | 0.511 | 1.30 | 6.00 | 924 |
| Stephan's Quintet | 1 | Weights of the first field | 0.015 | 0.114 | 0.429 | 1.35 | 8.21 | 937 |
| Stephan's Quintet | 1 | Trained longer on the first field | 0.018 | 0.113 | 0.453 | 1.37 | 8.27 | 947 |
| Stephan's Quintet | 1 | Trained on three fields | 0.021 | 0.107 | 0.415 | 1.33 | 7.48 | 871 |
| Stephan's Quintet | 3 | Best classical sky | 0.023 | 0.073 | 0.193 | 0.431 | 2.74 | 703 |
| Stephan's Quintet | 3 | Weights of the first field | 0.004 | 0.063 | 0.158 | 0.458 | 2.34 | 153 |
| Stephan's Quintet | 3 | Trained longer on the first field | 0.004 | 0.066 | 0.179 | 0.463 | 2.36 | 158 |
| Stephan's Quintet | 3 | Trained on three fields | 0.006 | 0.058 | 0.157 | 0.446 | 2.18 | 147 |

Change of the squared error of F277W when F444W is added, with as many exposures (four on the cluster strip, with five of HST
F160W; four on NGDEEP; three on Stephan's Quintet):

| Field | Weights | below 1 | 1 to 3 | 3 to 10 | 10 to 50 | 50 to 200 | above 200 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Cluster strip | Weights of the first field | -4.1% | -4.2% | -4.3% | -2.9% | -1.6% | -1.0% |
| Cluster strip | Trained longer on the first field | +0.5% | +1.1% | -1.2% | -4.0% | -3.5% | -0.3% |
| Cluster strip | Trained on three fields | -14.9% | -1.7% | -0.9% | -2.4% | -2.4% | -1.8% |
| NGDEEP | Weights of the first field | -14.5% | +3.0% | -0.7% | -0.8% | +2.0% | -1.6% |
| NGDEEP | Trained longer on the first field | -10.5% | +1.0% | -1.3% | -1.6% | +0.5% | -0.6% |
| NGDEEP | Trained on three fields | +1.6% | -7.4% | -3.7% | -1.7% | -1.4% | -2.5% |
| Stephan's Quintet | Weights of the first field | +35.2% | +1.6% | +5.8% | +0.9% | +0.5% | -3.0% |
| Stephan's Quintet | Trained longer on the first field | +66.2% | +0.6% | +17.4% | +6.4% | +1.3% | -2.6% |
| Stephan's Quintet | Trained on three fields | -11.9% | +0.3% | +0.9% | +0.5% | +0.6% | -3.8% |

A band with no exposure at the place, predicted from the other band: root of the squared error over the root of the squared
signal. The baseline is the other band's sky times one flux ratio per class, picked afterwards:

| Field | Predicted | Sky | 1 to 3 | 3 to 10 | 10 to 50 | 50 to 200 | above 200 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| NGDEEP | F444W from F277W | One flux ratio | 0.36 | 0.44 | 0.30 | 0.22 | 0.29 |
| NGDEEP | F444W from F277W | Weights of the first field | 0.38 | 0.41 | 0.32 | 0.28 | 0.33 |
| NGDEEP | F444W from F277W | Trained longer on the first field | 0.38 | 0.39 | 0.30 | 0.27 | 0.34 |
| NGDEEP | F444W from F277W | Trained on three fields | 0.47 | 0.46 | 0.35 | 0.30 | 0.33 |
| NGDEEP | F277W from F444W | One flux ratio | 0.46 | 0.36 | 0.39 | 0.38 | 0.25 |
| NGDEEP | F277W from F444W | Weights of the first field | 0.68 | 0.41 | 0.31 | 0.26 | 0.25 |
| NGDEEP | F277W from F444W | Trained longer on the first field | 0.85 | 0.48 | 0.33 | 0.24 | 0.23 |
| NGDEEP | F277W from F444W | Trained on three fields | 0.61 | 0.37 | 0.30 | 0.24 | 0.24 |
| Stephan's Quintet | F444W from F277W | One flux ratio | 0.31 | 0.12 | 0.18 | 0.40 | 0.36 |
| Stephan's Quintet | F444W from F277W | Weights of the first field | 0.38 | 0.12 | 0.22 | 0.50 | 0.58 |
| Stephan's Quintet | F444W from F277W | Trained longer on the first field | 0.35 | 0.15 | 0.22 | 0.48 | 0.55 |
| Stephan's Quintet | F444W from F277W | Trained on three fields | 0.30 | 0.20 | 0.24 | 0.44 | 0.54 |
| Stephan's Quintet | F277W from F444W | One flux ratio | 0.15 | 0.20 | 0.23 | 0.28 | 0.37 |
| Stephan's Quintet | F277W from F444W | Weights of the first field | 0.44 | 0.19 | 0.26 | 0.36 | 0.53 |
| Stephan's Quintet | F277W from F444W | Trained longer on the first field | 0.54 | 0.22 | 0.23 | 0.34 | 0.55 |
| Stephan's Quintet | F277W from F444W | Trained on three fields | 0.34 | 0.18 | 0.20 | 0.28 | 0.51 |

- One band alone, the first weights have less squared error than the best classical sky in 20 of the 24 cases above. The four
  others are bright structure in the galaxy group. There the last solve trusts the rule too much. With `beta` 0.12 and `scale` 4 in
  `polish.py` instead of 0.03 and 1, the error from one exposure changes by -4.7%, +3.1%, -3.7%, -12.7% and -4.7% in the classes
  above signal-to-noise 1 (`other_field_group_solve_width.json`).
- F444W raises the error of F277W on a new field by up to 6% with the first weights, by up to 17% after more training on the
  first field, and by 1% at most after training on all three (above signal-to-noise 1).
- On the cluster's own strip, the weights trained on three fields are at most 5% worse and up to 12% better than the first ones.
- **Still wrong on every field**: a band with no exposure, and the stated variance. Over the squared error of the rule alone it
  is 0.17, 0.12 and 0.64 in blank sky and 4.4, 3.6 and 2.7 at signal-to-noise 10 to 50 (NGDEEP, cluster, Stephan's Quintet).
- The two bands of a field must share one frame. The archive positions of the two NGDEEP visits differ by 0.69 arcseconds, so
  F444W, which comes from one visit, first lay 0.35 arcseconds away from F277W. `align_bands.py` ties them to 0.5
  milliarcseconds.

**The stated error of the final sky.** A small network of 4,609 weights corrects the variance that the last solve leaves by
formula. It learns from the product of what the final sky leaves in two halves of the exposures that it was not given, in the
training regions of all three fields. The table gives the stated variance over the squared error, both summed over a class,
on the parts that no training read (`final_sky_stated_error.json`, which also has 68% intervals and a network trained on the
cluster field alone):

| Field | Sky | Exposures | Formula: 1 to 3, 3 to 10, 10 to 50 | Network: 1 to 3, 3 to 10, 10 to 50 |
| --- | --- | --- | --- | --- |
| NGDEEP | F277W | 4 | 0.16, 0.51, 0.61 | 0.72, 0.95, 0.91 |
| NGDEEP | F277W | 1 | 0.05, 0.20, 0.48 | 0.69, 0.94, 1.00 |
| NGDEEP | F277W | 4, with 4 of F444W | 0.16, 0.57, 0.62 | 1.07, 1.44, 1.26 |
| NGDEEP | F444W | 4, with 4 of F277W | 0.28, 0.46, 0.49 | 0.93, 0.95, 1.01 |
| Cluster strip | F277W | 4 | 0.27, 0.56, 0.67 | 1.09, 1.15, 1.42 |
| Cluster strip | F277W | 1 | 0.08, 0.12, 0.11 | 1.38, 0.83, 0.47 |
| Cluster strip | F277W | 4, with 4 of F444W and 5 of F160W | 0.26, 0.55, 0.68 | 1.10, 1.23, 1.67 |
| Cluster strip | F444W | 4, with 4 of F277W and 5 of F160W | 0.29, 0.51, 0.52 | 1.04, 1.14, 1.48 |
| Stephan's Quintet | F277W | 3 | 0.13, 0.47, 0.43 | 0.75, 1.51, 1.93 |
| Stephan's Quintet | F277W | 1 | 0.08, 0.37, 0.44 | 0.83, 0.93, 1.38 |
| Stephan's Quintet | F277W | 3, with 3 of F444W | 0.09, 0.38, 0.40 | 0.62, 1.41, 1.68 |
| Stephan's Quintet | F444W | 3, with 3 of F277W | 0.19, 0.55, 0.52 | 0.73, 1.07, 1.21 |

35 of the 36 values lie within a factor of two of one. The sky itself does not change.

**A band with no exposure.** A network of colours starts from a random walk of the log of the brightness along the log of the
wavelength, which is a power law between two bands, and learns the departures. With three fields to learn from it does no better
than the simple laws (`missing_band_colours.json`): the root of the squared error over the root of the squared signal is 0.21 to
0.28 for F356W from its two neighbours on the cluster strip, against 0.16 to 0.18 for a power law. In F444W from F277W alone, on
NGDEEP, it is 0.36, 0.44, 0.29, 0.22 and 0.28 from the second class to the last, against 0.36, 0.44, 0.30, 0.22 and 0.29 for one
flux ratio per class, picked afterwards.

**What changed in a year.** Two visits of the NGDEEP parallel field, 2 February 2023 and 1 February 2024, each gathered into
one record per filter, and subtracted with `Record.change`. Six exposures per visit and filter, a square of 76 arcseconds. The
archive positions of the visits differ by 0.69 arcseconds in F277W, which `calibrate` solves. The list of known transients
(Transient Name Server, reported by the NGDEEP team) was read after the first search.

| Source | Reported magnitude | Change in F277W: magnitude, signal-to-noise | Change in F356W | Distance from the reported place |
| --- | --- | --- | --- | --- |
| AT 2024aihq | 25.92 (F200W) | 26.21, 322 | 26.33, 210 | 0.04 arcsec |
| AT 2024aihy | 27.89 (F200W) | 28.11, 60 | 28.01, 45 | 0.02 |
| AT 2024aiia | 28.12 (F200W) | 28.21, 52 | 28.14, 40 | 0.04 |
| AT 2024aihz | 29.39 (F200W) | 28.70, 34 | 28.71, 24 | 0.02 |
| AT 2024aihu | 28.81 (F200W) | 28.90, 28 | 29.46, 12 | 0.05 |
| AT 2023aefb, faded | 29.04 (F200W) | 29.89, -11 | 29.37, -13 | 0.03 |
| AT 2023aefa, faded | 29.88 (F277W) | 29.93, -11 | not found | 0.04 |
| Nucleus at 53.237256, -27.815225 | not on the list | 28.51, 41 | 28.25, 36 |  |
| Nucleus at 53.249599, -27.818848 | not on the list | 24.93, 1,116 | 24.47, 1,204 |  |

- Signal alone does not select them. 1,547 places change by more than 8 sigma in F277W and 889 in F356W, mostly in the
  spikes of bright stars and the cores of bright galaxies. Seven changes in F277W are explained by a point source to more
  than 60%: the five new transients and the two nuclei. All seven repeat in F356W. The two that faded are too faint for this cut.
- A point source explains 98% of the brightest new transient in F277W and 99% in F356W, and 91% and 92% of the second nucleus.
- **The core of a bright galaxy rose by 9%.** The second nucleus of the table has 4.4 microjansky in F277W and 6.3 in F356W,
  and gained 8.7% and 9.4%. The flux of the 102 compact sources above 50 nJy scatters by 1.1% and 1.0% between the visits. The 7 Ms
  Chandra catalogue (HEASARC, `chandfs7ms`) has no source within 12 arcseconds of it, or within 18 arcseconds of the first.
- **Two stars moved.** At 53.247195, -27.810858 (335 nJy in F277W, 232 in F356W): 16.6 milliarcseconds east and 5.0 south.
  At 53.246310, -27.810789 (159 and 377 nJy): 15.8 east and 5.0 south. The two filters differ by 0.1 and 0.7. The stars are 2.8
  arcseconds apart and move together, so they are probably a pair.
- Half of the 66 sources above 100 nJy that a point source explains to 95% moved by less than 0.6 milliarcseconds. Apart from
  the two stars, none moved by more than 3.9.
- The prototype gave the same sources, with fluxes up to 11% lower: it took the blur table as it is, and the library scales it
  to a sum of one (1.065 before, in F356W).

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
| Two other fields | In `rule_scripts/fields/`, with `SKY_FIELD` a folder that holds `field.json` (copied from `deep.json` or `group.json`) and the public `_cal.fits` files of programs 2079 and 2732: `prep.py`, `register.py`, `register_epochs.py` (two visits), `clean.py`, `maps.py` per band, then `align_bands.py` for the second band, `clean.py` and `maps.py` again, `train_fields.py`, `score.py`, `score_pair.py`, `score_missing_band.py`, `score_solve_width.py`. For the cluster strip after more training: `rule_scripts/score_pair_strip.py` |
| The stated error of the final sky | In `rule_scripts/errors/`: `collect_final.py`, `train_final.py`, `eval_final.py`. The error of the rule alone: `train_err.py`, `eval_err.py` |
| A band with no exposure | In `rule_scripts/colour/`: `pre.py`, `train_colour.py`, `eval_colour.py` |
| Two epochs of a deep field | `two_epochs.py` per filter, then `two_epochs_motion.py` and `two_epochs_picture.py`. They read the public `_cal.fits` files of program 2079: visits 004002 and 001002 (F277W), 004003 and 001003 (F356W), module b |
| Check that the prototype gives the same sky as these scripts | `api_check.py` |
| Many fields | See `many_fields/README.md` |
| The rule of the many fields, on the three fields above | `new_rule.py`: the regions, exposures, last solve and scores of the first rule. The new one never saw any of the three |
