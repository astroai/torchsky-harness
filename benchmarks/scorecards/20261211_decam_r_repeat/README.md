# DECaPS-East repeated stellar photometry

This local CPU experiment uses the two native r visits in the [frozen
five-mosaic manifest](../../../campaigns/continuous_sky/protocol/in/psf_decam_full_plane_pilot.json).
It has its own scores because neither g, i nor z contributes calibration
stars here. The larger multiband GPU comparison has a separate receipt.
The r images are both 50 seconds, with AIRMASS of 1.05 on 22 March 2021
and 1.27 on 4 March 2023 UT. CCD 61 was offline in both visits. The active
CCD roster was checked in all six science, weight and mask files. The
[layout](layout.json) records the native CCDNUM, DETPOS and DETSEC values
from the 2021 science image.

## Reading the comparison

[Protocol](protocol.json) fixes the primary model and measurement. Calibration
uses a fixed sky partition and Source Extractor positions. All neural fits
use identical training stars, native pixels and epoch budgets. The mesh
and local plane versions differ in their training sky subtraction. The
third adds a loss on whitened residuals summed over 3 by 3 pixel blocks.
The same independent outer plane and sky covariance enter *evaluation* for
all five models. Fluxes refer to the finite stamp after unit normalization
of the profile. The stamp sum is an additional diagnostic.

[Primary scores](cpu/scores.json) use only stars independently selected in
each epoch. Match the same held stars within 0.5 arcsec in both directions.
For fluxes `f1`, `f2`, subtract the median of `−2.5 log10(f2 / f1)` across
the matched sample, separately for each estimator. The primary statistic
is the RMS about this offset. Every pair has equal weight, including large
outliers. Neither astrophysical variability nor measurement artifacts
are removed. The paired jackknife omits one 2021 CCD at a time and refits
the median. It measures sensitivity to the detector sample within a single
field and pair of visits. Two visits cannot establish absolute flux accuracy,
a per-visit noise floor, or transfer to other fields.

[Additional coverage check](cpu/supplement/scores.json) includes five new
held targets. The choice to add them followed examination of the number
of matches per CCD, before scoring the flux differences. On CCDs 11, 41,
48 and 52, first restrict 2021 evaluation candidates to positions near
2023 reserved detections, then apply the selection cap. Keep the original
training rows and exclude any new targets overlapping the original inner
stamps. Refit the same PSFEx and Piff calibrations and require agreement
on their original predictions. New stars enter only the neural evaluation
set. The primary array remains separate. The plot audit checks that every
original pair has the same fluxes in both scorecards. This check provides
sparse detector coverage and should be interpreted separately.

## Measurements

All 122 detector-visits supplied all five fits, with 11,712 calibration
and 4,880 held stars. Of those held detections, 296 pairs on 57 CCDs
matched independently. The median separation was 0.053 arcsec. No star
changed detector. Positions were measured by Source Extractor.

| Profile or estimator | Gaussian RMS | Median absolute | 90th percentile | Equal CCD RMS | Huber RMS |
| --- | ---: | ---: | ---: | ---: | ---: |
| TorchSky mesh | 54.99 | 18.39 | 64.34 | 58.62 | 55.17 |
| TorchSky local plane | 56.26 | 19.69 | 66.98 | 59.73 | 54.41 |
| TorchSky plane and blocks | 56.09 | 19.39 | 67.03 | 59.58 | 54.09 |
| PSFEx | 54.09 | 17.46 | 67.47 | 58.52 | 60.98 |
| Piff | 52.51 | 16.16 | 67.18 | 56.56 | 61.06 |
| Plane-subtracted sum | 45.24 | 11.54 | 36.81 | 48.66 | — |

Units are millimagnitudes. The first four columns use the Gaussian
measurement. The sum uses no profile or fit. In the primary comparison
TorchSky mesh minus PSFEx was +0.90 mmag, with a 0.76 mmag paired
CCD jackknife standard error. For the robust measurement, increasing
the number of reweightings from eight to sixteen changed some individual
fluxes by up to 4.75%. Treat that comparison as a finite-step experiment.

### Where the discrepancy occurs

[Square aperture curves](growth.json) use the same primary stars at each
odd width from 3 to 21 pixels, centered at the rounded detection position.
With a local plane the RMS falls from 59.04 mmag at width 5 to 45.24
at width 21. Substituting the Source Extractor mesh at width 21 gives
44.64. The core fraction and fitted-to-summed flux ratios share pixels.
Their correlation cannot separate crowding, PSF changes, sky errors or
subpixel phase. The single largest absolute stamp discrepancy on CCD 54
accounts for 22.9% of summed squared stamp residuals. Omitting that same
row from every estimator and refitting each offset gives 50.50 mmag
for TorchSky mesh, 49.41 for PSFEx and 47.99 for Piff. No headline
statistic removes this source.

### Fitting local residuals

This [exploratory replay](shape/scores.json) was designed after reviewing
the original results. It repeats the same training and fits every model to
the same data, using the original variance maps and independent sky prior.
It checks each fixed-profile paired flux against the archived measurement.
The second fit adds column and row shifts, the third also includes the sum
of the two axial second differences, and the fourth frees all three second
differences independently. Each difference has its net integral removed
along the original PSF before fitting. All five coefficients can have either
sign. The model is a local linear correction to a unit-sum native profile.

| Profile | Fixed | Shift | Shift and width | Shift and shape | Shape, all CCDs |
| --- | ---: | ---: | ---: | ---: | ---: |
| TorchSky mesh | 54.99 | 51.68 | 47.87 | 46.32 | 46.85 |
| TorchSky local plane | 56.26 | 52.67 | 48.39 | 46.78 | 47.29 |
| TorchSky plane and blocks | 56.09 | 52.47 | 48.28 | 46.71 | 47.23 |
| PSFEx | 54.09 | 51.26 | 48.71 | 46.82 | 47.29 |
| Piff | 52.51 | 50.23 | 47.31 | 45.48 | 46.05 |

All values are repeat RMS in mmag. The first four columns use only
the [296 original pairs](shape/primary.png). Only the final column
uses [301 pairs covering every active detector](shape/supplement.png).
TorchSky mesh gained 8.67 mmag over its fixed-profile fit. Its difference
from PSFEx became −0.50 mmag with a 0.26 mmag paired CCD jackknife
standard error. Each single-detector deletion gave a difference between
−0.59 and −0.31 mmag. Piff had the lowest RMS among the five PSF models.
The median ratio of formal flux errors with all modes versus fixed profiles
was 1.006 for TorchSky mesh over all 4,880 original held stars. Actual errors
can include variability, incorrect source counts or profile misspecification.
Independent data are needed to validate the model ranking.

[Shape fits and aperture growth](shape-fit.png) ·
[Original focal plane](repeatability.png) ·
[Original coverage check](coverage-check.png)

### Known-flux and catalog-free controls

The [injections](injections.json) use independent Gaussian CDF integrals,
Poisson electrons, read noise and random sky-plane error. Each cell uses
512 stars. Weights use the nominal isolated brightness and profile. With
500,000 electrons, a 0.1 pixel error on each axis and a 5% width error
per axis, fitting all five extra modes reduces fractional RMS from 0.776%
to 0.168%. With the correct profile and 5,000 electrons it increases RMS
from 3.10% to 4.20%. An unmodeled 20% companion five pixels away increases
the bright-source RMS from 9.06% to 12.12% when the modes are added.

The [separate scene search](discovery.json) gives TorchSky the calibrated
Gaussian widths, a noisy image and a variance estimate made from those
pixels. Each fit starts from an empty source list. The first pass searches
the central 17 × 17 grid and refines centroids continuously. The second
configuration allows up to three detections, with a minimum improvement
of 25 in chi-square per addition. This threshold has no global significance
calibration. In 32 bright pair scenes it recovered all companions within
one pixel and reduced primary flux RMS from 5.41% to 0.165% and position
RMS from 0.243 to 0.0048 pixels. It recovered 24 of 32 fainter companions.
There were no extra detections in the 64 single-star scenes. These
controls have different noise weights, sky treatment and centering from
the first injections. Compare methods only within each experiment.

## Reproduction

Run from the harness root in a Pixi environment with an explicitly installed
torchsky subject containing `fit_stellar_fluxes` and `stellar_shape_modes`, plus the versions recorded
in `cpu/scores.json`. Provide Source Extractor and PSFEx on PATH. The original
run used separate noneditable installs for preparation and evaluation.
The shared background, ePSF and empirical PSF sources were identical.
A single such installation suffices. Use a new local scratch directory in
`WORK`. Do not write new runs into the archived scorecard.

```sh
unset PYTHONPATH
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
: "${WORK:?set a fresh scratch directory}"
archive=benchmarks/scorecards/20261211_decam_r_repeat
mkdir -p "$WORK/report"
cp "$archive/protocol.json" "$archive/layout.json" "$WORK/report/"
for visit in 1179801 975928; do
    pixi run -e test -- python -m benchmarks.prepare_psf_decam_repeats \
        --visit "$visit" --work "$WORK" --workers 2
done
for chip in 11 41 48 52; do
    pixi run -e test -- python -m benchmarks.extend_psf_decam_repeats \
        --work "$WORK" --chip "$chip"
done
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
unset VECLIB_MAXIMUM_THREADS MKL_NUM_THREADS
pixi run -e test -- python -m benchmarks.bench_psf_decam_repeats \
    --work "$WORK" --protocol "$WORK/report/protocol.json" --out "$WORK/report/cpu"
pixi run -e test -- python -m benchmarks.plot_psf_decam_repeats "$WORK/report"
pixi run -e test -- python -m benchmarks.diagnose_psf_decam_repeats \
    --work "$WORK" --scorecard "$WORK/report" --out "$WORK/report/growth.json"
pixi run -e test -- python -m benchmarks.bench_psf_decam_shape_modes \
    --work "$WORK" --scorecard "$WORK/report" --out "$WORK/report/shape"
pixi run -e test -- python -m benchmarks.plot_psf_decam_shape_modes "$WORK/report"
pixi run -e test -- python -m benchmarks.bench_psf_stellar_shape \
    --out "$WORK/report/injections.json"
pixi run -e test -- python -m benchmarks.bench_psf_stellar_discovery \
    --out "$WORK/report/discovery.json"
```

For a primary-only run omit the second loop. The stored compressed matched
tables contain the two catalogue row identifiers and physical CCDs, angular
separations and paired fluxes. The compact detector report records failures,
accepted star counts and per-adapter timings. Images, star cutouts and
per-star fitted kernels stay in the scratch directory.
