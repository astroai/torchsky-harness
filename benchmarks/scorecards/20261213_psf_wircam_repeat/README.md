# WIRCam repeatability, from sky to individual stars

On the later five visits **Torchsky reduced the median sky repeat
difference from 8.66 to 7.75 ADU** against CASU Nebuliser with the
same earlier exposures. The protected model retained 99.89% of the
persistent diffuse probe and 89.83% of its one-visit counterpart.
The stellar fits tell a different story. Once each star has a local
sky estimate, changing the large-scale background alone did little
for either its flux or its position.

![Sky and stellar repeatability on four WIRCam detectors](wircam.png)

## Matched sky tests

The [parent design](../20261213_psf_wircam_bulge/README.md) uses CFHT
WIRCam H-band observations of OGLE-2008-BLG-270 from a single night.
All 20 paired sky-retaining and pipeline-reduced exposures were
verified. The first ten supplied two passes over a five-position dither.
The development pass had already been inspected. The later pass,
1801977–81, was also used in earlier experiments. This is exploratory
within-night evidence. Four 2048 × 2048 detectors are represented.

### Repeat differences in ADU

The first block scores 57,742 matched pairs of 32 × 32 pixel cells.
Each image can contribute its own pixels to the sky estimate, as
in a standard full-image run of Nebuliser. The exception is the
held-cell control, which excludes each current scoring cell entirely.
The last block reserves one checkerboard parity of native pixels in
every scoring cell. Fit from the opposite parity and predict the
reserved pixels, then switch. These 115,480 pairs use fewer pixels per
median and must be compared within their block.

| Information used | Method | Median | P90 | P99 |
| --- | --- | ---: | ---: | ---: |
| Full image | CASU + repeats | 8.66 | **23.61** | **63.04** |
| Full image | Torchsky pooled | **7.19** | 25.82 | 87.82 |
| Full image | Torchsky protected | 7.75 | 29.61 | 94.13 |
| Held cells | Torchsky prior | 11.33 | 34.30 | 95.51 |
| Reserved pixels | CASU + repeats | 13.56 | **36.00** | 96.14 |
| Reserved pixels | Torchsky cross prediction | **12.99** | 36.55 | **93.83** |
| Reserved pixels | Torchsky held-cell prior | 13.70 | 39.09 | 99.21 |

The 10.4% improvement in the full-image protected median shrinks to
4.2% for the separate cross-prediction estimator. The latter predicts
each half directly and has its own gain. Both pipelines use the
same registration derived from full images. CASU receives zero
confidence and zero input for hidden pixels. Earlier calibration
exposures have full coverage. The split is a prediction check with
correlated sky, sampling and detector structure. It cannot establish an
absolute sky level. P90 and P99 matter for tails. Nebuliser still
wins both in the full-image comparison.

| Detector | Full CASU | Full protected | Reserved CASU | Reserved Torchsky |
| --- | ---: | ---: | ---: | ---: |
| 77 | 8.88 | 7.88 | 14.00 | 13.18 |
| 52 | 7.80 | 6.46 | 12.05 | 10.69 |
| 54 | 8.12 | 7.44 | 12.67 | 11.91 |
| 60 | 10.05 | 10.23 | 15.90 | 17.82 |

The detector 60 loss appears under both protocols. Its CASU reserved
P99 is 772.69 ADU, compared with 143.58 for Torchsky. Inspect defects,
readout structure and the effects of confidence holes before
interpreting that tail. Pooled percentiles weight the observed cells.
The same sky and visits contribute to multiple pairs.

### Detector 60 and bright structure

In a [local breakdown](brightness.json), detector 60 accounts for **340
of the 491** protected full-image differences above 100 ADU across the
mosaic. Of those 340, 241 occur in the brightest tenth of earlier
detector 60 sky cells. These cells contribute 1,695 of 14,366 pairs
due to different overlaps. On them, the median is 35.88 ADU for the
protected model versus 15.29 for the earlier local CASU run. Away from
them it is 9.08 versus 9.55 ADU. The corresponding P90 outside the
brightest cells remains worse at 48.11 versus 25.99 ADU. A model of
bright wings is worth testing, along with detector effects that need
not trace those wings.

To reproduce the strata, take the registered 32-pixel cell medians
from each of the ten unmodified sky-retaining calibration images.
Subtract the spatial median from each frame, then take the median
over time at each location, ignoring missing cells. Find the 90th
percentile per detector on supported scoring cells with at least two
live later visits. Divide the already pair-centred absolute differences
at this threshold, assigning equality to the bright group. The
100 ADU cut is a descriptive tail count. This analysis was chosen
after seeing the errors and cannot identify a physical cause.

### How much light survived

The [injection records](sky.json) use the parent experiment's broad
Gaussian (200 ADU peak, σ = 48 px) and compact Moffat probes. All were
injected before background estimation. The [CASU values](../20261213_psf_wircam_nebuliser/casu.json)
come from the earlier local build on the same files. The full-image
and reserved-pixel repeat differences above were recomputed directly
with the CANFAR binary. The [faint test](faint.json) uses separate,
off-centre elongated Gaussians with 40 ADU peaks, 90 × 30 px standard
deviations, rotated axes and no added stars. These are noiseless
perturbations of detrended data. They measure changes in the
template-projected sky, with the original masks and fixed registration.

| Method | Persistent diffuse | Single diffuse | Single compact | Persistent faint | Single faint |
| --- | ---: | ---: | ---: | ---: | ---: |
| CASU + repeats | 12.03% | 12.04% | 99.75% | Unmeasured | Unmeasured |
| Held-cell prior | 99.91% | 89.75% | 99.54% | 99.81% | 83.22% |
| Pooled | 99.91% | 88.19% | 98.76% | 99.79% | 75.31% |
| Protected | 99.89% | 89.83% | 98.82% | 99.88% | 80.71% |

The faint one-visit result rules out a blanket claim of lossless
diffuse transfer. Compact throughput is also slightly lower than
CASU. Persistent probes appear in all calibration and test exposures.
For the single-visit test each later image is perturbed separately.
The numbers apply to full-cell background subtraction, before the
stellar fitter removes a local residual level.

### Background model

1. Register visits by integer shifts. Estimate a common sky-fixed cell
   value, relative quadratic sky changes, a dither template and changes
   proportional to earlier scene brightness by weighted QR. Use the
   opposite colour of the cell checkerboard for fitting. A local plane
   predicts deviations in scoring cells. A masked neighbourhood mean
   completes the field elsewhere for stellar measurements.
2. Fit two additional robust iterations on temporal contrasts. Blend
   toward this global prediction near coherent changes inferred from
   adjacent fit cells. The resulting held-cell prediction is the prior.
3. Subtract that prediction and remove the common light from each pixel
   split across the five visits. On calibration cells fit a separate
   coefficient per visit from split contrasts `a` and `b`, with combined
   Tukey weights `w`. The Torchsky operator `split_background_gain` gives
   `g = clip(2 Σ w a b / Σ w(a²+b²), 0, 1)`. It minimizes weighted
   prediction error in both directions. Zero information gives zero
   adjustment. Cross prediction uses one half and its own outlier
   weight to predict the other. The pooled correction on the mean
   uses `2g/(1+g)`, appropriate for equal independent noise powers.
   The model can learn correlated scene or readout errors as well.
4. Suppress the correction near coherent or extreme changes. The
   protected variant falls back toward the global robust prediction
   also when the central contrast is unusual. The gain is learned on
   different cells from those used for reporting repeat error.

## Do the gains reach individual stars?

The [first CANFAR run](stars.json) used 5,931 common stars, including
1,460 with another detected reference peak within seven pixels.
Reference detection found 23,079 peaks passing the field and
significance cuts. Of the 11,611 in the evaluation tiles, only 51.1%
had usable measurements in every visit and all 18 arms. Bad central
pixels, missing support, nonpositive fitted fluxes and corrections
over one pixel exclude sources. Counts before this intersection
are in the individual detector reports. These are selected-source
repeatability statistics. They do not measure catalogue completeness,
absolute bias or agreement with an external astrometric frame.

Median absolute visit differences in instrumental magnitude are in
millimagnitudes. Position errors are the median norms of two-coordinate
visit differences in pixels. All ten visit pairs enter for each star.
Every row uses the same Torchsky stellar fitter. CASU names the
background provider only.

| Input to stellar fit | Local fit | Flux, mmag | Position, px |
| --- | --- | ---: | ---: |
| Sky-retaining | Annulus, linearized shift | 44.38 | 0.09953 |
| Sky-retaining | Delayed neighbour subtraction and plane | 44.43 | 0.09936 |
| Sky-retaining | Neighbours and re-rendered centroid | 43.82 | 0.08556 |
| CASU | Neighbours and re-rendered centroid | 43.82 | 0.08556 |
| CASU + repeats | Neighbours and re-rendered centroid | 43.99 | 0.08554 |
| Torchsky pooled | Neighbours and re-rendered centroid | 43.92 | 0.08565 |
| Torchsky protected | Neighbours and re-rendered centroid | 43.96 | 0.08561 |

Refining the centroid mattered more than the choice of background.
On close pairs the median flux differences after refinement were
44.09 mmag for the original input, 44.20 for CASU and 44.29 for
the protected sky. Cell discontinuities and the free local plane
are plausible reasons for the small differences. The experiment
cannot distinguish those explanations on its own.

### Native measurement protocol

Detect local peaks of a difference of Gaussian smooths (1 and 5 px)
on 1801935s. Use a four-scale peak cut for neighbours and five for
targets, with the scale from the image MAD. Keep the central common
footprint, 340 px inside each boundary. Assign alternating 128-pixel
tiles to calibration and scoring, using no external catalogue. Adjacent
tiles can share PSF wings or neighbours. A robust quadratic transform
from calibration peaks predicts each reference position on every later
detector. Build one empirical PSF per detector and visit by shifting,
normalizing and median combining supported calibration stamps with peak
significance between 10 and 30. This is a finite 15 × 15 pixel PSF.

Fit a local annular level for every method. The first fit uses a signed
PSF amplitude plus two finite-difference position modes. The next
fits up to four nearby reference peaks and updates a robust tilted
sky on residuals at iterations four and eight. The final fit fixes
these neighbours and sky, and uses three centroid updates with a
bicubic PSF and numerical derivatives. Refit amplitude at the new
position. The magnitude zero point and quadratic displacement field
for each visit use calibration stars only. The neighbour activation
threshold of 25 in the weighted squared residual is experimental.
The common noise proxy is based on the robust scatter of adjacent
pixel differences. Seeing, true variability and imperfect registration
can all contribute to the observed scatter.

## Learning spatial and subpixel calibration

The [local replay](selfcal.json) used 5,933 common stars, with a new
intersection for the extra smooth-map comparison. The new map samples
the same protected sky by bilinear interpolation between cell centres.
It is only used here to test how steps in the cell map affect stellar
fitting. Its diffuse transfer has not been remeasured.

On the sky-retaining images, median stellar differences changed as follows.
The fit in each row uses the re-rendered centroid and residual local sky.

| Calibration | Median mmag | P90 mmag | Median px | P90 px |
| --- | ---: | ---: | ---: | ---: |
| Scalar zero point and quadratic registration | 43.85 | 129.01 | 0.08558 | 0.17695 |
| Relative spatial quadratics | 37.05 | 110.59 | 0.08530 | 0.17688 |
| Spatial quadratics and subpixel harmonics | 36.15 | 108.94 | 0.07895 | 0.17367 |

The [calibration code](../../bench_psf_wircam_selfcal.py) fits each
component of log flux and centroid residual separately. It uses
Torchsky's `profile_scene_background` to eliminate a free unknown
level for each calibration star. The shared design contains relative
quadratic position terms and, in the last row, sine and cosine at one
cycle per pixel along each detector axis for each visit. Compute phase
from the predicted position before fitting the target. Apply three
Huber reweightings on the calibration stars and predict for the other
tiles. The experiment describes a repeatable measurement error. Its
fitted harmonics can absorb interpolation errors, undersampling and
intra-pixel sensitivity. They do not identify any one physical cause.

Taking the median over the stars and visit pairs within each scoring
tile, 252 of 285 tiles improved in magnitude and 251 in position with
the full calibration versus the first row. The median tile improvements
were 7.58 mmag and 0.00637 px. Each tile counts once here. The table
instead pools all pairs. The two summaries should not be interchanged.
A single night's coherent exposure errors limit generalization.

For the 1,460 common close sources in this replay, the corresponding
median errors with a local sky fell from 44.16 to 36.31 mmag and
from 0.08525 to 0.07849 px. The smooth version of the protected
background reached 36.14 mmag and 0.07898 px across all 5,933 stars.
Its improvement over stepwise cell corrections was small.

### Swapping calibration and evaluation stars

The [second CANFAR run](reverse.json) interchanged the two sets of
128-pixel tiles. It relearned the alignment, empirical PSF and
calibration from the opposite set of stars on the same five visits.
There were 5,928 usable calibration stars and 6,004 common evaluation
stars across the four detectors. This tests sensitivity to the choice
of stars within the field. Keep comparisons within this table because
the previous tables score different stars.

| Input and calibration | Median mmag | P90 mmag | Median px | P90 px |
| --- | ---: | ---: | ---: | ---: |
| Local sky, baseline registration | 43.00 | 127.28 | 0.08446 | 0.17610 |
| Local sky, spatial | 36.58 | 109.19 | 0.08408 | 0.17580 |
| Local sky, spatial and phase | 35.67 | 108.08 | 0.07792 | 0.17228 |
| CASU, spatial and phase | 35.61 | 108.18 | 0.07793 | 0.17227 |
| CASU + repeats, spatial and phase | 35.65 | 108.49 | 0.07799 | 0.17240 |
| Protected, spatial and phase | 35.68 | 109.37 | 0.07799 | 0.17278 |
| Smooth protected, spatial and phase | 35.62 | 108.12 | 0.07793 | 0.17234 |

Each row uses the same neighbour and centroid refinement and a local
residual sky. With local sky alone, the full calibration reduced median
magnitude differences by **17.1%** and position differences by **7.8%**.
Most of the photometric gain came from spatial calibration. Most of
the astrometric gain came from adding the phase terms. The improvement
held in 247 of 283 evaluation tiles for magnitude and 238 for position.
Median improvements across tiles were 6.61 mmag and 0.00615 px.
For 1,477 sources with a detected neighbour within seven pixels,
the changes were 41.97 to 34.77 mmag and 0.08296 to 0.07667 px.

With the full calibration, switching between background maps moved the
median by less than 0.08 mmag and 0.0001 px. For example, the local
sky alone beat plain CASU in magnitude on 143 of 283 tiles and in
position on 136. There is no convincing stellar advantage for either
background here. A test with absolute flux injections and a comparison
of source recovery rates could still distinguish them.

## Reproduction and limits

The [sky code](../../bench_psf_wircam_predictive.py), [faint transfer
test](../../bench_psf_wircam_faint.py), [stellar comparison](../../bench_psf_wircam_stars.py)
and [stellar calibration](../../bench_psf_wircam_selfcal.py) all use
the [same exposure manifest](../../../campaigns/continuous_sky/protocol/in/psf_wircam_bulge_20261213.json).
For a replay, use an installed Torchsky build including `split_background_gain`
and the native CASU executable. The sky score was assembled from cached
parent medians and recomputed native splits. The CANFAR run recomputed
the later measurements from the files and reproduced all Torchsky sky
medians within 0.000001 ADU. The faint and local calibration experiments
used the same Torchsky wheel as the jobs.

```sh
unset PYTHONPATH
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
ROOT=data/wircam/15AD91-OGLE-2008-BLG-270-H
OUT=benchmarks_results/wircam-repeat
pixi run -e test install-subject ../torchsky
pixi run -e test -- python -m benchmarks.stage_psf_wircam_bulge --download --root "$ROOT"
pixi run -e test -- python -m benchmarks.bench_psf_wircam_predictive --root "$ROOT" --output "$OUT/sky.json"
pixi run -e test -- python -m benchmarks.bench_psf_wircam_faint --root "$ROOT" --out "$OUT/faint.json"
for chip in 1 2 3 4
do
  pixi run -e test -- python -m benchmarks.bench_psf_wircam_stars --root "$ROOT" --chip "$chip" --output "$OUT"
done
pixi run -e test -- python -m benchmarks.bench_psf_wircam_stars --output "$OUT"
pixi run -e test -- python -m benchmarks.bench_psf_wircam_selfcal --root "$ROOT" --out "$OUT/selfcal.json"
pixi run -e test -- python -m benchmarks.bench_psf_wircam_selfcal --root "$ROOT" --casu --reverse --out "$OUT/reverse.json"
```

The [CANFAR launcher](../../../scripts/canfar/run_psf_wircam_stars.sh)
takes a frozen tarball and its SHA-256. Add `reverse` for the
complementary calibration check. The archive contains the harness
modules above, the WIRCam staging, bulge, guard and Nebuliser modules,
the manifest, subject helpers and a noneditable, Python-only Torchsky
wheel. These fits use tensor operators. No C++ extension or GPU is
required. The jobs used four CPU cores each in the AstroAI improc
image, with raw data and intermediates on local scratch. Only compact
results and logs were persisted. [Run identities](runs.json) include
the input and output hashes.

These results do not establish performance on another night, with
new sources, on wings outside the stamps or with fewer dithers.
The [next experiments](plan.md) address the detector tails,
confusion, calibration leakage and cross-instrument scaling.
