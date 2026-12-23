# Which parts of the PSF correction transfer between cameras?

A five-parameter correction learned from a crowded near-infrared field
improved DECam optical pixel predictions on 60 of 61 active CCDs. It
improved magnitude repeatability on 36 and position repeatability on
34. The converse experiment gave worse WIRCam pixel predictions on
all four detectors. Transferring just three subpixel terms and adapting
two shape terms improved WIRCam centroid repeatability on all four, with
a small loss in photometric repeatability.

The initial choice of which terms to freeze followed inspection of
the two fields. This is development evidence. The transfer concerns a
correction to a local PSF, and both cameras need local stars to build
that PSF. A shared interpolation artifact can transfer too.

## Full calibration sets

These are [local CPU replays](complete.json) on real images with the
same installed Torchsky wheel as the [WIRCam CANFAR study](../20261213_psf_wircam_repeat/README.md).
Each row uses the same detector and visit templates, positions, weights
and stellar fitter within one camera. Lower values are better.
The pixel column measures relative prediction error, defined below.
Stellar columns give median absolute magnitude differences and median
two-dimensional positional differences between visits. Parentheses
give 90th percentiles. The five rows represent four ways of learning
a correction and a common uncorrected control.

| Target | Learned correction | Pixel error | Magnitude, mmag | Position, px |
| --- | --- | ---: | ---: | ---: |
| DECam | None | 0.1363 | 19.07 (56.52) | 0.1580 (0.2965) |
| DECam | WIRCam only | 0.1242 | 18.62 (54.44) | 0.1491 (0.2891) |
| DECam | DECam only | 0.1266 | 17.77 (50.24) | 0.1528 (0.2920) |
| DECam | Both, equal weight | 0.1185 | 18.60 (51.75) | 0.1499 (0.2901) |
| DECam | WIRCam phase, local shape | 0.1263 | 17.92 (49.76) | 0.1533 (0.3004) |
| WIRCam | None | 0.6331 | 44.70 (133.98) | 0.1004 (0.2025) |
| WIRCam | DECam only | 0.6359 | 44.84 (137.88) | 0.0971 (0.2005) |
| WIRCam | WIRCam only | 0.6325 | 45.71 (138.82) | 0.1160 (0.2326) |
| WIRCam | Both, equal weight | 0.6343 | 44.69 (137.73) | 0.1015 (0.2073) |
| WIRCam | DECam phase, local shape | 0.6322 | 44.93 (135.32) | 0.0936 (0.1901) |

We scored every pixel prediction, including stars with poor centroids.
Stellar comparisons use the intersection with positive fluxes at all
visits across all eleven configurations, including the small training
subsets. This retains 301 DECam and 4,297 WIRCam stars on the complete
focal planes. The original one-pixel displacement cut is also reported.
It retains 300 and 4,277 stars, respectively. Four DECam configurations
failed that cut on the sole matched star on CCD 13. With this cut,
the DECam control and WIRCam-only correction gave 0.15644 and
0.14885 px. The WIRCam control and adapted correction gave 0.10011
and 0.09339 px. The choice to add a positive-flux comparison followed
that CCD 13 failure. Neither selection measures completeness.

The [fixed-slope control](fixed.json) illustrates another decision.
On the same 301 DECam stars the uncorrected template with a simple
central difference for the position fit gave **0.13952 px**. This beats
every full-calibration DECam row above on position. Its magnitude error
was 19.17 mmag. The fixed-slope DECam-only fit reached 17.47 mmag
and 0.14267 px. The fixed and complete derivative runs both relearn
the response and change the nominal position derivative. These runs
do not isolate the contribution of one derivative term. The lower
pixel loss of a model is insufficient grounds for deploying it.

## Sensitivity to the number and choice of calibration stars

![Repeatability across eight training subsets at each calibration budget](transfer.png)

In the [sample experiment](samples.json), keep the empirical templates
and evaluation sets fixed. Draw 32 or 128 local correction stars across
the whole camera. These budgets exclude the template and registration
stars. Local uses those stars for all five coefficients. Pooled adds
all correction stars from the other camera and weights each camera
equally. Adapted imports the three phase coefficients from the other
camera and fits the two remaining coefficients locally. The pixel
values of the target stars enter only when computing their own flux,
position and local sky. Field-level selection, background and registration
have already run.

Use eight permutations starting at seed 20261213. Each 32-star set
is nested in its 128-star set. Use positive flux across the 49 fits in
each camera, giving 301 DECam stars and 4,296 WIRCam stars. Each entry
is the median across eight draws of the median visit difference.
The one-pixel check retains 300 and 4,259 stars respectively. The
same fields and many training stars recur across the draws. The
spread measures sensitivity to calibration sampling on these images.

| Camera | Local stars | Local mmag / px | Pooled mmag / px | Adapted mmag / px |
| --- | ---: | ---: | ---: | ---: |
| DECam | 32 | 18.31 / 0.1531 | 18.35 / 0.1573 | 17.91 / 0.1538 |
| DECam | 128 | 17.89 / 0.1516 | 18.00 / 0.1504 | 18.11 / 0.1534 |
| WIRCam | 32 | 50.59 / 0.1190 | 46.69 / 0.1030 | 45.01 / 0.0919 |
| WIRCam | 128 | 44.87 / 0.1107 | 44.64 / 0.0981 | 44.93 / 0.0937 |

At 32 stars, WIRCam's adapted fit improved the centroid median over
the local fit in eight of eight draws and the photometric median in
six. Against the uncorrected template (44.70 mmag, 0.1004 px), it
improved centroids in eight draws and photometry in only one.
At 128 stars, it beat the local fit on position in all eight draws
and on photometry in three. On DECam the adapted fit beat local-only
position estimates in four of eight draws at each size. Additional
local stars sharply reduced the worst WIRCam photometric errors
across training subsets. The short learning curves do not establish
a monotonic scaling law.

## Next decision

Use a shared fit with a small set of coefficients calibrated on the
new camera. Let the evidence decide which coefficients can travel.
In particular, compare the current shared bicubic interpolation with
a continuous pixel-integrated response. Test whether the phase benefit
survives changing the interpolation scheme. Keep the non-adapted
model as a control for each scientific task.

Before choosing a production approach, freeze the design and reserve
a third instrument and new nights. Vary sampling, band, seeing, source
density and flux. Compare local-only, pooled, frozen and adapted fits
at the same target calibration budget. Measure total training cost and
count template stars separately. Require injected flux, separation,
position, wing and diffuse-light recovery alongside repeatability.
This experiment does not test background transfer, spectral response,
source discovery or absolute errors. The [next experiments](../20261213_psf_wircam_repeat/plan.md)
describe the broader scene and observation model.

## Shared calculation and camera-specific inputs

1. **Input adapters.** The [DECaPS-East](../20261213_psf_joint_calibration/README.md)
   r-band visits are 975928 and 1179801. The archive validates native
   stamps and the 301 matched pairs including five supplemental pairs.
   Use the SExtractor locations, mesh-subtracted pixels and precision
   on the inner 15 × 15 pixels, with 4,931 unmatched template candidates
   per visit and 925 separate calibration pairs. No archived PSF enters
   the fit. The [WIRCam H-band sequence](../20261213_psf_wircam_bulge/README.md)
   uses earlier reference detections, a per-chip registration from
   other stars, sky-retaining exposures 1801977–81 and unit weights on
   live pixels. Split 128-pixel calibration tiles again by column parity.
   There are 708 template candidates and 1,406 correction stars. Of
   11,611 evaluation candidates, 4,303 pass the footprint mask across
   all five visits. Keep every visit of a star together. Reject shared
   native stamp pixels between templates, correction training and
   evaluation within each exposure. Evaluation stamps may overlap.
2. **Local PSF.** Align separate template stars by bicubic resampling,
   subtract their outer median, scale by core counts, take the median
   stack and normalize its nonnegative part per detector and exposure.
   Shift the template to each star's predicted fractional pixel phase.
3. **Learned residual.** Use five columns on that shifted template.
   The first two are the sums over axes of second and fourth finite
   differences. The last three weight second, third and fourth
   differences by cosine, sine and cosine respectively at one cycle per
   pixel on each axis. Remove changes in stamp sum and first moments
   from every mode. All five coefficients are common across visits,
   filters and detectors in a pooled fit. The adapted fit imports the
   phase coefficients and estimates the first two from local stars.
   This signed, linear correction constrains stamp moments and does
   not enforce a positive optical intensity or capture distant wings.
4. **Pixel fit.** Fit flux, two linearized shifts multiplied by flux and
   a residual sky plane on every stamp. In the main analysis differentiate
   the full shifted template and correction at ±0.001 px. Check this
   derivative against automatic differentiation. Weight each calibration
   stamp by the inverse of its weighted squared data norm after removing
   the outer median. Balance cameras by giving each the same total
   contribution before fitting. Compress the weighted design with QR
   including the data column. Use Torchsky `fit_shared_response` with up
   to four accepted Gauss–Newton steps. This is a local linearization.
   No neighbour subtraction, iterative recentering or spatial catalogue
   calibration from the earlier experiments is applied here.
5. **Scoring.** Fit local parameters on one pixel parity and predict
   the other, then reverse. The pixel score is the median over all stamps
   of `sqrt(Σ w (data − prediction)² / Σ w data²)` for outer-median
   subtracted data. The full-image detections, outer level,
   meshes and registration are fixed. This checks conditional residual
   prediction. It does not simulate blind detection. Use both parities
   together for stellar fits. Transform DECam positions into first-visit
   pixels using native WCS. WIRCam uses fitted displacements relative to
   the registered reference in native pixel axes. Subtract a common
   median log flux ratio and two median position offsets on each scored
   visit pair. Pool all pairs for the reported percentiles. These
   relative metrics remove zero points and translations. They cannot
   establish absolute accuracy.

## Reproduction

Use the [camera experiment](../../bench_psf_cross_camera.py) and the
[calibration sample check](../../bench_psf_cross_camera_samples.py) in a
Harness environment with an installed Torchsky subject. The two roots
must contain the verified WIRCam s and p files and the existing DECam
replay, including native images under `input`, per-visit star archives,
`extra` and `mesh-extra.npz`. The latter is checked by the parent loader.
Only the observed cutouts and catalogue information are used.

```sh
unset PYTHONPATH
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
OUT=benchmarks_results/psf-cross-camera
pixi run -e test install-subject ../torchsky
pixi run -e test -- python -m benchmarks.bench_psf_cross_camera \
    --wircam "$WIRCAM" --decam "$DECAM" --output "$OUT/complete.json"
pixi run -e test -- python -m benchmarks.bench_psf_cross_camera \
    --wircam "$WIRCAM" --decam "$DECAM" --fixed-slope --output "$OUT/fixed.json"
pixi run -e test -- python -m benchmarks.bench_psf_cross_camera_samples \
    --wircam "$WIRCAM" --decam "$DECAM" --complete "$OUT/complete.json" \
    --output "$OUT/samples.json"
```
