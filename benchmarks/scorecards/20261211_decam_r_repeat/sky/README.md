# Does a better background fit improve repeated fluxes?

The [two-visit DECaPS-East r study](../README.md) gives two different
answers depending on what we measure. A plane fitted per star improves
the prediction of the outer pixels yet makes repeated stellar fluxes less
consistent. In a controlled experiment, a shared background spreads
missing light from bright stars to faint ones. Fitting the PSF wings and
companions together largely removes that error in this simulation.

## Observed DECam exposures

[Primary results](scores.json) · [Paired fluxes](matched.json.gz) ·
[Replay code](../../../bench_psf_decam_residual_sky.py)

The CPU replay used visits 975928 and 1179801, 61 active CCDs in each,
11,712 calibration stars and 4,880 held detections. CCD 61 was offline.
A fixed sky split separates calibration and test positions. Use the same
detections, masks, weights, 21 × 21 native stamps and PSF normalization
as the [shape experiment](../shape/scores.json). Re-evaluate the mesh
network at its training positions for calibration. Match each held source
independently, using the original reciprocal associations. Keep all 296
pairs on 57 CCDs. No clipping or constraint ties the two fitted fluxes.

All columns below use a common fit with flux and five zero-sum shift and
shape modes. The first three are RMS magnitude differences in mmag after
subtracting a separate median for each method. Lower is better. The
last column is TorchSky's root mean squared standardized pixel residual
on the outer two rows and columns on all four sides, fitting the scene
on only the central 17 × 17 pixels. The upstream sky maps and outer
plane may use these pixels. This is a holdout from the local source fit
only. Large residuals can include neighbours, wings and noise-model errors.

| Sky treatment | TorchSky | PSFEx | Piff | Outer RMS |
| --- | ---: | ---: | ---: | ---: |
| Source Extractor mesh | 45.943 | 46.469 | 45.187 | 23.70 |
| Independent outer plane | 46.218 | 46.666 | 45.347 | 23.29 |
| Mesh + exposure | 46.376 | 46.873 | 45.574 | 23.37 |
| Mesh + exposure + CCD | 46.223 | 46.761 | 45.461 | 23.36 |
| Mesh + separate CCD in each visit | 46.892 | 47.027 | 45.860 | 23.37 |
| Mesh + free level per source | 47.490 | 48.229 | 48.266 | 23.03 |
| Mesh + free plane per source | 47.640 | 48.412 | 48.610 | 22.90 |
| Original outer plane with covariance | 46.323 | 46.820 | 45.477 | — |

Estimate the residual level from 96 calibration stars on each detector.
Project both the data and background templates off each local source
design in whitened pixel space. Fit the remaining level and propagate its
formal variance. Combine levels by inverse variance, either by exposure,
by exposure plus an anchored detector term, or independently. This is
equivalent to a joint linear fit at the stated weights and PSFs. All
three profiles receive the same TorchSky-calibrated corrections. These
are comparisons of profiles under a common measurement procedure. Each
package's own complete pipeline may give different results.

The change from the original to mesh-only TorchSky fit was −0.380 mmag
with a delete-one-CCD standard error of 0.401 mmag. The change is too
small for a confident gain. Piff had the smallest mesh-only RMS. The
fixed-profile results are also archived. This exploratory replay reuses
one field and two epochs. Variability, blends, selection and position
errors may contribute. Repeatability cannot establish absolute accuracy.

### Separate check covering every active CCD

The [coverage supplement](supplement/scores.json) adds five reserved
matches to the primary sample on CCDs 11, 41, 48 and 52 after inspecting
coverage. The [301 pairs](supplement/matched.json.gz) span all 61 active
CCDs in both visits. The calibration corrections and original 296 pairs'
fluxes were identical across all 48 combinations of fit, sky and profile.

| Shift and shape fit, mmag | TorchSky | PSFEx | Piff |
| --- | ---: | ---: | ---: |
| Mesh | 46.551 | 47.015 | 45.841 |
| Mesh + exposure + CCD | 46.836 | 47.309 | 46.118 |
| Mesh + free plane per source | 48.143 | 48.905 | 49.321 |
| Original outer plane with covariance | 46.846 | 47.290 | 46.052 |

## Controlled sky, wings and blends

[Simulation](../../../bench_psf_shared_background.py) · [Measurements](injections.json)

The fixed seed produces 512 stamps across two dithered visits to eight
detectors with 32 stars per detector. The primary has 5,000 or 500,000
electrons. Each has one 20% companion five pixels away at a random angle.
The integrated Gaussian core varies with star and visit. A second Gaussian
three times wider carries 8% of the flux. Both components are independently
normalized on the finite stamp. Generate Poisson counts plus 5-electron
read noise and remove a known tilted illumination plane once. Its photon
noise remains. The true residual is one level per exposure plus a stable
detector offset. This deliberately favors an additive sharing model.

First give every fit the true geometry and noise variances. Fit all patches
jointly, allowing each flux to vary. With the correct PSF and companion
model, a single pass of fitting stars, estimating the shared residual
and refitting stars leaves 3.070 electrons/pixel sky RMS. The simultaneous
solve gives 0.214. A free level per patch gives 1.167 and separate fits
per detector-visit give 0.242. Faint-star RMS is 3.25% for the joint
additive fit and 3.25% with the true sky supplied.

| Scene used in additive fit | Sky RMS (electrons/pixel) | Faint flux RMS | Bright flux RMS |
| --- | ---: | ---: | ---: |
| Complete | 0.214 | 3.25% | 0.15% |
| Wing omitted | 31.319 | 29.27% | 5.32% |
| Companion omitted | 24.331 | 20.61% | 5.53% |
| Both omitted | 52.162 | 46.99% | 1.46% |

A smaller bright-star error in the last row reflects cancellation of errors.
Sky RMS is evaluated against the known residual level. Flux RMS is the
root mean square of the fitted-to-true primary flux ratio minus one.

### Learn wings on separate stars

Use the even-indexed stars for calibration and the odd ones for testing.
Keep both visits to each star on the same side. Fit a common wing fraction
and width ratio from a start of 3% and 2. At every nonlinear step solve
the individual fluxes and shared sky jointly. Freeze the response and
sky before measuring validation fluxes. There are 132 faint and 124
bright test measurements from 128 distinct stars.

| Calibration and validation design | Wing | Width ratio | Sky RMS (electrons/pixel) | Faint flux RMS | Bright flux RMS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Known companion position, core only | 0% | — | 32.875 | 31.38% | 5.29% |
| Known companion position, learned wing | 7.993% | 3.003 | 0.183 | 3.25% | 0.16% |
| Companion ignored, learned wing | 16.978% | 2.473 | 2.971 | 7.03% | 9.79% |
| Companion searched, learned wing | 7.995% | 3.018 | 0.216 | 3.35% | 0.17% |
| Same search with estimated variances | 7.995% | 3.019 | 0.216 | 3.35% | 0.17% |

The forced binary search removes the fitted primary core and a constant
sky, searches common offsets across visits, and refines the strongest
response to a 1/32-pixel grid. It uses uniform weights. The median location
errors are 0.330 pixels for faint primaries and 0.019 for bright primaries.
The final row estimates variance from an independent fit per patch to
both cores and a constant, adding read variance before freezing weights.
For this same search and variance estimate the core-only model gave
32.21% faint flux RMS. The learned model still has a −0.95% faint bias.

This is a single synthetic test with known primary geometry, PSF family,
companion count and detector law. No method sees validation flux truth
during fitting. There are no single stars here to test false detections.
Next vary the source count, colour and separation, add unresolved light,
and break the assumed wing and sky laws. Include single asymmetric stars
and blank fields at fixed false-alarm budgets. Test on independent real
visits with a wider footprint before changing the science default.

## Reproduction

Follow the [parent recipe](../README.md) through the CPU repeat and
shape runs. Keep those verified parents and install a TorchSky subject
containing `profile_scene_background` for this replay. The saved results
record the installed source, calibration predictions and parent digests.
Use new paths for both prediction caches and output directories.

```sh
unset PYTHONPATH
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
report="$WORK/report"
replay_sky() {
    pixi run -e test -- python -m benchmarks.bench_psf_decam_residual_sky \
        --work "$WORK" --scorecard "$report" "$@"
}
replay_sky --cache "$WORK/mesh-all.npz" --prepare
replay_sky --cache "$WORK/mesh-all.npz" --out "$report/sky"
replay_sky --cache "$WORK/mesh-extra.npz" --supplement --prepare
replay_sky --cache "$WORK/mesh-extra.npz" --supplement --out "$report/sky/supplement"
pixi run -e test -- python -m benchmarks.bench_psf_shared_background \
    --out "$report/sky/injections.json"
```
