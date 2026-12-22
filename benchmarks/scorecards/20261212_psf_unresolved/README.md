# Source discovery and galaxy photometry through unresolved light

[Blind injections](discovery.json) · [Paired diagnostics](paired.json) ·
[Galaxy fits](galaxies.json) · [DECam repeats](decam/scores.json) ·
[Star brightness](diagnostic.json) · [Transfer](transfer/scores.json)

![Simulated discovery and galaxy accuracy alongside observed repeat scatter](comparison.png)

Fitting more stars leaves noise from the ones below the threshold.
The [Torchsky fitter](../../../../torchsky/src/torchsky/catalogs/crowded.py)
can now account for a population of faint stars in both the search and
the flux fit. The simulated point-source result supports doing this when
the population is measured independently. The observed DECam result
shows a failure when estimating its strength from bright-star residuals.

## What the fitter sees

For a sky cell of area $A_j$ with independent Poisson counts from a
differential luminosity function $n_j(f)$ per unit area, the variance of
the incident flux below a chosen limit is

$$V_j=A_j\int f^2 n_j(f)\,df.$$

Model the mean light separately. A single realization of the fluctuations
appears through each visit's native response $H_e$. The joint covariance is

$$C_{ef}=\delta_{ef}N_e+H_e\,\mathrm{diag}(V)\,H_f^T.$$

$N_e$ describes independent detector and photon noise. Changes in seeing,
dither, masks and PSF wings enter through $H_e$. Use sky cells beyond
the measurement area. In the search keep $C$ fixed when comparing
candidate scenes. The fitted offsets and shared background templates
also use that covariance. This is generalized least squares. No sampling
is required. A Gaussian likelihood for the population approximates the
positive, non-Gaussian tail of the unresolved population.

Rendering is chunked over cells. A dense factorization is reused during
the search on each bounded patch. This is a CPU reference study. The
factorization still requires quadratic storage in retained pixels and
cubic work. Cross-visit effects require the same underlying sky and
a common flux convention. None of these results tests a foundation model.

## Blind detection on two dithered visits

[Simulation and search](../../bench_psf_unresolved.py) ·
[Paired analysis](../../score_psf_unresolved.py)

Draw a Poisson population on a 29 × 29 area at 2.5 stars per square
pixel. Each star has a continuous position and log-uniform flux between
5 and 80. Render the same sky into two 9 × 9 images with different PSFs
and a relative shift. Add per-visit constants and independent Gaussian
noise of standard deviation 10. This controlled experiment omits source
shot noise. The renderer integrates the Gaussian core and infinite
power-law wings over native pixels. Only the finite sky region supplies
stars. Three blended stars at given positions on separate noisy calibration
images constrain each fitted PSF. The comparison uses a Gaussian core
alone or a core with an independently fitted power-law halo.

Use 24 independent fields without bright targets to maximize the summed
surface-brightness fluctuation likelihood on a grid of variance values.
The fit uses one quadrature cell per unit area. It receives no faint-star
catalogue. The variance inferred with the halo was 3,162, compared with
2,371 for the core and 2,874 from the generating distribution, in squared
flux units per cell. PSF error can affect this estimate.

The search starts without sources. It can return at most one object.
Scan 49 positions on a 7 × 7 grid and refine the best candidate
continuously for up to six optimizer iterations. Set the detection cut
on the maximum improvement using a separate set of 128 target-free
fields at a nominal 5% rate. Report false alarms on another 128 fields.
Inject one 320-unit source at a random continuous location into each of
128 further fields. All arms see the same draws. A detection counts as
correct within 0.75 pixel. Fit the flux separately at the true position
on **every** injected field. This last measurement assesses photometry
independently of discovery.

| PSF | Population model | Correct | Wrong position | Missed | False alarms | Fixed-position flux RMS | Mean bias | 95% interval coverage |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Core | Omitted | 13 | 2 | 113 | 0 | 32.39% | −13.96% | 42.2% |
| Core | Shared | 64 | 2 | 62 | 4 | 24.63% | −11.07% | 96.1% |
| Core and wings | Omitted | 13 | 2 | 113 | 1 | 32.75% | −1.91% | 53.1% |
| Core and wings | Shared | 64 | 2 | 62 | 5 | 24.22% | −2.90% | 99.2% |

With the fitted halo, the fixed-position RMS change was −8.53 percentage
points. A paired percentile bootstrap interval at 95% runs from −13.36
to −3.82 points conditional on calibration. The formal intervals with
population modelling overcover in this draw. A better RMS can coexist
with a larger mean bias.

The observed false alarm counts differ. The following diagnostic uses
the **evaluation** null scores to compare the two halo fits at equal
counts. Those thresholds are retrospective. They cannot establish a
false alarm guarantee on another field. Bootstrap paired target and null
sets separately 2,000 times and recompute the thresholds, with a strict
comparison at ties. The small null sample limits tail resolution.

| False alarms per 128 | Omit population | Shared population | Change in correct detections | Approximate 95% interval |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 37 | +21 | −9 to 52 |
| 3 | 24 | 62 | +38 | 3 to 55 |
| 5 | 33 | 69 | +36 | 11 to 53 |
| 6 | 41 | 69 | +28 | 11 to 52 |
| 12 | 55 | 86 | +31 | 9 to 48 |

## Isolated galaxies on the same type of sky

The [galaxy experiment](../../bench_psf_unresolved_galaxies.py) uses a
new seed. It measures the flux of one isolated elliptical Gaussian galaxy
of flux 1,600 at a given centroid, orientation and intrinsic shape. The
compact and resolved cases have major and minor standard deviations
of (0.55, 0.38) and (1.25, 0.92) pixels. These are forced measurements.
There is no galaxy detection, morphology estimation or shear inference.
The true extended image uses 40-node Gaussian quadrature per axis.
The check against 56 nodes differs by less than 10⁻⁸ per pixel in unit
flux. The fitted response uses 32 nodes and a separately calibrated PSF.
The shared model enters Torchsky as an extended native template with
a free amplitude. An independent calculation using native Helmert
contrasts reproduced each of the resulting fluxes.

Compare independent noise, inflation of its diagonal by the sky term,
full correlations within each visit only, and the shared model.
Two additional experiments estimate the empirical covariance of the
two visits after removing per-visit means. Shrink it towards either
independent noise or the PSF-based covariance. Choose the empirical
weight by predictive Gaussian likelihood on 80 separate fields after
estimating the covariance on 240. The simulation adds two coherent
sinusoids directly to the native images in the structured case. The
analytic sky covariance omits these patterns. Both empirical models can
learn them from their respective training sets. The same 192 evaluation
fields are used for each shape and for both versions of the sky.

| PSF and covariance | Compact | Resolved | Compact + structure | Resolved + structure |
| --- | ---: | ---: | ---: | ---: |
| Core only, independent noise | 14.36% | 17.20% | 16.66% | 19.56% |
| Wings, independent noise | 8.29% | 13.71% | 13.40% | 18.11% |
| Wings, inflated diagonal | 8.56% | 13.78% | 14.17% | 18.39% |
| Wings, separate visits | 7.46% | 13.25% | 15.82% | 22.60% |
| Wings, shared population | 7.63% | 13.22% | 12.15% | 19.45% |
| Wings, empirical + independent | 8.49% | 15.19% | 8.81% | 15.73% |
| Wings, empirical + population | 7.63% | 13.22% | 8.17% | 13.99% |

Entries are fractional flux RMS. On the population alone, validation
selected zero empirical contribution to the hybrid. Adding structure
changed that weight to 0.25. The independent-noise anchor selected 0.5
in each case. The physics-only shared model actually *increased* the
resolved-galaxy error under extra structure relative to independent
noise. In the structured case, the hybrid's nominal 95% intervals covered
92.7% of compact and 96.4% of resolved galaxy fluxes. These measurements
condition on a single PSF calibration, the shapes and the repeated
structure distribution. They cannot establish transfer between cameras.

Resampling the 192 paired fields 4,000 times with NumPy's default
generator seeded at 3175 gives approximate 95% percentile intervals
for the change in RMS. On the structured sky the hybrid improved on
the shared population alone by 3.98 percentage points for compact
galaxies (interval 3.04 to 4.95) and 5.45 for resolved galaxies
(3.83 to 7.08). With the population alone, the intervals for changes
relative to independent pixel noise include zero for both shapes.
The calculation resamples the saved measurements at fixed calibration.

## Observed DECaPS-East r-band repeats

[Replay](../../bench_psf_decam_unresolved.py) ·
[Fluxes and conditional errors](decam/matched.json.gz) ·
[Calibration diagnostic](../../diagnose_psf_decam_unresolved.py) ·
[Repeat weighting](../../bench_psf_decam_unresolved_transfer.py)

Use the same [extended sample](../20261212_psf_residual_learning/README.md)
on all 61 active CCDs of visits 975928 and 1179801. The 301 pairs include
five added after inspecting detector coverage. Both visits use Source
Extractor positions. Estimate fluxes independently, with a free local
level over the original mesh plus five zero-integral shift and shape
columns. There is no blind search or cross-visit coupling in this test.
All comparisons use the same Torchsky fitter. Clipping negative PSF pixels
before unit normalization is common to both arms. This changes some
Piff and PSFEx profiles relative to earlier comparisons. The independent
Torchsky control matches the archived local-level fit.

There is no independent map of faint stellar variance here. Test a proxy
on the 96 complete training stars in each CCD and visit, with no access
to target measurements. Let $W$ be the original diagonal weights, $P$ the
orthogonal projector off the whitened central star, five shape columns
and local constant, and $H$ the translated, finite local PSF. Include
every integer sky cell that can contribute to the 21 × 21 stamp for this
kernel. The per-stamp moment estimate of a spatially constant incident
variance is

$$\widehat V=\frac{\lVert P W^{1/2} y\rVert^2-(441-7)}
{\lVert P W^{1/2} H\rVert_F^2}.$$

The denominator uses zero-padded correlations and is checked against the
explicit matrix. Take the nonnegative part of the median estimate for each
detector and visit. This robust aggregation is a heuristic. It is sensitive
to sky structure, weights, PSF errors and unmodelled neighbours. It is
**not** a direct measurement of an unresolved luminosity function.

| Profile | Independent RMS | Population RMS | Paired RMS change | Median absolute error before → after |
| --- | ---: | ---: | ---: | ---: |
| Torchsky | 48.03 | 67.79 | +19.75 ± 4.40 | 12.86 → 27.40 |
| PSFEx | 48.72 | 57.08 | +8.36 ± 2.05 | 13.78 → 20.65 |
| Piff | 49.38 | 78.26 | +28.88 ± 4.28 | 15.35 → 42.16 |

Units are millimagnitudes after removing the median difference per
method. Each paired standard error deletes one first-visit CCD at a time.
All 301 pairs had positive fluxes. The median formal Torchsky flux
uncertainty rose from 539 to 7,901 native flux units. Treating this
calibration power as unresolved sky is a poor choice for these data.

### What drives the proxy?

Split each detector's training stars by fitted flux quartile. The brightest
quartile had more residual power than the faintest in just 29 of 122
detector-visits. The median bright-to-faint ratio was 0.754. Repeating
the measurement after nine adaptive neighbour updates with the same
fitted central design and a fixed mesh left a median 24.0% of the
estimated power. We keep the original denominator and degrees of freedom
for this sensitivity check. Adaptive fitting can also consume noise and
genuine diffuse structure. The result cannot identify what fraction of
the sky is resolved.

### Can a different calibration sample decide how to use the correction?

Match 925 [calibration pairs](transfer/calibration.json.gz) on the training
side of the original sky split, separately from the 301 evaluation pairs.
The nearest reserved detections in the respective exposures are 6.89
and 6.72 arcseconds away. For each method compute paired flux differences
after applying a single relative throughput estimated from the median
mesh ratio. Divide by the pair's mean throughput-adjusted mesh flux,
center each column across pairs and minimize the mean squared difference
over convex combinations. Freeze the weights and apply them to each
evaluation visit independently. This objective preserves the common
flux scale. Variability and calibration errors can affect the weights.

The optimizer assigned all weight to the original mesh in both the
two-way comparison with the local level and the three-way comparison
including the population model. Its held RMS is 46.55 mmag, identical
to mesh. The repeat objective protects this control against a bad
correction. It establishes no improvement. These are post-hoc development
experiments on one well-studied field. Use disjoint exposures to evaluate
any choice of estimator before changing a default.

## Transfer from galaxy calibration to source discovery

[Native replay and transfer](../../bench_psf_unresolved_transfer.py) ·
[Measurements](hybrid.json)

Torchsky accepts native covariance factors for correlations beyond the
specified faint population. If $Y$ stacks $K$ centered calibration
images as columns, give each exposure its rows of
$F=\sqrt{a/(K-1)}\,Y$. The fit adds $F F^T$ to its covariance.
Here the empirical stacks contain measurement noise and the unresolved
population. Scale the noise variance and physical population variance
by $1-a$ before adding the empirical term. Keep offsets and target
amplitudes free. The native solver reproduced all 384 compact and
resolved galaxy fluxes on backgrounds with additional structure, with
maximum absolute differences of 1.82 × 10⁻¹² and 3.18 × 10⁻¹² flux
units from the independent calculation.

Freeze the calibrated PSF, the 240 training stacks and the weights
selected on the 80 validation stacks. Use these in the search for point
sources on fresh fields with the two extra structured components. All
four estimators use the same fitted PSF with extended wings. Recalibrate
the detection threshold for each estimator on a new set of 128
target-free fields. Score 128 more target-free fields and 128 injections
as in the original search. This transfer changes the science target
while keeping the camera, dither and sky distributions fixed.

| Covariance | Correct | Wrong position | Missed | False alarms | Fixed-position RMS | Mean bias | 95% coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Independent | 17 | 6 | 105 | 2 | 65.73% | −7.66% | 22.7% |
| Shared population | 35 | 5 | 88 | 7 | 43.09% | −6.12% | 82.0% |
| Empirical + independent | 44 | 4 | 80 | 5 | 32.42% | −4.28% | 78.1% |
| Empirical + population | 55 | 4 | 69 | 4 | 29.49% | −2.63% | 93.0% |

The hybrid had 0.294 pixel centroid RMS and 36.05% blind flux RMS on
its **55 correct detections**. These conditional scores depend strongly
on selection. Its difference in fixed-position flux RMS from the empirical
control was −2.93 percentage points with a paired 95% bootstrap interval
of −4.87 to −1.09 points. At five observed false alarms per 128 in the
retrospective diagnostic the correct counts were 19, 33, 45 and 66 in
table order. The paired interval for the detection change between hybrid
and empirical was −4 to +29, including zero. Use the same bootstrap design
and seed as in the first detection experiment. These are two simulations
of one instrument configuration, with no independent real-field validation
of the hybrid estimator.

## Reproduction

Use a fresh `OUT` and set `WORK` to the local directory from the
[DECam input recipe](../20261211_decam_r_repeat/sky/README.md) including
the supplementary mesh cache. Run from the harness root with the revised
Torchsky installed. The first group of reports records the subject before
adding the native empirical factor argument. The hybrid replay records
the subsequent installation and verifies the structured galaxy fluxes
against the earlier independent calculation. Each report preserves the
source hashes for its run.

```sh
unset PYTHONPATH
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
pixi run -e test install-subject ../torchsky
mkdir -p "$OUT"
pixi run -e test -- python -m benchmarks.bench_psf_unresolved \
    --out "$OUT/discovery.json"
pixi run -e test -- python -m benchmarks.score_psf_unresolved \
    --inputs "$OUT/discovery.json" --out "$OUT/paired.json"
pixi run -e test -- python -m benchmarks.bench_psf_unresolved_galaxies \
    --out "$OUT/galaxies.json"
pixi run -e test -- python -m benchmarks.bench_psf_unresolved_transfer \
    --galaxies "$OUT/galaxies.json" --out "$OUT/hybrid.json"
set -- --work "$WORK" --archive benchmarks/scorecards/20261211_decam_r_repeat \
    --cache "$WORK/mesh-extra.npz" \
    --previous benchmarks/scorecards/20261212_psf_residual_learning/decam
pixi run -e test -- python -m benchmarks.bench_psf_decam_unresolved \
    "$@" --out "$OUT/decam"
pixi run -e test -- python -m benchmarks.bench_psf_decam_unresolved_transfer \
    "$@" --control "$OUT/decam" --out "$OUT/transfer"
pixi run -e test -- python -m benchmarks.diagnose_psf_decam_unresolved \
    "$@" --control "$OUT/decam" --out "$OUT/diagnostic.json"
pixi run -e test -- python -m benchmarks.plot_psf_unresolved \
    --root "$OUT" --out "$OUT/comparison.png"
```

These CPU experiments compare estimators on common pixels. The Piff
and PSFEx arms reuse archived predictions. There are no new end-to-end
peer reductions, new CANFAR jobs or claims of cross-instrument transfer.
