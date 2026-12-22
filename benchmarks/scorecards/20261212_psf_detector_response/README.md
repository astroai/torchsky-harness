# Learning detector variation and measuring stellar flux

On two crowded DECaPS-East r visits, the best evidence for using detector
gradients came from a simulation with known spatial variation. **On the real
field, the pixel weights used during calibration mattered more.** A learned
residual correction improved repeatability, yet accepted much of the light
of a simulated neighbour. Keep it experimental.

![Repeatability and primary flux error](comparison.png)

## Scope and controls

Use the same [DECam sample](../20261211_decam_r_repeat/README.md)
on visits 975928 and 1179801 with the five extra detections in the
supplement. All 61 active CCDs contribute on both visits. The 11,712
training stamps and 4,885 reserved detections have nonoverlapping inner
footprints within a visit. The repeat statistic uses all 301 matched
reserved stars. Positions come from Source Extractor. The experiment
starts with selected bright stars. It tests residual discovery around an
existing primary and cannot establish blind catalogue completeness.

The [Piff adapter](../../bench_psf_decam_multiband.py) and
[fit helper](../../bench_psf_matched_shapes.py) used Piff 1.7.0 with a
17 × 17 PixelGrid, pitch one native pixel, Lanczos(3), degree-two
BasisPolynomial and at most 15 iterations per CCD per visit. The adapter
passes unit pixel scale and no supplied calibration weights or gain. Piff
refines training fluxes and centres. The held images in interpolation are
empty. These are choices of this arm. Piff supports other settings.
A signed interpolant can model structure unconstrained by positivity.
Its finite grid and independent quadratic detector fits limit the extent
and cross-chip sharing here. We reused the archived Piff and PSFEx profiles.
We did not rerun either complete photometry pipeline.

Use the original mesh sky and variance maps for all measurements.
[The common fitter](../../bench_psf_decam_detector_response.py) normalizes
each predicted 21 × 21 profile to unit stamp sum, including signed lobes.
It profiles a separate amplitude per visit. Allow either the fixed shape,
two zero-sum first differences or those plus three zero-sum second
differences. Call the last fit the shape fit. A pair has residual

$$
d_i = -2.5\log_{10}(f_{i2}/f_{i1}) -
      \operatorname{median}_j[-2.5\log_{10}(f_{j2}/f_{j1})].
$$

We report RMS, median absolute and 90th percentile absolute residuals
in millimagnitudes. No clipping or per-method exclusions. Pixel error
is the median of $\|y-fp\|_W/\|y\|_W$ at fixed shape over all 4,885
detections, using the native precision $W$. It includes real neighbours
and sky error. Each profile is evaluated at the original detection
position. Repeated inspections of this field informed these experiments.
Scores describe development on two visits. They cannot establish a
population ranking or absolute accuracy.

## Nine neural calibrations

[Training code](../../_psf_detector_response.py) uses Torchsky's
`EmpiricalNeuralPSF` with 32 hidden features and a 41 × 41 core at
half-pixel pitch. Shared inputs include two visit indicators and
$u,v,(3u^2-1)/2,uv,(3v^2-1)/2$ in chip coordinates scaled to $[-1,1]$.
There is a separate index for each detector and visit. Let $h$ be the
shared hidden state and $z$ the five polynomial inputs. Local models use

$$
h_{dc}=h+e_{dc,0}+\sum_j e_{dc,j}z_j .
$$

Each coefficient has its roster mean subtracted before use. The shared
output projection maps this state to spline logits relative to a median
training profile. The mass softmax and joint first moment anchor scale
and origin. There are 59,633 parameters in the shared fit and 79,153
with local trends. All nine models have 20 epochs of 192-star batches
with seed, initialization and schedule controlled. The original mesh
has a different input encoding and shares its detector offsets across
visits. Use the new shared arm to isolate local slopes.

At each step fit the training amplitude. Native weights use the
supplied precision. Unit weights give equal base importance to every
pixel. Huber clipping uses three noise standard deviations in both cases
with three amplitude updates. The unit-weight robust cost divides the
Huber cost of the standardized residual by the corresponding precision.
Normalize per star by its weighted image power. Squared loss uses a
single analytic amplitude fit. In arms with free training centres,
solve the amplitude and two first-difference coefficients after each
render in the second half of training. Limit each displacement update
to half a pixel for the local Taylor expansion. Apply it on the next
render. The tapered arm multiplies the centre-fit weights by the current
PSF, inspired by the Piff centre fit. These are approximate training
updates and are absent during held prediction.

[Full scores](scores.json) and [per-pair measurements](matched.json.gz)
include shift-only fits, training losses and per-chip pixel errors.

| Profile | Local terms | Update centres | Calibration | Fixed RMS | Shape RMS | Shape median abs. | Pixel error |
|---|---|---|---|---:|---:|---:|---:|
| Piff | Per chip | Yes | Piff | 52.714 | 45.841 | 10.176 | 23.76% |
| PSFEx | Per chip | Upstream | PSFEx | 54.278 | 47.015 | 11.057 | 22.63% |
| Original Torchsky mesh | Offsets | No | Native Huber | 54.770 | 46.551 | 12.141 | 19.48% |
| shared | Offsets | No | Native Huber | 54.960 | 46.490 | 11.793 | 19.39% |
| centres | Offsets | Yes | Native Huber | 54.981 | 46.494 | 11.619 | 19.43% |
| local | Quadratic | No | Native Huber | 55.970 | 46.977 | 11.785 | 19.37% |
| joint | Quadratic | Yes | Native Huber | 56.046 | 46.961 | 11.675 | 19.38% |
| native_l2 | Quadratic | Yes | Native squared | 55.006 | 46.977 | 11.035 | 19.49% |
| unit_fixed | Quadratic | No | Unit squared | 52.580 | 45.810 | 12.452 | 23.08% |
| uniform | Quadratic | Yes | Unit squared | 52.557 | 45.743 | 12.411 | 23.20% |
| tapered | Quadratic | Tapered | Unit squared | 52.472 | 45.727 | 12.547 | 23.26% |
| unit_huber | Quadratic | Yes | Unit Huber | 53.814 | 45.729 | 10.941 | 19.45% |

Among these experiments, `unit_huber` provides a useful compromise for
further tests. The paired shape RMS difference from `joint` is
−1.232 ± 0.216 mmag, with the standard error from deleting one CCD
at a time. Relative to Piff it is −0.111 ± 0.318 mmag. The tapered
model has a smaller RMS by 0.002 mmag and a larger median error. The
largest cumulative training displacement in `uniform` was 4.86 pixels.
Tapering reduced it to 1.93 pixels. The step cap alone cannot prevent
a centre from moving to a neighbour.

## Learn what residual light to count

[Calibration and evaluation](../../bench_psf_decam_residual_flux.py) ·
[Scores](flux/scores.json) · [Calibration and held observables](flux/matched.json.gz) ·
[Paired intervals](audit.json)

For each star let $A$ contain the normalized profile and five zero-sum
shape columns. With $W^{1/2} A=QR$, the usual flux is $q_0^T y$ with
$q_0=W^{1/2}QR^{-T}e_1$. Let $H$ contain piecewise-linear radial hats
at integer radii from 0 to 10 native pixels, evaluated about the
detection position. The last hat holds all larger radii. Measure

$$
D=W^{1/2}(I-QQ^T)W^{-1/2}H,\qquad
\hat f=(q_0+D\beta)^T y .
$$

The QR projection works on each small design. It never builds a
441 × 441 projector. For fixed weights, geometry and coefficients,
$D^TA=0$. Each filter has unit response to changes in primary flux
and zero response to the five fitted modes. The all-ones coefficient
vector reproduces the stamp sum. Neither identity guarantees correct
photometry under a wrong profile or missing sources.

Learn one set of coefficients from the original mesh profiles of 925
training pairs. The nearest reserved detection is 6.89 and 6.72 arcsec
away in the respective visits. Let $z=(q_0^Ty,D^Ty)$, $s$ be the
median ratio of base fluxes and
$u=(z_2/s-z_1)/[(z_{10}+z_{20}/s)/2]$ with visit 1 as reference. Minimize the centered mean
square of $u^T(1,\beta)$ plus ridge on $\beta$. Choose ridge by
five-fold validation grouped by CCD number modulo five, recomputing
the scale ratio inside each training fold. The selected strength is
0.1 times mean residual-feature power. Apply the resulting filter to
each test image independently, without using the other test flux.

The unconstrained filter admits extra neighbouring light. For the
constrained version, estimate $G$ as the mean outer product of the
12 measurements of a shifted unit-flux calibration profile. Draw 16
offsets per calibration detection uniformly in area from 4 to 8 pixels,
with bilinear translation and zero padding. Impose
$(1,\beta)^T G (1,\beta)\leq G_{00}$ with a scalar Lagrange multiplier
and a bracketed solve at the selected ridge strength. The bound is
on the average squared response in this calibration distribution only.

| Model and measurement | RMS | Median abs. | P90 abs. | Noise ratio | Neighbour response |
|---|---:|---:|---:|---:|---:|
| Piff shape | 45.841 | 10.176 | 38.451 | 1.000 | 0.716 |
| PSFEx shape | 47.015 | 11.057 | 38.017 | 1.000 | 0.618 |
| Original Torchsky shape | 46.551 | 12.141 | 36.215 | 1.000 | 0.667 |
| Unit Huber shape | 45.729 | 10.941 | 36.355 | 1.000 | 0.705 |
| Unit Huber with learned correction | 44.843 | 9.975 | 33.347 | 1.129 | 1.087 |
| Unit Huber with leakage constraint | 45.337 | 8.205 | 32.958 | 1.041 | 0.682 |
| Piff with same constraint | 46.200 | 9.780 | 35.909 | 1.045 | 0.686 |
| PSFEx with same constraint | 46.004 | 8.535 | 31.758 | 1.044 | 0.650 |
| Mesh-subtracted stamp sum | 45.203 | 10.651 | 35.866 | 1.079 | 0.946 |

Noise ratios are median conditional standard deviations relative to
each model's shape fit, using the Unit Huber fit for the stamp sum.
Neighbour response is RMS primary-flux change per unit added flux
before clipping by the stamp. The same random shifted Piff profiles
probe every arm. Negative interpolant lobes are clipped before probe
normalization. This self-test favors no general conclusion about Piff.
The archive includes a second set of probes drawn from PSFEx. The
filters are trained only on Torchsky calibration profiles, including
when transferred to peer profiles.

Across 5,000 [paired CCD resamples](../../audit_psf_detector_response.py),
Unit Huber with the constraint minus the original Piff shape fit gave
−1.97 mmag in median absolute error (95% interval −3.65 to −0.25)
and −0.50 mmag in RMS (−1.59 to +0.26). Recompute the median for
every draw. With the same constrained measurement on Piff, the
differences are −1.57 (−2.62 to +0.50) and −0.86 (−1.68 to −0.10).
The intervals condition on these trained models and this repeatedly
examined field. No adjustment covers the number of variants tried.

## Does the correction transfer to crowded scenes?

[Analytic mixtures](../../bench_psf_detector_injections.py) ·
[Known-flux results](injections.json) ·
[Residual peak search](../../bench_psf_detector_companions.py) ·
[Search scores](companions.json)

Eight simulated detectors in two exposures have alternating width gradients,
displaced asymmetric wings and 0.12 pixel Gaussian position errors per axis.
Integrate the two Gaussian components with independent CDF differences.
Generate 1,536 calibration stars, including 402 blended cases, and 512
reserved primaries with 300,000 to 850,000 electrons before clipping by
the detector stamp. Each reserved primary is measured alone and with a
20% companion at a random position 4–8 pixels away. The two images share
the same primary and sky noise. Fit the same nine calibrations from
scratch. The first test uses known noise variances. Its PSF error is
relative unweighted image norm at the supplied phase against the true
normalized shape, with RMS aggregation. Its target flux is the actual
primary signal inside the stamp.

| Model | PSF error | Isolated flux RMS | Isolated position RMS (px) | Blended flux RMS |
|---|---:|---:|---:|---:|
| Shared | 9.57% | 0.424% | 0.0294 | 5.85% |
| Local quadratic | 1.53% | 0.202% | 0.0225 | 6.27% |
| Local quadratic with centre updates | 1.40% | 0.190% | 0.0271 | 6.23% |
| Unit Huber | 2.50% | 0.434% | 0.0316 | 6.29% |
| True profile at supplied position | 0 | 0.144% | 0.0041 | 6.13% |

Flux uses all five shape modes. Position uses the two shifts alone.
The synthetic gradients favor a local polynomial. The remaining
blended error with the true profile makes a separately modelled
companion an important control.

For that control, search the strongest positive residual peak on a
4–10 pixel integer annulus after projecting out the primary. Retain
the original sky. Estimate variance from the observed signal above
the 160-electron sky plus the sky and 25-electron-squared read
variance. Fit a second source at the peak and then refit both using
local shift and shape terms. The second profile is a translated,
zero-padded copy of the primary at this location. Calibrate a nominal
5% threshold separately per model on 256 clean stamps and evaluate
on the remaining 256 clean and 256 blended stamps. With the native
Huber fit and local coefficients, the search triggered on one clean
stamp and all 256 blends. The predicted peak lay within one pixel
of the companion peak in 237 cases. Blended primary RMS fell from
5.98% to 1.49% with an integer secondary and to 0.539% after refitting.
This simulation contains at most one bright companion. Its detection
threshold is specific to that noise and calibration setup.

### Real images and failure under transfer

[DECam search](../../bench_psf_decam_companions.py) ·
[Real results](scene/scores.json) ·
[Additional projection](../../bench_psf_residual_projection.py) ·
[Projection results and fresh simulated scenes](projection/scores.json)

On the real sample use the supplied weight maps. With a fixed
$\Delta\chi^2>25$ threshold the Unit Huber search selects 592 of 602
detections. The threshold is an exploratory control with no global
false-alarm interpretation. Requiring both visits to pass and their
peak offsets to agree within $\sqrt{2}$ pixels retains 240 pairs.
For that check fit a local mean detector-to-tangent-plane matrix per
CCD using calibration positions. Only the decision to add a companion
is shared. Fit each flux independently. A negative secondary in the
unrestricted real-data refit reverts to the positive integer fit.
The independent refit increased RMS from 45.73 to 55.07 mmag.
Coincidence reduced it to 49.17 mmag. Every profile did worse than
its own single-star fit. The flags can include real sources,
misregistration, residual PSF structure and sky errors.

On an independent simulation seed with the known variance law,
transferring the constrained coefficients to a new Unit Huber
calibration lowered isolated RMS from 0.433% to 0.372%. Blended RMS
rose from 5.99% to 11.27%. The injected companions change the photon
noise and the weight map. The average leakage condition on fixed
training weights does not protect an individual scene.

A final test uses a third simulated seed with variance estimated from
the noisy pixels. Project the learned correction off the primary and
the candidate companion's six columns each, at the same fixed gain
threshold. The projection preserves the original single-star filter's
coupling to those columns. A simultaneous two-source fit is needed to
remove that coupling. This fixed threshold flags 271 of 512 isolated
Unit Huber stars. Do not transfer thresholds between populations.

| Unit Huber measurement | Real RMS (mmag) | Real median abs. (mmag) | Synthetic isolated RMS | Synthetic blended RMS |
|---|---:|---:|---:|---:|
| One star | 45.73 | 10.94 | 0.449% | 6.16% |
| Leakage constraint | 45.34 | 8.21 | 0.354% | 11.27% |
| Projected correction | 45.87 | 10.54 | 0.365% | 6.20% |
| Two stars when selected | 55.07 | 14.19 | 1.365% | 0.90% |

A safer follow-up is to use independent visits to propose and
validate a shared source population, allow variable stars, fit
the incident scene through each exposure and measure recovery of
added light at frozen false-alarm rates. Include a new field and
an unseen night before changing defaults.

## Native response and execution cost

[Grid benchmark](../../bench_psf_detector_grid.py) · [Recorded timing samples](grid.json)

The same source can be bound to multiple responses, with detector
conditions set by each exposure. Keep wavelengths, motion and fluxes
in the scene. Apply the pixel integral once. Combine incident light
before any nonlinear detector response. Use a fixed linear transpose
only for fixed linear instrument operations.

A new rectangular evaluation computes $W_y M W_x^T$ for the full
spline mass matrix and the integrals of each spline over each pixel
axis. It reuses weights per row and column and avoids gathering knot
neighbourhoods independently at every pixel. There is no rank
restriction on $M$. A broad sparse footprint can still favor the
point path. The materialized grid costs memory proportional to
the batch times the grid size. Batch training to bound it.

| Stamps per batch | Point evaluations (stamps/s) | Axis contractions (stamps/s) |
|---:|---:|---:|
| 8 | 1,275 | 2,620 |
| 192 | 1,967 | 10,236 |
| 1,024 | 2,272 | 12,298 |

Local two-thread CPU, float32, 21 × 21 stamps, 41 × 41 knots,
forward and reverse passes including parameter and position
gradients, median of seven after warmup. Largest absolute pixel
difference was 1.50 × 10⁻⁸ or less. Largest gradient difference
was below 1.65 × 10⁻⁷. These are renderer timings only. No CUDA,
MPS or end-to-end peer timing comparison is inferred.

## Reproduction

Follow the [parent replay](../20261211_decam_r_repeat/sky/README.md)
through the supplemental mesh cache. Use the unchanged archived peer
calibrations, a fresh scratch path in `OUT` and a noneditable Torchsky
installation with the new detector features and grid renderer. The
installed subject, module hashes, training and held counts and
prediction digests are in the scores. Files under `fits` are scratch
products. New runs must use a new output directory.

```sh
unset PYTHONPATH
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
pixi run -e test install-subject ../torchsky
mkdir -p "$OUT"
D="$OUT/study"
set -- --work "$WORK" --cache "$WORK/mesh-extra.npz" --fits "$OUT/fits" \
  --archive benchmarks/scorecards/20261211_decam_r_repeat \
  --previous benchmarks/scorecards/20261212_psf_residual_learning/decam
pixi run -e test -- python -m benchmarks.bench_psf_decam_detector_response \
  "$@" --train --out "$D"
pixi run -e test -- python -m benchmarks.bench_psf_detector_grid --out "$D/grid.json"
pixi run -e test -- python -m benchmarks.bench_psf_detector_injections --out "$D/injections.json"
pixi run -e test -- python -m benchmarks.bench_psf_detector_companions --path "$D/companions.json"
pixi run -e test -- python -m benchmarks.bench_psf_decam_companions "$@" --study-dir "$D" --out "$D/scene"
pixi run -e test -- python -m benchmarks.bench_psf_decam_residual_flux "$@" --study-dir "$D" --out "$D/flux"
pixi run -e test -- python -m benchmarks.audit_psf_detector_response --root "$D"
pixi run -e test -- python -m benchmarks.bench_psf_residual_projection "$@" --study-dir "$D" --out "$D/projection"
pixi run -e test -- python -m benchmarks.plot_psf_detector_response --root "$D"
```

