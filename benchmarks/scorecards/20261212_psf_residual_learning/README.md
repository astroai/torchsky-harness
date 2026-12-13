# Learning a residual background on native patches

[Production learner](../../../../torchsky/src/torchsky/map/operators/background.py) ·
[Variable star counts](synthetic.json) · [Real DECam fits](decam/scores.json) ·
[Matched fluxes](decam/matched.json.gz)

The installed Torchsky learner improved simulated faint-source photometry
when the number of training stars varied. Adding six free modes to the
existing DECam mesh increased repeat scatter for all three PSF profiles.
We keep the mesh as the control for these data. The tests use different
sources, geometry and subtraction methods. Their numerical scales are
not interchangeable.

## Controlled experiment

The [simulation](../../bench_psf_learned_background.py) reuses the two
dithered visits, sky frequencies, Gaussian noise, bright primary,
570-electron companion and 56 possible companion sites of the
[structured sky test](../20261212_psf_structured_sky/README.md). First
replay the previous 4,096 calibration patches with two stars each. The
Frobenius norm of the difference between the six-dimensional projectors
from the streaming Torchsky learner and the original dense NumPy reference
is 8.24 × 10⁻¹⁵. The two bases can have different column signs and order.

For the new experiment, generate 4,096 independent calibration patches with
zero to five stars drawn uniformly in position, including subpixel positions.
The fitter sees no training positions, fluxes or counts. All three methods
learn six modes. Direct image PCA uses the patches without subtraction.
The fixed method subtracts two positive matched-filter peaks. The adaptive
method subtracts at most eight, each above a projection threshold estimated
from the maximum response on 512 independent, star-free structured fields.
The first-step cutoff was 200.96 in image units. Reusing it on successive
residuals is a heuristic. A star can be selected more than once.

The experiment uses fresh, independent sets of 256 primary-only fields
for detection calibration, 256 primary-only fields for false alarms, and
256 injected pairs. Freeze the maximum search statistic cutoff separately
per method for a nominal 5% false alarm rate. For every injection fit both
fluxes at supplied positions as a separate measurement, irrespective of
the blind detection outcome.

| Training procedure | Faint flux RMS | Faint bias | Correct companion | Wrong location | False alarm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct image PCA | 36.74% | −0.44% | 63 | 19 | 12 |
| Two subtractions | 24.90% | +0.88% | 203 | 20 | 7 |
| Adaptive subtraction | 18.40% | +0.33% | 247 | 7 | 6 |

The controlled test keeps fixed dither geometry and known PSFs. Its
rank matches the number of independent sine and cosine directions.
Although training coordinates vary continuously, the test companion
lies on the candidate grid. False alarm counts use the independent
primary-only set.

## Observed DECaPS-East r-band repeats

The [replay](../../bench_psf_decam_learned_background.py) uses the
[extended sample](../20261211_decam_r_repeat/sky/README.md) on exposures
975928 and 1179801. All 61 active CCDs contribute in both visits. The
301 pairs include five added to cover gaps in the primary sample. The
observations have been inspected in earlier development experiments.

For each visit, stream one CCD at a time and learn six modes from the
mesh-subtracted 21 × 21 stamps after a weighted fit of the central Torchsky
profile, five zero-integral shift and shape columns and a free constant.
Remove only the fitted source terms. The learner removes the spatial
mean in each stamp, then centers the residuals across patches. Each visit
uses 5,856 calibration stars. Templates are common to all CCDs in a visit.
Their coefficients are free per test star. This is a comparison of
profiles under a common Torchsky fitter with Source Extractor positions.
No test stamp enters background training. Repeat fluxes remain independent.

| Sky model | Torchsky | PSFEx | Piff |
| --- | ---: | ---: | ---: |
| Mesh | 46.55 | 47.01 | 45.84 |
| Mesh + free level | 48.03 | 48.71 | 48.97 |
| Mesh + six modes | 47.50 | 47.76 | 46.64 |
| Mesh + six modes + free level | 48.94 | 50.05 | 50.39 |

Values are RMS differences in millimagnitudes after removing each method's
median offset. The six-mode Torchsky result was worse by 0.95 mmag with
a 0.37 mmag paired delete-one-CCD standard error. Median absolute residual
also rose from 12.14 to 13.78 mmag. Reusing two visits cannot establish
absolute accuracy. Stellar variability and neighbours remain possible
confounders. These bright, star-centered calibration patches can contain
PSF errors in addition to diffuse structure. Neither their noise levels
nor the instrument responses are uniform across a mosaic.

### Conditional noise cost

For a design whitened by the square root of the inverse variance, compute
its thin QR and solve $R^T z = e_1$. The conditional noise standard deviation
of the flux is $\|Qz\|$. Holding the PSF, mode shapes and weights fixed,
adding six free modes raised the median formal flux standard deviation
across 602 matched Torchsky measurements by **0.48%**. The 90th percentile
increase was 1.04%. Adding only a free level cost 6.68% at the median,
and including both terms cost 8.45%. The formal uncertainty does not
include errors in the fitted templates or object model. The ratio of
these per-stamp standard deviations and the RMS of magnitude differences
measure different quantities.

### Reproduction

Use an installed subject with `learn_background_templates`. For the
observed replay follow the [parent recipe](../20261211_decam_r_repeat/sky/README.md)
through the supplementary prediction cache. Use the same frozen inputs
and hashes as the parent. From the harness root, with a fresh output
location and the parent work directory available, run

```sh
unset PYTHONPATH
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
pixi run -e test -- python -m benchmarks.bench_psf_learned_background \
    --out "$WORK/synthetic.json"
pixi run -e test -- python -m benchmarks.bench_psf_decam_learned_background \
    --work "$WORK" --cache "$WORK/mesh-extra.npz" \
    --scorecard benchmarks/scorecards/20261211_decam_r_repeat --out "$WORK/decam"
```

The scripts verify subject identity and archive parent hashes, source
hashes, split sizes, trial settings and paired fluxes. The real replay
checks the mesh and free-level amplitudes against the frozen results.
Do not use the selected real pairs for choosing the mode count.
