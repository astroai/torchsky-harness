# Learning a PSF width from blends

Starting from a PSF 8% too wide, fitting unlabelled pairs and correcting
for source confusion recovered **23 of 36 companions**, up from 19.
On the same 67 stars, the mean relative error of held flux predictions
fell from **18.33% to 12.24%** and the mean centroid error from **0.129
to 0.104 px**. An unmatched detection disappeared. All 48 primaries were
found before and after calibration. The fitted width error fell to
+0.082% in this controlled experiment. This precision depends on knowing
the simulated population.

## Measurements on the same test fields

The two sections use different initial widths. In each section compare
against its own initial model on matches common to the two methods.
Flux error is the mean over matched stars of the four-epoch RMS divided
by each star's true baseline. Offset is the mean distance to the
matched position. Every row uses nine training visits and four held
phases, matching within 0.45 px. An unmatched detection can be an
incorrectly positioned source. A missed source contributes to the count
deficit, never a zero flux error.

| Calibration | Final width error | Companions / 36 | Unmatched | Common | Flux error | Offset, px |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial +8% | +8.00% | 19 | 1 | 67 | 18.33% | 0.129 |
| Pairs | +2.05% | 22 | 0 | 67 | 13.04% | 0.108 |
| Pairs with a static second moment | +2.94% | 22 | 0 | 67 | 13.49% | 0.108 |
| Isolated | +0.38% | 23 | 0 | 67 | 12.30% | 0.103 |
| Pairs with matched simulation correction | +0.08% | 23 | 0 | 67 | 12.24% | 0.104 |
| Isolated with mismatched pair correction | −1.55% | 24 | 0 | 67 | 11.74% | 0.103 |
| Initial correct | 0.00% | 23 | 0 | 71 | 12.32% | 0.111 |
| Pairs | +1.96% | 22 | 0 | 70 | 12.90% | 0.113 |
| Pairs with a static second moment | +2.94% | 22 | 0 | 70 | 13.43% | 0.114 |
| Isolated | +0.39% | 23 | 0 | 71 | 12.39% | 0.110 |
| Pairs with matched simulation correction | −0.01% | 23 | 0 | 71 | 12.32% | 0.111 |
| Isolated with mismatched pair correction | −1.55% | 24 | 0 | 71 | 11.88% | 0.109 |

On the 70 matches retained by the uncorrected pair calibration when the
input PSF was correct, the starting error was 12.10% and the offset
0.110 px. This calibration degraded both metrics. The mismatched
correction produced a PSF that was too narrow even though it increased
the match count. A close-pair catalogue can reward compensating errors.

There are only 12 independent draws of the nuisance parameters. Each
appears once with a single star and once at each of 0.95, 1.65 and
2.60 px separation. For the +8% to matched-correction comparison,
the paired mean flux error fell by 6.09 percentage points. A block
bootstrap gave a 95% interval for the reduction of 4.09 to 7.69
points. The centroid error reduction was 0.0253 px, interval 0.0110 to
0.0413 px. Draw 10,000 resamples of 12 scene indices with replacement
using NumPy `default_rng(20261213)`. Keep all separations together
and divide the summed paired improvement by the number of common
stars in each resample. These intervals condition on the fitted PSF,
selection of common stars and this simulator.

## How the calibration works

1. Generate 12 independent training patches with either one star each
   or **only blends**, four at each separation. Use the [pixel
   simulator](../../bench_psf_variable_blends.py), with independent
   Gaussian CDF integrals, anisotropic seeing, subpixel dithers, visit
   sky levels and known heteroscedastic noise. The simulator supplies
   the nominal width metadata with a controlled multiplicative error.
   The fitter receives pixels, noise, nominal response, the dither
   mapping and the period. It never receives true source positions,
   multiplicities, variable identities or held fluxes.
2. Search a half-pixel grid using `fit_crowded_field`, joint temporal
   columns, one candidate seed per addition, 12 refinement steps and
   a threshold of 25 in training chi-square. Each detected star gets
   a baseline plus sine and cosine components. Use a separate constant
   sky per visit. Profile these local columns while fitting one shared
   log-width correction with `fit_shared_response`. Re-render the
   pixel-integrated PSF, rediscover the catalogue and update once more.
   [The estimator](../../bench_psf_blind_width.py) differentiates the
   exact pixel integrals via a Jacobian-vector product. The response
   update uses a local linearization. No finite crop is renormalized.
3. For pixel `p` of visit `e` the fitted mean is
   `b_e + Σ_s F_se P_ep(x_s, σ_e exp(δ))`. The optional nuisance term
   is `Σ_s m_s ∂P_ep/∂q` at `q = 0`, where `q` adds the same variance to
   both axes and `m_s` is a signed, time-independent amplitude. This
   approximates an unresolved second moment. It worsened measured bias.
   The [raw fits](width.json) include both rounds, counts and conditional
   uncertainties. Those uncertainties omit selection and model error.
4. The [injection calibration](../../bench_psf_width_bias.py) uses
   four new draws of 12 blended patches at nominal width. Their fitted
   factors were 1.0141, 1.0242, 1.0242 and 1.0162. Divide the measured
   width by their geometric mean, 1.01968. Apply the identical factor
   to an isolated training set as a mismatch control. The [paired
   results](bias.json) include comparisons with and without this
   correction. None of these patches is a scoring patch.

The calibration step is experimental. A fixed confusion correction
requires the right distribution of unresolved separations, variability
and contrasts. Do not apply this factor to survey images. Only a
single shared width within the Gaussian family was learned. The
[real infrared measurements](README.md) test background subtraction.

## Fresh close pairs

With the main search budget, the corrected model found 0, 11 and 12
companions at 0.95, 1.65 and 2.60 px. To check the failure at the
closest separation we froze the blended fit **before** simulation bias
correction (final width error +2.05%). The [transfer test](../../bench_psf_width_transfer.py)
uses a fresh seed, 12 isolated controls and 12 pairs at 0.95 px.
All four arms have two candidate seeds and 20 refinement steps.
Split allows one additional catalogue change among splitting, merging
or removal. Here every accepted change was a split. RMS in this table
pools the squared relative primary errors over all 48 predictions in
each group. This aggregation differs from the first table.

| Search | Companions / 12 | Isolated RMS | Pair primary RMS | Pair primary conditional 95% coverage |
| --- | ---: | ---: | ---: | ---: |
| Initial +8% | 0 | 9.60% | 48.86% | 0 / 48 |
| Initial +8%, split | 1 | 9.60% | 46.34% | 4 / 48 |
| Calibrated | 0 | 4.13% | 40.42% | 0 / 48 |
| Calibrated, split | 3 | 4.13% | 35.37% | 0 / 48 |

All primaries matched. No arm had extra unmatched detections. With
splitting, the sole companion detected by both PSFs had **17.44
percentage points worse** relative flux error after calibration.
The conditional 95% interval for calibrated isolated primaries covered
47 of 48 values. Coverage collapsed in blends because fixed-catalogue
uncertainty omits missed companions and errors in the inferred geometry.
[Transfer scores](transfer.json) retain the paired comparisons. The
next test should track flux summed over the whole blend alongside
individual fluxes and quantify uncertainty across viable catalogues.

## Seed feasibility and reproduction

The Torchsky search now checks changes to the fluxes of existing stars
before truncating the candidate list. In whitened coordinates with
existing QR factors, a trial contribution `d` shifts their coefficients
by `−R⁻¹ Qᵀ d`. A physically invalid blend cannot consume the only
seed. The signed visit override remains available.

The [paired replay](../../bench_psf_seed_budget.py) compares [before](before.json)
and [after](after.json) builds. The fix restored the missing companion
in a deterministic regression. It changed no refined catalogues here.
With zero refinement and an 8% too-wide PSF it changed one catalogue,
increasing unmatched detections from 49 to 50 without adding a match.
The gains above come from response calibration.

Use the harness test environment with the recorded noneditable builds.
To reproduce the before/after comparison, use the earlier build for
the first command and the updated build for all subsequent commands.
The files record installed content hashes as both builds included
working-tree changes at the same Git revision.

```sh
unset PYTHONPATH
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
OUT=benchmarks_results/psf-width
pixi run -e test -- python -m benchmarks.bench_psf_seed_budget --output "$OUT/before.json"
pixi run -e test -- python -m benchmarks.bench_psf_seed_budget \
  --reference "$OUT/before.json" --output "$OUT/after.json"
pixi run -e test -- python -m benchmarks.bench_psf_blind_width \
  --reference "$OUT/after.json" --output "$OUT/width.json"
pixi run -e test -- python -m benchmarks.bench_psf_width_bias \
  --nominal "$OUT/after.json" --reference "$OUT/width.json" --output "$OUT/bias.json"
pixi run -e test -- python -m benchmarks.bench_psf_width_transfer \
  --reference "$OUT/width.json" --output "$OUT/transfer.json"
```
