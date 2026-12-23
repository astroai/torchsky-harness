# Independent 47 Tuc F277W holdout

The same frozen ground correction still behaves differently under the two target renderers. The new field gives no evidence that a renderer-matched correction improves on the uncorrected integrated spline. Crowding and saturation also make the single-star iterative fit fail too often for a production measurement.

## Inputs and split

The public MAST observation 355582608 is 47 Tuc (NGC 104) from JWST program 8816, observed on October 22, 2025. The fit uses NRCBLONG in F277W, as in M92, with a different sky field and observation date. Visit 001 supplied discovery and the calibration/comparison exposure. Visit 003 supplied the held exposure roughly 9 hours 20 minutes after the comparison exposure. The three-footprint probe retained 6,480 of 10,201 positions before a science pixel was inspected. Calibration templates and correction vectors use only visit 001 and the previous frozen ground coefficients. The held exposure supplies a native mask and the repeated stellar measurement. [Published observing summary](https://academic.oup.com/view-large/574321993) · [Product hashes and headers](products.json)

The [strict protocol](protocol.json) stopped at three independent template candidates and two correction stars, short of its required 30 and 128. No held-fit score was computed. The [masked-core revision](masked_protocol.json) was frozen using only that training-support result. It applied the existing half-live-core requirement to both saturation strata, retained the outer-annulus requirement, and continued to assign zero weight to every flagged pixel. It kept the original exposure roles, training budgets, fitting options and primary comparisons. The run then used 256 templates and 128 correction stars, with 464 unsaturated-core attempts and 21 saturation-masked core attempts. [JWST data-quality flags](https://jwst.readthedocs.io/en/latest/jwst/references_general/references_general.html)

## Frozen comparisons

The two target renderers share a single learned continuous spline. The sampled arm evaluates it at integer pixel centers and interpolates those pixel-integrated samples at the trial centroid. The integrated arm evaluates the exact native integral. The table uses the 195 stars with unsaturated cores that passed all 16 configurations. Flux and position are median-centered visit differences.

| Target renderer | Frozen correction | Iterative median (mmag) | Iterative P90 position (px) | Successful unsaturated pairs of 464 |
| --- | --- | ---: | ---: | ---: |
| Sampled | None | 29.10 | 0.11037 | 230 |
| Sampled | Empirical ground model | 26.92 | 0.13760 | 228 |
| Sampled | Integrated ground model | 32.82 | 0.11579 | 231 |
| Integrated | None | 17.95 | 0.08154 | 232 |
| Integrated | Empirical ground model | 28.62 | 0.17064 | 229 |
| Integrated | Integrated ground model | 21.03 | 0.09494 | 238 |

With the frozen empirical correction, exact target integration increased the correction's magnitude effect relative to sampled application by 12.84 mmag. The paired 128-pixel tile interval was +3.11 to +20.94 mmag. The sampled arm alone changed by −2.17 mmag [−7.04, +3.71], while the exact integrated arm changed by +10.67 mmag [+3.17, +17.58]. The integrated-trained correction increased the integrated target's median by 3.08 mmag [−0.45, +7.10] and position P90 by 0.01339 px [−0.00002, +0.02938]. The 256-pixel intervals give the same interpretation. These paired spatial intervals condition on this one field and the shared successful stars. [Scores](scores.json) · [Spatial audit](spatial.json)

## Failure and injection controls

The one-step arms returned 455–460 successful unsaturated pairs. The iterative arms returned 228–259; most unsuccessful exposure fits reached the frozen iteration limit. Of 102 unsaturated attempts with another discovery peak within five pixels, only one passed every arm. All one-step arms returned measurements on the 21 saturation-masked attempts. Only two passed every arm, so the all-arm sample supplies little information about saturated photometry. Negative fitted profile samples were common in the signed correction arms. The uncorrected integrated reference stayed nonnegative.

In the descriptive 452-star cohort common to the one-step fits alone, the empirical correction also worsened photometry through exact integration, from 44.12 to 61.82 mmag. The sampled version moved from 52.05 to 52.84 mmag. The direction of the renderer interaction therefore also appears on the larger cohort, where the sampled correction gave no measured gain.

A separate noise-free injection uses independently integrated Gaussian cores and asymmetric wings, masks the saturated pixels, and fits a per-exposure residual sky. Omitting the contaminant biased the primary flux by +19.25% for a 1.45-pixel blend and by −1.08% for a neighbour centered beyond the stamp boundary. Joint fits recovered the injected positions, fluxes and sky in both cases with the calibrated response. The injections supply known source topology and do not measure real-field discovery completeness. [Injection tests](../../../tests/test_psf_47tuc_holdout.py)

## Reproduction

The [frozen receipts](frozen.sha256) identify the source and input protocols. Use the pinned Torchsky 0.6.0 wheel in the scorecard and run `benchmarks.bench_psf_47tuc_holdout` with the three verified FITS files and a fresh output directory. Use `--strict` to reproduce the original sample-support failure. The fit run writes the scorecard, spatial contrasts and signed per-exposure fits. The latter are stored locally in the ignored `runs/20261214_psf_47tuc_holdout` directory, and the scorecard records their SHA-256.
