# Crowded stellar prediction and companion discovery

## 1. Predict a fresh 47 Tuc exposure

The new NRCBLONG F277W exposure is visit 002. Visit 001 supplies reference peaks, the integrated template and the stellar flux fits. The held core supplies no fitted flux or sky coefficient. A separate outer annulus in visit 002 supplies a conditional sky plane. The geometry comes from the native headers. This scores held pixels rather than comparing two flux fits. [Frozen protocol](protocol.json) · [Fresh exposure](fresh_product.json)

The models use the same 153 patches and masks. The sample includes 79 crowded stamps and 19 saturation-masked stamps, with overlap. All three signed fixed-position fits completed on all 153 patches. The full-support arm includes reference sources centered outside a stamp when their modeled PSF contributes within it. These additional fluxes are fitted from the same training stamps. The comparison does not give them independent wide-aperture measurements.

| Crowded stamps, 79 attempted | Median core RMS (per-pixel noise σ) | P90 | Paired median change from primary only |
| --- | ---: | ---: | ---: |
| Primary only | 9.17 | 21.53 | — |
| Sources centered inside the stamp | 8.62 | 19.91 | −0.195 [−0.411, −0.080] |
| All modeled support | 10.45 | 30.68 | +0.017 [−0.230, +0.185] |

The in-stamp neighbour fit improved 50 of 79 crowded patches. The full-support arm fitted at least one negative flux in 71 of 153 stamps, including 134 nonpositive coefficients across them. These signed solutions expose the cost of allowing weak tail columns to carry independently fitted flux. The results support testing flux constraints from wider training apertures. They leave the reason for individual poor fits open. Masked saturation has only 19 attempts, and its paired intervals include zero. [Real prediction scores and attempts](prediction.json)

A follow-up paired comparison on the 116 patches with off-stamp neighbours gives a median increase of 0.121 σ [0.007, 0.197] for full support relative to in-stamp sources. The interval uses 2,000 paired draws from the 33 occupied 128-pixel tiles. This compares two fitted scene models on the same photons.

## 2. Blind proposals with held prediction

Synthetic truth uses independent Gaussian CDF pixel integrals, a sky plane, masked pixels and native dithers. Discovery sees two visits. A third exposure confirms candidates by comparing nested flux and background fits. A fourth supplies the incident scene for prediction scoring after fluxes and source topology are frozen. Stars are matched one to one within 0.45 px. [Protocol](protocol.json)

| Injected separation | Confirmed companions / 32 | False sources | Relative companion flux RMSE among recoveries |
| --- | ---: | ---: | ---: |
| 0.95 px | 0 | 3 | — |
| 1.65 px | 2 | 2 | 26.2% |
| 2.60 px | 4 | 0 | 8.7% |

The recovered-only flux errors condition on two or four stars. Read them alongside the low completeness.

## 3. Calibrate false detections

Each calibration scene contributes the largest false-candidate confirmation gain. Take the largest finite-sample upper order statistic across 32 draws per family. The constant-star family set the threshold at Δχ² = 61.13. On 128 fresh null-window evaluations, one constant-star window produced one extra source. The other three families produced zero false detections in 32 windows each. A zero count in 32 still admits a 10.9% upper endpoint of the two-sided 95% exact binomial interval. The average across the four families is descriptive. The evaluation scenes are paired across families. [Null calibration and signed synthetic attempts](confirmation.json)

## 4. Locate the confirmation bottleneck

With fresh simulated seeds, discovery proposed a candidate within the companion matching radius in 9, 20 and 29 of 32 attempts at separations of 0.95, 1.65 and 2.60 px. Standard confirmation accepted 2, 0 and 0 companions. Allowing the brighter discovery source to move within ±0.5 pixel per axis under both confirmation hypotheses accepted 0, 0 and 0. Neither method recorded a false source in the 128 fresh null windows. The centroid optimizer rejected 4 of 128 calibration scenes and 4 of 224 evaluation scenes. The calibration thresholds were both 135.36. The largest gain from any forced injection at the two true positions was 84.21, so none passed that threshold.

Replaying the calibration maximum found a constant star split into two proposals each within 0.43 px of the injected star. Their fitted discovery fluxes were 610.79 and 612.09. Only one can match the real star, and the second supplied the 135.36 false gain. Both candidates act as approximations to the same primary. This failure persists when the secondary test refines the brighter proposal alone because the brighter member of the split retains the original fixed-catalogue confirmation test. [Centroid protocol](centroid_protocol.json) · [All proposal and confirmation outcomes](centroid.json)

## 5. Compare the split against a recentered single star

The merge-aware confirmation fits its one-star control and one-star-plus-companion alternative inside the same centroid bounds. It starts from the proposed position with the best one-star discovery likelihood. The second source stays at its proposed discovery position. The strongest eligible companion competes with the recentered one-star profile. The original fixed confirmation uses the same proposals and fresh seeds. Each method gets its own threshold from the four calibration nulls. [Frozen comparison](merge_protocol.json)

| Separation | Fixed confirmations / 32 | Merge-aware confirmations / 32 | Merge-aware median held scene error |
| --- | ---: | ---: | ---: |
| 0.95 px | 0 | 0 | 4.72% |
| 1.65 px | 0 | 1 | 9.77% |
| 2.60 px | 0 | 11 | 12.52% |

The merge-aware rule lowered the threshold from 168.63 to 43.14. There was one false detection in 128 null windows, from the correlated family, versus zero for the original confirmation on this seed. At 2.60 px, companion flux RMSE was 7.20% among the 11 recoveries. The held relative incident-scene error at this separation went from 15.21% to 12.52%. Even with known positions, the exact-coordinate diagnostic cleared the merge-aware threshold in only 3, 12 and 17 of 32 cases. That places a limit on what better proposals alone can accomplish at this single-visit confirmation depth.

The recentering optimizer failed in 2 of 128 calibration windows and 10 of 224 evaluation windows. The frozen policy discards the whole merge-aware window after this failure, losing six true primaries in the constant and asymmetric nulls and four primaries in the injected cases. Preserve the single-source fit if a companion refit fails in a subsequent implementation. The result is a bounded two-source improvement with a loss of primary completeness, and its false-positive rate still needs a larger independent sample before adoption. [Full merge scores and attempted fits](merge.json)

## 6. Preserve a valid primary when refinement fails

Both arms see the same discovery proposals and perform the same confirmation fits. The strict control discards the window on any fit failure. The guarded fit keeps a rank-valid fixed-position primary when recentering fails, then lets each companion hypothesis succeed or fail independently. A failed final pair flux refit can fall back to the already tested single-source model. A candidate must still pass confirmation at positive flux. The null calibration explicitly covers both output paths. [Recovery protocol](recovery_protocol.json)

In 64 fresh scenes per case, the guarded fit restored all 15 primaries lost by the strict fit. It recovered all 192 primaries on the three single-star null families, versus 178 for the strict fit, and all 192 injected primaries, versus 191. The rescued windows had 11 discovery centroid failures, three confirmation centroid failures and one optional companion failure. Both fitted thresholds were Δχ² = 26.83. Companion recovery was unchanged at 0, 9 and 33 of 64 at 0.95, 1.65 and 2.60 px. The two fits produced the same six false detections in 64 correlated-background null windows, and none in the other three null families. The correlated-family exact 95% interval was 3.5–19.3%. This sample supports preserving the primary, with wide uncertainty on the correlated-null false-alarm rate. [Recovery scores and null calibration](recovery.json)

## 7. Wider training stamps on the 47 Tuc development cohort

The wide fit uses 31 × 31 pixels from each of the same two native visit-001 exposures. Fluxes are frozen for visit 002, with its sky plane fitted on the same disjoint annulus and its central pixels scored as before. The fit includes the previous narrow footprint's known source support and sources centered in the wider training windows. It completed on 151 of the original 153 stamps. Two training windows crossed a detector edge. [Wide-aperture protocol](wide_aperture_protocol.json)

On the same 151 stamps, the number with a nonpositive source flux fell from 71 in the narrow full-support fit to 3. On the 79 crowded stamps, widening the windows also reduced the full-support P90 core residual from 30.68σ to 21.02σ. The simpler narrow fit with in-stamp neighbours still performed better, with a median of 8.62σ and a P90 of 19.91σ, versus 9.60σ and 21.02σ for wide training. The paired median change relative to the in-stamp control was +0.871σ [0.528, 1.103] across crowded stamps. The saturation-masked comparison has 19 attempts and its interval includes zero. [Signed wide-aperture scores](wide_aperture.json)

An independently integrated Gaussian injection verifies that the wide fit can recover a known bright off-stamp neighbour and an independent detector plane, with the scored core withheld. The real ablation uses previously inspected patches and the same field-averaged PSF in each model. It establishes the limits of this wide-window estimator. The causes of the remaining science residuals are unresolved. [Injection test](../../../tests/test_psf_crowded_wide_aperture.py)

## Reproduction

The [initial](frozen.sha256), [centroid](centroid_frozen.sha256), [merge](merge_frozen.sha256), [recovery](recovery_frozen.sha256) and [wide-aperture](wide_aperture_frozen.sha256) checksums identify the runners and protocols. The JSON scorecards record the installed Torchsky subject. Run the real prediction modules with the three verified visit-001 and visit-002 FITS products and the confirmation modules with their locked simulated seeds. The archived JSON files retain the attempted stamps and scenes, including rejected and signed fits.
