# B278 flux attribution and guide-calibrated PSF and registration

This replay uses the original two 2015 B278 science patches, native pixel rows, count normalization, shared covariance and independent blend and diffuse injections. The runner rebuilds the injected counts before estimating any candidate response and records the resulting native sample and injected-array hashes. The archived joint and WIRCam-only flux throughputs and W2 RMS reproduce within \(10^{-8}\). W1 and V1 supply the joint scene fit, W1 supplies the WIRCam-only fit, and both predict the same held W2 pixels. The 2010 template remains sealed. [Frozen trial](../20261214_b278_shared_sky/README.md) · [Replay protocol](protocol.json)

## Flux attribution

Both the original and the injected scenes minimize the covariance-whitened residual with nonnegative coefficients for a single incident-sky dictionary and unconstrained per-training-exposure detector planes. For training injection \(d_t\), the paired fits give
\[
d_t=A_{t,\rm pair}\Delta f_{\rm pair}+A_{t,\rm diffuse}\Delta f_{\rm diffuse}
+A_{t,\rm atlas}\Delta f_{\rm atlas}+B_t\Delta b_t+\Delta r_t.
\]
The held prediction increment is \(A_h\Delta f + C_{ht}C_{tt}^{-1}\Delta r_t\). Project the training terms onto the known signal in the \(C_{tt}^{-1}\) metric, and project the held terms in the native Euclidean metric. The signed projections measure alignment with the injection. They may be negative and are not orthogonal variance fractions. The training projections sum to one by construction.

Forced coefficients measure assignment to the designated pair and diffuse components. Incident apertures integrate the whole recovered sky difference, including the other atoms. Use a fixed 0.8″ Gaussian weight centered on the blend, and a compensated difference of 0.85″ and 1.70″ Gaussian weights centered on the diffuse injection. The diffuse weight has zero integral and first moment on the tangent plane. Each result is normalized by the same aperture on independent incident truth. This allows a sky-level comparison without summing the total masses of nearby or off-patch atoms.

| Archived joint fit | Forced template throughput | Full incident aperture | Aligned training signal from other sky atoms | Aligned training signal from local planes |
| --- | ---: | ---: | ---: | ---: |
| South blend | 0.399 | 0.928 | 0.436 | −0.0001 |
| North diffuse | 0.000 | 0.759 | 0.614 | 0.045 |

- **South blend.** Neighboring atoms account for 0.433 of the incident blend aperture, and the diffuse template accounts for another 0.096. Freezing the other sky terms at their matched baseline values raises forced pair throughput from 0.399 to 0.820. Freezing only the detector planes gives 0.400. The conditional held residual contributes only 0.032 of the aligned W2 blend increment. The low held error was largely due to redistribution within the sky representation.
- **North diffuse.** Both fitted diffuse coefficients are at zero and the half-objective gradients at the bound are positive. Projecting out planes retains 0.988 of the whitened diffuse column norm. Projecting out planes and the other active sky atoms retains 0.479. The signed forced-template control recovers 0.940 of the injection increment, with fitted levels of −338 and −239 in incident flux units. This establishes the role of the positive boundary in this paired diagnostic. Freezing the planes alone leaves throughput zero. The conditional residual contributes 0.334 of the aligned held W2 diffuse increment. The incident aperture recovers part of the broad contrast while the fit assigns zero to the designated diffuse component.

The freeze controls use the known uninjected baseline, and the signed control relaxes physical nonnegativity for the forced template. They diagnose assignment in the replay. Estimating a standalone diffuse component from real science data still requires independent separation from neighbors and residual structure.

## Guide-calibrated native operator

The candidate uses \(m_e=b_e+g_e P_e K_e W'_e S\). The tangent-plane coordinates passed into the archived WCS receive an additive residual \([1,east,north]M_e\), with W1 fixing the reference. The centered native optical response is a two-component Gaussian mixture with fitted detector-axis core widths. Integrate both terms over square native pixels using Gaussian CDF differences. Keep the archived 7% wing fraction and broadening scale. The same sky atoms, normalized relative gains, local plane policy and fitted residual covariance are used throughout. Test PSF only, registration only and both changes.

Guide peaks are exterior to the central 74″ square. Fit nonnegative stellar flux, centroid and local plane on masked native stamps. Use the training stars' median fitted width on each frame. Select the affine over translation using leave-one-tile-out tests within the training tiles, then score the odd-parity held tiles. The PSF metric is median held stellar core RMS divided by that star's rim noise after refitting its centroid, flux and plane with the width fixed. Registration measures relative residuals on held reciprocal matches. It is conditional on bright, sufficiently isolated guides with usable stamps and matching support.

| Exposure | Held PSF guides | Measured core FWHM x, y | Held stellar core RMS/noise, old → new | Held matched position p90, old → new |
| --- | ---: | ---: | ---: | ---: |
| W1 | 312 | 0.594″, 0.664″ | 2.21 → 1.30 | Reference |
| W2 | 354 | 0.580″, 0.558″ | 2.70 → 1.44 | 0.456″ → 0.046″ on 251 pairs |
| V1 | 354 | 1.015″, 0.999″ | 2.38 → 2.04 | 0.552″ → 0.157″ on 70 pairs |
| V2 | 291 | 1.227″, 1.172″ | 4.97 → 1.87 | 0.647″ → 0.136″ on 40 pairs |

The measured cores and registration differ from the operators used to generate the archived injected pixels. The exact replay tests sensitivity to that mismatch. It isolates any improvement on real guide stars and real held image pixels from agreement with the archived injection operator. The normalized relative gains remain a conditional choice, and the cross-epoch guide alignment supplies no independent proper-motion or absolute flux calibration.

## Same-injection replay

RMS is measured on real held W2 pixels in normalized counts. Blend held errors use relative L2 and include the conditional residual. Throughputs use the incident sky before the optical response. The results show the archive and the combined PSF and registration candidate. The individual changes and V2 scores are in the raw score.

| Patch and fit | Real W2 RMS, old → new | Held blend error, old → new | Blend aperture, old → new | Diffuse aperture, old → new | Forced diffuse, old → new |
| --- | ---: | ---: | ---: | ---: | ---: |
| South WIRCam | 3.212 → 2.397 | 0.070 → 0.185 | 0.933 → 0.870 | 0.980 → 1.094 | 1.005 → 0.930 |
| South two cameras | 3.739 → 2.636 | 0.047 → 0.273 | 0.928 → 0.829 | 0.907 → 0.745 | 0.846 → 0.628 |
| North WIRCam | 3.577 → 3.706 | 0.050 → 0.199 | 0.867 → 0.899 | 1.078 → 0.771 | 0.000 → 0.944 |
| North two cameras | 4.169 → 2.459 | 0.263 → 0.318 | 0.696 → 0.601 | 0.759 → 0.917 | 0.000 → 0.000 |

The guide-calibrated two-camera model lowers real W2 RMS on both placements. The WIRCam-only fit remains better on the south placement. Against the fixed blend injections, the new two-camera response worsens held errors on both placements and reduces the incident aperture throughputs. On the north placement, the broad diffuse contrast moves closer to truth in the two-camera incident sky while the diffuse coefficient remains at its bound. Even with the other sky and planes frozen, that coefficient remains zero in the calibrated joint fit. Releasing its sign recovers 0.959 of the increment from two negative fitted levels. Better PSF and registration help real prediction here. Evidence for improved two-camera photometry would require an independent injection cohort that varies optical response, color and epoch behavior.

## Reproduction

Run from the harness with the installed subject and the same verified 2015 inputs. The runner verifies the previous science and geometry receipt before fitting. [Numerical score](scores.json) · [Frozen hashes](frozen.sha256)

```sh
card=benchmarks/scorecards/20261214_b278_flux_recovery
pixi run -e test -- python -m benchmarks.bench_b278_flux_recovery \
  --protocol "$card/protocol.json" --json-out /tmp/b278-flux-recovery.json
pixi run -e test -- python -m pytest -q \
  tests/test_b278_exterior_calibration.py tests/test_b278_flux_recovery.py
```
