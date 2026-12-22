# Shared-sky residual covariance and incident-sky fits on B278

The development test uses WIRCam 1801935/1801936 and VIRCAM .791/.794 in the previously verified 2015 overlap. It reserves four spatial tiles for covariance calibration, three disjoint tiles for covariance checks, and two other tiles for scene tests. Four corner tiles determine the native exposure levels, robust scales and covariance parameters. The tests preserve the archive and confidence masks. For the background checks, the provisional peak exclusion uses only W1 and V1. The exterior guide translations from the previous audit stay fixed. W2 and V2 scene counts are used for scoring. This is inspected development data. The 2010 template remains sealed. [Protocol](protocol.json) · [Prior geometry and phase audit](../20261214_b278_native_information/README.md)

## Covariance and held-repeat formulation

The data are native counts after subtracting an exposure-specific Huber plane and dividing by that exposure's calibration-tile MAD scale. For sky position \(r\), camera \(c\) and exposure \(e\), the mean-zero residual model is

\[
 R_e(r) = a_c G(r) + G_c(r) + \epsilon_e,
\]

where \(G\) is a spatial Gaussian process shared between cameras, \(G_c\) is a second Gaussian process shared only between repeats of one camera, and \(\epsilon_e\) is independent white variance on distinct native observations. Both spatial kernels are Gaussian in tangent-plane arcseconds, with independently fitted amplitudes and lengths. Set the WIRCam loading on the common process to one. These components describe effective residual structure after the native products and masks. Their values cannot assign variance to a physical sky component, photon noise or a detector mechanism.

Fit the covariance by Gaussian marginal likelihood on 352 native calibration rows. The comparison holds the marginal variance fixed for the diagonal and per-exposure controls and separately refits a camera-only shared covariance with the between-camera term removed. A follow-up scalar variance calibration uses leave-one-corner-out refits and the mean squared held whitened residual. It leaves all conditional means unchanged. The three evaluation tiles are excluded from these fits.

For training samples \(t\) and held samples \(h\), score the Gaussian conditional with mean correction \(C_{ht}C_{tt}^{-1}R_t\) and covariance \(C_{hh}-C_{ht}C_{tt}^{-1}C_{th}\). The W2-only and V2-only checks each use the same-camera first exposure. The joint check conditions both held repeats on W1 and V1. We also score W2 on identical pixels with and without V1.

At each held tile, the texture injection uses 64 independent draws of a Matérn-3/2 angular covariance with length 0.47″ and variance 0.60 at WIRCam, loading 0.80 at VIRCAM, and independent variance 0.24. It uses the actual native sample locations. Paired subtraction of predictions for the injected and original backgrounds gives the same result as conditioning on the perturbations directly because the fitted interpolant is linear and its covariance is frozen. The truth oracle uses the generating covariance under the same sampling geometry. Marginal coverage is reported by independent draws, with Monte Carlo standard errors that account for correlation between pixels within a draw.

## One incident sky through a composite native operator

For each exposure, the fitted mean is \(m_e=b_e+g_e P_e K_e W_e S\). The archive WCS plus the frozen guide translation maps the incident atoms into the exposure. A centered two-Gaussian optical PSF is integrated over square native pixels. The response gain is fixed to one in normalized count units, across both cameras, for the shared-scene test. This is a prescribed injected response and a conditional real-data assumption. Held exposure levels come from the calibration corners. Training planes may make additional local adjustments.

The fit profiles unconstrained training planes in covariance-whitened coordinates and solves for one vector of nonnegative sky amplitudes. The sky basis is a fixed grid of compact Gaussian atoms plus forced blend and diffuse templates. All arms see the same dictionary and native masks. The independent optical injection uses a different, anisotropic two-Gaussian PSF and Gauss–Hermite integration of a tilted diffuse Gaussian through the exact native WCS. The 0.62″ blend has an incident secondary-to-primary flux ratio of 0.34. Each baseline and each injected copy is fit independently at fixed covariance. The reported incident increment is the paired difference of linear coefficients. The held prediction has separate scores for the recovered incident sky and for the incident sky plus the conditional residual mean.

The controls use WIRCam alone on the W2 target, both cameras with diagonal or per-exposure covariance, and separate camera skies with the same full covariance. The forced blend coordinates and the two epoch groups are fixed. This experiment measures photometric response and diffuse-template attenuation in two real backgrounds. The residual Schur complement is scored with the fitted scene held fixed. Coverage of real-source measurements will require propagating fit and calibration uncertainty. Blind completeness and astrometry require their own endpoints.

## Measured results

The real background checks use 44 held pixels per tile, divided equally between W2 and V2. RMS is in normalized counts. The log predictive density is in nats per held pixel, with higher values indicating better predictions. The raw JSON also reports same-camera, jointly conditioned W2, marginal, and fully separate covariance scores.

| Held tile east offset | Conditional RMS, diagonal → shared | LPD, diagonal | LPD, shared | LPD, shared with calibrated variance | Real nominal 95% fraction, calibrated |
| --- | ---: | ---: | ---: | ---: | ---: |
| −14″ | 2.239 → 1.916 | −2.517 | −2.726 | −1.964 | 91% |
| 0″ | 2.318 → 1.049 | −3.184 | −1.397 | −1.220 | 93% |
| +14″ | 0.921 → 0.837 | −1.238 | −0.905 | −1.021 | 98% |

The same-camera-only refit gave LPDs of −2.872, −1.529 and −0.950. The unscaled shared model improved on that refit at all three tiles. Its nominal texture-injection coverage was 84.8–87.2%. The variance multiplier learned from the corners was 1.93, bringing texture coverage to 93.3–94.9% with Monte Carlo standard errors of about 0.4–0.5 percentage points. The generating-covariance oracle covered 94.4–95.8%. The shared predictor reduced texture RMS by 4–11% over diagonal covariance. The calibration-corner squared whitened errors ranged from 0.57 to 4.68, so the global multiplier is a useful local correction with substantial spatial variation still present.

The science comparison scores the same W2 pixels under the different incident-sky fits. A lower blend increment error in this table includes recovery by the conditional residual process. Blend flux and diffuse throughput use only the incident-sky coefficients.

| Science tile | Fitted sky with shared covariance | Real W2 RMS | Injected W2 blend increment relative L2 | Forced incident blend flux bias | Diffuse template throughput |
| --- | --- | ---: | ---: | ---: | ---: |
| South | WIRCam only | 3.212 | 0.070 | −47% | 1.005 |
| South | Both cameras, shared sky | 3.739 | 0.047 | −60% | 0.846 |
| South | Both cameras, separate skies | 3.277 | 0.067 | −47% | 0.967 |
| North | WIRCam only | 3.577 | 0.050 | −19% | 0.000 |
| North | Both cameras, shared sky | 4.169 | 0.263 | −22% | 0.000 |
| North | Both cameras, separate skies | 3.529 | 0.034 | −20% | 0.000 |

The common sky worsened real W2 RMS on both placements versus WIRCam alone. On the south placement its held blend increment was close to truth despite losing 60% of the incident forced blend flux. All five arms returned zero paired diffuse-template amplitude on the north placement. These are separate fit and prediction failures to keep in the development harness. The injected truth changed by at most 0.00011 normalized counts per pixel between Gauss–Hermite orders 40 and 56.

Use the scaled shared covariance as a development background comparator. The two-camera incident-sky test supplies conditional predictions but fails to establish a gain over WIRCam alone on these placements. A fit with transferable cross-camera photometry needs independent response and source-colour calibration. Assessing real astrometry also needs local ePSF and epoch standards. The faint diffuse fit needs a contrast that can be separated from the learned residual process on independent injection placements.

## Reproduction

From the harness, use the same installed subject and native products cited by the previous input receipt. The frozen score can be replayed after discarding elapsed time. [Score JSON](scores.json) · [Frozen hashes](frozen.sha256)

```sh
card=benchmarks/scorecards/20261214_b278_shared_sky
pixi run -e test -- python -m benchmarks.bench_b278_shared_sky \
  --protocol "$card/protocol.json" --json-out /tmp/b278-shared-sky.json
pixi run -e test -- python -m pytest -q \
  tests/test_b278_shared_residual.py tests/test_b278_joint_scene.py
```
