# B278 dither phase, residual covariance and native information

This development audit uses WIRCam detector 54 from exposures 1801935 and 1801936 and VIRCAM detector 8 from the verified 2015 pawprints .791 and .794. The two camera nights are 125.438 days apart. Each same-camera pair is separated by about 30 seconds. The sky origin is the geometric center of the verified .794 cutout at ICRS (271.405373°, −30.663170°). A fixed 44″ square provides the phase and covariance samples. The central 10″ square supplies 3,846 live native rows for the rank calculation. A sample is common if its sky position maps to a live native pixel in all four frames. [Input and fiducial protocol](protocol.json) · [Detector overlap and confidence provenance](../20261214_cross_instrument_b278_repeat/README.md)

## Dither phase

We express the shift of the same sky ray on the two detector grids as \(p=\operatorname{wrap}_{[-1/2,1/2)}(u_2-u_1)\). We evaluate it at first-exposure integer pixel centers and independently at provisional reciprocal peak centroids. The guide translations are measured on alternate exterior tiles outside the common patch plus a 15″ guard, with the other tiles used for audit. VIRCAM .794 is aligned to .791 using the same-camera exterior peaks. The direct WIRCam-to-.794 guide is retained as a control. The first-harmonic SVD removes a constant displacement independently in each exposure.

| Same-camera pair | WCS plus guides phase (x, y) in pixels | Provisional sources | Source phase resultant lengths (x, y) | P90 source positional residual in pixels |
| --- | ---: | ---: | ---: | ---: |
| WIRCam 1801935 → 1801936 | (−0.163, −0.138) | 23 | (0.88, 0.81) | 0.32 |
| VIRCAM .791 → .794 | (−0.398, −0.381) | 24 | (0.12, 0.28) | 0.39 |

One denotes perfect phase concentration. The two VIRCAM guide routes move the WCS phase estimate by about 0.38 pixel in each axis. The direct same-camera route lowered the exterior held position P90 to 0.17–0.20″. The on-patch VIRCAM centroids still give a weakly concentrated phase difference. Both axes have within-exposure first-harmonic support among the provisional stars. This is evidence of sampled phases. Calibrated subpixel registration and phase-dependent PSF recovery need an independent validation. [Per-fold guides, phase distributions and singular values](scores.json)

## Native background

We mask the union of peaks projected from all four images, using both four- and six-native-pixel exclusion radii. Fit a Huber plane on remaining common live pixels and form residuals \(r_e(i)\). For native detector lag \(h\), estimate \(C_e(h)=\sum_{i\in B_h}r_e(i)r_e(i+h)/|B_h|\), where both pixels must survive the mask. The table uses the six-pixel mask. RMS is \(\sqrt{C_e(0)}\) in that image's stored count units after the recorded pedestal or plane removal. The score includes pair counts and all detector lags from −4 to +4 on each axis.

| Native frame | Blank pixels | RMS | \(C_e(1,0)/C_e(0)\) | \(C_e(0,1)/C_e(0)\) |
| --- | ---: | ---: | ---: | ---: |
| WIRCam 1801935 | 14,719 | 592.5 | 0.775 | 0.735 |
| WIRCam 1801936 | 14,597 | 609.6 | 0.774 | 0.716 |
| VIRCAM .791 | 10,776 | 345.2 | 0.855 | 0.784 |
| VIRCAM .794 | 10,873 | 407.1 | 0.843 | 0.796 |

Nearest live blank pixels at the same sky positions had Pearson correlations **0.933** for the WIRCam repeat, **0.984** for the VIRCAM repeat and **0.821** across the first frame of each camera. Four 6″ shifted controls per pair gave 0.12–0.32. Products were paired by sky position without interpolating their pixel values. These are descriptive correlations with spatially dependent pairs. The strong common component is consistent with unresolved sky light or source wings surviving the mask. Shared reduction structure may also contribute. These measurements characterize residual backgrounds. An independent detector-noise or cross-exposure likelihood has yet to be established. [Covariance grids, pair counts and shifted controls](scores.json)

## What the observation operator can identify

On a fixed reference tangent plane, the local mean is \(m_e=b_e+g_e P_e K_e W_e S\). The WCS \(W_e\) maps source centers to each native grid after the exterior-guide shift. \(K_e\) is a centered two-Gaussian optical mixture, \(P_e\) integrates it over each live native pixel, \(g_e\) is a conditional response scale, and \(b_e\) is a native plane. The shared incident sky in this design probe has a 0.58″ unequal pair, two other point sources and a smooth Gaussian excess. The weights and source locations are specified in the protocol. The fiducial seeing, count scale, colour and motion are assumptions for evaluating the derivatives. The observations supply the native coordinates, support, and residual covariance. No sky coefficients were fit to patch counts.

In float64, build the step-scaled Jacobian \(J=C^{-1/2}\partial m/\partial\theta=[S_J,N_J]\) and evaluate the SVD of \((I-U_NU_N^T)S_J\). The retained left singular vectors of the nuisance block define \(U_N\). An unprojected tolerance of \(\epsilon_{64}\max(m,n)\sigma_{\max}(S_J)\) sets numerical rank. The two metrics are the diagonal zero-lag covariance and the native lag covariance with a separable Bartlett taper. The taper was positive definite on all four rank windows without additional diagonal shrinkage. Both metrics are block diagonal between exposures and are used for sensitivity only. Full spectra, null vectors, unit steps, and conditional standard errors are in the score.

The five chosen contrasts have local rank five with free planes, relative exposure translations, optical widths and wing fractions. Adding independent source-by-source colour and angular displacement in VIRCAM preserves the WIRCam-reference rank. **Every reported standard error then equals the WIRCam-only value to numerical precision.** With unrestricted changes between camera epochs, the second camera adds no information about these tied WIRCam-epoch contrasts. With a static sky and tied relative band response, the second camera does contribute conditional information.

| Four-frame tapered metric | Pair total | Log flux ratio | Separation E, N | Relative diffuse template amplitude |
| --- | ---: | ---: | ---: | ---: |
| Fixed optical/geometric response | 5.1% | 0.238 | 63, 62 mas | 34.8% |
| Free translation, width and wings | 32.7% | 0.246 | 64, 63 mas | 39.9% |
| Also free per-source colour and angular changes | 47.7% | 0.329 | 87, 82 mas | 57.9% |

Use these local Jacobian sensitivity scales to compare the prescribed probe across modeling choices. For example, the free-optics diffuse scale changes from 13.0% with diagonal variance to 39.9% with tapered residual covariance. Both probes assume independent exposures when computing these scales. Measurement uncertainties need a validated joint likelihood.

Five structural controls return rank zero on the actual whitened rows in their declared limits. These are registration when a translated optical centroid is also free, relative camera gain with free source colours, relative registration with common motion at two epochs, sky level and gradients with free detector planes under the local affine model, and common intrinsic blur with free optical blur. In the separate finite common-kernel control, exchanging optical and celestial halo fractions of 0.1 and 0.3 leaves the entire prediction unchanged to floating-point precision. Actual camera-specific spectral responses and wing calibrators would be needed to break that ambiguity on this field. [Numerical rank and null controls](scores.json)

**Fit decision.** Proceed with development injections and same-night repeat controls on this patch. A quantitative two-camera shared-sky fit needs a better local guide and PSF model and a likelihood that accounts for the repeated residual structure. Inter-camera photometry and motion also need independent passbands, source colours and motion anchors. The 2010 template remains sealed.

## Reproduction

From the harness, use Pixi with an installed Torchsky subject and the verified staged products. Provide a fresh output path. The static score can be compared after dropping `elapsed_seconds`. [Previous WIRCam product manifest](../../../campaigns/continuous_sky/protocol/in/psf_wircam_bulge_20261213.json) · [Frozen hashes](frozen.sha256)

```sh
card=benchmarks/scorecards/20261214_b278_native_information
pixi run -e test -- python -m benchmarks.audit_b278_native_information \
  --protocol "$card/protocol.json" --json-out /tmp/b278-native-information.json
pixi run -e test -- python -m pytest -q tests/test_b278_native_information.py \
  tests/test_b278_native_covariance.py tests/test_b278_profile_rank.py
```
