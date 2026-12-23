# B278 flexible PSF and joint registration replay

This development experiment replays the four disjoint B278 placements and all eight PSF, colour and epoch combinations from the previous factorial. The runner checks the hashes of the native rows and injected arrays for every combination. Both cameras supply W1 and V1 for the two-camera scene fit. W1 supplies the WIRCam comparator. Both predict the same held W2 pixels. The frozen native covariance, masks, colour and epoch prescriptions, and incident-sky dictionary carry over. The 2010 template remains sealed. [Previous factorial and injected truth](../20261215_b278_injection_stress/README.md) · [Replay protocol](protocol.json)

## Joint calibration on native guide stamps

Each shared guide \(j\) has one adjustable position offset \(s_j\) in tangent-plane arcseconds. On exposure \(e\), its displacement around the frozen prediction is \(J_{ej}(s_j+t_e)\), where \(J_{ej}\) is the local Jacobian of the frozen, affine-corrected WCS. Fix \(t_{\rm W1}=0\) to set the registration reference. Fit one residual translation for each other exposure. This retains the previously calibrated affine terms while testing the smallest additional relative registration model.

Each exposure has a centered two-Gaussian PSF. Fit x and y widths of the core, x and y widths of the broad component, and the broad-component flux fraction. The positive broad-component excess widths are added in quadrature to the core widths. The two centered components have unit total integral before masking. Square pixels are integrated with the Gaussian CDF. Guide-specific stellar flux and a local count plane are profiled over live stamp pixels. Width and wing-mass penalties are weakly centered on the frozen guide response. The joint objective over all training stamps estimates the PSF properties, shared guide offsets, and residual relative translations together.

The 12 training guides and 12 held guides occupy separate exterior spatial tiles. Each has one matched stamp in all four exposures. Both camera arms start from the common matched guide roster. The WIRCam-only calibration uses W1 and W2 guide counts. On held guides, estimate the reference position from W1 alone, project it into each other exposure, and profile only the flux and count plane there. Compare centered stellar core residuals and centroid position residuals to the frozen calibration. These guide metrics apply to selected bright, isolated stars from the previously inspected field. They do not measure absolute astrometry or the distribution of offsets across all stars.

A fitted PSF can only learn the response present in its calibration stamps. Run two versions of the guide calibration.

- **Real exterior guides.** Fit the recorded exterior stars. In the frozen factorial, the perturbed optical response applies to the added science source. The exterior real stars retain their measured response. This comparison tests transfer under that mismatch.
- **Matched synthetic exterior guides.** On the same training and held guide geometry, simulate independent bright guides with the nominal or perturbed optical truth from the factorial, shared small position offsets, a local plane and independent standard normal noise. A Gauss–Legendre pixel integral supplies the guide truth. The frozen target response has zero extra registration relative to the archived map. Fit both optics and registration from the simulated training stamps, without using those truth parameters as estimates. This tests recovery with a calibration data set that carries the imposed optical perturbation. It uses a PSF family that can reproduce the generating mixture and a simpler guide noise model than the real stamps.

## One shared incident sky

Compose the fitted tangent translation with the frozen affine WCS, then render the same incident field into each exposure. The per-exposure optical response is the fitted PSF. Integrate it over native square pixels and apply the exposure response. The forced sources can use their supplied inter-camera colours and epoch shifts. Their reference-epoch and reference-band coefficients are shared by the cameras. The other sky atoms retain the static response, and the same covariance-whitened scene fit profiles local detector planes. The original and injected science images receive separate fits. The reported incident response is their paired difference. The primary scores are forced blend total and the compensated diffuse aperture, with W2 native increment metrics and incident blend aperture saved alongside.

## Reproduction

From the harness, use the same installed subject and verified 2015 native inputs. [Frozen score](scores.json) · [Source and score hashes](frozen.sha256)

```sh
card=benchmarks/scorecards/20261215_b278_flexible_operator
pixi run -e test -- python -m benchmarks.bench_b278_flexible_operator \
  --protocol "$card/protocol.json" --json-out /tmp/b278-flexible-operator.json
pixi run -e test -- python -m pytest -q tests/test_b278_flexible_operator.py \
  tests/test_b278_flexible_fit.py tests/test_b278_flexible_guides.py
```
