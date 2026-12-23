# Science injections on real shared-sky development images

This bounded harness experiment uses two supported patches each in the existing 47 Tuc and M92 NIRCam F277W cohorts. The patch indices are drawn from the existing native mask support using the declared seed offset. Real images and masks are paired between injected and uninjected copies. The training exposures fit the sky and local pedestals. The held exposures score the predicted increment. This stage uses the already inspected NIRCam development data.

## Forward formulation

For true injected sky $S_*$, add $A_e^{\mathrm{inj}}S_*$ to both the training and held native observations in a development copy. The injection map uses the exact FITS WCS and the midpoint of the staged and joint residual geometric corrections. Its throughput is the geometric mean of their gains. The optical response is an independent, normalized Gaussian mixture in detector coordinates, including analytic box integrals using the Gaussian CDF. Integrate the intrinsic elliptical sources by Gauss–Hermite in reference-plane coordinates. Use order 96 for the adopted injections and compare it to order 72 per retained pixel. Keep each visit's mask and fractional optical flux losses. Flux amplitudes are set using the median original training ERR for the patch, before scoring held pixels.

The protocol injects the following scenes independently.

- A compact unequal pair separated by approximately 2.21 reference pixels, with secondary-to-primary intrinsic flux ratio 0.34.
- The identical incident pair with a larger and wider optical wing component. The true incident difference between the two pair injections is zero.
- A tilted extended Gaussian representing diffuse light.

All injections are deterministic additive signals on real noisy data, with original variances held fixed. The science-patch pedestal and sky are refit. The off-patch stellar calibration is fixed separately for the staged and jointly calibrated arms. The experiment isolates scene and local-background response under PSF mismatch, with the physical forward operator applied once per exposure. It does not measure the effect of putting injected sources into calibration-star training.

The sky fits use the existing adaptive Gaussian and Fourier-feature neural models and a positive 19 × 19 pixel-basis control with bilinear interpolation. Both calibration arms receive the identical injected observations, supports, and optimizer settings per representation. The same random initialization serves the paired neural fits. Fit at 112² sky nodes, score held predictions at 168², and rerender the fitted fields at 216² to measure numerical sensitivity.

## Science measurements

Define the recovered increment $\Delta\widehat S=\widehat S_{\mathrm{inj}}-\widehat S_{\mathrm{real}}$. Form native increment residuals on held visits using each arm's operator and subtract the independently rendered injected counts. Report signed standardized mean, RMS, and relative weighted L2 error.

Known pair locations define fixed, disjoint Gaussian-weighted windows for **forced** aperture measurements. Compute combined flux bias, window flux ratio bias, and the error in the separation between the two signed first moments relative to the same windows on truth. Convert the separation-vector error to east and north angles through the reference WCS. Both component windows need positive differential flux to report a ratio or separation. These observables characterize paired forced apertures for a crowded scene.

The diffuse contrast uses a difference of smooth apertures projected orthogonally to constant and linear sky modes. Diffuse throughput is the reconstructed forced contrast divided by its input truth. The pair-only leakage subtracts the true stellar contribution to the same diffuse contrast before normalization. The wing leakage uses the difference of the recovered broad-wing and ordinary pair skies, which have identical true incident light.

A separate staged-operator pixel-basis run compares profiled pedestals with pedestals estimated on the original images and fixed through both refits. Freezing the pedestal changed the recovered diffuse contrast as follows. The injected contrast is 1.0 in each patch.

| Field and reference center | Profiled pedestal | Frozen pedestal |
| --- | ---: | ---: |
| 47 Tuc (1024, 896) | 0.880 | 1.085 |
| 47 Tuc (1152, 896) | 1.193 | 1.093 |
| M92 (1024, 1152) | 1.385 | 1.435 |
| M92 (1536, 512) | 0.846 | 1.075 |

Freezing the pedestal brought throughput closer to unity on three patches. The large excess in the other M92 patch persisted. [47 Tuc pedestal replay](47tuc_pedestal_check.json) · [M92 pedestal replay](m92_pedestal_check.json)

All scores are descriptive over four development patches. The visit and pixel dependence, source shot noise, blind discovery, neighbor-label assignment, uncertainty coverage, and matched DOLPHOT runs need their own designs. The previous M92 DOLPHOT fit provides a reproducible setup with its own inputs and endpoint. [DOLPHOT reference setup](../20261203_m92_dolphot_canfar/source-identities.json)

## Results

The paired scores use 800 live held native pixels across the four patches, reused across scenarios and arms. Each cell shows staged and joint results in that order. Held error is the median relative weighted L2 of the injected increment across patches, visits and scenes. The two diffuse metrics are medians across the two patches in each field. Their targets are 1 for throughput and 0 for wing leakage.

| Field | Shared sky | Held relative L2, staged → joint | Diffuse throughput, staged → joint | Absolute wing leakage, staged → joint |
| --- | --- | ---: | ---: | ---: |
| 47 Tuc | Adaptive Gaussians | 0.226 → 0.226 | 0.608 → 1.131 | 0.037 → 0.051 |
| 47 Tuc | Neural field | 0.751 → 0.773 | 0.083 → 0.512 | 0.572 → 0.377 |
| 47 Tuc | Pixel basis | 0.431 → 0.426 | 1.036 → 1.027 | 0.106 → 0.066 |
| M92 | Adaptive Gaussians | 0.441 → 0.376 | 1.300 → 1.262 | 0.438 → 0.792 |
| M92 | Neural field | 0.840 → 0.713 | 1.989 → 2.198 | 0.613 → 3.184 |
| M92 | Pixel basis | 1.006 → 0.852 | 1.116 → 1.123 | 0.137 → 0.071 |

- Adaptive Gaussians had the lowest median held native error in both fields under both calibrations. The pixel basis had median diffuse throughput closest to unity in all four field–calibration combinations. Across its individual patches, throughput still ranged from 0.737 to 1.509.
- In the ordinary pair scenario, adaptive-Gaussian median absolute combined-flux error ranged from 8.9% to 17.0% across the four field–calibration combinations. Median separation-vector error ranged from 12.6 to 30.6 mas. For M92, joint fitting reduced adaptive-Gaussian held pixel error from 0.441 to 0.376, while median flux-ratio error rose from 32% to 48% and absolute wing leakage rose from 44% to 79% of the injected diffuse contrast.
- The broadened-wing neural fit in 47 Tuc had a nonpositive differential component window in one patch under each calibration. Ratio and separation are undefined in those two fits. The staged M92 pixel basis had a positive secondary window with only 0.28% of its true differential flux in one ordinary-pair fit. Dividing the signed first moment by that flux yielded an 11.5 arcsec separation error. The scorecard retains that case and the nonpositive-window failures.
- The 72-to-96 truth-integral difference was at most 0.00061 times a native pixel ERR. For the 168²-to-216² held rerender, the worst held-visit RMS change was 0.00028 ERR for adaptive Gaussians, 0.0090 ERR for the pixel basis and 0.69 ERR for the neural field. That grid check changes the evaluation grid of the fitted sky. Neural quadrature at training resolution and optimizer convergence remain open.

Each patch took 7.5–8.4 minutes on the local CPU with the field jobs running concurrently. The raw files include training objectives, times, parameter counts and per-visit native scores. [47 Tuc raw scores](47tuc_scores.json) · [M92 raw scores](m92_scores.json) · [Rollup with failures](injection_summary.json)

## Reproduction

Use the same installed Torchsky subject and verified native visits from the prior real-image work. Set `field` to `47tuc` or `m92` and `inputs` to the corresponding FITS input directory. Use unique output paths.

```sh
prior=benchmarks/scorecards/20261214_shared_sky_native_operator
joint=benchmarks/scorecards/20261214_shared_sky_joint_operator
card=benchmarks/scorecards/20261214_shared_sky_injections
out=/tmp

pixi run -e test -- python -m benchmarks.bench_shared_sky_injections \
  --primary "$prior/${field}_scores.json" --joint "$joint/${field}_joint_stars.json" \
  --input-dir "$inputs" --protocol "$card/protocol.json" --json-out "$out/${field}_scores.json"
pixi run -e test -- python -m benchmarks.audit_shared_sky_injection_background \
  --primary "$prior/${field}_scores.json" --joint "$joint/${field}_joint_stars.json" \
  --input-dir "$inputs" --protocol "$card/protocol.json" --json-out "$out/${field}_pedestal_check.json"
pixi run -e test -- python -m benchmarks.summarize_shared_sky_injections \
  --root "$out" --json-out "$out/injection_summary.json"
pixi run -e test -- pytest -q tests/test_shared_sky_injection_truth.py
```

The rollup checks that the pedestal replay reproduces the corresponding profiled pixel-basis score. [Protocol](protocol.json) · [Source and input hashes](frozen.sha256)
