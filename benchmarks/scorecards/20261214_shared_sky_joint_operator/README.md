# Full fine-grid shared-sky replay and joint native calibration

## Experiments

Replay all 18 supported 47 Tuc patches and all 16 supported M92 patches from the [staged comparison](../20261214_shared_sky_native_operator/README.md). Keep the previously selected operator, identical native masks, visits, source-model budgets, pedestal treatment and per-patch seeds. Refit both the adaptive 18-Gaussian sky and the nonnegative Fourier-feature neural sky at 144² integration nodes. Score the original held native pixels at 216² nodes. Pool the squared residuals divided by pipeline ERR variance, take their square root, and resample whole paired patches for the interval.

Fit the exposure response separately in a deliberately different experiment. Its prediction for a calibration star $s$ at position $u_s$ with integrated flux $f_s$ is

$$
m_{esp} = ell_{es}(p) + g_e f_s\,
K_{ep}\bigl(T_e(W_e u_s);M_e\bigr),\qquad
T_e(v)=v+a_e+B_e(v-v_0).
$$

$W_e$ maps the reference coordinates to the detector. $T_e$ is the residual registration, $M_e$ contains the PSF spline masses, $K_{ep}$ integrates the centered PSF over the native detector pixel, and $g_e$ is relative throughput. A per-stamp plane $\ell_{es}$ describes the additive background. PSF, registration, and throughput enter the same pixel operator during fitting and prediction.

The staged operator initializes all exposure parameters. Its selected affine or translation family is retained per field. The joint likelihood optimizes target PSF masses, translations, allowed affine terms, and throughput together with one position and flux per calibration star shared among all its observed exposures. The reference exposure fixes the astrometric and relative-flux gauges. A softmax of the perturbed staged log masses enforces positivity and unit mass. The model removes the continuous PSF photocentre before pixel integration, which fixes the translation ambiguity between the PSF and registration. Candidate science predictions apply the final operator with the original FITS WCS. The optimizer uses local WCS Jacobians over source shifts of at most 0.35 reference pixels per axis.

The weighted per-stamp residual $r_{es}$ is projected orthogonally to the weighted background plane by QR. Pixel inverse variances are normalized by the stamp's weighted signal power. The fit minimizes

$$
\operatorname{mean}_{es}\,2c^2\left(\sqrt{1+\lVert r_{es}\rVert^2/c^2}-1\right)
+ \lambda_M\operatorname{mean}_e\lVert\sqrt{M_e}-\sqrt{M_{e,0}}\rVert^2
+ \lambda_T\operatorname{mean}_e\lVert\Delta T_e\rVert^2 .
$$

Here $c=0.20$, $\lambda_M=0.025$, and $\lambda_T=0.001$. Geometry regularization acts on the bounded translation and affine displacement coefficients in pixel units. The robust loss is monotone in the stamp's squared norm, so least-squares plane profiling remains exact. The sampled WCS linearization error at the four allowed corner offsets reached $5.8\times10^{-7}$ pixel. [Fixed likelihood settings](joint_settings.json)

### Independence and audit

Keep the original off-patch roles and convergence cohort. Joint refinement uses the stage's **registration-role stars** and their reference stamps, with 201 unique sources in 47 Tuc and 287 in M92. The frozen PSFs learned on the original template roles supply the warm start. Audit star positions and fluxes come from the reference exposure alone. The target stamp annulus fits its own background plane and the masked core measures joint prediction error. Baseline audit scores are reproduced from the original scorecard on identical stars. Spatial intervals resample 128-reference-pixel tiles.

The positional diagnostic uses a fixed, independently fit single-star centroid with the staged target PSF. It is a relative proxy and may favor the staged response. The main audit is direct pixel prediction. A separate science check refits both skies under the joint operator on four supported patches per field selected by a fixed seed without regard to prediction error. It pairs each result with the all-fine staged fit on identical pixels. The full 34-patch run evaluates the staged operator.

## Joint stellar validation

Both training objectives fell, by 1.22% on 47 Tuc and 0.20% on M92. The audit medians moved in the favorable direction on all three science holdout exposures, with spatial intervals spanning zero. Positional proxy tails moved in the opposite direction. This leaves the joint operator's advantage uncertain.

| Science holdout exposure | Audit stars | Median core error, staged → joint | Joint minus staged, paired 95% interval | Position proxy P90, staged → joint (px) |
| --- | ---: | ---: | ---: | ---: |
| 47 Tuc visit 002 | 93 | 0.1242 → 0.1224 | [−0.0112, +0.0032] | 0.149 → 0.153 |
| 47 Tuc visit 003 | 118 | 0.1167 → 0.1102 | [−0.0109, +0.0007] | 0.131 → 0.143 |
| M92 dither 00004 | 200 | 0.1045 → 0.1004 | [−0.0104, +0.0010] | 0.045 → 0.049 |

[Full 47 Tuc stellar audit](47tuc_joint_stars.json) · [Full M92 stellar audit](m92_joint_stars.json)

## All held science patches at the finer resolution

The replay covered all 34 supported patches and the same 6,936 held native pixels per arm. RMS is in units of the pipeline ERR.

| Field | Held patches | Held pixels | Background proxy | Gaussian atoms | Neural field | Neural change vs atoms, paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 47 Tuc | 18 | 4,766 | 6.58 | 2.93 | 3.20 | +9.4% [−14.2%, +40.4%] |
| M92 | 16 | 2,170 | 29.43 | 9.13 | 9.29 | +1.8% [−12.2%, +20.9%] |

The atom model's median patch-level change on rerendering from 144² to 216² nodes was 0.00012 ERR in 47 Tuc and 0.0032 ERR in M92. The neural field medians were 0.0022 and 0.363 ERR, respectively. One patch in each field still exceeded one ERR of neural rendering discrepancy, with maxima of 1.08 and 2.54 ERR. [47 Tuc full replay](47tuc_all_fine.json) · [M92 full replay](m92_all_fine.json)

## Joint operator in the matched science subset

Each cell pairs the staged and joint operators on the same four patches, training grid, held grid, masks and initialization seeds. The skies were refit under each operator.

| Field | Held pixels | Gaussian RMS, staged → joint | Neural RMS, staged → joint |
| --- | ---: | ---: | ---: |
| 47 Tuc | 1,058 | 4.10 → 3.79 | 2.33 → 2.18 |
| M92 | 535 | 8.23 → 8.15 | 8.18 → 8.34 |

Joint calibration lowered RMS for both representations on the selected 47 Tuc patches. The M92 effects went in different directions. These are descriptive paired effects on small samples. [47 Tuc rollup](47tuc_summary.json) · [M92 rollup](m92_summary.json)

## Reproduction

Use a non-editable Torchsky subject in the harness Pixi test environment and the same checksum-verified NIRCam FITS inputs as the [staged comparison](../20261214_shared_sky_native_operator/README.md). Set `field=47tuc` or `field=m92` and `inputs` to the corresponding directory of FITS files. Use fresh paths under `out`.

```sh
out=/tmp
prior=benchmarks/scorecards/20261214_shared_sky_native_operator
card=benchmarks/scorecards/20261214_shared_sky_joint_operator

pixi run -e test -- python -m benchmarks.refine_shared_sky_native_operator \
  --primary "$prior/${field}_scores.json" --input-dir "$inputs" \
  --fit-grid 144 --held-grid 216 --threshold-over-err -1 --max-patches 52 \
  --json-out "$out/${field}_all_fine.json"
pixi run -e test -- python -m benchmarks.bench_joint_stellar_native_operator \
  --primary "$prior/${field}_scores.json" --input-dir "$inputs" \
  --settings "$card/joint_settings.json" --json-out "$out/${field}_joint_stars.json"
pixi run -e test -- python -m benchmarks.check_joint_operator_scene \
  --primary "$prior/${field}_scores.json" --input-dir "$inputs" \
  --joint-stars "$out/${field}_joint_stars.json" --json-out "$out/${field}_joint_scene.json"
pixi run -e test -- python -m benchmarks.summarize_shared_sky_joint_operator \
  --primary "$prior/${field}_scores.json" --finer "$out/${field}_all_fine.json" \
  --joint-scene "$out/${field}_joint_scene.json" --json-out "$out/${field}_summary.json"
```

The score files record installed package fingerprints and input hashes. The rollup verifies exact primary patch coverage and matched native support. The tests verify the factored spline and both gradients against Torchsky's direct pixel integral, recover a synthetic joint translation, shape and throughput, and check weighted-plane profiling. [Source and protocol hashes](frozen.sha256)
