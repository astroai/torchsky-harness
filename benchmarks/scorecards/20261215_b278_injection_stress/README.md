# B278 held-out PSF, colour and epoch injection factorial

This experiment uses four disjoint 5.3″ square placements centered at east and north coordinates `(±7″, ±7″)` in the verified 2015 overlap. The pixel boxes are disjoint from the earlier science, covariance calibration and covariance evaluation patches. The field itself has been inspected. W1 and V1 train the two-camera fit, W1 trains the WIRCam comparator, and both predict the same held W2 native rows. V2 is a secondary held check for the two-camera fit. The masks, normalization, guide calibration and residual covariance are frozen from earlier runs. The 2010 template remains sealed. [Protocol](protocol.json) · [Calibrated operator and prior replay](../20261214_b278_flux_recovery/README.md)

## Formulation

Write the shared sky as nonnegative reference-epoch and reference-band amplitudes \(f_j\) on a dictionary of compact Gaussian atoms, two forced point sources and a diffuse template. Exposure \(e\) observes
\[
m_e = b_e + \sum_j f_j\,a_{ej}\,P_e K_e W'_e T(\delta_{ej})\phi_j .
\]
The displacement \(T\) acts on incident coordinates in tangent-plane arcseconds. The affine-corrected WCS \(W'_e\) maps those positions into the exposure. The centered two-component Gaussian PSF \(K_e\) and the square-pixel integral \(P_e\) map incident flux to native counts. \(a_{ej}\) is the relative response in normalized counts. Fit with the existing covariance-whitened nonnegative solver and one unconstrained plane per training exposure. Each injected image and its original counterpart receive independent fits. All components in a given fit share one amplitude vector across exposures.

In the static two-camera arm, all colour ratios are one and all epoch displacements are zero. The prescribed two-camera arm uses the injected colour and epoch laws for the three forced bases. Those values are supplied for this control. The guide PSFs are fixed in both arms. The background atom dictionary stays in the static reference frame. For W2, the reported conditional prediction adds the frozen shared-covariance correction \(C_{ht}C_{tt}^{-1}\Delta r_t\) to the fitted sky increment. The raw scores also include the held sky-only increment and the absolute prediction error on the original field.

Each placement sees all eight combinations of three binary factors. Constant reference-epoch truth is a 0.62″ blend with fluxes 80 and 27.2 plus a diffuse Gaussian of flux 105, evaluated in separate blend and diffuse overlays. These are normalized incident-flux units. The positive factor levels are as follows.

| Factor | Applied injection change |
| --- | --- |
| PSF | Per-exposure detector-axis core widths scale by 0.88–1.16 relative to the exterior guide. Broad widths scale by 0.90–1.20 and optical wing fractions range from 4% to 19%. |
| Colour | VIRCAM-to-WIRCam responses are 1.25 for the primary, 0.72 for the secondary and 1.18 for diffuse emission. This changes the VIRCAM companion-to-primary flux ratio from 0.34 to 0.196. |
| Epoch | At the 2015 VIRCAM epoch, the primary moves (90, −50) mas east and north and the secondary moves (−80, 100) mas. WIRCam defines the reference epoch and diffuse emission stays stationary. |

Gauss–Hermite integration independently transports the tilted, elliptical diffuse truth through the corrected native WCS. The optical pixel integral uses a Gaussian CDF on each axis. The injected star and diffuse profiles retain their fixed reference amplitudes and relative-response factors. Finite masks and crop edges can lose part of that flux. Exact checks confirm WIRCam truth is unchanged under the two VIRCAM-only toggles, the diffuse render is unchanged by epoch shifts, and the two joint arms are identical with neutral colour and epoch settings.

## Scoring

The primary science readouts are the forced blend total and the compensated diffuse aperture. The blend aperture, forced diffuse amplitude, forced blend flux ratio and held W2 relative L2 help distinguish source assignment, broad incident-sky recovery and native prediction. Incident apertures integrate the paired fit difference across all model atoms, normalized by the same window applied to the independent truth. The diffuse weight subtracts a broad Gaussian from a narrow Gaussian with matching integral. An improvement in held error can include a contribution from the conditional residual process. [Flux attribution and aperture definitions](../20261214_b278_flux_recovery/README.md)

Results are paired across four spatial placements per condition. The factorial repeats the same pixel backgrounds, so its 32 rows share four spatial blocks. The injections reuse the measured noise realization and fixed covariance. They probe response of the paired fit. Precision, completeness and astrophysical source-colour or motion estimation require separate tests.

## Results on the four placements

Each entry is the median absolute fractional error from the known incident throughput, expressed as a percent. Each triplet is ordered as WIRCam alone, static two-camera fit, and two-camera fit with the prescribed departures. The runs score 1,166 distinct held W2 rows across the four placements. Raising the independent truth integral from Gauss–Hermite order 72 to 96 changed at most 0.00096 normalized counts per pixel after colour scaling. The order-96 render supplies the injected truth.

| Active injection stress | Forced blend total error | Compensated diffuse aperture error |
| --- | ---: | ---: |
| None | 6.5 / 5.2 / 5.2 | 31.8 / 19.1 / 19.1 |
| Epoch | 6.5 / 8.6 / 5.7 | 31.8 / 19.1 / 19.1 |
| Colour | 6.5 / 3.7 / 5.0 | 31.8 / 8.1 / 12.6 |
| Colour and epoch | 6.5 / 6.3 / 5.5 | 31.8 / 8.1 / 12.2 |
| PSF | 16.4 / 27.8 / 27.8 | 32.5 / 33.8 / 33.8 |
| PSF and epoch | 16.4 / 29.7 / 28.5 | 32.5 / 33.8 / 33.8 |
| PSF and colour | 16.4 / 24.4 / 30.8 | 32.5 / 17.7 / 27.5 |
| PSF, colour and epoch | 16.4 / 27.1 / 31.5 | 32.5 / 17.7 / 26.9 |

- **Blend flux.** Both joint arms had greater forced blend total error than WIRCam alone on three of four placements in each PSF-perturbed condition. Under all three stresses, the prescribed arm had a median blend aperture error of 22.7%, compared with 4.6% for WIRCam alone. The northwest placement returned zero forced secondary increment in every condition and arm, leaving its flux ratio undefined.
- **Held blend prediction.** With matched guide PSFs and colour and epoch stress active, the prescribed arm lowered median W2 relative L2 from 0.059 for the static joint fit to 0.016. WIRCam alone gave 0.029. In the fully stressed case, the prescribed arm gave 0.169, compared with 0.152 for WIRCam alone. In the matched case, aperture and forced measures still distinguish blend recovery from the low held pixel error.
- **Diffuse recovery.** Under all stresses, the prescribed arm's median absolute aperture error was 26.9%, compared with 32.5% for WIRCam. Each was closer to truth on two placements, and the median paired change was +0.8 percentage points. The static arm scored 17.7% under the same condition, where the injected VIRCAM diffuse flux was 18% higher and the fit assumed equal normalized response. All new placements had nonzero forced diffuse increments, and the raw scores retain the coefficients and aperture contribution by component.

For these placements, the gain from supplying exact source colours and shifts depended on how well the guide PSF described the injected light. The campaign samples one prescribed perturbation pattern per factor, with components, guide response and covariance held fixed across placements.

## Reproduction

From the harness, use the same installed subject and the verified 2015 products. The runner checks the underlying receipts before opening the inputs. [Numerical scores](scores.json) · [Summary](summary.json) · [Frozen hashes](frozen.sha256)

```sh
card=benchmarks/scorecards/20261215_b278_injection_stress
pixi run -e test -- python -m benchmarks.bench_b278_injection_stress \
  --protocol "$card/protocol.json" --json-out /tmp/b278-injection-stress.json
pixi run -e test -- python -m benchmarks.summarize_b278_injection_stress \
  --scores /tmp/b278-injection-stress.json --json-out /tmp/b278-injection-summary.json
```
