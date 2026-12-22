# Calibrated native operators and the shared sky on 47 Tuc and M92

## Formulation

Each exposure maps the same incident sky to its own retained detector pixels. For pixel $p$ of exposure $e$,

$$
m_{ep}=b_e + (A_e S)_p,qquad
(A_e S)_p = g_e \int_\Omega K_{ep}\bigl(T_e(W_e u)\bigr)\, S(u)\,d^2u .
$$

$W_e$ is the FITS WCS map from the reference image plane, $T_e(v)=v+a_e+B_e(v-v_0)$ is residual registration in native detector coordinates, and $K_{ep}$ integrates the exposure PSF over pixel $p$. Translation sets $B_e=0$. The throughput is $g_e$. These terms form one operator. The same map, response convention and flux scale predict calibration star stamps and propagate the sky into native pixels. The term $b_e$ is an additive detector-space pedestal. The implementation evaluates the exact pixel integral of a nonnegative spline by separating its two axes and multiplying out their integrated basis responses. The retained mask restricts the operator's rows. Masked or off-image flux is lost.

A shift in a PSF centroid can trade directly against astrometric translation. The spline photocentre is fixed to zero before pixel integration, and the first exposure anchors the coordinate and flux scales. Each stellar PSF fit profiles stellar flux and a local plane while refining centroids. The translation variant uses a median correction measured against the reference stars. The affine variant adds a robust fitted linear correction around the detector center. Relative throughput is the median log flux ratio on the same registration stars. Stellar fits and astrometric fits estimate components in stages. Operator selection uses the combined native-pixel prediction.

### Calibration design

Compare four operators on the same converged stars per exposure, crossing a shared reference PSF or a free exposure PSF with translation or affine registration. Separate off-patch spatial tiles provide PSF templates, registration and gain measurements, selection stars, and a final audit. Keep an interior guard at tile boundaries and a 32-native-pixel Chebyshev exclusion distance about every scheduled sky patch center. Select one operator per field using the mean across exposures of the median core prediction error on the selection stars. For these predictions the reference exposure supplies the point position and flux, and only the outer annulus of the target stamp supplies an additive plane. The audit uses the same test, plus position residuals and a diagnostic that locally refits each star to measure PSF shape.

The first 47 Tuc calibration attempt had too few stars in the separate roles. The final calibration admits each reference/exposure pair independently and allows a few flagged core samples while requiring a live central pixel and at least 90% live outer pixels. All flagged samples retain zero weight. M92 had sufficient support under the stricter common-footprint and live-core rule. The patch locations, exposure roles, and science scores use the frozen protocols. [47 Tuc protocol](47tuc_protocol.json) · [M92 protocol](m92_protocol.json)

### Sky fits and holdouts

The adaptive model starts empty, adds positive Gaussian atoms from the weighted joint residual, and refines their fluxes, centers and axis-aligned widths as a group. The cap is 18 atoms. The coordinate neural field is a positive scalar readout from a width-24 Fourier-feature MLP. Both fit the same heteroskedastic native pixel loss on the first two exposures of each field, with analytically profiled training pedestals about calibration-only background proxies. Held patches use the off-patch proxies directly. Both models share the chosen calibrated operator and native masks, and use 96² fit nodes and 144² scoring nodes per patch. The node area is applied once in reference plane units. Each patch contains one field shared by all its visits.

The 47 Tuc draw excludes all 12 centers from the earlier [shared-sky pilot](../20261214_shared_sky_47tuc/README.md). The two later exposures are from visits 002 and 003. M92 uses dither 00004 for scoring, from the same numbered visit as its training exposures, and excludes the guarded rectangle of the earlier [native M92 pilot](../20261203_m92_native_canfar/ingestion.json). The WCS lattice and protocol seed determine the scheduled centers. A common 85% native support gate applies across exposures. The FITS inputs are all F277W on NRCBLONG. They test replication on a second sky field at matched wavelength and detector. This measures prediction on disjoint science patches conditional on off-patch calibration from the same exposures.

## Results

The selection stars chose exposure PSFs with affine correction for 47 Tuc and exposure PSFs with translation for M92. On the audit stars of the science holdout exposures, the fitted operators improved relative position tails and the combined core prediction. The comparison below uses the shared reference PSF with translation as its benchmark on exactly the same audit stars.

| Science holdout exposure | Audit stars | P90 position residual, baseline → selected (px) | Median relative core pixel error, baseline → selected |
| --- | ---: | ---: | ---: |
| 47 Tuc visit 002 | 93 | 0.199 → 0.149 | 0.143 → 0.124 |
| 47 Tuc visit 003 | 118 | 0.160 → 0.131 | 0.136 → 0.117 |
| M92 dither 00004 | 200 | 0.074 → 0.045 | 0.110 → 0.105 |

The four-variant results show that the exposure-specific PSFs account for most of the gains in these audits. Affine registration had a small effect and varied with exposure. The standalone PSF shape diagnostic also varied with exposure. The table summarizes the joint prediction and calibrated relative positions on a common sample, with the first exposure as the astrometric and photometric reference. [47 Tuc stellar and sky scores](47tuc_scores.json) · [M92 stellar and sky scores](m92_scores.json)

Sky prediction RMS pools live native pixels in units of the pipeline per-pixel error. Uncertainty resamples complete paired patches and preserves all available held exposures for each chosen patch.

| Field | Scored / scheduled patches | Held pixels per arm | Background proxy | Gaussian atoms | Neural field | Neural change vs atoms, paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 47 Tuc | 18 / 28 | 4,766 | 6.58 | 2.88 | 3.22 | +11.6% [−10.9%, +41.5%] |
| M92 | 16 / 24 | 2,170 | 29.43 | 9.52 | 9.83 | +3.2% [−9.5%, +23.0%] |

The two fields give lower pooled prediction error for atoms on the primary grids. Both paired intervals span zero. The remaining errors include differences in the field model, calibration, background and detector response. The pilot measures repeat prediction within these data. The sky itself is unknown, and the fields share the instrument and filter.

In 47 Tuc, one neural patch exceeded one pipeline ERR of rendering discrepancy between the training and scoring grids. Finer-grid fitting reduced that patch's worst discrepancy from 2.43 to 1.08 ERR and moved its held prediction RMS from 2.92 and 2.58 to 2.16 and 2.16 on the two visits. The Gaussian predictions there stayed near their initial 5.69 and 5.31. [47 Tuc grid sensitivity](47tuc_grid_check.json)

In M92, eight neural patches crossed that threshold. Refit both models on the four worst affected patches at the finer resolution. Their worst rendering discrepancy dropped from 5.71 to 0.98 ERR. Substituting those four predictions into the original pooled score changes the M92 comparison from 9.52 versus 9.83 to 9.53 versus 9.54 for atoms and the neural field, respectively. On 47 Tuc the same substitution moves 2.88 versus 3.22 to 2.89 versus 3.19. These substitutions mix resolutions and measure sensitivity of the pooled result to the targeted reruns. [M92 grid sensitivity](m92_grid_check.json)

## Reproduction

Install a non-editable Torchsky subject in the harness Pixi test environment. Put each field's checksum-verified FITS products in its own input directory. Run from the harness root with fresh output paths.

```sh
pixi run -e test -- python -m benchmarks.bench_shared_sky_native_operator \
  --input-dir /path/to/47tuc-cal \
  --protocol benchmarks/scorecards/20261214_shared_sky_native_operator/47tuc_protocol.json \
  --json-out /tmp/shared-sky-47tuc-operator.json
pixi run -e test -- python -m benchmarks.bench_shared_sky_native_operator \
  --input-dir /path/to/m92-cal \
  --protocol benchmarks/scorecards/20261214_shared_sky_native_operator/m92_protocol.json \
  --json-out /tmp/shared-sky-m92-operator.json
pixi run -e test -- pytest -q tests/test_shared_sky_native_operator.py \
  tests/test_shared_sky_47tuc.py tests/test_shared_sky_representations.py
```

Pass `--calibration-only` to reproduce the four-operator stellar checks without fitting the sky patches. The score files record installed Torchsky fingerprints, protocol/source hashes, all four calibration audits, empirical PSF masses, support for every scheduled patch, and all retained prediction statistics. [Source and protocol checksums](frozen.sha256)

The optional refinement replay ranks patches by the coarse-versus-fine prediction discrepancy scaled by the pipeline ERR. It takes up to four patches per field above one ERR of discrepancy, then reruns both sky fits with 144² training nodes and 216² scoring nodes. The replay restores the frozen operator, reuses the same patch seeds, and verifies native mask equality. A selected subset is a numerical sensitivity check.

```sh
pixi run -e test -- python -m benchmarks.refine_shared_sky_native_operator \
  --input-dir /path/to/m92-cal \
  --primary /tmp/shared-sky-m92-operator.json \
  --json-out /tmp/shared-sky-m92-grid-check.json
```
