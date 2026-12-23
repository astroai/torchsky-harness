# Preserving the primary in Torchsky companion confirmation

## Formulation

Confirm candidates proposed by two independent discovery exposures on a third native exposure. The primary-only hypothesis and each primary-plus-companion alternative use the same diagonal weights, sky terms, and coordinate-wise bounds for the primary. Companion coordinates stay fixed during confirmation. Each trial profiles shared stellar fluxes and the supplied sky terms. The fitter uses projected, backtracked centroid steps so that a trial clipped by the box can move back inside it. A distinct fourth exposure supplies the incident-scene truth for prediction scoring.

The guarded arm keeps the positive, identifiable primary profile through rank or numerical failures in optional fits. The strict control discards the window when an optional fit fails, using the same library calculations. Both reject identifiable candidates with nonpositive starting flux. Each arm's detection threshold is calibrated from the largest false gain in each null window at the same nominal 5% target. A deliberate duplicate-position control isolates the rank-failure behavior from the ordinary search. It is excluded from threshold calibration and population scores. [Frozen protocol](protocol.json)

The scientific comparison lives in the harness. The installed Torchsky package supplies the two nested fits, gain and failure diagnostics. The previous SciPy-based [recovery experiment](../20261214_psf_crowded_prediction/recovery.json) remains a separate result with its own seeds and optimizer.

## Results

On the duplicate-position failure control, all 32 alternatives failed the rank check. The guarded policy retained **32 of 32** primaries above the frozen threshold. The strict control retained **0 of 32**.

There were no rank or numerical failures during the ordinary fresh evaluation, so the guarded and strict policies produced the same catalogue scores. Each calibrated threshold was Δχ² = 30.41.

| Evaluation set | Windows | Primaries, either arm | Companions, either arm | Windows with false detections, either arm |
| --- | ---: | ---: | ---: | ---: |
| Empty null | 48 | — | — | 0 |
| Constant-star null | 48 | 48 | — | 0 |
| Asymmetric PSF null | 48 | 48 | — | 0 |
| Correlated-background null | 48 | 48 | — | 5 |
| Separation 0.95 px | 48 | 48 | 0 | 0 |
| Separation 1.65 px | 48 | 48 | 2 | 1 |
| Separation 2.60 px | 48 | 48 | 19 | 4 |

The correlated-background false-window rate was 5/48, with a 95% exact binomial interval of 3.5–22.7%. Near-blend completeness and robustness to correlated backgrounds remain separate problems. The duplicate control tests recovery after a known failure. It is excluded from the ordinary evaluation denominators. [Scores, attempts, and installed subject identity](scores.json)

## Reproduction

Use a non-editable Torchsky installation that includes `torchsky.catalogs.fit_crowded_companions`. Run `benchmarks.bench_psf_companion_library` under the harness Pixi test environment with a fresh JSON output path. The [checksums](frozen.sha256) pin the runner and protocol. The scored installation used Torch 2.14.1 on CPU and the Torchsky build with the native extension disabled.
