# M92 PSF renderer crossover

A correction learned from empirical ground-camera stacks improves stellar repeatability when applied through bicubic interpolation of a fixed M92 spline. Applying the same correction to the exact pixel integral of that spline degrades it. Relearning the ground correction with pixel integration brings the M92 photometric median close to its uncorrected value and improves the astrometric tail.

This is a development study on the same three JWST/NIRCam NRCBLONG F277W dithers as the [locked experiment](../20261213_psf_nircam_camera_holdout/README.md). The locked local replay selected the same stars and reproduced all 16 median and P90 scores within 0.000000054 mmag and 0.000000000044 pixel. The original program, protocol and scores retain their recorded hashes.

## Crossover

Both the sampled and integrated M92 arms use the **same** fitted nonnegative continuous spline. The sampled arm evaluates its pixel response on an integer lattice and uses bicubic shifts between lattice samples. The integrated arm evaluates the analytic pixel integral at each trial centroid. The empirical arm instead learns a separate native stack. Ground templates use the analogous three constructions. The same native residual modes and flux and first-moment constraints are used for each. The estimators retain finite stamp losses as centroids move.

Ground correction training uses 64 stars per camera and two visits per star, with equal total camera weight. The separate template sets use 768 DECam and 384 WIRCam star stamps. M92 uses 202 separate template candidates and 128 local correction stars. Each target arm uses identical native stamps, masks, starting centers and a fitted planar sky. The iterative estimator re-renders after centroid updates and differentiates the full response, including phase-dependent correction terms. The one-step estimator supplies the checkerboard pixel prediction diagnostic.

Results below use the **206 stars** successful in all 63 configurations. Magnitude and position scores use visit differences after subtracting a common offset. The full scores also report each arm's successful cohort, sky quadrants and the 99th percentiles.

| M92 renderer | Ground correction | Iterative median mmag | Iterative P90 mmag | Iterative median position (px) | Iterative P90 position (px) | Successful stars of 278 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Sampled spline | None | 18.27 | 39.69 | 0.02982 | 0.05721 | 270 |
| Sampled spline | Frozen empirical | 11.39 | 26.98 | 0.02101 | 0.04044 | 267 |
| Sampled spline | Frozen integrated | 22.77 | 48.24 | 0.02993 | 0.06251 | 271 |
| Pixel-integrated spline | None | 10.69 | 25.30 | 0.02494 | 0.07689 | 272 |
| Pixel-integrated spline | Frozen empirical | 16.03 | 40.77 | 0.02973 | 0.26095 | 236 |
| Pixel-integrated spline | Frozen integrated | 10.59 | 27.48 | 0.01860 | 0.04872 | 267 |

At 128 pixels, paired resampling of occupied regions gives a median photometry change of −6.88 mmag [−10.95, −3.01] when the empirical correction is applied through the sampled spline, and +5.34 mmag [+3.24, +8.35] through the integrated spline. Switching the application renderer changes the correction's effect by +12.22 mmag, with a central interval of [+7.21, +18.10]. For integrated training and application, the photometry change is −0.10 mmag [−1.29, +1.46], and the position P90 change is −0.02818 px [−0.03824, −0.01787]. Resampling 256-pixel regions gives the same conclusions. The intervals condition on these exposures, fitted templates and the common successful cohort. [Spatial audit](spatial.json)

All 278 attempts succeeded for every one-step arm. Iterative arms succeeded on 236–274 stars. The strongest mismatch, frozen empirical correction applied to the integrated spline, hit the iteration limit on 49 of 556 exposure fits, involving 42 stars. Its position P90 rose from 0.084 to 0.252 px in quadrant 1 and from 0.100 to 0.317 px in quadrant 2. It also produced negative profile values in all 556 exposure fits. The matched integrated correction also produced some negative values. Its astrometric gain is evidence about this fitting estimator on these visits. The corrected profiles still require a physical positivity constraint. [Full scorecard](scores.json)

The development data establish that the renderer can reverse the apparent value of the same correction. Absolute photometry, crowded-neighbour recovery, saturation-specific outcomes and generalization to an untouched visit still need their own tests. The held pair constrains repeatability within one field and camera.

## Reproduction

Follow the [frozen development protocol](protocol.json). Supply the verified M92 input directory, the DECam `r-repeat` work directory with `mesh-extra.npz`, the verified WIRCam bundle, and a fresh output directory. Run `benchmarks.bench_psf_renderer_cross` and `benchmarks.audit_psf_renderer_cross` with the installed Torchsky 0.6.0 subject shown in the scorecard. The crossover took 73.4 seconds with two Torch threads on the local CPU.

The local ignored `runs/20261214_psf_renderer_cross` directory contains the archived replay and a compressed file of signed per-exposure fluxes, shifts, profile minima, one-step held-pixel errors and fit statuses. The scorecard records the compressed file's SHA-256. The independent checks compare bicubic evaluation with PyTorch, verify the sampled correction's flux and first moments, and recover masked signed-flux injections from independent Gaussian integrals.
