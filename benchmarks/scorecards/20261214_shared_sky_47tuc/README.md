# Shared sky on real JWST 47 Tuc exposures

This is a native-pixel prediction pilot on JWST programme 8816, observation 002, NIRCam NRCBLONG in F277W. Use the two exposures from visit 001 to fit the sky, then predict exposures from visits 002 and 003. The FITS products and their SHA-256 digests are in the protocol. Their native science, error, data-quality and pixel-area planes are read through Torchfits. [Product and protocol lock](protocol.json)

## Formulation

Each patch has one static, nonnegative incident brightness field shared by the four exposures. The model predicts each native pixel by mapping sky coordinates through that exposure's WCS and astrometric translation, applying the normalized pixel-integrated PSF, integrating over the incident patch, and multiplying by the relative throughput. A constant additive pedestal models the detector-space background. Both arms use the same native coordinates, support, calibrated response, error weights, and sky quadrature. [Synthetic comparison with known incident truth](../20261214_shared_sky_representations/README.md)

- **Adaptive Gaussian atoms.** Start from an empty field. Add an atom from the joint weighted residual and refine the fluxes, centers, and axis-aligned widths of all active atoms. The cap is 18 atoms with up to 42 L-BFGS iterations after each birth.
- **Neural field.** Map coordinates through fixed Fourier features and a two-hidden-layer, width-24 tanh network with a softplus readout. Fit with 440 Adam steps followed by up to 90 L-BFGS iterations.

The objective uses the squared native residuals weighted by the inverse variance from the error plane. A training exposure's pedestal is profiled with a Gaussian penalty about its off-patch background proxy. The penalty standard deviation is the median native pixel error for that training patch. Held predictions use the off-patch proxy directly. Scoring compares both representations and a constant predictor equal to that proxy. The proxy is a median of matched pixels separated from detected peaks and is an additive reference level, with unresolved light included.

Twelve of 81 candidate centers were selected by a seeded draw from a 128-pixel reference-frame lattice using WCS footprint alone. Each model covers a 27 × 27 reference-pixel square, with training and scoring squares of 16 and 12 pixels in each dimension. The first fit uses 72² sky quadrature points and scores predictions on 108². The refinement check uses 120² fit points and scores predictions on 180². Each run records the prediction difference from rendering the same fitted field on both of its grids. Geometry maps the quadrature nodes and pixel centers. The original detector samples supply the residuals. Each scheduled patch needs at least 85% live native pixels in each exposure. The scorecard records the support of every scheduled patch. [Finer-grid protocol](fine_grid_protocol.json)

## Calibration and scoring split

A positive, centered spline response was learned on disjoint stellar stamps from the first exposure and then fixed. A separate off-patch star set estimates a median centroid translation and a robust relative flux scale for each exposure. Background proxies come from a separate set of matched off-patch pixels. Both later visits can supply pixels in these calibration regions. A 32-native-pixel exclusion around every evaluation patch center separates them from stellar and background calibration. The later-visit pixels inside the evaluation patches supply the residuals only.

Pool squared standardized errors across native pixels and report their square root. The paired interval resamples complete sky patches and carries both models and both visits together. It quantifies spatial variation within this fixed set of exposures. Correlated detector noise, absolute sky brightness, incident morphology, and repeatability across other datasets require separate evidence.

## Results

Seven of 12 patches met the common support criterion. The finer-grid comparison scores 1,845 live native pixels per arm. Error units are the per-pixel pipeline ERR estimates.

| Held visit | Pixels | Off-patch background proxy | Adaptive Gaussian atoms | Neural field |
| --- | ---: | ---: | ---: | ---: |
| 002 | 904 | 7.90 | 4.71 | 5.42 |
| 003 | 941 | 7.01 | 2.51 | 3.00 |
| Pooled | 1,845 | 7.46 | 3.75 | 4.36 |

The neural field's pooled RMS was 16.1% higher than the Gaussian model's, with a paired-patch 95% interval of −25.3% to +30.7%. Rankings varied across patches. For example, the patch at reference pixel (768, 1408) had RMS 1.93 and 1.92 from the neural field, versus 4.31 and 4.08 from the Gaussian model. The Gaussian and neural fits took medians of about 6.5 and 6.3 CPU seconds per patch, respectively, excluding PSF and visit calibration, response-matrix construction and proposal-bank setup. [Finer-grid scores](fine_grid_scores.json)

An exploratory run revealed sensitivity in the neural rendering and a WCS round-trip error at exact reference pixel boundaries. Both reported runs use an exact identity for the reference visit and contain the full 17 × 17 set of candidate reference pixels per training patch before masking. The coarser run yielded pooled RMS 3.71 for the atoms and 4.42 for the neural field. On the finer fit, changing only the rendering grid shifted the prediction by at most 0.0054 ERR for the Gaussian model and 0.292 ERR for the neural field, using RMS within each patch and visit. The pooled ranking persisted across the two reported grids. [Coarser-grid scores](scores.json)

Calibration used 128 PSF stars, 62 and 44 matched registration stars on visits 002 and 003, and 3,124 common background-proxy samples. The P90 position residual on the calibration stars was 0.35 and 0.24 pixels on the two held visits, respectively. Prediction errors reflect scene, response and registration errors together. All four exposures are from one detector and filter.

## Reproduction

Install a non-editable Torchsky subject in the harness Pixi test environment. Place the four named `cal.fits` products together and run the comparison from the harness root with a fresh output path. Substitute `fine_grid_protocol.json` to reproduce the finer-grid result.

```sh
pixi run -e test -- python -m benchmarks.bench_shared_sky_47tuc \
  --input-dir /path/to/47tuc-cal \
  --protocol benchmarks/scorecards/20261214_shared_sky_47tuc/protocol.json \
  --json-out /tmp/shared-sky-47tuc.json
pixi run -e test -- pytest -q tests/test_shared_sky_47tuc.py tests/test_shared_sky_representations.py
```

The score JSON records the installed Torchsky path and content fingerprint, the frozen protocol and runner hashes, the fitted PSF, the off-patch calibration, and pixel scores for all supported patches. [Runner, protocol and dependency hashes](frozen.sha256)
