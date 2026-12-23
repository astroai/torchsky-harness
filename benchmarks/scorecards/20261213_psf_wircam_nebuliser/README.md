# WIRCam sky subtraction and blind stellar calibration

**CASU Nebuliser with repeat correction had the smallest repeat error
on each of the four WIRCam detectors.** It also removed about 88% of
a broad injected signal. That behaviour can help a compact-source
catalogue and harm a diffuse-emission measurement. The [separate
stellar calibration experiment](calibration.md) tests discovery and
photometry in simulated blends. The infrared test below measures how
background subtraction changes the light available for those tasks.

![Later-pass sky error and diffuse recovery, with a separate simulation of close-pair photometry](recovery.png)

The right panel uses a fresh simulation with a PSF initially 8% too
wide. It uses calibration from blends before the additional simulation
correction. The left panel shows selected methods from the sky comparison.

## Matched comparisons on the later pass

All rows use the same 57,742 paired cells. Errors in ADU are percentiles
of the absolute difference between registered cell medians after
subtracting the median difference of each visit pair. Recovery columns
give projected signal remaining, with 100% ideal for preservation.
Single means that the signal occurs in just one evaluation exposure.
Repeat corrections use the same ten earlier exposures.

| Subtraction | Median | P90 | P99 | Persistent diffuse | Single diffuse | Single star |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CASU | 17.96 | 53.82 | 191.78 | 12.04% | 12.04% | 99.75% |
| CASU + repeats | **8.66** | **23.61** | **63.04** | 12.03% | 12.04% | 99.75% |
| SExtractor + repeats | 11.94 | 32.71 | 88.06 | 39.50% | 39.57% | 99.94% |
| Photutils + repeats | 12.14 | 33.25 | 88.32 | 42.16% | 42.19% | 99.94% |
| Torchsky protected | 10.60 | 29.94 | 75.10 | 99.97% | 77.31% | 99.61% |
| Torchsky robust global | 13.58 | 41.15 | 105.83 | 99.98% | 93.32% | 98.88% |
| Torchsky robust local | 10.98 | 32.04 | 88.06 | 100.02% | 85.19% | 99.56% |
| Torchsky 64 px exclusion | 11.91 | 35.57 | 93.15 | 99.98% | 92.68% | 99.18% |
| Torchsky adaptive | 11.09 | 32.87 | 87.27 | 99.97% | 89.56% | 99.53% |
| Torchsky scene + protected | 10.50 | 29.70 | 74.87 | 99.92% | 77.36% | 99.65% |
| Torchsky scene + adaptive | 11.01 | 32.53 | 87.20 | 99.91% | 89.65% | 99.58% |

The brightness term improved the protected median on every detector.
Using it with the adaptive exclusion raised one-visit diffuse recovery by
12.34 percentage points over the original protected fit. The price was
0.41 ADU higher median error and 12.10 ADU higher P99 error. Detector
60 remains especially difficult. On the development pass, the corresponding
medians were 7.50 ADU for CASU with repeats, 8.44 for the original
protected fit, 8.37 for scene + protected and 8.60 for scene + adaptive.
Both passes had already been inspected. Treat the new fits as exploratory.

| Detector | CASU + repeats | Protected | Scene + protected | Scene + adaptive | Adaptive with scene, single diffuse |
| --- | ---: | ---: | ---: | ---: | ---: |
| 77 | 8.88 | 10.42 | 10.36 | 10.90 | 90.71% |
| 52 | 7.80 | 9.14 | 9.07 | 9.25 | 92.90% |
| 54 | 8.12 | 9.29 | 9.27 | 9.48 | 91.66% |
| 60 | 10.04 | 14.98 | 14.91 | 16.56 | 83.41% |

## What changed

The [parent comparison](../20261213_psf_wircam_bulge/README.md)
defines registration, masks, matched cells, donor images and injection
geometry. The 20 H-band exposures cover one crowded field and one
night, all four 2048 × 2048 detectors, with 10 calibration and two
disjoint sets of five evaluation visits. Visits, sources and cell pairs
overlap within each pass. A low difference can reflect the removal of
astrophysical light or recurring registration errors. Neither absolute
sky calibration nor PSF photometry is measured by this diagnostic.

**CASU.** The [adapter](../../bench_psf_wircam_nebuliser.py) calls the
CASU 1.0.43 executable for each original and injected detector, 160 calls
in total. The 65-pixel median width is close to the 64-pixel mesh spacing
of the other tools. Linear smoothing uses 33 pixels. Both widths are
fixed. This is one configuration, with no tuning sweep. Confidence is
100 for live pixels and zero elsewhere. Verify the processing marker
and input minus sky identity on live pixels. No live sky predictions
equalled the −999 sentinel. For the repeats arm subtract a template
built from the earlier CASU residuals, exactly as for SExtractor and
Photutils. The [CASU record](casu.json) checks the original registration,
live counts, pair counts and unsubtracted control against the
[parent record](../20261213_psf_wircam_bulge/scores.json).

**Torchsky.** The [new fits](../../bench_psf_wircam_guard.py) build on
Torchsky's joint QR fit for a common cell intensity, relative visit
quadratics and an empirical dither template. The optional scene term
uses the median of the ten earlier images after centring each on its
own median. Multiply this spatial template by visit coefficients
constrained to sum to zero. This models changes correlated with earlier
scene brightness. It cannot distinguish transparency, PSF changes or
background residuals. A fitted coefficient is unsafe to interpret as a
photometric correction without independent stars.

For the robust fit, centre residuals on each cell's median over visits
and compute per-visit Tukey bisquare weights with cutoff 4.685 times
the robust scale. The scale is 1.4826 times the median absolute
deviation from the cell medians with a one-ADU floor on that deviation.
Reject cells with fewer than two supported observations. Refit twice,
then estimate a local plane from the remaining visit contrasts. The
zero-clearance version uses a 7 × 7 window. The 64-pixel version uses
11 × 11 and excludes centres at distance ≤ 2 cells. Both support and
exclusion change together.

The adaptive fit blends the original protected fit with the 64-pixel
version. It estimates a visit change by the median over the four axial
neighbours, requiring at least two. It weights the wider exclusion by
one minus a bisquare weight based on that change relative to the visit
distribution. Missing support falls back to the protected fit. The
held cell never contributes a current measurement to the choice.
The [full ablation](guard.json) includes both passes and all detectors.

**Interpretation.** The single-image algorithms see the full detector.
Torchsky uses alternate 32 × 32 sky cells for current fitting. All
methods have access to the earlier images at the scoring locations.
The 48-pixel Gaussian width of the diffuse probe is large relative to
the CASU filter. The projected compact probe has a 12-pixel truncation
radius. Its high response gives no bound on bias in extended wings.
[DeNeb and dual-phase flow matching](related-methods.md) address
different steps of the inference and have no direct scores here.

## Deployment and reproduction

The [CANFAR check](../../../scripts/canfar/check_wircam_nebuliser.sh)
ran one full detector of 1801935s with the installed `nebuliser`
in `images.canfar.net/astroai/improc:latest`. The full comparison ran
locally on macOS arm64 using unmodified C sources from the same
`casutools-1.0.43.tar.gz` archive vendored by `canfar-containers` at
`b7b073c965f20ef529b1ae732f0c6e6e14003a34`. The local build used
Clang with `-std=gnu11 -O3`, Homebrew CFITSIO and WCSLIB and the package
version macros from the configure log. The [probe record](improc.json)
contains binary and map digests. Map digests differ. The three reported
quantiles differ by less than 0.010 ADU. Pixelwise agreement between
platforms remains untested.

Follow the [parent staging instructions](../20261213_psf_wircam_bulge/README.md#reproduce)
to set `ROOT` and `EXTRACTOR` and install the subject. Set `CASU` to
the binary and `ARCHIVE` to its source archive. The replay used cached
cell summaries, and reproduced the protected reference metrics on
every detector. These commands rebuild the summaries from native images.

```sh
pixi run -e smacs -- python -m benchmarks.bench_psf_wircam_nebuliser \
  --root "$ROOT" --nebuliser "$CASU" --source-archive "$ARCHIVE" \
  --output benchmarks_results/wircam/casu.json
pixi run -e smacs -- python -m benchmarks.bench_psf_wircam_guard \
  --root "$ROOT" --extractor "$EXTRACTOR" --output benchmarks_results/wircam/guard.json
```
