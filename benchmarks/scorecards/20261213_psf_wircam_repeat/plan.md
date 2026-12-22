# Improving crowded-field flux, position and background estimates

## A common fit with two scientific outputs

Model each native visit in calibrated detector units. A schematic
single-band prediction at detector pixel p in exposure e is

```text
μ[e,p] = b[e,p] + R[e,p]( D + ∑ᵢ F[i,e] δ(x − x[i,e]) )
```

Here `D` carries diffuse astrophysical light and unresolved structure.
`R` includes the coordinate map, throughput and pixel-integrated response.
The additive term `b` is reserved for contributions defined in detector
units. Fit photon backgrounds before nonlinear detector response when
raw data and calibrations support it. Preserve diffuse and compact
predictions separately. A stellar catalogue may marginalize over
extended foregrounds while a surface-brightness analysis needs their
estimated map and uncertainty. A single flattened image loses that choice.

Use repeated dithers to separate sky-fixed and detector-fixed structure.
Constant levels, global gain, coherent translation and PSF centroid
remain degenerate without constraints. Set explicit relative gauges
within a visit group, then tie them to independent standards. An
unresolved companion can imitate a broader PSF. Better training loss
alone cannot resolve these ambiguities.

## What to implement next

| Priority | Model and experiment | Evidence required before adoption |
| --- | --- | --- |
| 1. Relative photometry and astrometry | Fit source flux and position across native stamps. Refit the detector residuals only after subtracting neighbours. Learn smooth spatial and subpixel response errors on disjoint stars, with a common pointing component across chips. | Compare the same accepted stars plus per-method failures. Measure distributions of magnitude differences, two-coordinate residuals and their spatial correlations. Separate the contribution of registration, PSF, deblending and sky. |
| 2. Sky and wings | Replace piecewise corrections with a continuous detector field including measurable readout modes, shared exposure amplitudes and per-chip deviations. Add a rendered bright-star wing component beyond the fitting stamp. Use sky residuals after source subtraction to learn low-rank modes across visits. | Compare disjoint-pixel and disjoint-cell predictions with identical masks. Require transfer curves versus surface brightness, angular scale, persistence, colour, distance to saturated stars and detector boundaries. Track extreme errors by chip. |
| 3. Confusion and calibration | Compare close-pair hypotheses in the native likelihood. Project out nuisance sky and stellar coefficients using block QR. Use the expected covariance from undetected stars propagated through the PSFs of several visits. Evaluate individual and summed blend fluxes. | Inject before sky subtraction on real images. Vary separation, contrast, luminosity function, astrometric motion and variability. Count misses, spurious peaks, duplicate matches and interval coverage. Test a deliberately wrong training population. |
| 4. Learned PSF and detector corrections | Learn a continuous residual response as a function of position, wavelength, source flux, subpixel phase and visit state. Enforce flux and first-moment conventions independently of scale and pointing. Compare this model with a purely empirical operator learned from pixels and metadata and with the calibrated physical response. | Withhold stars, nights, chips, filters and then instruments. Report flux and centroid transfer, encircled energy, shape correlations, predictive residuals, calibration coverage and throughput. Include held spectral standards where available. |

## How to scale the experiment

First establish repeatability and injected-source fidelity on WIRCam
nights with different dither patterns. Add [VISTA crowded and sparse
fields](../20261213_psf_wircam_bulge/vista.md), then matched optical
fields in DECam and MegaCam and sharper space images where the footprints
overlap. Treat variability, passband-dependent positions, proper motions
and differing resolution explicitly before using one instrument to
evaluate another. A higher-resolution catalogue can supply an independent
check on blends without supplying the detections for the tested arm.

Keep sources, repeats and near-duplicate pointings together in the outer
split. Freeze a detector or night before selecting the number of modes.
For spatial interpolation also report verification with a buffer around
training tiles. Use blocked resampling by field and night. Repeated
visit pairs of one star cannot serve as independent trials. Refit a small
per-visit state on permitted calibration pixels only. Measure how error
changes with increasing numbers of training fields at fixed test fields,
then at fixed compute budget. Report failure regions alongside the mean.

Use Torchsky for the batched numerical primitives and Torchsky Harness
for immutable splits and comparisons. Stream native patches from scratch
on CANFAR and reduce local normal or QR factors. Keep validation stars
and pixel scores independent from training gradients. Compare identical
catalogues, PSFs and sky inputs before swapping complete pipelines.
Run CASU, SExtractor and Photutils sky controls, PSFEx and Piff PSF
controls, and crowded-field comparators including crowdsource and
DAOPHOT where available. Preserve unsupported cells in the comparison
matrix. A method winning on a particular camera does not establish
generality. Benchmark CPU and GPU throughput on identical data.

The first WIRCam runs implement a subset of priorities 1 and 2.
They do not certify absolute accuracy or a pretrained multi-instrument
model. The largest near-term risk is learning the recurring field,
including real diffuse emission, as a detector correction.
