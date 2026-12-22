# Spectral PSFs and correlated sky in DECaPS-East

This development study keeps the [original repeat sample](../20261211_decam_r_repeat/README.md)
and its supplemental matches fixed. Two native DECam r visits, 975928
and 1179801, give 925 calibration pairs and 301 evaluation pairs across
61 active CCDs. Stellar repeatability, predicting a withheld image and
recovering a change in brightness answer different questions. A common
error in both flux measurements can disappear from the repeat statistic.

![Paired errors and image transfer](comparison.png)

## A spectrum for each star

Start with the positive neural ePSF already calibrated at each star's
position, subpixel phase, CCD and visit. Each pixel $p$ of its normalized
21 × 21 stamp has mass $P^0_{ep}$. For each visit $e$ learn a correction
at each wavelength knot $k$,

$$
K_{epk}=\operatorname{softmax}_{p}
\left[\log P^0_{ep}+B_{ep}^{T}\theta_{ek}\right].
$$

The six smooth basis functions are two dipoles, two quadrupoles and
two radial terms. Coordinates $(x,y)$ are offsets from the source in
units of three pixels. Writing $t=x^2+y^2$ and $q=t/(1+t)$, use
$B=(x/(1+t),y/(1+t),(x^2-y^2)/(1+t),2xy/(1+t),q,q^2)$.
The correction is shared across CCDs in a visit. The original spatial
variation remains in $P^0$. The unit mass is a finite-stamp convention.
This model cannot infer the flux beyond its footprint.

Use piecewise-linear hats $h_k$ over the r response from 5400 to
7350 Å. Each star's observed spectral energy density supplies the
photon weights. For throughput $T$ the native prediction is

$$
w_{sk}=\frac{\int \lambda F_{\lambda,s} T(\lambda)h_k(\lambda)\,d\lambda}
{\int \lambda F_{\lambda,s} T(\lambda)\,d\lambda},
\qquad
P_{esp}=\sum_k w_{sk}K_{epk}.
$$

A two-knot response sees only the first wavelength moment. With
three knots, two spectra with identical effective wavelengths can
produce different images. We test that distinction with a controlled
pair. These fitted knots are latent response parameters. Broadband
data alone do not independently calibrate each monochromatic PSF.

[Torchsky synthetic photometry and the fit](../../bench_psf_decam_chromatic.py)
integrate the hats on all 391 r-band samples. The 5 Å trapezoidal rule
uses the [DECam DR1 response curves](https://speclite.readthedocs.io/en/latest/filters.html#decam-dr1-filters)
averaged across CCDs with the reference atmosphere at airmass 1.2.
The [curve manifest](../../../campaigns/continuous_sky/protocol/in/psf_decam_passbands.json)
records sources and checksums. This approximation leaves visit-dependent
extinction and chromatic differences between individual CCDs uncalibrated.
The independent native quadrature operator evaluates every pixel at
every wavelength for the extreme held colours of both visits. This
checks the reduction on a common grid. It cannot validate the assumed
wavelength dependence.

At calibration, profile an independent stellar amplitude, recomputing
three robust weights per iteration. Minimize a Huber pixel cost with
threshold three standard deviations divided by measured weighted
stamp power. The grey refit has one set of shape parameters. The direct
colour control predicts the log correction from standardized colour.
The shuffled control permutes usable test spectra identically in both
visits and leaves missing information unchanged.

For each held star we fit either flux alone at the original position or
flux plus five free zero-integral shift and shape modes. We use the
same mesh sky and independent amplitudes per visit. The main statistic
is the RMS of $-2.5\log_{10}(f_2/f_1)$ after subtracting its sample
median. Intervals reported as one standard error use paired deletions
of one first-visit CCD at a time with the median recomputed. These
are development comparisons on a repeatedly examined field.

### Independent colours and sampled XP

[Forced g and i photometry](../../prepare_psf_decam_colours.py)
uses exposures 975918 and 975929. The stellar coordinates come from
the r detections. No r flux enters the colour. Each band uses a
pixel-integrated Gaussian with the CCD header FWHM, two centroid
derivatives, a free constant and the observed masks. We require half
of the profile's squared norm on usable pixels and formal signal to
noise of at least five in both bands. Overlapping calibration colours
are excluded if they would reuse test pixels. Only 519 calibration
and 173 test pairs on 56 test CCDs had usable colours. For 125 of
301 test pairs the i measurement had inadequate support. Retain the
remaining targets with the calibration median.

The [initial colour trial](spectral/scores.json) inverts synthetic
g−i for one continuum slope $F_\lambda\propto\lambda^s$. Its
header-derived colour scale has a large offset. With 358 shared
calibrators, median synthetic Gaia g−i minus this proxy is +1.88092 mag.
On 129 held stars that difference is +1.87973 mag, with a median
absolute discrepancy of 0.03010 mag **after** applying the training
offset. This is a calibration of this pair of exposures and this
proxy. It does not identify the contribution from each zero point,
aperture loss or blending. Preserve the uncorrected trial for diagnosis.

The [DR3 comparison](xp/scores.json) uses 14 checksum-verified
[ESA sampled XP files](https://cdn.gea.esac.esa.int/Gaia/gdr3/Spectroscopy/xp_sampled_mean_spectrum/_MD5SUM.txt).
Propagate catalogue positions to 2022.2 using the reported proper
motions where available. Retain one counterpart within 0.5 arcsec
with no second within 1 arcsec among XP sources. The 736 calibration
and 245 held XP matches span 60 held CCDs. Interpolate the measured
DR3 spectrum from 336–1020 nm at 2 nm spacing onto each response
grid. With a fixed profile, three knots give 55.793 mmag versus
56.032 for grey. With shape freedom, they give 50.452 versus 50.552
mmag. A power law matched to synthetic g−i gives 50.447 mmag.
That near tie limits any claim of an advantage from detailed spectral
structure. On the complete plane we use 245 DR3 spectra, 44 corrected
colour proxies and 12 calibration-median estimates.

### Continuous XP from CANFAR

The [DR4 records](dr4/scores.json) come from the CANFAR HATS
collections `/arc/projects/hats/gaia/dr4` and
`/arc/projects/hats/gaia/dr4_xp_continuous`. We read 19 source
and 26 XP tiles through ARC, retaining the selected rows. The headless
worker was still pending when the direct read completed and was
cancelled. All fits in this study ran locally on CPU. There were 650
unambiguous astrometric matches across the training and evaluation
sets. Of these, 648 have spectra and all 648 passed the flux checks.
Halving the integration spacing from 5 Å to 2.5 Å and recalibrating
the continuous XP basis shifted the largest normalized knot weight
by 0.00000502 or less.

**DR4 did not yield a measurable gain over DR3.** The matched
release comparison uses 442 common training pairs and 149 common
test pairs on 48 CCDs. Fitting independent shifts and shape modes
gave 49.282 mmag with DR3 and 49.311 mmag with DR4, a difference
of +0.029 ± 0.074 mmag. The table below restores every test star.
The DR4-first arm uses 160 DR4 spectra, 96 DR3 spectra, 37 corrected
g−i proxies and 8 training-median fallbacks. The control models
train on this same expanded calibration set. For the DR3-first row
the availability and calibration sample are those of the earlier
DR3 experiment. The table includes [paired CCD differences](paired.json)
against the archived profiles under the common fitter.

| Profile or spectral input | Fixed shape RMS (mmag) | Free shape RMS (mmag) |
|---|---:|---:|
| Piff | — | 45.841 |
| Torchsky with DR4 first | 54.063 | 46.492 |
| Torchsky with DR3 first | 54.073 | 46.492 |
| Direct colour | 54.194 | 46.506 |
| Grey refit | 54.144 | 46.530 |
| Original Torchsky mesh | 54.770 | 46.551 |
| DR4-first spectra shuffled | 54.160 | 46.554 |
| PSFEx | — | 47.015 |

Only the free-shape peer fits were scored here. The DR4-first gain
over the mesh is 0.060 ± 0.058 mmag. Compared with the grey refit
the gain is 0.038 ± 0.030 mmag. The difference from DR3 first is
−0.0007 ± 0.0034 mmag. The direction relative to Piff and PSFEx
survives each one-CCD deletion, but the estimated uncertainties are
large relative to both differences. The grey and spectral refits have
similar median pixel residuals, 20.21% and 20.22% of the weighted
stamp norm respectively. Treat the spectral correction as an
experimental option. A useful next test is a held night with a
different airmass, independently calibrated passbands, and positions
constrained by the astrometry across visits. That would check how
much wavelength dependence is absorbed by the five free shape modes.


### How to read the release comparison

[The HATS selector](../../../scripts/canfar/select_psf_dr4.py) starts
from the r-pair world coordinates. It uses the DR4 astrometric catalogue,
propagates positions linearly from J2017.5 to 2022.2, and applies the
0.5 and 1 arcsec cuts against all DR4 catalogue entries in the selected
tiles. Missing proper motions use zero. Join the retained source IDs to
DR4 continuous XP within that release. DR3 and DR4 source numbers
never serve as cross-release keys. The DR3 ambiguity check used
only stars with sampled XP, a different selection. Restrict both
training and scoring to common sky rows to compare release information.

[The DR4 experiment](../../bench_psf_decam_dr4.py) reads the
coefficient arrays with [TorchGaiaXP](https://github.com/astroai/torchgaiaxp)
0.4.0 from checkout ad65666df627db987925ab919638690ee3e7bbdd.
Apply its coefficient correction once. Evaluate the continuous
solution in float64 at the g, r and i throughput knots, converting Å to
nm and W m⁻² nm⁻¹ to erg s⁻¹ cm⁻² Å⁻¹. The HATS collection omits
coefficient correlations. Only central spectra enter these fits. The
jackknife cannot replace the missing uncertainty propagation. Both
releases supply time-averaged spectra. Blends, binaries, variability
and spectral differences between epochs can bias an individual match.

## Independent sky calibration

[Raw-sky preparation](../../prepare_psf_decam_sky_fields.py) selects
25,376 positions on a shuffled grid by coordinates and valid pixel
support, without a brightness cut. Each point has three native
21 × 21 stamps. These patches contain stars and unresolved structure.
Every active CCD supplies 320 training, 48 validation and 48 evaluation
positions. Assign entire 40 arcsec sky cells to folds, avoid their edges
by 6 arcsec, reject centers within 10 arcsec of r calibration or evaluation
stars, and reject repeated native pixels. This study is independent of
the three-instrument transfer experiment below. The two studies can
sample the same part of the sky.

[The stellar experiment](stars/scores.json) uses only the r stamps
at 19,520 calibration positions. Estimate an empirical 2 × 2 covariance
per nonconstant orthonormal cosine mode and CCD. Robust scales use the
median absolute deviation divided by the Gaussian 75th percentile.
Estimate the correlation from the difference of the squared scales of
the standardized sum and difference, divided by four. Subtract the
expected diagonal measurement variance, project each matrix onto the
positive semidefinite cone, and keep every positive eigenvalue. This
approximates modes as independent. It does not identify all fluctuation
power with unresolved stars. Rounding the stamp centers leaves relative
phases in the native covariance.

[Torchsky's joint fit](../../bench_psf_decam_field_covariance.py)
uses these factors in the crowded-field likelihood. Both visits get
a free level and five independent shape coefficients. A common
amplitude and an unpenalized signed contrast give two independent
fluxes. An injection regression and a dense generalized least-squares
oracle check that a variable star retains the correct response.
The separate arm has exactly the same within-visit covariance blocks
as the joint fit, with the cross-visit blocks set to zero.

| PSF supplied to the common fitter | Original mesh | Local level | Separate covariance | Joint covariance |
|---|---:|---:|---:|---:|
| Torchsky | 46.55 | 48.03 | 72.71 | 52.30 |
| PSFEx | 47.01 | 48.72 | 61.97 | 54.07 |
| Piff | 45.84 | 49.38 | 83.92 | 57.10 |

Values are repeat RMS in mmag. The mesh column restores the original
signed profiles. The other columns use a nonnegative profile for the
crowded-field response contract. The archive also records the original
signed local fit. On Torchsky the two local controls agree. Pairing
the sky helps relative to separate covariance. The original mesh
still performs better. A convex combination learned on 925 calibration
pairs assigned 6.70% to joint covariance and 93.30% to the mesh.
It scored 46.69 mmag. Keep this correction experimental.

## Predicting crowded images without a catalogue

In the [full-plane experiment](transfer/scores.json), predict each
r visit using only its independent references. A 5 × 5 kernel per
channel and CCD transfers the central 13 × 13 pixels in each stamp.
Bicubic interpolation aligns the reference center phases and neglects
local WCS gradients. Remove one intercept per stamp from both sides.
Fit ridge regression on calibration stamps, choose the penalty on
validation stamps and freeze it. Also fit a convex blend between the
other-r prediction and the two-band prediction by validation error.
All arms see the same 2,928 evaluation centers.

| Target | Other r | Other r and g | Validation blend | CCDs improved by blend | Change in RMS after deleting one CCD |
|---|---:|---:|---:|---:|---:|
| 2021 | 77.73 | 78.00 | 77.29 | 36/61 | −0.67 to −0.29 |
| 2023 | 52.50 | 53.70 | 51.93 | 43/61 | −0.88 to −0.40 |

Pixel RMS in image counts after removing a free DC level. A separate
probe adds 1,000 counts only to the target in a Gaussian with FWHM
4.5 pixels at the known center. Fit its amplitude and a constant in
the residual. Keep the masks and noise fixed. This measures contamination
of differential flux, with unit throughput by construction. It does
not measure absolute stellar flux, photon shot noise from the added
source or discovery. The blend changed probe RMS from 1,770 to 1,744
counts in 2021 and from 1,313 to 1,331 in 2023.

## One real DECam, Hubble and CFHT overlap

[Input identities and archive queries](../../../campaigns/continuous_sky/protocol/in/psf_shared_bulge.json)
link the public HST WFC3/UVIS F606W drizzled product ic8x62040
from 2014 and the CFHT MegaPrime r.MP9602 image 3180859p
from 2025. This comparison uses CCD 36 of the latter and DECam CCD
19. The two r targets use most of the same sky and are dependent.

[The experiment](../../bench_psf_shared_bulge.py) projects only
the references through their own WCS. Smooth Hubble and CFHT with
Gaussian widths of 3.3 and 0.7 native pixels before bilinear sampling.
Hubble requires positive weight. CFHT uses the data section, finite
positive counts and the saturation threshold, without a separate
DQ product. Fit an affine correction from 40 training subfields
on CFHT. Its header registration is off by about 23 DECam pixels.
Other references use an integer residual translation. Separate training,
validation and evaluation strips by 42 rows. Each arm uses the same
complete 21 × 21 tiles, with 11 × 11 kernels and an independent free
level. The 2021 split has 250, 154 and 106 tiles. The 2023 split has
236, 154 and 99. No target pixel contributes to the predictors.

| Target | Other r | CFHT only | HST only | All channels | Guarded HST with r | Guarded CFHT with r | Guarded all |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2021 | 72.14 | 312.51 | 1108.95 | 137.72 | 70.47 | 73.11 | 72.97 |
| 2023 | 44.51 | 194.79 | 845.52 | 57.30 | 44.54 | 43.39 | 43.34 |

Entries are [held-out pixel RMS in counts](bulge/scores.json).
A single bright tile accounted for roughly half the HST-only squared
error in each target. After seeing the failure we tried a reference
agreement check. For two predictions $a,b$ compute $d=\langle(a-b)^2\rangle$
on each tile. The correction from the joint prediction $j$ becomes
$a+\alpha m(j-a)/(m+d)$, with $m$ the median validation disagreement
and $\alpha$ chosen on validation in $[0,1]$. The application uses
only references. The recipe was developed on this footprint, so this
is exploratory evidence. All-channel probe RMS rose from 1,244 to
1,337 counts for the guarded 2021 fit and fell from 968 to 899 in 2023.
There is no consistent gain across the two visits.


## Reproduce the measurements

Use the harness Pixi test environment with a noneditable Torchsky
subject. The DR4 evaluator also needs TorchGaiaXP 0.4.0. The selector
on the CANFAR HATS mount needs NumPy, SciPy and PyArrow. Set
`WORK` to the validated scratch products for the original r
[replay](../20261211_decam_r_repeat/README.md), including the
[supplemental predictions](../20261212_psf_residual_learning/README.md)
in `mesh-extra.npz`. Put the two independent visit triplets in
`G` and `I` under the names in the [NOIRLab inventory](../../../campaigns/continuous_sky/protocol/in/psf_decam_east_20261205.json.gz).
Keep the Hubble and CFHT products and the three response curves
in `INPUTS`. Use a fresh `OUT` on scratch.

For DR3, save the CSV from the query in [the DR3 record](xp/scores.json)
as `gaia.csv`, the checksum list as `xp-md5`, and the listed
compressed partitions in `INPUTS`. For DR4 copy the
`partition_info.csv` files from `/arc/projects/hats/gaia/dr4` and
`/arc/projects/hats/gaia/dr4_xp_continuous` as `dr4-main-part` and
`dr4-part`. The optional target-tile filter samples an 80 arcsec box
around every target at 10 arcsec intervals and intersects the resulting
HATS pixels with the full pointing. It can miss extreme proper motions.
Omit that filter for an inclusive disc on the mounted catalogues.

```sh
unset PYTHONPATH
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
pixi run -e test install-subject ../torchsky
mkdir -p "$OUT"
PREV=benchmarks/scorecards/20261212_psf_residual_learning/decam
set -- --work "$WORK" --archive benchmarks/scorecards/20261211_decam_r_repeat \
  --cache "$WORK/mesh-extra.npz" --previous "$PREV"
pixi run -e test -- python -m benchmarks.prepare_psf_decam_sky_fields \
  "$@" --g "$G" --out "$OUT/sky"
cp "$OUT/sky/metadata.json" "$OUT/sky.json"
pixi run -e test -- python -m benchmarks.bench_psf_decam_field_covariance \
  "$@" --sky "$OUT/sky" --out "$OUT/stars"
pixi run -e test -- python -m benchmarks.bench_psf_decam_sky_transfer \
  --sky "$OUT/sky" --previous "$PREV" --out "$OUT/transfer"
pixi run -e test -- python -m benchmarks.bench_psf_shared_bulge \
  --work "$WORK" --g "$G" --external "$INPUTS" --out "$OUT/bulge"
pixi run -e test -- python -m benchmarks.prepare_psf_decam_colours \
  "$@" --g "$G" --i "$I" --out "$OUT/colours"
pixi run -e test -- python -m benchmarks.bench_psf_decam_chromatic \
  "$@" --colours "$OUT/colours" --filters "$INPUTS" --out "$OUT/spectral"
pixi run -e test -- python -m benchmarks.bench_psf_decam_gaia_xp \
  "$@" --colours-dir "$OUT/colours" --proxy "$OUT/spectral" \
  --inputs "$INPUTS" --out "$OUT/xp"
pixi run -e test -- python -m benchmarks.prepare_psf_dr4_selection \
  --colours "$OUT/colours" --inputs "$INPUTS" --target-tiles --out "$OUT/request.json"
pixi run -e test -- python scripts/canfar/select_psf_dr4.py \
  --request "$OUT/request.json" --out "$OUT/selection"
cp "$OUT/request.json" "$OUT/selection/request.json"
pixi run -e test -- python -m benchmarks.bench_psf_decam_dr4 \
  "$@" --study "$OUT" --inputs "$INPUTS" --selection "$OUT/selection" --out "$OUT/dr4"
pixi run -e test -- python -m benchmarks.plot_psf_sky_fields --root "$OUT"
```

The compact records contain positional matches, per-pair measurements,
spectral weights, held-out tile errors and hashes. Large images, sky
cutouts, full catalogue partitions and coefficient files stay outside
the repository. The original peer profiles are reused without new
end-to-end executions of Piff or PSFEx. No GPU speed comparison was
performed here.

This study uses data from [ESA Gaia](https://www.cosmos.esa.int/gaia)
processed by [DPAC](https://www.cosmos.esa.int/web/gaia/dpac/consortium),
NOIRLab DECam, HST programme 13463 via MAST and CFHT programme
25AD97 via CADC. See the [Gaia acknowledgements](https://gea.esac.esa.int/archive/documentation/credits.html).

