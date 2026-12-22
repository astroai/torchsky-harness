# PSF software comparisons

Run these commands in the harness checkout. The [inventory](../campaigns/continuous_sky/psf_comparisons.toml) specifies the peer, scientific observable, and primary source for every comparison. The [torchsky research plan](https://github.com/sfabbro/torchsky/blob/main/torchsky_psf_research_plan.md) sets the observing and validation strategy.

## Check coverage

```sh
pixi run -e test -- python -m benchmarks.score_psf_campaign --json-out /tmp/psf-coverage.json
pixi run -e test -- python -m benchmarks.score_psf_campaign --case low_photon_video
```

Coverage exits nonzero for missing required evidence or invalid evidence on any selected track. Optional tracks still appear in the report. Each score is scoped to one tool, case and track. A score says that comparable products were measured. A science claim additionally requires an agreed error budget, sensitivity in the blind sample, acceptable calibration in difficult strata and an improvement over the relevant alternatives. Report all attempted configurations and failures. Reading the inventory or importing an installed package adds no measured results.

As of 12 December 2026 the inventory contains 91 case–tool pairs covering 147 required tracks and two optional IRAF DAOPHOT tracks. The default command reads the saved results and reports **22 scored, 127 missing, 0 invalid**. WaveDiff and MCCD each have both weak-lensing tracks scored. Use `--case`, `--track` and `--tool` to inspect each peer and test. Real-data pilots and operator timing reports linked below have their own scope and coverage records.

### Stellar PSF, galaxy profile and posterior comparisons

The following 11 required tracks await paired products. Use
`--tool astrophot`, `--tool autoprof` or `--tool hstpsf` to inspect them.

| Peer | Tracks | Matched comparison |
| --- | ---: | --- |
| [AstroPhot](https://astrophot.readthedocs.io/en/stable/tutorials/AdvancedPSFModels.html) | 6 | Single-band and multiband galaxy fitting, reserved galaxy diagnostics, forced stellar blends, a calibration-star PSF and a separate HST F814W PSF. |
| [AutoProf](https://autoprof.readthedocs.io/en/stable/autoprof.pipeline_steps.html#autoprof.pipeline_steps.PSF.PSF_Image) | 2 | Median stellar stack and [forced galaxy isophotes](https://autoprof.readthedocs.io/en/stable/defaultpipeline.html). |
| [HSTPSF](https://github.com/Ciela-Institute/HSTPSF) | 3 | Mean PSF on HST ACS/WFC F814W injections, signal uncertainty on injections and predictive uncertainty on withheld FLT pixels. |

**Stellar profiles.** For `native_calibration_stars`, remove evaluation
stars from the image available for star selection. Match the calibration
area per CCD and record the actual selected stars, including failures.
Compare the AutoProf `PSF_Image` stack and AstroPhot models with TorchSky
on the same detector grid. Score pixel flux fractions and encircled energy
against a frozen response, with one common normalization aperture and pixel
phase. Each stellar or galaxy profile product must identify its `track`,
and each reference channel must carry checksummed `truth`. A FWHM estimate
alone cannot satisfy this test. For forced galaxy
profiles, fix the center, ellipse geometry, radial grid, PSF, sky convention
and masks. Supply post-convolution truth in linear units so even negative
measured sky-subtracted bins remain in the comparison. Keep AstroPhot
fits using supplied PSFs separate from fits that infer the PSF jointly.

**HST predictive accuracy.** Use the [Stone et al. experiment](https://arxiv.org/abs/2511.19594)
and the released sampler's 32 × 32 ACS/WFC F814W FLT inputs. Freeze
science pixels, uncertainties, data-quality flags, exposure time, sky
information and the extra holdout mask. Hide evaluation pixels before
initialization, sky estimation and inference. Record model and template
provenance. Exclude train/test overlap in simulations. Compare against
AstroPhot's Moffat control and TorchSky's empirical fit on the same
response grid. Render each draw at the native phase before averaging.
For the two uncertainty tracks distinguish the targets explicitly.

* `acs_wfc_f814w_injections` scores inferred signal against the
  known noiseless signal, including the same fitted nuisance parameters.
* `acs_wfc_f814w_withheld_pixels` scores predictions including the
  measurement noise against hidden valid pixel values. Exclude detector
  defects from truth. Document which nuisance parameters are held fixed.

Both products must identify their `track`. The reference channel
`native_pixel_electrons` has unit `electron`, shape `[N]`, a checksummed
`truth` array, a `draw_count` of at least two and an ordered
`strata` list. Each list item has a unique `label` and a positive
`pixel_count` for a contiguous block on the frozen grid. Partition all
N pixels by source brightness and mask fraction. Supply checksummed arrays.

* HSTPSF supplies `[N, draw_count]` samples. Keep each draw coherent across
  the pixels of a star. Use this same format and budget for TorchSky when
  the reference channel's `torchsky_format` is `draws` or absent.
* For the direct TorchSky fit set `torchsky_format` in the reference and
  `format` on the TorchSky product channel to `mean_interval_90` before
  fitting. Its `[N, 3]` rows hold the predicted mean, 5th and 95th percentiles.
  Calibrate the interval on separate data. Point-only comparisons belong
  in `stellar_psf`.

Both sides receive mean bias and RMSE, coverage, width and 90% interval
score. For endpoints L and U and truth y, score each row as
`U − L + 20 max(L − y, 0) + 20 max(y − U, 0)`. Lower is better. For draws
the evaluator also reports the empirical
[continuous ranked probability score](https://scoringrules.readthedocs.io/en/latest/generated/scoringrules.crps_ensemble.html),
which is unavailable from three summaries. Check joint shape calibration
separately. Propagate coherent draws or shared fit covariance through the
same flux, centroid and morphology fit. Block uncertainty by star and visit.
Report training and calibration separately from cold and warm inference,
including sampler steps, memory, CPU/GPU hardware, throughput and total
time per field at matched accuracy. Wider-field and other-band transfer
require separate validation.

## Benchmark completion criteria

**Datasets and peers.** Use native pixels and freeze each instrument's full
science-detector roster, masks and active area. Give the methods the same
exposures and calibration information in each matched comparison. Record
which wavelengths, flux levels, scenes and detector states each result
covers. Keep the following campaigns as independent acceptance tests.

- **Extragalactic imaging and weak lensing.** Start with independent
  Euclid-like galaxy simulations and deep extragalactic native exposures
  with repeated visits. Include unresolved objects, compact and extended
  galaxies, star–galaxy blends, multicomponent colour gradients and
  wing-dominated neighbours. Put Piff, PSFEx, MCCD and WaveDiff predictions
  through the same downstream galaxy fit where the tool supports the
  instrument and calibration. Compare SourceXtractor++ with the same supplied
  PSF and separately with its usual PSFEx inputs. Include physical, hybrid
  and data-only torchsky arms. Measure per-band flux and colour error,
  tangent-plane centroid bias and RMS, size, ellipticity, mask sensitivity,
  uncertainty coverage, deblending failures and excess shear bias relative
  to an exact-PSF control. Freeze test galaxies and block uncertainty by
  independent sky region or visit. [Euclid Morphology Challenge](https://arxiv.org/abs/2209.12906) ·
  [SourceXtractor++ measurements](https://sourcextractorplusplus.readthedocs.io/en/latest/Measurements.html)
- **Dense stellar fields.** Use the six-exposure MegaCam mosaic for initial
  ablations, repeated DECaPS-East `griz` mosaics for ground-based transfer,
  and NIRCam and HST dithers for undersampled space images. Compare
  [standalone DAOPHOT/ALLSTAR](https://doi.org/10.1086/131977),
  [DoPHOT](https://astro.uc.cl/en/software-y-computacion/),
  [Andrew Dolphin's DOLPHOT](https://arxiv.org/abs/2402.03504),
  Photutils, an Anderson–King dithered ePSF, `hst1pass`/STDPSF,
  Piff/PSFEx through a common fitter, and the applicable native
  [crowdsource](https://github.com/schlafly/crowdsource) and SourceXtractor++
  catalogues. The optional IRAF implementation is scored separately from
  Stetson's standalone programs. Run IRAF DAOPHOT/ALLSTAR
  once its executable and configuration are verified. Score forced fits,
  blind detection and joint fitting with no isolated calibrators on their
  respective supported inputs. Report flux ratios, repeat photometry and
  astrometry, pixel-phase bias, separation error, completeness at fixed
  false-detection rate, and split/merge rates versus density, contrast,
  subpixel phase and saturation. Use independent artificial stars and real
  repeat measurements. [Anderson–King ePSF](https://arxiv.org/abs/astro-ph/0006325) ·
  [IRAF DAOPHOT](https://iraf.readthedocs.io/en/latest/tasks/noao/digiphot/daophot/index.html)
- **Detector effects and defects.** Compare raw or read-level simulation,
  standard pipeline corrections, and torchsky in forward modelling and
  downstream measurements. Test no correction, each correction and
  combinations on matched inputs. Use flat pairs and spots for
  brighter-fatter and intrapixel response, transfer-distance and background
  ladders for CTI, and ramps with known illumination histories for gain,
  nonlinearity, saturation, IPC and persistence. Include per-amplifier
  effects, distorted pixels and flat/QE errors. Inject hot/dead pixels,
  columns, cosmic rays, missing regions and imperfect masks at predeclared
  rates. Measure charge and aperture flux, centroid shifts, trail profiles,
  moments, flat covariance, residuals versus fluence and failure rate.
  Keep the raw, corrected and calibrated stage explicit to prevent duplicate
  corrections. Start from GalSim SiliconSensor, CALACS CTE, Detector1,
  STPSF and Pyxel in their documented regimes. [CALACS CTE](https://www.stsci.edu/hst/instrumentation/acs/performance/pixel-based-cte-corrections) ·
  [JWST Detector1](https://jwst-docs.stsci.edu/jwst-science-calibration-pipeline/stages-of-jwst-data-processing/calwebb_detector1) ·
  [Pyxel models](https://esa.gitlab.io/pyxel/doc/stable/tutorials/overview.html)
- **Extreme AO.** Reserve on-axis and off-axis SPHERE/ZIMPOL stars by
  sequence and guide distance. Compare PRIME and applicable TipTorch modes
  with equal access to telemetry, guide images and pupil information.
  Measure core and halo energy, residual speckle structure, flux and
  centroid over time. Test detection and post-detection companion fitting
  separately on rotating coronagraphic sequences. [PRIME on SPHERE/ZIMPOL](https://academic.oup.com/mnras/article/494/1/775/5815805)
- **Specialist instruments.** Use STPSF and HST library/optics peers for
  space PSFs, TipTorch/PRIME/P3 for off-axis AO, pyKLIP/PACO for coronagraphs,
  TRIPPy for trails, and DanceCam, multi-frame blind deconvolution and stack
  controls for low-count bursts. Use CASA/WSClean and the registered
  direction-dependent beam tools on matched visibilities, and MARX,
  SAOTrace/ChaRT and SIXTE on matched event simulations. Score radio flux,
  position and shape versus off-axis angle, frequency and sampling. Score
  X-ray event containment, astrometry and spectral redistribution versus
  off-axis angle, energy and count rate. Keep optical, detector and
  end-to-end quantities defined in the corresponding native units.

**Accuracy and cost.** Each campaign should measure the PSF itself on
reserved data, then swap PSFs through a common science fit, then compare
native pipelines where runnable. On the same support, record pixel residual
and likelihood, centroid, second and fourth moments, core and wing
encircled energy, residual spatial correlations and science bias. Report
paired uncertainty and failures by night, instrument state, CCD and
difficult subgroup. Use calibration-only selection, retain every required
CCD in the denominator, and report worst-CCD and equal-CCD scores.
Time calibration, rendering and catalogue fitting both separately and end
to end. Report cold and warm timings, sources or native pixels per second,
CPU threads, GPU model and precision, peak host/device memory and I/O.
Compare speed on the same hardware and at a common accuracy threshold.
Record CPU and GPU runs only for the modes each tool can execute.

**Execution order.** Collect the full-focal-plane MegaCam ablation and extend
the single-band galaxy measurement to overlapping, multiband scenes. Bring the strongest
options into the five-mosaic DECaPS-East pilot and the held JWST/HST
comparisons. Expand to the full season-held DECaPS cohort and specialist
datasets once the smaller runs recover the expected truth. Resolve and
record the `astroai/improc` image digest, real executable/import versions
and supported accelerator modes in every run. The image build tests
SourceXtractor++, PSFEx, Piff and Photutils. MCCD, WaveDiff, DOLPHOT,
standalone DAOPHOT, DoPHOT, crowdsource and IRAF DAOPHOT require
individual runtime verification and use pinned
specialist environments where needed. Image recipe: `dockerfiles/improc/Dockerfile` in the `canfar-containers` repository ·
[Specialist runner](#run-a-specialist-in-its-native-environment) ·
[Existing GPU operator measurements](#run-psf-scale-tests-on-canfar-gpus)

## Galaxy measurements with an empirical PSF

### Held-field flux comparison, 11 December 2026

Torchsky reduced fractional flux RMS by **18.9% against PSFEx** across
324 galaxies on four new simulated fields. Every field had lower RMS. Each
field draws stars, galaxies and noise from the same spatial PSF law. The
paired delete-one-field jackknife with a Student t critical value gives
an approximate 95% interval of −0.0415 to −0.00069 percentage points for
the difference. Only four independent fields support that interval.

| Calibration | Flux RMS (%) | Flux bias (%) | Centroid RMS (mas) | Radius RMS (%) | Ellipticity RMS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact response at anchor | 0.0853 | −0.00085 | 0.651 | 0.1021 | 0.002557 |
| PSFEx 3.24.2 | 0.1113 | +0.03505 | 0.926 | 0.3534 | 0.003439 |
| Earlier neural calibration | 0.1286 | +0.04828 | 0.745 | 0.1185 | 0.002735 |
| Neural calibration with pooled wings and block loss | **0.0902** | +0.00451 | 0.729 | 0.1037 | 0.002617 |

All methods used the same galaxy pixels and Gaussian galaxy fitter, with a
free centroid, radius, ellipticity, flux and constant sky. Calibration stars
had a known flat sky. PSFEx used quadratic spatial variation, recentering and
native sampling. The neural calibration pools noisy wing pixels toward a
monotone radial profile while retaining the high-signal asymmetry. Alongside
native pixel errors it penalizes coherent errors with equally weighted,
noise-standardized sums over 3 × 3 blocks. This is an extra training loss
on the same pixels. The L-BFGS limit also rose from 180 to 400 iterations.
The experiment tests the combined recipe on this simulator. Sky errors,
different optics and real galaxy structure remain open.

[Frozen protocol](../benchmarks/scorecards/20261211_galaxy_flux/protocol.json) ·
[Scores by field and size](../benchmarks/scorecards/20261211_galaxy_flux/scores.json) ·
[Individual measurements](../benchmarks/scorecards/20261211_galaxy_flux/measurements.json) ·
[Inputs and timings](../benchmarks/scorecards/20261211_galaxy_flux/provenance.json) ·
[Runner](../benchmarks/bench_psf_galaxy_flux.py)

**What accounts for the gain?** A post-hoc [equal-budget replay](../benchmarks/bench_psf_galaxy_flux_ablation.py)
crossed the two initializations with the two objectives on the same four
fields. All four fits had a 400-iteration limit. We checked the input hashes
and reproduced the original combined fit galaxy by galaxy.

| Initialization | Native pixels, flux RMS (%) | Native pixels plus blocks, flux RMS (%) |
| --- | ---: | ---: |
| Ordinary empirical stack | 0.10822 | 0.08994 |
| Pooled wing stack | 0.10748 | 0.09022 |

The longer fit improved the earlier baseline. The block term then reduced
flux RMS on every field with either initialization. The small effect of wing
pooling changed sign between objectives. These data support testing the
block term independently on new fields. The original preselected result
above remains the comparison against PSFEx.
[Equal-budget results](../benchmarks/scorecards/20261211_galaxy_flux/equal-budget.json)

### Original comparison, 11 December 2026

The four held simulations contain 324
galaxies, with 160 compact and 164 resolved. All fits returned a measurement.
The neural PSF had the smallest size and shape errors among the three learned
PSFs. PSFEx had the smallest flux error. The exact-PSF control uses the
underlying response law at each nominal anchor.

| PSF and galaxy estimator | Flux RMS (%) | Centroid RMS (mas) | Radius RMS (%) | Ellipticity RMS |
| --- | ---: | ---: | ---: | ---: |
| Exact PSF, common fit | 0.0954 | 0.584 | 0.1128 | 0.002538 |
| Torchsky, common fit | 0.1365 | 0.735 | 0.1330 | 0.002685 |
| Piff, common fit | 0.1217 | 0.805 | 0.3572 | 0.003484 |
| PSFEx, common fit | 0.1122 | 0.794 | 0.3660 | 0.003443 |
| PSFEx, native SourceXtractor++ | 0.1169 | 1.477 | 1.0309 | 0.009664 |

In the compact subset the radius errors were 0.143% for torchsky and
0.490% for PSFEx. In the resolved subset they were 0.123% and 0.174%.
The approximate paired 95% interval on the centroid RMS difference between
torchsky and PSFEx spans −0.176 to +0.058 mas. The corresponding interval
against Piff spans −0.142 to +0.002 mas. Each block resamples the stars,
galaxies and noise with the same underlying spatial law. Four blocks give
limited precision. These results leave the multiband, real-data and
complete-mosaic comparisons open.

[Paired scores and strata](../benchmarks/scorecards/20261211_psf_galaxies/scores.json) ·
[Inputs, model settings and CPU timings](../benchmarks/scorecards/20261211_psf_galaxies/provenance.json) ·
[Protocol](../benchmarks/scorecards/20261211_psf_galaxies/protocol.json)

**What improved.** A [controlled replay](../benchmarks/scorecards/20261211_psf_galaxies/initialization.json)
used the same calibration pixels, initial stellar positions, 41 × 41 grids,
optimizer budget, known calibration sky and galaxy pixels for two neural fits.
Switching from a two-pixel Gaussian start and ordinary logits to the stack
and scaled logit updates reduced flux RMS from 0.829% to 0.136%, centroid RMS
from 4.115 to 0.735 mas and radius RMS from 0.188% to 0.133%. Across the four
fields the RMS error in the fraction of light beyond five pixels fell from
0.812–0.834 to 0.096–0.101 percentage points. Piff had a smaller error on
that wing metric at 0.034–0.049 percentage points. The replay tests the
initialization and update scaling together. It cannot attribute the gain
to either change alone. [Replay code](../benchmarks/bench_psf_galaxy_initialization.py)

The [single-band experiment](../benchmarks/bench_psf_galaxies.py) uses
separate calibration and science exposures of the same spatially varying
PSF. Each realization has 100 calibration stars and 81 isolated galaxies
at disjoint detector positions on a 640 × 640 pixel detector. Both exposures
have a flat sky of 100 counts and independent Gaussian noise with standard
deviation 3 counts per pixel. The model has a narrow elliptical core and a
displaced broader wing with zero combined first moment. Convolution adds
intrinsic and PSF covariances before independent two-dimensional quadrature
over each pixel. Each galaxy has a Gaussian light profile and a random
subpixel phase. The integer anchor is known. The subpixel centroid, flux,
size and two shape components are fitted.

Source Extractor 2.28.2 measures calibration positions and vignettes. The
harness checks every selected vignette against the original image after sky
subtraction. PSFEx 3.24.2 uses native sampling, recentering and second-degree
spatial interpolation. Piff 1.7.0 fits a 21 × 21 PixelGrid at unit pitch
with a degree-two spatial basis and free stellar centroids. Each peer gets
the same input stars. PSFEx can reject stars internally. Torchsky fits a
41 × 41 neural spline grid with half-pixel pitch and 24 hidden units.
Its reference masses come from the calibration stack, with the lower limit
set by the noise of the stack. The fit profiles out positive stellar fluxes
and jointly refines positions for up to 180 L-BFGS steps.

All three PSFs and the exact response at each integer anchor pass through
the same Gaussian fit. It normalizes each finite native ePSF, convolves
by Fourier multiplication, and profiles out flux and constant sky in
27 × 27 pixels. The separate [SourceXtractor++ 1.1.0 fit](../benchmarks/_psf_sourcextractor.py)
uses the same PSFEx file and anchors with a fixed Sérsic index of 0.5.
It estimates a constant noise level internally, uses the supplied sky and
fits a 26 × 26 window. The explicit variance-map option crashed with this
macOS build. These differences matter when comparing the two fits with the
same PSFEx model. No galaxy detection or deblending is tested here.

The scored position is the fitted origin **plus the ePSF first moment**
in the 27-pixel crop, converted at 200 mas per pixel. This aligns the
photocentre convention across tools. Both PSFEx-based catalogues receive
the same shift at each anchor. The unadjusted origins remain in each
catalogue under `origin_east_mas` and `origin_north_mas`. The per-block
pixel residuals in provenance use the original, unaligned kernels and
therefore include origin differences.

Raw origin RMS was 0.771 mas for torchsky, 21.678 mas for Piff and
21.571 mas for PSFEx. The much smaller photocentre differences in the table
show why the two coordinates need separate reporting. PSFEx retained 352
of the 400 candidate stars. Median CPU calibration plus rendering times
per field were 34.4 s for torchsky, 7.5 s for Piff and 4.6 s for PSFEx.
These include engine-specific setup and exclude common catalogue extraction
and galaxy fitting. Other checks were running concurrently. Use dedicated
warm runs for speed comparisons.

Development used seed 381942. At unit knot spacing and with sky profiled
per calibration stamp, the neural flux RMS was 0.694% from a Gaussian
start with free positions and 0.667% with positions fixed. A calibration
stack and scaled updates gave 0.135% and 0.146% respectively. With free
positions and half-pixel knots, profiling sky gave 0.150% and using the
known calibration sky gave 0.111%. PSFEx automatic sampling without
recentering gave 0.547%, while the wider native-sampling model with
recentering gave 0.095%. An initial Piff fit fixing star positions gave
0.113%. The final runs allowed positional refinement for all three models.
Four additional development draws, 481104–481107, checked the centering
convention before the final four seeds. No development row enters the table.

Use the Pixi test environment with a non-editable subject installation,
Piff 1.7.0, GalSim 2.8.5, the two Astromatic executables and a separate
SourceXtractor++ installation. For the Astrorama macOS build the embedded
Python used NumPy 2.3.5 and Astropy 6.1.7. The native adapter accepts an
absolute executable path. Use fresh work and output directories.

```sh
pixi run -e test -- python -m benchmarks.bench_psf_galaxies --work /tmp/galaxy-inputs calibrate --seeds 481108 481109 481110 481111
pixi run -e test -- python -m benchmarks.bench_psf_galaxies --work /tmp/galaxy-inputs score --out /tmp/galaxy-scores
pixi run -e test -- python -m benchmarks.bench_psf_galaxy_initialization --work /tmp/galaxy-inputs --out /tmp/galaxy-scores
```

## Surface-brightness fluctuations and extended wings

The native likelihood models a common unresolved population across two
dithers. Its covariance includes the response of every kept pixel to every
independent stellar cell in a finite sky grid. The model removes one constant
sky per exposure. The generator draws Poisson numbers of equal-flux stars,
then independent detector counts and Gaussian read noise. The fitted
Gaussian likelihood uses the known smooth scene and expected detector
variance, a deliberate control for PSF error. Real observations also need
uncertainties from masking, sky modelling, galaxy subtraction and unresolved
contaminants. The FAST-SBF track requires a separate paired reduction.
[SBF measurement uncertainties](https://arxiv.org/abs/2403.14758) ·
[FAST-SBF](https://arxiv.org/abs/2510.20373)

Each simulation has 96 independent stellar realizations with two masked
9 × 9 native footprints and one shared PSF calibration per camera.
Fit the response on three blended stars with supplied positions and free
flux and sky. Compare a free Gaussian core, a four-Gaussian mixture,
a Gaussian plus a circular power-law halo, and a hybrid adding one learned
displaced elliptical Gaussian. Each uses the same 41 × 41 calibration
pixels. The wide calibration uses 97 × 97 pixels around the same stars
with the shared central measurements held fixed. The independent-dither
control drops the cross-exposure covariance. The exact-PSF control uses
the generator response. The fitted PSFs receive no simulated halo parameters.

Report the mean signed error relative to the injected fluctuation flux of
19, the RMS change relative to fitting the same images with the exact PSF
divided by 19, and the coverage of a nominal 95% likelihood-ratio region
on the trial grid. The first statistic includes population and detector
noise. The second isolates the effect of changing the response in a fixed
fit. The paired standard errors condition on one calibration and sky grid
per configuration. The symmetric and one-lobe cases informed development.
The split-lobe case uses a fresh seed and two displaced components that
the one-lobe fit cannot reproduce exactly.

**Measurements on 11 December 2026.** In the symmetric case the Gaussian
core gave −24.26% mean flux bias, the fitted power-law halo −1.89% and the
exact PSF −1.80%. With one displaced lobe, the circular halo gave +8.00%,
the hybrid +1.58% and the exact PSF +1.56%. The four-Gaussian mixture had
the lowest per-field RMS in both cases. These are different objectives
when realization noise dominates. [Symmetric](../benchmarks/scorecards/20261211_psf_sbf/symmetric.json) ·
[One lobe](../benchmarks/scorecards/20261211_psf_sbf/asymmetric.json)

On the split-lobe draw the core, four-Gaussian mixture, circular halo and
hybrid shifted the inferred flux by 24.42%, 1.45%, 8.97% and 5.32% RMS
relative to using the exact PSF. Widening the hybrid calibration lowered
that shift to 0.38%. The mean absolute error against injected truth changed
by +0.05 ± 0.49 percentage points (one conditional standard error).
The wide fit still had 31.95% per-field RMS error against truth and the
exact-PSF fit had 31.90%. The change measures sensitivity to calibration
support. Further tests need independent calibrations, galaxy populations
and real backgrounds. [Split-lobe scorecard](../benchmarks/scorecards/20261211_psf_sbf/split.json)

Run the [SBF benchmark](../benchmarks/bench_psf_sbf.py) with an installed
torchsky subject. Use `--geometry symmetric --seed 771211`,
`--geometry asymmetric --seed 771212` or `--geometry split --seed 771213`.

```sh
pixi run -e test -- python -m benchmarks.bench_psf_sbf --fields 96 --geometry split --seed 771213 --out /tmp/sbf-split.json
```

## WaveDiff and MCCD comparisons

### WaveDiff with a measured VIS passband

WaveDiff 3.2.0 and torchsky's multiscale neural ePSF use 96 shared noisy
training stars and 42 reserved stars in a simulated diffraction field. Both
receive the same source photon spectra and Euclid VIS throughput at 11
wavelengths. The optical truth uses an independently rendered obscured pupil
with spatially varying path errors. WaveDiff gets the pupil geometry as
instrument information. Each monochromatic crop is normalized on the common
21-pixel stamp before applying the photon weights. These runs use centred
native pixels and synthetic astronomical sources. [Fixture and runner](../benchmarks/bench_psf_wavediff.py) ·
[VIS throughput](https://svo2.cab.inta-csic.es/theory/fps/index.php?id=Euclid%2FVIS.vis) ·
[WaveDiff v3.2.0](https://github.com/CosmoStat/wf-psf/releases/tag/v3.2.0)

WaveDiff achieved 1.53% relative pixel RMS, 0.80% fractional size RMS and
0.00763 ellipticity RMS. The torchsky neural ePSF measured 5.52%, 1.63% and
0.02331 on the same stars. Both predictions cover all 42 reserved sources.
The known-shear comparison uses 42 galaxy rings and the same GalSim REGAUSS
estimator. With the exact PSFs it still gives pooled multiplicative biases
of about −10.3% and −19.2% in this fixture. The exact-PSF control identifies
a large estimator contribution to the absolute shear errors. [PSF scorecard](../benchmarks/scorecards/20261206_wavediff/score.json) ·
[Paired shear score](../benchmarks/scorecards/20261206_wavediff/shear_score_wavediff.json) ·
[Exact-PSF shear score](../benchmarks/scorecards/20261206_wavediff/shear_score_oracle.json)

Run `prepare`, `wavediff`, `torchsky` and `score` with the same `--work`
directory. `prepare` takes `--throughput` with the SVO profile `Euclid/VIS.vis`
in VOTable format. Fit with `--steps 150` for WaveDiff, which applies that
count in each of its two stages, and `--steps 450` for torchsky. Use an
isolated Python 3.11 environment for WaveDiff with TensorFlow 2.15.0. Its
released source hash and the arm64 dependency versions are recorded with
the result. [Execution record](../benchmarks/scorecards/20261206_wavediff/execution.json) ·
[Comparator environment](../benchmarks/scorecards/20261206_wavediff/wavediff-environment.json)

The 10 December ablation gives both optical models the same pupil samples
and evaluates the same frozen stars. The torchsky physical fit uses 14
pupil modes, each varying quadratically across the field. The hybrid fit
also learns a spatially varying, smooth correction in the pupil. Using
three focus starts selected on calibration pixels, the physical and hybrid
fits reached 5.74% and 4.42% relative pixel RMS, respectively. WaveDiff
remains at 1.53%. The hybrid fit reduced size and ellipticity errors versus
the empirical torchsky model, while its pooled shear errors increased.
These follow-up arms revisit the existing held stars. [Pupil ablation](../benchmarks/scorecards/20261210_wavediff_pupil_ablation/score.json) ·
[Hybrid shear result](../benchmarks/scorecards/20261210_wavediff_pupil_ablation/shear_score_torchsky_wavefront.json)

Up to 16 full-calibration L-BFGS iterations after the hybrid fit reduce
held pixel RMS to 4.36% and fractional size RMS to 1.07%. The optimizer
accumulates gradients over calibration batches. The model and regularizer
are the same as in the preceding hybrid fit. [Refined PSF score](../benchmarks/scorecards/20261210_wavediff_pupil_ablation/polished-score.json) ·
[Refined shear score](../benchmarks/scorecards/20261210_wavediff_pupil_ablation/polished-shear.json)

Two fresh draws keep the same pupil, optical-path field and passband, and
resample positions, spectra, noise and galaxy rings. With the same fit
settings, hybrid torchsky, WaveDiff and empirical torchsky gave relative
pixel RMS of 0.18%, 1.24% and 4.97% for seed `812009`, and 3.23%, 1.18%
and 4.99% for seed `812010`. The hybrid fit also had the lowest stellar
size and ellipticity errors on the first new draw. WaveDiff had the
lowest errors on the second draw and on the original draw. Both new draws
have absolute shear biases of order 10% to 20% with the exact-PSF control.
They test fit stability within one simulated optical field. [Three-draw summary](../benchmarks/scorecards/20261210_wavediff_fresh/summary.json) ·
[Hybrid campaign score, seed 812009](../benchmarks/scorecards/20261210_wavediff_fresh/seed-812009/campaign_score_hybrid.json) ·
[Hybrid campaign score, seed 812010](../benchmarks/scorecards/20261210_wavediff_fresh/seed-812010/campaign_score_hybrid.json)

Pass `--fixture-seed` to `prepare` to reproduce the new draws. Fit the
hybrid arm with `torchsky_wavefront --steps 150 --polish-steps 16` in the
same working directory. The `score` stage writes
`runs_torchsky_wavefront.json`, which `benchmarks.score_psf_campaign --runs`
uses to score the hybrid arm on both weak-lensing tracks.

#### Wavefront optimization and the shear control

With the same held VIS stars, staged fitting reached **0.192%** relative
pixel RMS on draw `63351` and **0.141%** on draw `812010`, compared with
**4.359%** and **3.228%** for the earlier hybrid. WaveDiff reached **1.532%**
and **1.175%**. Staging fits constant, linear and quadratic field terms for
each of three focus initializations and selects them using calibration pixel
error. The learned residual is projected off the piston and fitted pupil
modes. The new fit spends more optimization work on each start. These paired
results reuse the two earlier hard catalogue draws from one optical field.
The 90th-percentile held-star errors were 0.27% and 0.23%, compared with
2.47% and 2.27% for WaveDiff.
[Draw 63351](../benchmarks/scorecards/20261211_psf_accuracy/wavefront-staged-63351.json) ·
[Draw 812010](../benchmarks/scorecards/20261211_psf_accuracy/wavefront-staged-812010.json) ·
[Fixed-pixel optimizer matrix](../benchmarks/scorecards/20261210_wavediff_stability/matrix.json)

On the 42 rings of draw `812010`, the exact PSF gave noiseless REGAUSS
multiplicative biases of −7.92% and −16.59%. With the same galaxies, a
matched Gaussian forward fit through the native ePSF gave +0.20% and
−0.05%. The staged torchsky PSF shifted those two forward-fit biases by
+0.0066 and +0.0198 percentage points relative to the exact PSF. With sky
noise, the exact-PSF forward-fit biases were −3.15% and −1.63%. The
Gaussian morphology matches the simulated galaxies in this diagnostic;
the finite native ePSF is interpolated in Fourier space. [Paired shear control](../benchmarks/scorecards/20261211_psf_accuracy/shear-control-staged-812010.json)

Run the hybrid with `--staged-wavefront --steps 150 --polish-steps 16`.
Use `prepare --optics-seed` to add cubic field dependence and higher pupil
modes to the independent optical reference. The shape benchmark and galaxy
simulation use the same perturbed optical field for that draw.
With catalogue seed `812010` and new optical seed `710521`, the staged
fit gave **0.536%** held pixel RMS and **0.761%** at the 90th percentile.
The original WaveDiff arm gave **1.332%** and **2.169%**. The corresponding
staged torchsky and WaveDiff size RMS values were **0.117%** and **0.436%**.
Both fits still use quadratic field dependence. [New optical field](../benchmarks/scorecards/20261211_psf_accuracy/wavefront-optics-710521.json)

The same field also has a bounded WaveDiff projection-and-reset comparison
using 150 nonparametric updates per cycle for three cycles. That
configuration reached **11.95%** pixel RMS. The original WaveDiff arm
was stronger here. The published 12-cycle schedule and larger Zernike
basis remain a separate comparison. [Bounded projection score](../benchmarks/scorecards/20261211_psf_accuracy/wavefront-projected-wavediff-710521.json) ·
[Published WaveDiff schedule](https://arxiv.org/abs/2607.01032)

### MCCD on complete simulated and real mosaics

MCCD 1.2.4 in its hybrid global and local configuration and torchsky use the
same 800 calibration stars and 160 held stars across all 40 simulated CCDs.
MCCD achieved 0.20% equal-CCD fractional size RMS, versus 0.89% for
torchsky. MCCD also had lower RMS in both stellar ellipticity components.
On 40 held galaxy rings, torchsky had the smaller absolute $m_1$ (0.078%
versus 0.715%) and MCCD had the smaller absolute $m_2$ (0.152% versus
1.578%). This achromatic simulation supplies the same native images and
centres to both fits. [Per-CCD scorecard](../benchmarks/scorecards/20261206_mccd_synthetic/shapes.json) ·
[Paired shear score](../benchmarks/scorecards/20261206_mccd_synthetic/score_mccd.json) ·
[MCCD method](https://doi.org/10.1051/0004-6361/202039584)

The bounded local MCCD replay predicted all 1,026 reserved stars on
the real 40-CCD MegaCam exposure `2784453`. The same two observed stars
failed adaptive moments for both methods. On the 1,024 common measurable
stars, equal-CCD fractional size RMS was 72.11% for MCCD and 36.64% for
torchsky. MCCD had smaller ellipticity residuals in both components. The
local diagnostic uses reduced solver subiterations. [Bounded diagnostic](../benchmarks/scorecards/20261206_mccd_megacam_local/summary.json)

The 10 December CANFAR replay used the default MCCD solver iteration counts
and all 40 science CCDs. The same two of the 1,026 observed reserved stars
failed adaptive moments. On the 1,024 common measurable stars, equal-CCD
fractional size RMS was 84.33% for MCCD and 36.64% for torchsky. The median
signed fractional size errors were +42.70% and +6.77%. MCCD had smaller
equal-CCD ellipticity RMS in both components (0.1121 and 0.0373, versus
0.1172 and 0.0440). Torchsky had lower size RMS on every CCD. Size here is
the trace of the adaptive second-moment matrix. Both fits use shared
candidate stars and centroids from one exposure. Torchsky profiles flux
and background with inverse pixel variance. The MCCD arm uses the shared
aperture normalization and its default observation weights. [CANFAR scorecard](../benchmarks/scorecards/20261210_mccd_megacam_canfar/summary.json) ·
[Execution record](../benchmarks/scorecards/20261210_mccd_megacam_canfar/execution.json)

The CANFAR launcher fetches the original hash-verified CFIS exposure and
reruns the saved Gaia DR3 query in `/scratch`. It also accepts the cached
archive path for a replay with frozen inputs. The job emits a digest and
compressed per-star scorecard to the session log. [CFIS images](https://www.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/en/community/unions/MegaPipe_CFIS_DR3.html) ·
[CANFAR submitter](../scripts/canfar/submit_psf_mccd.py) ·
[Worker](../scripts/canfar/run_psf_mccd.sh) ·
[Scorecard collector](../scripts/canfar/collect_psf_mccd.py)

#### Empirical sharing across CCDs

The hierarchical neural ePSF separates continuous position and colour
features from regularized detector offsets. Its core and optional wing
grids use a joint positive flux convention and native pixel integration.
On the frozen 40-CCD MCCD simulation, the 360-step hierarchical core fit
gave **1.07%** relative pixel RMS compared with **2.49%** for the
360-step baseline. Equal-CCD size RMS was **0.406%** and **0.342%**,
respectively. The hierarchical core lowered both ellipticity errors.
The free wing grid increased pixel RMS on this approximately Gaussian
fixture. [Synthetic scorecard](../benchmarks/scorecards/20261211_psf_accuracy/mosaic-synthetic.json)

On a four-CCD synthetic crowded field with detector discontinuities and
wide wings, the hierarchical wing fit achieved lower pixel residuals and
higher faint-source flux errors than the original conditioned wing fit.
Adding an independent sky measurement equivalent to 512 blank pixels per
patch reduced the hierarchical faint-flux RMS from **2.08% to 1.36%** on
new visits and from **1.86% to 1.47%** on a new band and visits. The
conditioned wing baseline with the same sky measurement reached **1.30%**
and **1.39%**. These are forced blends with supplied centres and matched
pixel variances. [Free-sky score](../benchmarks/scorecards/20261211_psf_accuracy/repeated-crowded-detector-jumps.json) ·
[Sky-anchored score](../benchmarks/scorecards/20261211_psf_accuracy/repeated-crowded-sky-anchor.json)

The real `--mosaic-accuracy` run uses the same held stars and centroids
for Piff, Photutils, the baseline torchsky fit at two update budgets, and
the hierarchical core and core-plus-wing fits. It records shared stellar
shape support and results stratified by aperture signal-to-noise, nearby
catalogue sources, CCD edge distance and pixel phase. The forced blend
diagnostic measures response to a translated held native star inside a
six-pixel aperture under fixed variances, centres and sky basis. This
isolates aperture-flux error at separations of one to three pixels in
both detector axes. It uses observed stamps with measurement noise and
supplied companion positions. [MegaCam runner](../benchmarks/bench_psf_megacam_focal_plane.py) ·
[CANFAR submitter](../scripts/canfar/submit_psf_mccd.py)

#### Separate accuracy gains across repeated real exposures

The larger CANFAR ablation freezes six calibrated CFIS MegaCam $r$-band
exposures across five nights. The archived headers identify all 40 science
CCDs on every exposure. A shared Gaia DR3 query covers the active focal
planes. The worker verifies the original calibrated archive checksums and
uses `/scratch` for the images and fits. Each exposure gets its own fixed
calibration and held-star split. [Verified cohort](../campaigns/continuous_sky/protocol/in/psf_megacam_ablation_20261211.json)

The matched matrix fits detector offsets and wings in a two-by-two design.
With both enabled, a second two-by-two design varies independent blank-sky
information and calibration-only centroid refinement. A final arm adds
Huber pixel weighting. The external sky observation comes from a disjoint
24–40 pixel annulus with Gaia neighbour masks and an uncertainty estimated
across sectors. Held positions stay fixed throughout. The same 720-update
budget and calibration data apply to the empirical torchsky fits. Piff,
Photutils and MCCD receive the same native calibration sample.

The scorer retains paired shape and close-companion photometry effects,
weights exposures and CCDs equally, and groups uncertainty by observing
night. The overlap in sky footprint makes the uncertainty conditional on
the field. It preserves complete pairs when a third method fails and records
missing support in the full matrix. The photometry diagnostic uses supplied
companion locations and translated held native stamps. [Fit matrix](../benchmarks/bench_psf_megacam_focal_plane.py) ·
[Paired scorer](../benchmarks/score_psf_megacam_ablation.py) ·
[Original submission](../benchmarks/scorecards/20261211_megacam_ablation/launch.json) ·
[GPU retry with diagnostic retention](../benchmarks/scorecards/20261211_psf_full_plane/megacam-checkpointed-r2.json)

Collect each completed exposure while the run is active with
`scripts/canfar/collect_psf_mccd.py --mosaic-ablation --partial`. The final
collector accepts `--checkpoints` with that directory and checks recovered
report hashes against the paired score. Both modes take `--session` and
`--out`.

The local stress fixture independently integrates an asymmetric core and
wide wing over native pixels for 480 calibration and 160 held profiles
across 40 CCDs. The two fits share the same underlying photons, sky and held
profiles. The stressed calibration adds 0.16-pixel per-axis registration
error and three positive 25-sigma pixel outliers per calibration stamp.
Across two draws, detector offsets and wings reduced stressed held-profile
RMS from 10.97–11.63% to 2.45–2.49%. An independent sky anchor reduced it
to 2.34% on each draw and improved six-pixel encircled energy. Joint
centroid refinement from the first update raised pixel RMS to 2.83%.
Delaying centroid refinement until the last third gave 2.28–2.34%,
close to the fixed-centroid fit. Huber weighting with centroid refinement
increased profile RMS under both schedules. Forced two-pixel flux errors
depended on detector axis. The warm-up models are local follow-up arms,
outside the frozen CANFAR bundle. [Stress fixture](../benchmarks/bench_psf_megacam_ablation_synthetic.py) ·
[First synthetic score](../benchmarks/scorecards/20261211_megacam_ablation/synthetic-ablation.json) ·
[Second synthetic score](../benchmarks/scorecards/20261211_megacam_ablation/synthetic-ablation-replicate.json) ·
[Centroid warm-up scores](../benchmarks/scorecards/20261211_megacam_ablation/synthetic-centroid-warmup-replicate.json)

## Matched science measurements on 5 December

### Weak lensing with colour-dependent native PSFs

Piff 1.7's spatial and colour-conditioned PixelGrid and torchsky's data-only
neural ePSF use the same 108 noisy calibrators, 36 reserved stars and 32
intrinsic galaxy rings. The GalSim REGAUSS shear estimator receives matched
galaxies, masks, noise and centres. The paired torchsky-minus-Piff $m_1$
difference is +0.00683, with a conditional interval of +0.00551 to +0.00815.
The $m_2$ interval spans zero. An exact PSF gives about 0.1% noiseless
multiplicative bias. Fixing the PSF colour shifts the response about +5%
for blue and −7% for red galaxies. The result uses a single simulated
detector and supplied integrated galaxy colours. Both Piff campaign tracks
score with these controls. [Piff scorecard](../benchmarks/scorecards/20261205_weak_lensing_piff/campaign_score.json) ·
[DES Y6 method](https://arxiv.org/abs/2501.05781)

### Evaluate a complete MegaCam focal plane

For a mosaic comparison, freeze the roster of science detectors from the
native exposure and instrument configuration. Every claimed full-focal-plane
result must cover that roster on identical held-out stars. Report the number
of stars and failures on each CCD, equal-CCD and worst-CCD shape errors, and
residual correlations for pairs within and across detectors. Missing detectors
or failed measurements make that method's full-focal-plane score incomplete.

The CFIS/UNIONS $r$-band exposure `2784453p.fits.fz` covers CCDs `00` through
`39`, including the four outlying CCDs. The runner verifies native amplifier
identities and projects independent Gaia DR3 sources into every detector.
It uses `DATASEC` and the signed `DETSEC` to orient the stamps and locate their
centres in the focal plane. A deterministic split reserves every fourth
quality-selected star per chip quadrant in magnitude order. The fit uses the
remaining native stamps. The five methods receive the same sample and input
centres. These are Piff PixelGrid, a Photutils ePSF per CCD, and torchsky's
parametric Gaussian, empirical neural spline and Gaussian–spline mixture.
Gaia BP–RP conditions the Piff and torchsky models. The held measurements use
stellar shape and residual correlation, with galaxy shear calibration a
separate observable. [Full-plane benchmark](../benchmarks/bench_psf_megacam_focal_plane.py) ·
[CANFAR runner](../scripts/canfar/run_psf_megacam_focal_plane.sh) ·
[CFHT CCD layout](https://www.cfht.hawaii.edu/Instruments/Imaging/MegaPrime/specsinformation.html)

CANFAR job `yu5q5a6j` fit all five models on 2,832 calibration stars and
predicted all 1,026 reserved stars across 40 CCDs. GalSim's adaptive moment
measurement failed on the same two star IDs on CCDs 06 and 35 for every
method. The frozen-sample completion flag therefore records failure. The
paired diagnostic uses the 1,024 common measurable stars, with at least
20 on every science CCD. Equal-CCD fractional size RMS was 0.343 for the
per-CCD Photutils ePSF, 0.605 for the global Piff configuration, 0.404 for
the parametric Gaussian, 0.366 for the neural ePSF and 0.371 for the hybrid.
Photutils also had the lowest median absolute fractional size error
(9.71%) and median ellipticity error norm (0.0332). The neural ePSF had
the best size RMS of the three torchsky models. These errors are from a
single real exposure and a shared native stellar selection. The paired
sample is conditional on adaptive-moment success, and the Piff arm uses
one global colour-and-position polynomial. [Per-CCD scorecard](../benchmarks/scorecards/20261205_megacam_full_focal_plane_canfar/summary.json) ·
[Paired measurable stars](../benchmarks/scorecards/20261205_megacam_full_focal_plane_canfar/common-support.json)

For the earlier MegaCam configuration, CADC identifies four candidate
Polonskaya frames with the filters and durations reported in the TRIPPy
paper. The manifest links the complete calibrated mosaics and records the
target CCD and approximate location. The older filters use 36 illuminated
science CCDs. [Polonskaya archive manifest](../campaigns/continuous_sky/protocol/in/psf_polonskaya_megacam_inputs.json) ·
[TRIPPy validation](https://doi.org/10.3847/0004-6256/151/6/158)

### Learn across repeated crowded DECam mosaics

The frozen DECaPS-East archive cohort contains 1,707 native DECam exposures
in `griz` across 61 observing nights. Each exposure has a matched science
image, data-quality mask and weight map from the same processing bundle.
The products total 1.129 TB compressed. The original split assigns 709
exposures from 2021 to training, 182 exposures from disjoint 2021 nights to
model selection, and 816 exposures from 2023 to the season holdout. The older
overlapping Baade's Window B1 pointing adds a decade baseline and `u` coverage for a
separate transfer experiment. The pointing and detector boundaries change
in that transfer. The [bulge inventory](../campaigns/decam_baade_window/discover.py)
checks candidate pointings and the detector lists in sample exposures.
[Frozen metadata and splits](../campaigns/continuous_sky/protocol/in/psf_decam_east_20261205.json.gz) ·
[Archive query](../benchmarks/inventory_psf_decam_east.py) ·
[Survey characterization](https://academic.oup.com/mnras/article/519/3/3881/6835526) ·
[Overlap and observing epochs](https://arxiv.org/html/2611.26961v1#S2)

The scratch pilot uses five complete mosaics across both seasons and all
four bands. Archive HDU metadata show the same 61 active CCDs in each of
the 15 science, mask and weight products. CCD 61 was offline. The CANFAR
validator rechecks archive hashes, exposure identities and native geometry
on the downloaded files.
Use native CCD numbers to join the three products. Stream one exposure at a
time through CANFAR `/scratch`. For the full fits, partition the data by night
and stream one detector at a time into each training or prediction batch.
Keep CCD, amplifier and position labels on each pixel block and retain the
physical detector mask. Record exposure and model failures per CCD and keep
them in the denominator of the full-plane score. [CANFAR scratch launcher](../scripts/canfar/run_psf_decam_mosaic_stage.sh) ·
[Pilot product identities](../campaigns/continuous_sky/protocol/in/psf_decam_full_plane_pilot.json) ·
[Archive HDU roster](../benchmarks/scorecards/20261205_decam_repeated_crowded/archive-hdu-coverage.json)

**Season holdout after the pilot.** Two 2023 pilot exposures, 1179801 and
1179803, remove all 24 exposures from the observing night of 2023-03-03.
With the pilot as the sole declaration, the derived holdout has at most
792 exposures across 37 nights. The audit finds no shared archive product
MD5s across the derived splits among the 5,121 science, mask and weight
products. The mosaic stage verifies the downloaded bytes and active CCD
roster. [Derived split audit](../campaigns/continuous_sky/protocol/in/psf_decam_east_20261213_split_audit.json)

Reproduce the audit from the harness root.

```bash
protocol=campaigns/continuous_sky/protocol/in
audit=$(mktemp)
env -u PYTHONPATH PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  pixi run --as-is -e test -- python -m benchmarks.audit_psf_decam_east_split \
  --inventory "$protocol/psf_decam_east_20261205.json.gz" \
  --pilot "$protocol/psf_decam_full_plane_pilot.json" \
  --audit-out "$audit"
cmp "$audit" "$protocol/psf_decam_east_20261213_split_audit.json"
```

Repeat `--seen ROLE PATH` for other known exposures used in development.
Use `seen`, `calibration` or `tuning` as the role. Each file uses `schema: 1`,
`field: DECaPS-East` and a `visits` array. For an exposure in the frozen
inventory, a visit entry with only its `exposure_id` is sufficient. For an
exposure outside it, supply the observing `night` and `products` as in the
pilot. Pass `--selection PATH` with a JSON array of the exact proposed blind
exposure IDs. For an accepted selection, `--stage-manifest PATH` writes the
matching archive rows and CCD mask for the mosaic stager. The audit records
the selected IDs and input hashes. Unselected candidates remain reserved
for season evaluation.

**Joint response, scene and sky calibration.** The [paired DECam comparison](../benchmarks/scorecards/20261213_psf_joint_calibration/README.md)
fits visit-specific PSF corrections on 925 calibration pairs and evaluates
301 other pairs with independent fluxes on both visits. It also tests
withholding entire detectors from the corrections. A joint update to
Torchsky mesh lowered centred repeat RMS from 46.55 to 46.42 mmag, with
a worse 90th percentile. The archived Unit Huber profile with native
weights retained the lowest RMS of these shape fits. Piff retained the
lowest median absolute difference. Three stars account for roughly 46%
of the squared error in both fits and remain in the comparison.

**Inner PSF wings across detectors.** The [DECam wing replay](../benchmarks/scorecards/20261213_psf_decam_wing_transfer/README.md)
withholds the 5–8 pixel annulus from each stamp fit on both development
`r` visits. It compares archived Torchsky, PSFEx and Piff predictions
under the same background choices. With mesh subtraction, both Torchsky
responses had lower median weighted residuals than either peer on both
visits. The ranking changes in the tails. The original detection and
mesh use the full images, so this measures conditional ring prediction.
It cannot establish total flux accuracy or independent season transfer.

**In-visit multiband calibration.** The [pilot](../benchmarks/bench_psf_decam_multiband.py)
fits all 61 active CCDs of exposures 975918 (g), 975921 (i), 975928 (r),
1179801 (r) and 1179803 (z). Both seasons provide calibration pixels.
Keep these visits separate from any blind season-transfer evaluation of
the models developed here. Source Extractor supplies the same candidate
positions to all methods. Fixed sky cells with boundary buffers keep
training stars apart from evaluation stars across all exposures. The
runner checks the closest separation on the sphere. Each CCD contributes
up to 96 calibration and 40 held stars, distributed over four quadrants.
This evaluates bright, selected sources with known approximate centroids.

PSFEx and Piff fit each detector separately. The [neural ePSF](../benchmarks/_psf_decam_model.py)
shares information across detectors, visits and bands with detector
embeddings, position and categorical band and visit inputs. Three fits
compare a Source Extractor sky mesh, an independent local plane and that
plane with an additional loss on 3 × 3 sums. The neural models start from
a median stack and use robust residuals. Each evaluation profile is normalized
over 21 × 21 pixels. The common flux fit uses a tilted sky measured on
unsegmented pixels outside the stamp in a 47 × 47 cutout. It propagates
the full 3 × 3 covariance of the sky level and both gradients. For profile
`p`, sky-subtracted pixels `d`, weights `W`, plane basis `B = [1, x, y]`
and outer-fit covariance `S`, it minimizes
`(d − f p − B b)ᵀ W (d − f p − B b) + bᵀ S⁻¹ b` over flux `f` and the
three sky corrections `b`. A second diagnostic frees a constant sky.

The common reference is the sum of the plane-subtracted stamp. Blends,
noise and truncation affect that reference. Use the r-band repeats for an
independent check of consistency. Match mutual nearest held stars within
0.5 arcsec across CCD boundaries and subtract the median magnitude offset.
The [collector](../scripts/canfar/collect_psf_decam.py) checks the score
digest and rebuilds equal-detector summaries from individual CCDs. Missing
any method on any of 305 detector-visits or missing repeated measurements
prevents a complete score.

**Local adapter check.** The science, mask and weight files for 975918
passed their archive checksum and 61-CCD geometry checks. Fits on CCDs
1, 31 and 62 used 288 training and 120 held stars. The nearest train-to-held
distance was 7.23 arcsec.

| Model | RMS difference from stamp sum (%) | Relative pixel RMS (%) |
| --- | ---: | ---: |
| PSFEx | 11.48 | 22.86 |
| Piff | 6.96 | 19.45 |
| Torchsky, mesh | 5.80 | 18.98 |
| Torchsky, plane | 6.30 | 18.84 |
| Torchsky, plane and blocks | 6.33 | 18.89 |

These are checks on one g exposure. They establish neither absolute flux
accuracy nor full-camera performance.
[Local measurements](../benchmarks/scorecards/20261211_psf_full_plane/native-g-smoke.json) ·
[CANFAR resubmission](../benchmarks/scorecards/20261211_psf_full_plane/decam-griz-r2.json) ·
[Job status at last check](../benchmarks/scorecards/20261211_psf_full_plane/status.json)

### Two-visit DECaPS-East r-band photometry

The separate [local CPU comparison](../benchmarks/scorecards/20261211_decam_r_repeat/README.md)
used both complete r mosaics. All five profiles were available on each of
122 detector-visits. The 11,712 calibration stars and 4,880 held detections
were separated by at least 3.35 arcsec across the two exposures. Among the
held detections, 296 independent matches covered 57 of 61 active detectors.
All methods used the same stars without clipping. The primary statistic is
the RMS of the difference in magnitudes between visits after removing the
sample median for each method.

| Profile | Original RMS | Shift only | Shift and width | Shift and shape |
| --- | ---: | ---: | ---: | ---: |
| TorchSky mesh | 54.99 | 51.68 | 47.87 | 46.32 |
| PSFEx | 54.09 | 51.26 | 48.71 | 46.82 |
| Piff | 52.51 | 50.23 | 47.31 | 45.48 |

Values are in millimagnitudes. The original fit favored PSFEx over TorchSky.
The other three columns are an exploratory [common fitter replay](../benchmarks/bench_psf_decam_shape_modes.py).
The full fit adds two first and three second spatial differences of each
model PSF to its flux and sky design. Each difference is projected to zero
integral. The paired difference for TorchSky mesh minus PSFEx was −0.50
mmag with a 0.26 mmag delete-one-CCD standard error. Piff retained the
lowest PSF-fit RMS. Summing the full plane-subtracted stamp gave 45.24
mmag. Blending and real variability complicate interpretation of these
two-visit differences. A separate coverage check added five matched targets
on four CCDs after examining the counts. The ranking was unchanged.

Injections show why the modes are optional. A neighbor can be absorbed
as shape error. In crowded scenes test an explicit multi-source search
and compare the flux and centroid recovery as well as missed companions.
[Fit comparison](../benchmarks/scorecards/20261211_decam_r_repeat/shape-fit.png) ·
[All active CCDs](../benchmarks/scorecards/20261211_decam_r_repeat/shape/supplement.png) ·
[Known-flux controls](../benchmarks/scorecards/20261211_decam_r_repeat/injections.json) ·
[Catalog-free discovery](../benchmarks/scorecards/20261211_decam_r_repeat/discovery.json)

The [residual sky study](../benchmarks/scorecards/20261211_decam_r_repeat/sky/README.md)
keeps the same primary stars and PSFs. Adding an unconstrained plane per
star reduced outer pixel errors but raised TorchSky repeat RMS from 45.94
to 47.64 mmag. In controlled blends an omitted companion biased the inferred
wing light and a shared sky propagated that error to other stars. Test
companion recovery and extended light together with each new sky model.

### Structured sky and source detection

The [controlled study](../benchmarks/scorecards/20261212_psf_structured_sky/README.md)
varies the placement of the PSF in the diffuse-light model. In 512
two-visit injections, learning six modes after removing bright peaks gave
14.60% faint flux RMS, compared with 34.88% for direct image PCA and
12.19% for a known map rendered through each PSF. Compare map
truth, recovery of faint flux and the maximum profile likelihood ratio
over the entire companion search. Recalibrate thresholds on independent
null fields for each model. Repeat the full search on single stars with
incorrect wings, unresolved emission, detector defects and negative
controls without stars. Record false detections per searched area on
real mosaics. Use disjoint nights and fields to fit and test any learned
templates.

The separate `structured_background` comparison uses the
[Patrón and Regier method](https://arxiv.org/html/2612.12707v1) and
[author-linked code](https://github.com/gapatron/astro-background-modeling).
Record the version, trained parameters, foreground simulation, random seeds,
number of EM iterations, field split and computational cost. Freeze these
choices before inspecting test injections. Two semi-synthetic tests require
independent truth in every channel.

* `fixed_map_injections` estimates the background once per original field,
  then measures added stars away from known objects. This isolates the
  effect of an existing sky error on a common photometry fit.
* `refit_blended_injections` injects before inferring the sky and includes
  blends on filaments. This also measures how much new stellar light the
  estimator absorbs. Vary correlations between star density and diffuse
  emission to break the foreground simulator assumptions.

Match native sky electrons per pixel, annular Fourier power with the same
window, mask, DC removal and bin edges, and recovered over injected flux
at the same injection IDs. The evaluator compares each method with truth
and rejects a swapped track. Report power alongside real-space residuals
since power alone loses phase. A real optical to infrared cross-correlation
can serve as an additional diagnostic. It cannot supply pixel truth. The
controlled Torchsky study has no diffusion EM measurements.

The [installed residual learner](../benchmarks/scorecards/20261212_psf_residual_learning/README.md)
now accepts complete streams of native patches with a common visit layout.
On fresh fields with zero to five stars per training patch, using a peak
cutoff calibrated on separate structured blanks reduced faint flux RMS
from 24.90% for two subtractions to 18.40%. The replay of 301 real DECam
repeats across all active CCDs gave a different outcome. Adding six free
modes learned from star-centered fit residuals raised Torchsky RMS from
46.55 to 47.50 mmag. Preserve the mesh control and validate any change
on new fields. The two tests use different foreground fits and targets.

The [sky update study](../benchmarks/scorecards/20261212_psf_sky_cadence/README.md)
separates neighbour subtraction during training and measurement. On the
same DECam pairs, fitting the original six sky modes after passes 3, 6
and 9 gave 47.73 mmag with neighbours, compared with 48.63 when updating
every pass. Relearning the modes with the delayed schedule and measuring
only the central star gave 46.52 mmag, consistent with the mesh control.
On the same pixels with added companions, the neighbour fit greatly
reduced the response of target flux to the added light. Its preferred
sky schedule changed with the injection profile. Preserve the real
repeat and injection metrics separately.

### Discovery through unresolved light

The [unresolved population study](../benchmarks/scorecards/20261212_psf_unresolved/README.md)
puts the same population in both native visits before searching for
individual sources. With a calibrated core and halo the sky covariance
reduced fixed-position flux RMS from 32.75% to 24.22% on 128 injections.
The number of correctly located sources rose from 13 to 64, with one
versus five false alarms in 128 independent target-free fields. At five
observed false alarms on the retrospective curve the counts were 33 and 69.
The test permits at most one bright detection per field.

On simulated isolated galaxies, covariance learned from independent
sky patches helped when unmodelled correlated structure was present.
Transferring that calibration to fresh structured fields with point
sources gave 55 correct detections with four false alarms, compared
with 35 and seven for the physical covariance and 44 and five for the
empirical control. The hybrid gave the smallest fixed-position flux RMS
at 29.49%. This test kept the camera and sky distribution fixed.
On real DECam repeats, treating the power in bright-star residuals as
faint stellar variance worsened every PSF profile. The separate
calibration repeats retained the original mesh. Keep these controls
separate. Measure a population model on disjoint sky positions, using
the same masks, native sampling and selection in calibration and search.

### Spectra and sky structure on a common field

The [spectra and sky study](../benchmarks/scorecards/20261212_psf_sky_fields/README.md)
uses TorchGaiaXP to calibrate continuous Gaia DR4 spectra from CANFAR.
Torchsky integrates the photon response across the DECam r passband
for a three-knot correction to the spatial ePSF. On 149 held stars
with both releases, the DR4 minus DR3 repeat RMS was +0.029 ± 0.074
mmag. On the full 301 stars across 61 CCDs, the DR4-first model with
spectral and colour fallbacks scored 46.492 mmag. Piff scored 45.841
and PSFEx 47.015 under the same fitter. Test on independent nights
with per-CCD transmission before adopting the spectral correction.

Keep the mesh as the stellar baseline. Sky covariance measured at
independent positions improved when fitted jointly across visits,
but stellar repeatability remained poorer than with the mesh. Adding
a g image with a weight chosen on validation tiles improved r image
prediction in both visits. On the smaller Hubble and CFHT overlap,
using all references helped only one visit. Score pixel prediction
and stellar flux recovery separately.

### Detector gradients, calibration weights and unresolved companions

The [detector response study](../benchmarks/scorecards/20261212_psf_detector_response/README.md)
replays the same 301 DECaPS-East pairs with nine neural calibrations.
In a synthetic mosaic with strong spatial gradients, detector-specific
quadratic terms and training-centre updates reduce normalized PSF error
from 9.57% to 1.40%. On the real field, changing calibration weights
while retaining robust clipping had more impact on repeat RMS.
The resulting shape fit scored 45.73 mmag versus 45.84 for the Piff
profiles and 47.01 for PSFEx. The Piff difference is inconclusive.

A residual filter learned on 925 independent pairs with a constraint
on average neighbour leakage reached 8.21 mmag median absolute scatter.
Its simulated transfer test nearly doubled the primary flux error
for blends. A two-star fit recovered much of that light but frequently
added false sources at a fixed detection threshold. Require independent
source discovery, variable-source recovery and held-visit pixel tests
before adopting either photometry strategy.

### Extension to the full archive

Use a positive native ePSF with a fine core grid and coarse wing grid.
Their common mass normalization and centroid preserve the flux convention
across postage-stamp sizes. Condition the profile on focal-plane and
within-chip position, source spectrum or colour, and observed visit state
such as seeing, focus, airmass and parallactic angle when available. Use
shared parameters across chips and visits, with regularized chip and visit
corrections when calibration pixels support them. Compare a physical model,
the same model with learned corrections, a data-only predictor and versions
with individual condition groups removed. For the wavelength-resolved arm,
integrate against the photon spectrum and measured total transmission at
each position. Score held-band interpolation with an entire filter removed
from training. Broadband images constrain integrated shapes and can leave
multiple monochromatic wavelength responses consistent with the data.
[Native ePSF conventions](https://github.com/sfabbro/torchsky/blob/main/docs/models/psf-conventions.md#learn-a-neural-epsf-from-pixels) ·
[Measured DECam passband variation](https://doi.org/10.3847/0004-6256/151/6/157)

Run the same PSF test stars and source-flux solver with per-CCD,
colour-dependent Piff PixelGrid, PSFEx from reserved-split LDAC, and the
torchsky models. First measure prediction with only the metadata available
for a new visit. Then give each adaptable method the same disjoint guide
stars and measure the gain against traditional per-visit fits. Match on
stable sky source IDs and hold some IDs out of every visit's PSF calibration.
DECaPS2 colours and positions provide a prior from independent exposures for
catalogue-assisted fits. Use injections and repeat visits to assess accuracy,
since the released DECaPS2 catalogue itself was built with `crowdsource`.
Record the Piff star rejection, PSFEx sample selection, and effective
calibration count per CCD. Compare end-to-end blind crowded-field catalogues
with `crowdsource`'s native DECam pipeline and retain its default detection
and deblending as a separate arm. Require standalone DAOPHOT/ALLSTAR and
DoPHOT blind searches on the same footprint. Check an optional ALLFRAME
joint-visit result if a runnable distribution is available. [Piff DES Y6 recipe](https://arxiv.org/abs/2501.05781) ·
[PSFEx adapter](../benchmarks/_psfex.py) · [crowdsource](https://github.com/schlafly/crowdsource) ·
[Catalogue query](../campaigns/continuous_sky/protocol/in/psf_decam_east_reference.adql)

On crowded calibration patches, jointly render all neighbours and fit sky,
nonnegative fluxes and refined centroids. Generate catalogue seeds from
training images and compare with a catalogue-assisted arm. Hold all science
pixels out of PSF training and visit adaptation. Measure native-pixel
likelihood, core second and fourth moments, encircled energy and directional
wing residuals versus radius. For crowded photometry, report flux and colour
bias, scatter and interval coverage, astrometric repeatability, completeness,
false splits and merged blends. Use independent source injections with
multiple PSF generators alongside sky-matched repeat measurements. Stratify
by band, source brightness, blend separation, density, amplifier and chip.
Report equal-CCD and worst-CCD errors plus paired uncertainty obtained with
night and sky-region blocks. Keep throughput and memory measurements with
the fitted model and product identities.

The synthetic prerequisite fits blended scenes with two known positions,
per-image free fluxes and a fitted background. With the same optimizer and
training images, a conditioned core and wing fit reduced faint-source flux
RMS from 6.38% to 2.22% on unseen visits and from 4.81% to 1.98% when both
visit and band were unseen. The scorecard includes per-CCD measurements and
ablation of spatial, temporal and spectral features. The synthetic bands
measure interpolation between normalized wavelengths. The real archive
experiment uses the instrument throughput and carries the DQ mask through
the likelihood. [Synthetic benchmark](../benchmarks/bench_psf_repeated_crowded.py) ·
[Synthetic ablation scorecard](../benchmarks/scorecards/20261205_decam_repeated_crowded/synthetic.json)

### Broadband empirical PSFs in crowded fields

Train two equal-size neural ePSFs on the same native stars observed through
three overlapping passbands with supplied photon spectra. The chromatic arm
learns a continuous wavelength-conditioned shape under the spectral integral.
On 24 reserved stars in a new passband its pixel-fraction RMS was 0.00144,
versus 0.00256 for the achromatic control. Both models recovered four
injected sources across two close-pair patches without position catalogues.
The chromatic arm added zero extra detections, versus three for the control.
The two patch-wise held dither RMS values were 5.70 and 7.18 electrons for
the chromatic model and 8.82 and 7.55 for the control. Each patch supplies
one shared spectrum. These are synthetic tests with an independent
chromatic PSF generator. [Training and reserved products](../benchmarks/scorecards/20261205_broadband_empirical/score.json)

### AO propagation and withheld field angles

HCIPy 0.7.1 and torchsky agree to 3.75 × 10⁻¹⁶ in pixel flux fraction
over 24 simulated exposure, direction and wavelength combinations using
two frozen-flow layers and delayed mirror commands. The guide-only fit
recovered a mirror gain of 0.760015 for an injected 0.76. Maximum errors
on the held directions were 8.57 × 10⁻⁶ in Strehl and 3.53 × 10⁻⁶ in
encircled energy. P3 1.7.1 generated a shared residual OPD spectrum for
four on-axis H/K SCAO configurations. Maximum pixel differences were
8.33 × 10⁻¹⁷ against P3 and 1.02 × 10⁻¹⁶ against a separate pupil-pair
calculation. P3's native off-axis SCAO path raised a shape error. HCIPy
provides the off-axis synthetic evidence. Observed telemetry is a distinct
science track. [HCIPy result](../benchmarks/scorecards/20261205_hcipy_ao/execution.json) ·
[P3 result](../benchmarks/scorecards/20261205_p3_ao/execution.json)

### Direct imaging against pyKLIP forward modelling

An independent matrix DFT generates off-axis Lyot PSFs, speckle sequences
and blind injections. Propagated torchsky templates and the torch KLIP
derivative are compared with the installed pyKLIP forward model on the
same ADI frames and search grid. Both found 10 of 30 injections, all at
the highest contrast ratio, 3 × 10⁻³. Each found zero alarms on 30 blank
fields and three unmatched candidates on the injected fields. Detected
positions have 0.666 px RMS error and the median contrast error is −10.64%.
The two lower contrast groups had zero recoveries. The blank sample's
two-sided 95% upper false-alarm bound is 11.57%. [Synthetic scorecard](../benchmarks/scorecards/20261205_psf_direct_imaging/scorecard.json) ·
[pyKLIP forward modelling](https://doi.org/10.3847/0004-637x/824/2/117)

The 11 December replay fixes the accepted grid candidates and profiles
positive contrast over continuous positions within one pixel per axis.
The refit uses the science cube and nominal optical response. Across the
ten archived recoveries, centroid RMS fell from 0.666 to 0.094 pixel and
median absolute contrast error fell from 10.64% to 3.28%. Eight fresh
bright injections with the same frozen threshold yielded eight recoveries.
Centroid RMS fell from 0.541 to 0.148 pixel and median absolute contrast
error from 18.04% to 10.83%. Selection is fixed, so the result only tests
characterization of the original candidates. The attribution diagnostic
uses paired blanks and realized optics to isolate sources of error.
[Replay](../benchmarks/bench_psf_direct_imaging_flux.py) ·
[Per-companion results](../benchmarks/scorecards/20261211_psf_direct_imaging_flux/scorecard.json)

A separate CANFAR replay uses 61 public VLT/NACO L′ frames of β Pic and
the supplied PSF calibration. Both forward methods place β Pic b third
among 420 search sites, within 0.707 pixel of the tutorial position. Two
injections on the observed cube ranked first in both methods. Their
baseline-subtracted flux biases were −28.62% and −22.04%. This is a
single-cube, single-band recovery check. [CANFAR VLT/NACO scorecard](../benchmarks/scorecards/20261205_psf_direct_imaging_naco_canfar/vlt-naco.json) ·
[Public ADI inputs](https://vip.readthedocs.io/en/latest/tutorials/01A_quickstart.html)

### Curved trails with field-dependent optics

Integrate the native pixel response at the moving absolute source position
at each shutter node. Compare with TRIPPy 1.1.1 using the shutter-weighted
straight-line approximation to the same supplied motion and representative
Moffat width. Both fit the midpoint, source flux and sky on the same
pixels. The five one-second simulations include a stationary control,
straight trails, a shutter ramp, and strong curvature with a varying PSF.
On the last Poisson trial, absolute flux errors were about 0.53% and
23.49%, and midpoint errors 0.009 and 0.754 pixel, for torchsky and
TRIPPy respectively. A 48-node shutter rule and six-node per-axis pixel
rule kept torchsky's maximum native pixel fraction error under 6.2 × 10⁻⁹
against the refined independent integral. This tests the supplied-path
forward model with one noise realization per case. [TRIPPy scorecard](../benchmarks/scorecards/20261205_accelerated_trails_trippy/score.json)

### Sub-electron companion recovery in bursts

Four noisy simultaneous guides calibrate a spatially varying frame response
for simulated 64-frame blends. Compare full native Poisson inference with a
field-averaged response, exact Poisson sums over eight phase groups, and a
sharp-frame subset. On 24 injected pairs at 0.22 companion electrons per
frame, detections were 12, 3, 8 and 6 respectively. They produced 3, 3, 6
and 5 false detections on 48 separate blank-companion trials. The median
absolute flux error of the field-conditioned fit was 0.110 electrons per
frame and its median absolute modulation error was 0.115. Trial positions
are supplied, and the guide estimates assume Gaussian profiles. The public
DanceCam repository provides figure code. A matched execution of the full
inference model requires its implementation and weights.
[Burst scorecard](../benchmarks/scorecards/20261205_burst_blends/score.json) ·
[DanceCam code availability](https://arxiv.org/html/2405.05250v1)

## Integrate a chromatic PSF through a measured passband

The GalSim 2.8.5 comparison uses the packaged STScI WFC3/IR F160W total-throughput table, with the table's stated thinning and piecewise-linear interpolation. It renders blue and red point sources and a compact galaxy with a 0.65 nm Gaussian emission-line width (sigma) near the stamp edge. All cases have wavelength-dependent image width and centroid. The comparison preserves aperture losses and reports native-pixel electron counts. An independent reference integrates closed-form Gaussian pixel fractions using adaptive wavelength quadrature.

Across 867 native pixels, torchsky's maximum error against the reference was 1.27 × 10⁻⁹ electrons. On this emission-line galaxy, GalSim's default wavelength sampling on the supplied band knots overestimated the retained electron count by 41.3%. Inserting wavelength samples while preserving the same passband reduced the retained-flux error to 2.93 parts per million and the maximum pixel error to 3.53 × 10⁻⁴ electrons. The scorer uses this refined GalSim product. The sparse-grid result is kept as a separate sampling diagnostic. The fixture prescribes Gaussian optics and uses measured throughput. Spatially varying optics, measured galaxy spectra and shear require separate tests. [Execution and convergence](../benchmarks/scorecards/20261202_galsim_chromatic/execution.json) · [Scored products](../benchmarks/scorecards/20261202_galsim_chromatic/score.json) · [GalSim chromatic profiles](https://galsim-developers.github.io/GalSim/_build/html/chromatic.html)

```sh
pixi run -e test install-subject ../torchsky
pixi run -e test -- python -m pip install --no-deps --no-index /path/to/lsstdesc_coord-1.3.1-py3-none-any.whl /path/to/galsim-2.8.5-cp313-cp313-macosx_14_0_arm64.whl
pixi run -e test -- python -m benchmarks.bench_galsim_chromatic \
  --galsim-wheel /path/to/galsim-2.8.5-cp313-cp313-macosx_14_0_arm64.whl \
  --out /tmp/new-galsim-chromatic
pixi run -e test -- python -m benchmarks.score_psf_campaign \
  --runs /tmp/new-galsim-chromatic/runs.json --case chromatic_response --tool galsim
```

## Reproduce the bounded Photutils comparison

```sh
pixi run --as-is -e phase0-astrometry-portable -- python -m benchmarks.bench_photutils_epsf --json-out /tmp/photutils-epsf.json
pixi run -e test -- python -m benchmarks.score_psf_campaign --case epsf_gaussian_contract
```

The first command runs the installed Photutils EPSFBuilder and torchsky GaussianPixelResponse on the same dithered standards. Each model feeds a common fitter on a held-out two-source blend with supplied approximate positions. The second command checks the saved [scorecard](../benchmarks/scorecards/20261127_photutils_epsf.json) with its original tolerances and measurement identities. The fixture is noiseless and Gaussian, giving the Gaussian model a matched response family. This comparison measures sampling and fitting on that fixture. It uses isolated calibration standards.

## Compare reserved star shapes with Piff

The bounded single-detector fixture fits 36 monochromatic, noiseless star
stamps at nine detector positions and predicts 12 reserved stamps at six
different positions and phases. Both methods receive the training
centroids. Independent pixel quadrature integrates a continuous elliptical
Gaussian with field-dependent size and shear. Piff 1.7.0 uses Gaussian
profiles with first-order spatial interpolation. Torchsky fits a bilinear
positive spline ePSF. The Gaussian family matches the generator.

On the reserved stars, fractional size RMS was 0.0196% for Piff and 1.47%
for torchsky. Ellipticity component RMS was (0.000228, 0.0000224) for Piff
and (0.0112, 0.0192) for torchsky. This fixture measures native stellar
second moments at reserved phases and positions. Galaxy shear, source
colour, fourth moments and spatial correlations require the full lensing
tracks. [Diagnostic runner](../benchmarks/bench_piff_reserved_stars.py)

The diagnostic uses an isolated venv created via Pixi's test environment
with `--system-site-packages`, the installed torchsky subject, GalSim 2.8.5,
and Piff 1.7.0. Run from the harness checkout.

```sh
OMP_NUM_THREADS=2 pixi run -e test -- /path/to/piff-venv/bin/python \
  -m benchmarks.bench_piff_reserved_stars --out /tmp/new-piff-reserved-stars.json
```

The saved product contains all reserved predictions, truth, and runtime
identities. [Piff diagnostic result](../benchmarks/diagnostics/20261202_piff_reserved_star_shapes.json)

### Compare Gaussian, deformable, and neural models

The matched diagnostic adds Piff PixelGrid, torchsky's affine elliptical
Gaussian, and a neural ePSF trained from uniform knot masses. Run the same
procedure on an affine elliptical Gaussian and a synthetic PSF with
field-dependent asymmetric wings. Independent continuous pixel integration
sets truth. Each case has 36 calibration stamps, 12 reserved stars and
four known-shear galaxies. The shared galaxy estimator fits shear and flux
with supplied Gaussian morphology, size and centroids. Its pixel-lattice
convolution error is measured with the truth point-source PSF.

The affine Gaussian recovers its matched fixture to numerical precision.
On asymmetric wings, held-out pixel-fraction RMS was 0.000344 for Piff
PixelGrid, 0.000383 for the torchsky bilinear spline, and 0.000389 for the
neural model. The neural model reduced the spline's 5.5-pixel aperture
error from 0.00434 to 0.000988, with larger size error. The report retains
centroid, ellipticity, fourth-moment and shear errors. This diagnostic uses
synthetic monochromatic images and a fixed galaxy family. The formal
known-shear and reserved-star tracks also require their full controls.
[Matched shapes result](../benchmarks/diagnostics/20261202_piff_matched_psf_shapes.json)

```sh
OMP_NUM_THREADS=2 pixi run -e test -- /path/to/piff-venv/bin/python \
  -m benchmarks.bench_psf_matched_shapes --out /tmp/new-matched-shapes.json
```

Add `--warped-template` to also learn a shared three-component template
and its field-dependent deformation. This fit fixes one component's
template width and the overall photocentre to anchor the fit. On the
asymmetric fixture it improved fractional size RMS to 4.16%, compared
with 8.86% for the bilinear spline and 11.29% for Piff PixelGrid. Its pixel
RMS was higher at 0.000522. Across the four galaxies, the warped model's
shear RMS was (0.000734, 0.00259) versus (0.00536, 0.00149) for Piff
PixelGrid. The two shear components favour different models in this
small test. [Warped-template result](../benchmarks/diagnostics/20261202_piff_warped_psf_shapes.json)

## Test transfer of a data-only ePSF

Pretrain the neural ePSF on 48 stars from each of four synthetic detectors.
Use 12 stamps to calibrate a fifth detector, then evaluate on 72
independently generated stars at reserved subpixel phases. Compare the
same architecture with pretraining followed by adaptation, pretraining
alone, and fitting from scratch. Adapted and scratch models receive the
same target calibration data and 70 target updates. The model receives
detector positions and wavelength and learns the shape directly from
native pixels. The comparison uses no optical PSF prior.

On the fifth detector, pixel-fraction RMS was 0.001745 after adaptation,
0.002499 zero-shot and 0.005777 from scratch. Blind flux RMS was 1.97%,
3.90% and 8.17% respectively. Blind centroid RMS was 0.0225, 0.0152 and
0.0553 px, so zero-shot was best for that endpoint. The transfer result
applies to these simulated detectors and the fixed calibration budget.
[Transfer scorecard](../benchmarks/scorecards/20261202_empirical_psf_transfer/results.json)

### Apply the transferred response to blends without a catalogue

Freeze the zero-shot, adapted, and scratch neural responses. On four
independent synthetic blends and one blank, give the native finder two
dithered images and a geometry-only search grid. Fit positions, fluxes,
and backgrounds. Score the catalogue against independent truth and
predict the third dither with the fitted scene held fixed.

All three methods matched 9 of 9 stars within 0.6 pixel and made no
detections on the blank. The adapted, zero-shot, and scratch models
produced 1, 2, and 10 unmatched detections, with withheld stellar-signal
RMS of 4.14, 6.79, and 12.72 electrons per pixel. Zero-shot had the lowest
matched flux RMS at 9.1%, compared with 19.9% for adaptation and 36.1%
from scratch. One accepted split in the adapted fit added a spurious
component in the tight red pair. These few fields show how prediction
and parameter recovery can rank models differently.
[Catalogue-free crowding scorecard](../benchmarks/scorecards/20261202_empirical_psf_crowding/results.json)

### Compare calibration objectives and wing support

Train the same neural ePSF with either profiled least squares or the
conditional photon likelihood. Use 36 calibration stamps with Poisson
draws at 12,000 expected incident photons per source, and 32 fresh
positions and phases per truth case. The fixture supplies calibrator
centres and omits background and read noise. Conditioning on the recorded
photon count profiles out each flux. The fit uses a fixed probability
floor of `1e-12` outside compact support to evaluate the log
likelihood. Both objectives receive 240 Adam updates.

With a 19 × 19 spline basis, conditional likelihood reduced fractional
size RMS from 17.10% to 0.58% on Gaussian stars and from 10.51% to 1.07%
on asymmetric wings. On asymmetric wings, expanding the likelihood fit
to 27 × 27 reduced the 5.5-pixel aperture-energy RMS from 0.00184 to
0.000447 while increasing size RMS to 2.03%. The larger least-squares
fit had 37.85% size RMS at the same update budget. The scorecard records
all objective and support combinations.
[Neural objective scorecard](../benchmarks/scorecards/20261202_neural_psf_objectives/results.json)

```sh
OMP_NUM_THREADS=2 pixi run -e test -- python -m benchmarks.bench_psf_neural_objectives \
  --out /tmp/new-neural-psf-objectives.json
```

## Fit a PSF without isolated stars

Both methods start from the same four dithered images per field and the information that each field contains two stars. They find initial positions from the pixels. Torchsky jointly estimates a shared core and halo, both stars' positions and fluxes, and a background across 12 calibration fields. Photutils alternates joint fits with EPSFBuilder updates on neighbour-subtracted stamps. Every stamp originates in a blended image. The models use the same downstream two-source fit on eight separate evaluation fields. A fifth native dither tests their predicted pixels with the sky, positions and fluxes fixed.

```sh
pixi run --as-is -e phase0-astrometry-portable -- python -m benchmarks.bench_psf_crowded --out /tmp/new-psf-crowded
pixi run -e test -- python -m benchmarks.score_psf_campaign --runs /tmp/new-psf-crowded/runs.json --case crowded_field --track zero_isolation --tool photutils_epsf
```

The neighbour contributed at least 11.36% of the expected stellar electrons in every calibration aperture and 13.55% in every evaluation aperture. Both methods recovered both stars in all eight evaluation fields. Primary-centroid RMSE was 0.0604 px for torchsky and 0.0250 px for Photutils. Their paired difference was +0.0353 px (approximate 95% field-jackknife interval +0.0152 to +0.0554 px, conditional on the shared calibration set). Flux-ratio biases were +2.07% and +1.02%. Mean pixel RMS on the withheld dither was 7.43 and 6.98 electrons, against 7 electrons of injected noise. The shared two-star count, constant PSF, known dither offsets and additive Gaussian noise define this fixture. The injected PSF had a rotated core. The torchsky model used an axis-aligned core. Unknown source counts and field-dependent PSFs require separate experiments. [Scored blend measurements](../benchmarks/scorecards/20261128_crowded/scores.json) · [Observing and fitting assumptions](../benchmarks/scorecards/20261128_crowded/protocol.json)

## Discover sources with unknown positions and counts

This experiment supplies only calibrated pixel arrays, dither offsets, a noise scale and a previously fitted PSF to the source finder. The same finder runs with torchsky and Photutils ePSFs. It searches from the first to the last pixel centre, allows an empty catalogue, and considers additions, splits, removals and merges up to a five-source computation limit. Positions, fluxes and background are fitted jointly on three images. A fourth image selects the catalogue. A fifth measures out-of-sample pixel error.

Development fields determine the penalty per added source and the choice between two torchsky calibrations. Both the axis-aligned and rotated core models use the same 12 independent calibration fields as Photutils. The rotated core plus halo can represent the nominal simulator PSF. Its shape parameters are learned from pixels. On the separate asymmetric-single stress test, a displaced optical lobe conserves flux and photocentre and gives both methods a PSF mismatch. The preset development budget is 0.10 spurious detections per field, applied across the full sample, blank fields and asymmetric single stars. Keep the evaluation fields unopened until the operating points are saved. Compare the fainter member's recovery across both separation and flux ratio, signed flux bias, centroid errors, and the coverage of conditional flux intervals. [Frozen rotated calibration](../benchmarks/scorecards/20261129_blind_calibration/calibration.json)

```sh
pixi run --as-is -e phase0-astrometry-portable -- python -m benchmarks.bench_psf_blind --phase development --out /tmp/new-blind-psf
pixi run --as-is -e phase0-astrometry-portable -- python -m benchmarks.bench_psf_blind --phase evaluation --out /tmp/new-blind-psf
pixi run --as-is -e test -- python -m benchmarks.score_psf_campaign --runs /tmp/new-blind-psf/runs.json --case crowded_field --track blind_source_search --tool photutils_epsf
```

**Measured on 29 November 2026.** Development selected the rotated core for torchsky. Both finalists chose a penalty of 256 in units of selection-image chi-square per source. Across 40 new fields torchsky found 54 of 67 sources (80.6%) and Photutils found 55 (82.1%). Both had zero spurious detections, including on five blanks and five asymmetric single-star controls. The additional Photutils match occurred in a field with at least three stars. The approximate paired 95% interval for the completeness difference (torchsky minus Photutils) spans −4.43 to +1.44 percentage points. On matched stars, centroid RMS was 0.111 versus 0.100 px, and mean fractional flux bias was +1.36% versus +1.23%. Conditional one-sigma flux intervals covered 28/54 and 30/55 matched sources. One selected torchsky fit reached the 45-evaluation limit and is included. [Blind scorecard](../benchmarks/scorecards/20261129_blind_crowded/scores.json) · [Selected torchsky catalogues](../benchmarks/scorecards/20261129_blind_crowded/torchsky.json)

**What limited companion recovery.** Each separation–contrast bin contained five pairs. Both methods recovered four brighter secondaries in close pairs and all five in wide pairs. Both missed all ten secondaries with flux ratios 0.12–0.30. Every one of those ten fields had a two-source proposal: torchsky's improvement in selection-image chi-square over a one-source fit ranged from 26.3 to 249.1, below the frozen penalty of 256. The need for the penalty was visible on development fields. A penalty of 128 recovered 50 development sources for either finalist but produced two false companions on the four asymmetric single stars. A penalty of 256 recovered 43 and produced none. This experiment isolates a tradeoff between unmodelled PSF asymmetry and faint companions. A useful independent test would include detector-fixed asymmetry and multiple roll angles, so that the sky separation and optical lobe move differently on the detector. [Development operating points](../benchmarks/scorecards/20261129_blind_crowded/development.json) · [Field classifications and injected sources](../benchmarks/scorecards/20261129_blind_crowded/reference.json)

### Compare independent catalogue discovery

Use a known stationary Gaussian PSF on a separate synthetic single-exposure
fixture. Photutils 3.1.1 StarFinder uses the pixel-integrated PSF as a
finite search template. Torchsky searches and refits through its native
likelihood. Each method chooses a threshold on the same 20 development
blanks. The evaluation contains 20 fresh blanks and eight fields per
source stratum. Neither method receives positions or counts.

Both methods found all eight single stars. At 0.65-pixel separation,
torchsky matched 16 of 16 stars and StarFinder matched eight within the
0.5-pixel tolerance. On evaluation blanks, torchsky emitted three false
sources and StarFinder one. Only StarFinder met the 0.10 false-sources
per blank target on the reserved sample. The torchsky fit accepted zero
topology changes on these fields. The diagnostic compares source finders
under a matched PSF. The separate native blend tests exercise split, merge,
and remove moves. [Independent discovery result](../benchmarks/scorecards/20261202_independent_discovery/execution.json)

### Recover a variable source and its constant neighbour

The [fixed-position control](../benchmarks/scorecards/20261213_psf_variable_blends/README.md)
separates light-curve fitting from the [catalogue-free search](../benchmarks/scorecards/20261213_psf_variable_blend_search/README.md).
Both use a known period and calibrated responses. Fit nine simulated
visits and predict flux at four other phases. Compare match counts as
well as flux errors and interval coverage on the common matched stars.

The [paired visit-flux check](../benchmarks/scorecards/20261213_psf_nonnegative_visit_search/README.md)
repeats the search on 128 scenes with signed and nonnegative training
visit predictions. Rejecting negative trials removed a false split at
2.60 pixels but cost one real companion at 0.95 pixels. These are reused
development scenes at a fixed improvement threshold. A blind comparison
needs separate calibration of false detections, including any period search.

The [unknown-period experiment](../benchmarks/scorecards/20261213_psf_period_search/README.md)
keeps positions fixed but withholds variable identity and frequency.
It tests 61 frequencies per star and fits the period again with a
constant neighbour if exactly one star passes. At 0.95 pixels it selected
31/32 bright variables and 13/32 faint variables on the frequency grid.
It flagged at least one member of 6/128 pairs of constant stars.
That false-positive check excludes catalogue discovery.

## Test whether camera roll separates faint companions from PSF structure

Give the fixed-roll and two-roll strategies the same scene, the same five exposures, the same sky-coordinate noise draws and identical first three images. The fixed strategy holds the camera at 0°. The other rotates the square detector by 90° for the fourth and fifth exposures. Transforming the native data to common pixel order is an exact permutation in this experiment. The simulator records edge losses per source and exposure. Both strategies inherit the rotated torchsky core and the Photutils ePSF from the previous calibration.

The common first three images generate and fit a single list of candidate catalogues for each method. Each observing arm selects a catalogue on its fourth image, then predicts its fifth. Both ordinary and asymmetric detector PSFs occur in binary and higher-multiplicity fields. On 48 development fields, choose a penalty for each method and arm with the previous false-source rule. Use 64 fresh fields to score the change in recovery of secondaries with flux ratios 0.12–0.30. The same-source pairing gives the numbers gained and lost when the detector turns. A secondary analysis reapplies the fixed-roll penalty to both arms.

```sh
pixi run --as-is -e phase0-astrometry-portable -- python -m benchmarks.bench_psf_roll --phase development --out /tmp/new-psf-roll
pixi run --as-is -e phase0-astrometry-portable -- python -m benchmarks.bench_psf_roll --phase evaluation --out /tmp/new-psf-roll
```

**Measured on 30 November 2026.** For torchsky and Photutils alike, the two-roll strategy recovered 12 of 16 low-contrast secondaries (75%), compared with 5 of 16 at fixed roll (31%). The seven additional matches were gains on the same underlying sources, with no losses. The paired change was +43.75 percentage points (approximate 95% interval +18.6 to +68.9 points). Both methods went from 95/108 to 104/108 stars recovered. Torchsky's spurious detections fell from four to one and Photutils' from five to one across 64 fields. Both fixed-roll catalogues produced a false companion on one of the eight asymmetric single-star fields, exceeding the 0.10 per-field control budget. The rotated catalogues had zero on those controls and zero on the eight blanks. A larger control sample is needed to establish the population rate. [Paired recovery and false-source results](../benchmarks/scorecards/20261130_roll/scores.json)

The role of the threshold matters. Using the fixed-roll penalty of 128 for both strategies gave 5/16 faint secondaries at fixed roll and 6/16 with the turn. Independent development calibration admitted a lower penalty of 8 with the turn, which gave 12/16 on the blind sample. The improved recovery came with a higher mean fifth-image pixel RMS for torchsky (7.30 to 7.66 electrons) and Photutils (7.30 to 7.67 electrons). Their rolled one-sigma flux intervals each covered 41/104 matched stars. Thus the catalogues tie on the primary recovery measure in this synthetic experiment, and both understate flux uncertainty. [Common-penalty catalogues](../benchmarks/scorecards/20261130_roll/execution.json) · [Development decisions and thresholds](../benchmarks/scorecards/20261130_roll/protocol.json)

To rescore either observing arm through the main campaign, pass its `fixed/runs.json` or `roll90/runs.json` with `--case crowded_field --track blind_source_search --tool photutils_epsf`. The paired study is an additional dataset for that comparison. It does not add another independent software comparator to the inventory count.

## Reproduce the injected-trail and low-photon measurements

The measured CPU environment used an installed torchsky 0.4.0 wheel. The trail generator also requires TRIPPy 1.1.1 to be importable in the selected environment. Its protocol records the Moffat optics, shutter, aperture correction and shared image-derived motion estimate. Across four three-epoch sequences, three moving and one stationary, mean signed flux bias was +0.179% for torchsky, +0.743% for the TRIPPy trailed profile and +0.088% for the TRIPPy pill. Only flux estimation was independent across methods. [Trailed-profile result](../benchmarks/scorecards/20261128_trails/score_trippy_tsf.json) · [Pill-aperture result](../benchmarks/scorecards/20261128_trails/score_trippy_pill.json)

```sh
pixi run --as-is -e phase0-astrometry-portable -- python -m benchmarks.bench_psf_trippy --out /tmp/new-psf-trails
pixi run -e test -- python -m benchmarks.score_psf_campaign --runs /tmp/new-psf-trails/runs.json --case trails --track injected_trails
```

The video generator compares native-frame Poisson fitting, a registered stack and lucky imaging on the same guide-calibrated synthetic bursts. Each method used its own threshold set on 40 development blanks. At 0.35 source electrons per frame, completeness was 12/12, 12/12 and 10/12 respectively. Across 48 held-out fields spanning both tested flux levels and blank controls, false detections per field were 0.104, 0.167 and 0.104. All exceeded the preset 0.10 budget. The saved products include detections over the full search region, forced variability amplitude, counts from the blank fields alone and the frame selection for lucky imaging. [Paired results](../benchmarks/scorecards/20261128_video/scores.json) · [Counts and provenance](../benchmarks/scorecards/20261128_video/execution.json)

```sh
pixi run --as-is -e phase0-astrometry-portable -- python -m benchmarks.bench_psf_video --out /tmp/new-psf-video
pixi run -e test -- python -m benchmarks.score_psf_campaign --runs /tmp/new-psf-video/runs.json --case low_photon_video --track simulated_bursts --tool registered_stack
pixi run -e test -- python -m benchmarks.score_psf_campaign --runs /tmp/new-psf-video/runs.json --case low_photon_video --track simulated_bursts --tool lucky_imaging
```

Use new output directories when regenerating either fixture. To rescore the saved results without installing or running an external peer, omit `--runs` and keep the same case, track and tool selection.

## Ground-based infrared sky in the Galactic bulge

The [WIRCam comparison](../benchmarks/scorecards/20261213_psf_wircam_bulge/README.md)
uses 20 sky-retaining H-band images paired with their CFHT reductions.
The first ten calibrate repeat patterns. Five informed development and
five later exposures test the frozen choices on all four detectors.
The protected Torchsky background fit reached 10.60 ADU median absolute
repeat difference versus 11.94 for SExtractor and 12.14 for Photutils
when each used the same earlier images. It recovered 99.97% of a persistent
diffuse probe and 77.31% when that light appeared only once. This
measures relative sky and signal preservation on one night.
The [VISTA follow-up](../benchmarks/scorecards/20261213_psf_wircam_bulge/vista.md)
includes an exposure roster for VVV and VVVX and archive counts for
UltraVISTA. Those ESO comparisons have no pixel scores yet.

The [CASU and adaptive sky comparison](../benchmarks/scorecards/20261213_psf_wircam_nebuliser/README.md)
uses both passes again. With repeat correction, CASU Nebuliser led
on median repeat error on all four detectors at 8.66 ADU pooled.
It retained 12.04% of the single-visit diffuse probe. A Torchsky
fit with a scene brightness term and adaptive exclusion retained
89.65% at 11.01 ADU. The single-visit compact responses were 99.75%
and 99.58%. These projections describe the background step only.

The [blind calibration tests](../benchmarks/scorecards/20261213_psf_wircam_nebuliser/calibration.md)
measure discovery and held flux on simulated blends. They include
a correct starting PSF, a deliberately wide one, a separate training
sample with no isolated stars, and population mismatch in bias correction.
[DeNeb and dual-phase flow matching](../benchmarks/scorecards/20261213_psf_wircam_nebuliser/related-methods.md)
remain unscored pending runnable releases or matched outputs.

The [CANFAR repeatability and stellar tests](../benchmarks/scorecards/20261213_psf_wircam_repeat/README.md)
compare CASU and a split-sample Torchsky background estimator on
the same four detectors. Median full-image error fell from 8.66 to
7.75 ADU with the protected fit. Predictions on reserved pixels gave
12.99 versus 13.56 ADU for CASU. CASU still gave smaller full-image
P90 and P99 errors. With a local sky fitted to each star, the sky-map
ranking did not carry over to photometry or astrometry. The larger
improvements came from re-rendering centroids and learning spatial
and subpixel calibration on other stars. With calibration and scoring
tiles swapped, median differences across visits fell from 43.00 to
35.67 mmag and from 0.08446 to 0.07792 pixels on 6,004 stars.
The [next experiments](../benchmarks/scorecards/20261213_psf_wircam_repeat/plan.md)
cover bright wings, detector response, blends and transfer between
instruments.

## Transfer between optical and infrared cameras

The [reciprocal DECam and WIRCam experiment](../benchmarks/scorecards/20261213_psf_cross_camera/README.md)
tests a five-parameter correction to local empirical templates across
61 active DECam CCDs and four WIRCam detectors. On WIRCam, importing
three subpixel terms from DECam and fitting two shape coefficients
locally improved centroid repeatability in eight of eight draws at
both local calibration budgets. Photometry usually favoured the
uncorrected template. The reverse transfer improved DECam pixel
predictions on 60 CCDs, with mixed results for stellar measurements.
These local replays measure sensitivity to the calibration population
on two previously studied fields.

### Frozen transfer to JWST NIRCam

The [M92 camera holdout](../benchmarks/scorecards/20261213_psf_nircam_camera_holdout/README.md)
applies the frozen pooled DECam and WIRCam correction to two measurement
models on the same 278 NIRCam F277W stars. On CANFAR the median magnitude
difference fell from 21.00 to 11.89 mmag with a bicubic template. With
a continuous pixel-integrated template it rose from 11.19 to 23.27 mmag.
The median position differences changed in the same directions. The
template construction and rendering both change between the two models.
Keep the uncorrected control when transferring residuals to a new renderer.

## Real crowded-field pilot on NIRCam

The [LMC exposure manifest](../campaigns/continuous_sky/protocol/in/psf_lmc_pilot.json) fixes 42 native `_cal` products, one detector (NRCBLONG), two filters (F277W and F356W) and a 20.48 arcsec field centered on RA 80.497535°, Dec −69.501006°. Each filter has 14 exposures for fitting, four for model selection and three from a held-out visit. Visit IDs are disjoint across the three stages even when pooling both filters. The metadata place the box entirely on the detector. The manifest records the archive identifiers and the hash of the parent split. [Parent visit split](../campaigns/continuous_sky/protocol/out_splits_LMC.json)

At ingestion, verify SCI/ERR/DQ and WCS coverage on the native exposures, record the input and calibration-file checksums, and determine the isolation sample from fitting data alone. Fit on the 14 exposures per band. Select model complexity on the four development exposures. Freeze the result before predicting the three held-out exposures, using the WCS and calibration allowed to both methods. This experiment measures repeat visits to the same stars. There is only one evaluation visit per filter, so repeat the experiment on independent fields before quoting a population error. The held-out visit scores and real zero-isolation certification are pending.

The first three F277W fit products passed native SCI/ERR/DQ/AREA and CRDS AREA/PHOTOM checks. A bounded run used the first two for source discovery and shared spline PSF calibration and reserved the third for prediction. It selected three 19 by 19 pixel patches from the first image, fit a constant background on the outer pixels of the reserved dither, and scored its interior. The learned model lowered prediction RMS in two patches and raised it from 0.0745 to 0.0814 microJy per pixel in the third. Two source searches reached the five-source cap. The RMS of residuals divided by the pipeline standard errors ranged from 2.83 to 5.13. Absolute aperture energy, source accuracy, and comparison with an independent specialist require separate references. [Run record](../benchmarks/scorecards/20261201_lmc_dithers/smoke.json) · [Ingestion and calibration evidence](../benchmarks/scorecards/20261201_lmc_dithers/ingestion.json)

```sh
pixi run -e test install-subject ../torchsky
pixi run -e test -- python -m benchmarks.stage_psf_lmc_native \
  --input-dir /path/to/cal --ref-dir /path/to/crds --out /tmp/lmc-native \
  --product jw01476001002_02101_00001_nrcblong_cal.fits \
  --product jw01476001002_02101_00002_nrcblong_cal.fits \
  --product jw01476001002_02101_00003_nrcblong_cal.fits
pixi run -e test -- python -m benchmarks.smoke_psf_lmc_dithers \
  /tmp/lmc-native/ingestion.json /tmp/lmc-native/smoke.json
```

### Compare Photutils on a reserved visit

The bounded comparison adds F277W product `jw01476001001_02101_00001_nrcblong_cal.fits` from the reserved visit. Twelve disjoint 19 × 19 patches are chosen from the first fit dither. Torchsky calibrates a shared spline ePSF from the first two exposures. Photutils 3.1.1 builds an ePSF on neighbour-subtracted stamps from those exposures. Both calibrations start with the same catalogue discovered from the fit pixels, capped at five sources per patch. A common solver refits the fluxes and positions in the same training pixels for each model with that topology fixed.

The third exposure tests prediction within the fit visit. The fourth tests prediction between visits. For each model, a constant background is fitted at radii greater than 7.5 pixels on each reserved patch. RMS is scored on the disjoint interior pixels, both in µJy per pixel and in units of the pipeline standard error. The primary endpoint pools the standard-error residuals from the independent visit. This measures prediction for a common source topology and a shared PSF within each method. Independent fluxes, positions and injection truth are required to score recovery, absolute photometry and real zero-isolation performance.

The CANFAR runner installs the staged torchsky source and pinned Photutils wheel into the locked Linux bench environment and checks the cutout hashes before fitting. The staging manifest for job `xdx9myqt` at `/arc/projects/ots/torchsky-runs/psf-lmc-20261202-163000-peer` matches the verified local bundle. On 2 December 2026, Kubernetes scheduled the job but reported `FailedMount` on the production Ceph volume `cephfs-workloads-production-cavern-pv`. The CSI driver reported `permission denied` before the benchmark runner started. ARC has the staged inputs and no run marker or scorecard. [CANFAR runner](../scripts/canfar/run_psf_lmc_peer.sh) · [CANFAR support](https://www.opencadc.org/canfar/edge/platform/support/#contact-support)

### Compare stationary and detector-dependent ePSFs

The spatial comparison uses the same four F277W exposures, twelve training-selected patches and held-out pixel score. The stationary model fits one spline. The bilinear model fits four corner splines over the full NRCBLONG detector bounds fixed by the training metadata. Both start from the same response and keep the discovered catalogue topology fixed during calibration. The benchmark verifies catalogue agreement, checks that the training source weights span all four bilinear terms, and rejects overlapping native pixel patches.

The scorecard reports pooled and per-quadrant residuals and counts evaluated source positions inside and outside the training position hull. The two training dithers occupy a narrower detector x range than the reserved dithers. Predictions beyond the hull test extrapolation within the detector. [Benchmark](../benchmarks/bench_psf_lmc_spatial.py)

For a CPU CANFAR run, stage the current torchsky source distribution as `torchsky.tar.gz` and the harness sources as `harness.tar.gz`, with `pixi.lock`, `pixi.toml`, both LMC benchmark modules and all package directories listed in `pyproject.toml`. Build a wheel from the staged harness before uploading to check its package layout. Reuse the checksummed `lmc-native.tar.gz` from the Photutils pilot. Put the runner, `source-identities.json` and `SHA256SUMS` in a fresh `psf-lmc-YYYYMMDD-HHMMSS-spatial` directory under `/arc/projects/ots/torchsky-runs`. Run the script with that run ID. It writes `lmc-spatial.json`, the dependencies and the input and output checksums in the run's `canfar` directory. [Spatial CANFAR runner](../scripts/canfar/run_psf_lmc_spatial.sh)

Job `j8ljnuc3` was submitted with the verified inputs at `/arc/projects/ots/torchsky-runs/psf-lmc-20261202-180900-spatial`. The bundle includes the four frozen cutouts and the stationary and bilinear fit implementations. Kubernetes reported the same production Ceph volume mount error. The runner has produced no scorecard.

On 2 December 2026, both mount-failed sessions were stopped after checking
that their runners had written no start or exit records. CANFAR accepted
one retry per session using copies of the original checksummed bundles and
the original resource requests. Photutils retry `rbaisokt` uses
`/arc/projects/ots/torchsky-runs/psf-lmc-20261202-232730-peer`. Spatial retry
`rq0dlze9` uses `/arc/projects/ots/torchsky-runs/psf-lmc-20261202-232730-spatial`.

Photutils retry `rbaisokt` encountered the same Ceph `FailedMount` error and
was stopped before the runner started. Its replacement `fpq4w4za` uses the
original checksummed bundle at
`/arc/projects/ots/torchsky-runs/psf-lmc-20261202-233829-peer` and the same
registered `images.canfar.net/astroai/base:26.11` image as the spatial retry.
Photutils retry `fpq4w4za` completed with a verified scorecard. Across 2,108
pixels on the independent visit, the pooled residual RMS in units of pipeline
standard error was 3.383 for torchsky and 3.247 for Photutils. Across 2,093
pixels on the reserved exposure from the fit visit, it was 3.481 for torchsky
and 3.505 for Photutils. In the final common solver, all twelve torchsky patch
fits and eleven of twelve Photutils patch fits converged.
[Photutils comparison scorecard](../benchmarks/scorecards/20261202_lmc_peer_canfar/lmc-peer.json)

Spatial retry `rq0dlze9` reached the runner and failed during harness installation
because its archive omitted `benchmarks/replays` and `benchmarks/updc`. The
archive was repaired and built locally as a wheel using the same benchmark
code and inputs. CANFAR accepted retry `kt0slch6` with the registered
`images.canfar.net/astroai/base:26.11` tag after rejecting `:latest` at
submission. This retry uses
`/arc/projects/ots/torchsky-runs/psf-lmc-20261202-233145-spatial`.

Spatial retry `kt0slch6` completed with a verified scorecard. Across 2,108
pixels on the independent visit, the pooled residual RMS in units of pipeline
standard error was 3.387 for the stationary ePSF and 3.240 for the bilinear
ePSF, a 4.3% reduction. All 50 evaluated sources on that visit were outside
the training position hull. This is a single F277W detector and visit pair.
[Spatial scorecard](../benchmarks/scorecards/20261202_lmc_spatial_canfar/lmc-spatial.json)

The two runs used separate frozen torchsky snapshots and calibration protocols.
Each score should be compared with its paired baseline within the same run.

### Matched three-model replay

Run the Photutils benchmark with `--compare-spatial` to score a stationary
torchsky spline, a bilinear torchsky spline, and a stationary Photutils ePSF
on the same native pixels. The replay uses absolute detector coordinates and
checks that the stationary and spatial seeds discover the same source list.
All three models start their final, fixed-topology scene fit from that list.
The same bounded least-squares solver fits fluxes and centroids on the two
training dithers and reports convergence per patch. The reserved images
contribute only the per-patch background fit on the annulus and the prediction
score on its disjoint interior. The scorecard also records the rank and
conditioning of the bilinear training weights and the reserved source counts
inside and outside their detector-position hull.

Use the archived CANFAR peer runner with `RUN_ID --compare-spatial` and stage
both comparison modules and `smoke_psf_lmc_dithers.py`. This is a replay on the
already inspected exposures. Model selection and complexity tuning should use
the designated development visits. The remaining reserved dithers test more
pixels from the same visit. An independent field or visit is required to
measure transfer across observing conditions. [Benchmark](../benchmarks/bench_psf_lmc_photutils.py) · [Frozen pilot split](../campaigns/continuous_sky/protocol/in/psf_lmc_pilot.json)

CANFAR job `orxkax8s` completed using `astroai/base:26.11` and the same
checksummed torchsky source as the previous spatial run. All twelve final
scene fits converged for each model. On 2,108 interior pixels from the
reserved visit, pooled RMS in units of pipeline standard error was **3.379**
for the stationary spline, **3.225** for the bilinear spline, and **3.206**
for Photutils. On 2,093 interior pixels from the reserved exposure in the
fit visit, the scores were 3.478, 3.433 and 3.452 in the same order.

The bilinear spline improved 4.6% over the stationary spline on the reserved
visit. Photutils had the lower pooled RMS there, and omitting either of two
individual patches reversed that ordering. All 50 catalogue positions on
each reserved exposure were outside the training hull. The bilinear model
also ended calibration with higher training chi-square than the stationary
model, even though its family contains the stationary case. This motivates
testing a stationary warm start and spatial regularization on development
visits before scoring unused exposures. [Verified scorecard](../benchmarks/scorecards/20261202_lmc_matched_canfar/lmc-peer.json)

### Compare stationary starts on a development visit

`--compare-stationary-start` adds a bilinear fit initialized from the calibrated
stationary spline and its training scene. Repeat `--spatial-regularization WEIGHT`
to add fits with distinct positive regularization weights. Each arm uses the
same fixed source topology, starts and training masks for the final scene fit.
The scorecard records the calibration start and end chi-square for each spline
and the training chi-square after the common final fit for every arm. The reported
chi-square values measure the pixel residuals. During calibration, each selected
weight multiplies the sum of squared differences from the mean corner spline.

Stage the first three fit products from the matched replay and one `development`
F277W product from the frozen pilot. For example, add
`--product jw01476003004_04101_00001_nrcblong_cal.fits` to the three `--product`
arguments in the native staging command above. Include `stage_psf_lmc_native.py`
and `campaigns/continuous_sky/protocol/in/psf_lmc_pilot.json` in the staged harness
sources. The matched benchmark checks the pilot checksum and scores the fourth
exposure under `development_visit`. Use the same comparison arguments with
`scripts/canfar/run_psf_lmc_peer.sh RUN_ID`.

```bash
pixi run -e bench -- python -m benchmarks.bench_psf_lmc_photutils \
  --ingestion /tmp/lmc-native/ingestion.json \
  --photutils-wheel /path/to/photutils.whl \
  --compare-stationary-start --spatial-regularization 100000 \
  --development-product jw01476003004_04101_00001_nrcblong_cal.fits \
  --out /tmp/lmc-development.json
```

After development, stage a fresh evaluation bundle with the same first three
products and a frozen evaluation exposure such as
`jw01476001001_02101_00002_nrcblong_cal.fits`. Use `--evaluation-product` with its
basename and the selected regularization weight. This scores another exposure
from the previously used evaluation visit.

CANFAR development job `sxn4huhy` lowered unpenalized calibration chi-square
from 369,021 for the cold bilinear fit to 363,135 for the bilinear fit started
from the stationary solution. The stationary calibration gave 367,943. The
development scores were 566–585 pipeline standard errors across all arms.
The archived image registration places this development exposure 3.586
arcseconds away from the first fit exposure in relative pointing correction,
about 57 long-wave detector pixels. The header-only 19-pixel stamps miss
the registered source positions. Use this result to diagnose registration.
The two regularization weights still need selection on registered
development data. The unregularized stationary-start arm was frozen for
evaluation before that exposure was scored. [Development scorecard](../benchmarks/scorecards/20261202_lmc_stationary_start_dev_canfar/lmc-peer.json) · [Archived registration](../campaigns/continuous_sky/protocol/in/register_xcorr.json)

CANFAR evaluation job `bijx0ilx` scored the previously unscored second exposure
of the reserved visit. Across its 2,110 interior pixels, pooled RMS in units
of pipeline standard error was 5.126 (stationary spline), 5.184 (cold bilinear),
5.175 (stationary-start bilinear), and 5.070 (Photutils). The corresponding
RMS in µJy per pixel was 0.857, 0.872, 0.900, and 0.850. Eleven of twelve
final scene fits converged for the stationary-start arm. All twelve converged
for each other model. The training improvement did not close the gap on this
exposure. [Evaluation scorecard](../benchmarks/scorecards/20261202_lmc_stationary_start_eval_canfar/lmc-peer.json)

### Register development exposures on native pixels

For a registration-conditioned diagnostic, add `--registration
campaigns/continuous_sky/protocol/in/register_xcorr.json` when staging the
three fit products and one development product. The stager checks the
registration component, passband, and detector. It applies each relative
pointing correction in the pilot's tangent plane before selecting native
pixels. Field preparation composes the same correction into each WCS
mapping. The FITS WCS cards and pixel samples are preserved. The ingestion
and matched scorecard record the archived calibration checksum and gauge.

The archived registration used a larger image set. Use it for diagnostics
on the fit and development products. For a blind transfer measurement,
estimate and freeze pointing corrections using astrometric information
disjoint from the scored pixels. [Stager](../benchmarks/stage_psf_lmc_native.py) · [Registration inputs](../campaigns/continuous_sky/protocol/in/register_xcorr.json)

The two CPU CANFAR runs used the same fit products, calibration budget and
three stationary-start weights (0, 100,000, and 1,000,000). The unregularized
stationary-start calibration reached chi-square 361,110 from the stationary
solution at 363,908. Cold bilinear calibration ended at 368,304.

- **Program 01476**, CANFAR `ox9uvuek`. On 1,869 registered development pixels,
  pooled RMS in pipeline standard-error units was 17.934 for the stationary
  spline, 18.099 for cold bilinear, 17.405 for unregularized stationary-start
  bilinear, and 16.827 for Photutils. Stationary RMS on the same exposure
  with header-only registration was 578.250, with a different native footprint.
  Both tested regularization weights increased the standardized RMS slightly
  relative to the unregularized stationary-start arm.
  [Scorecard](../benchmarks/scorecards/20261203_lmc_registered_01476_canfar/lmc-peer.json)
- **Program 04447**, CANFAR `tcwu7g79`. On 1,924 registered development pixels,
  the bilinear fit with weight 1,000,000 scored 15.266, compared with 15.659
  for the stationary spline, 15.766 for the unregularized stationary-start
  bilinear fit, and 15.763 for Photutils. The weight 100,000 arm scored 15.367.
  [Scorecard](../benchmarks/scorecards/20261203_lmc_registered_04447_canfar/lmc-peer.json)

Both visits placed all 50 scored catalogue positions outside the training
position hull. The preferred regularization weight differed across visits.
These measurements cover native F277W pixel prediction with a shared source
topology and external pointing calibration.

### Adapt the ePSF using separate patches on the target exposure

The `--compare-visit-adaptation` run selects 24 disjoint patches by peak
contrast in the first fit dither. Fit the shared stationary ePSF
and scenes on the first two dithers. On the target image, the first 12
patches are reserved for scoring and the remaining 12 supply a shared
native detector translation and gain. A second adaptation arm also
fits the positive spline masses, preserving their total and photocentre
and penalizing departure from the training spline. The benchmark uses a
per-axis pointing bound of one native pixel and a mass penalty weight of
10,000.

The fixed stationary torchsky and Photutils baselines and both adaptation
arms score the same 12 patches. The target-pixel non-overlap check includes
every valid pixel of each calibration and score stamp, including the annuli
used for local scoring backgrounds. The input catalogue, including fluxes
and centroids in the reference frame, continues to come from the two fit
dithers. The visit gain and detector offset are applied only after mapping
these positions to the target exposure. This comparison measures what the
additional target calibration pixels buy. The frozen Photutils baseline
shares the training footprint and does not use those target pixels.
[Benchmark](../benchmarks/bench_psf_lmc_photutils.py) · [CANFAR runner](../scripts/canfar/run_psf_lmc_peer.sh)

All three CPU CANFAR runs completed with verified scorecards. Pooled
development residual RMS in units of pipeline standard error was as follows.

- **Program 01476, first dither** (`csxj8ghg`, 1,869 score pixels).
  Fixed torchsky 17.760, fixed Photutils 16.651, shift and gain 16.913, and
  joint shape, shift and gain 15.868.
  [Scorecard](../benchmarks/scorecards/20261203_lmc_visit_1476_canfar/lmc-peer.json)
- **Program 04447, first dither** (`zilppomi`, 1,924 score pixels).
  Fixed torchsky 15.617, fixed Photutils 15.009, shift and gain 15.167, and
  joint shape, shift and gain 14.114.
  [Scorecard](../benchmarks/scorecards/20261203_lmc_visit_4447_canfar/lmc-peer.json)
- **Program 04447, previously unscored second dither** (`gewy7ser`, 1,957 score
  pixels). Fixed torchsky 16.535, fixed Photutils 15.887, shift and gain 15.930,
  and joint shape, shift and gain 14.751. No fit setting was changed for
  this dither.
  [Scorecard](../benchmarks/scorecards/20261203_lmc_visit_4447b_canfar/lmc-peer.json)

Joint adaptation reduced pooled standardized RMS by 9.6–10.8% against the
fixed torchsky response and 6.2–7.4% against shift and gain alone. Removing
any one score patch preserves the pooled improvement on every exposure.
The fresh dither's RMS also fell from 0.233 to 0.159 µJy per pixel.
The remaining residuals measure the combined errors of the fixed scenes,
astrometry, shared PSF and pipeline variances. These are predictions of
registered pixels from the same LMC sky field across two development visits.

### Transfer the source scene to a separate dither

Stage the three original fit products and two registered F277W development
exposures from one visit. Pass the first development exposure with
`--scene-transfer-product` and the second with `--development-product`,
together with `--compare-visit-adaptation`. The reference scene comes from
the original two fit exposures. For each development dither, adapt its
PSF, gain, and shift on the separate calibration patches. Update the source
scene on the first development dither, once with nonnegative fluxes free
and once with both fluxes and centroids free. Hold the source count fixed.

Predict the second development dither with each reference-coordinate scene
and the same second-dither PSF, gain, and shift. The two scene update arms
use only the first dither. The second-dither model calibration uses its
disjoint target calibration patches, and its local background uses its
scoring annulus. Score the same interior native pixels for all three scene
choices. Report the A-side convergence and calibrated reference scene
coordinates and fluxes. This is conditional prediction on a known field,
with the archived astrometric registration shared across arms.
[Benchmark](../benchmarks/bench_psf_lmc_photutils.py) · [CANFAR runner](../scripts/canfar/run_psf_lmc_peer.sh)

The two initial CANFAR runs gave different answers for the A-only scene
update. In program 04447, pooled standard-error RMS on dither B fell from
14.751 with the unchanged scene to 8.994 after refitting fluxes on dither A.
It rose to 9.875 when centroids also moved. In program 01476, the same
three scores were 15.142, 16.660, and 159.059. The last result was driven
by two bright sources whose centres were saturated on both development
dithers. For the brightest source in each affected patch, every native pixel
within 1.5 pixels of the reference centroid was saturated on those two
dithers. The original two fit dithers retained all seven pixels inside that
radius for each source. The A-only joint fits inflated their fluxes by
34 and 11 times, respectively. Keep the unsaturated reference dithers in the
likelihood when testing updated scenes on these data.
[Program 04447](../benchmarks/scorecards/20261203_lmc_scene_transfer_4447_canfar/lmc-peer.json) · [Program 01476](../benchmarks/scorecards/20261203_lmc_scene_transfer_1476_canfar/lmc-peer.json)

The joint scene fit sums the actual pixel likelihoods of the two original
fit dithers and dither A. It uses the calibrated response for each exposure
and profiles its background separately. The two original dithers retain
the unsaturated cores. Dither B uses the same response and pixel masks as
in the initial runs.

- **Program 01476** (`ooqejxvt`). The reference-plus-A flux-only and joint
  flux-and-centroid fits scored 9.795 and 9.698, respectively, versus 15.142
  for the unchanged scene. The two catastrophic flux estimates changed
  from 6,026 to 177 µJy and from 1,634 to 151 µJy. The joint fit's raw pixel
  RMS was 0.227 µJy per pixel versus 0.234 for the unchanged scene. Eleven
  of twelve joint fits converged.
  [Scorecard](../benchmarks/scorecards/20261203_lmc_joint_scene_1476_canfar/lmc-peer.json)
- **Program 04447** (`dddekl9a`). The corresponding scores were 8.903 and
  8.667, versus 14.751 for the unchanged scene. The joint fit's raw RMS was
  0.152 µJy per pixel versus 0.159. All twelve joint fits converged.
  [Scorecard](../benchmarks/scorecards/20261203_lmc_joint_scene_4447_canfar/lmc-peer.json)

The joint updates improved standardized RMS by 36% and 41%, respectively.
Omitting any one patch preserves the pooled improvement in both runs.
These are diagnostic replays on the same pairs used to identify the
saturation failure. Validate flux and centroid recovery on independent
injections and fields before choosing the survey policy.

## Compare M92 F277W with DOLPHOT

Two independent catalogue searches use the same native NIRCam NRCBLONG
F277W exposures, nominal dithers `00001` and `00002` from JWST program
01334. The frozen 20.48 arcsec square is centered at RA 259.2938164°,
Dec +43.1375374° on the inner side of the detector. DOLPHOT searches the
enclosing rectangle in the first exposure. Torchsky discovers sources in
12 disjoint 19 × 19 pixel patches selected on the first training image.
Both searches start from pixels. DOLPHOT 3.1 uses its upstream NIRCam
F277W library, masks, native alignment and aperture corrections. Torchsky
uses `DQ == 0`, the archived WCS and a learned stationary spline initialized
by a Gaussian. The nominal dither `00004` supplies 1,666 reserved core
pixels for torchsky prediction. The published reduction describes an
anomalous third dither, which is reserved for a separate stress test.
[Input manifest](../campaigns/continuous_sky/protocol/in/psf_m92_f277w_inputs.json) ·
[Verified native ingestion](../benchmarks/scorecards/20261203_m92_native_canfar/ingestion.json) ·
[Published M92 reduction](https://arxiv.org/abs/2402.03504)

DOLPHOT produced 5,451 rows in the enclosing rectangle. The scorer found
79 eligible DOLPHOT stars inside the 12 common discovery boxes after
selecting stellar types 1 and 2, a zero F277W quality flag and valid AB
magnitudes. It brings the first exposure's two pixel-origin conventions
into agreement, converts DOLPHOT's output AB magnitudes to µJy and matches
one-to-one, maximizing the number of pairs before minimizing their
separations. It saves both 0.5- and 1-pixel matches and their row IDs.
These are catalogue agreement statistics. The methods use different masks,
backgrounds, alignment and photometry conventions, and there is no
independent source truth in this run.
[Catalogue scorer](../benchmarks/score_psf_m92_catalogues.py) ·
[DOLPHOT settings](../benchmarks/scorecards/20261203_m92_dolphot_canfar/m92.param)

- **Five sources per patch.** All 12 searches stopped at the cap. Within
  0.5 pixel, 36 of 60 torchsky sources matched, with median separation
  0.212 pixel and median torchsky/DOLPHOT flux ratio 0.829. The learned
  spline raised the reserved standardized RMS from 26.10 to 27.48 and
  the raw RMS from 0.252 to 0.299 µJy per pixel.
  [Catalogue pairs](../benchmarks/scorecards/20261203_m92_dolphot_canfar/agreement-cap5.json) ·
  [Native pixel results](../benchmarks/scorecards/20261203_m92_native_canfar/m92-native.json)
- **Twelve sources per patch.** The cap was the only changed fit setting.
  All 12 patches again reached it. Within 0.5 pixel, 53 of 144 sources
  matched, with median separation 0.200 pixel and median flux ratio 0.755.
  One patch contained fitted sources at 174.5 Jy and 48.2 Jy, contributing
  99.974% of the model's reserved chi-square. The full
  standardized RMS reached 1,122.61 and three learned-model scene fits
  failed to converge. As an influence diagnostic, leaving that patch out
  changes the cap-12 seed and spline RMS to 18.18 and 18.66 standardized
  units, and 0.182 and 0.194 µJy per pixel. The patch remains in the primary
  result. The same omission at cap 5 gives 25.58 and 25.18 standardized
  units and 0.243 and 0.266 µJy per pixel.
  [Catalogue pairs](../benchmarks/scorecards/20261203_m92_dolphot_canfar/agreement-cap12.json) ·
  [Native pixel results](../benchmarks/scorecards/20261203_m92_native_cap12_canfar/m92-native.json)

The training-pixel diagnostic sums each fitted source's pixel-integrated
response on usable pixels in each fit exposure. It also reports the squared
norm of the source's whitened template after projecting out per-exposure
backgrounds and the other source templates. The reciprocal is the local
Gaussian flux variance at fixed centroids and PSF. To reproduce the
diagnostic on CANFAR, stage the checksummed catalogue as `m92-fit.json`
with the native inputs and pass `--diagnose` to the native runner.

On CANFAR, the 174.5 Jy source retained zero modeled light in the first
training exposure and 3.23 × 10⁻⁹ in the second. The 48.2 Jy source
retained 3.18 × 10⁻⁸ and 1.97 × 10⁻⁸. The median source-exposure
fraction across the catalogue was 0.903. Both outliers had masked centre
pixels and fitted conditional signal-to-noise ratios above 60. The
likelihood improvement alone can therefore admit a component even when
it explains the data through a negligible fraction of its PSF. Use
injections to calibrate source selection with PSF model uncertainty on
partially masked stars. Some stars with masked centres retain substantial
measured wings. The diagnostic run `jkk70erd` is archived under
`psf-m92-20261203-212300-native` on ARC. An earlier diagnostic attempt
failed before writing a product due to a missing import.
[Training support and conditional flux information](../benchmarks/scorecards/20261203_m92_support_canfar/m92-support.json)

Use independently calibrated wide-wing responses and a common flux
aperture for flux recovery. A check of the DOLPHOT F277W tables at
two adjacent detector-x nodes near the field found that a central 7 × 7
square holds 91.4–91.9% of the energy in the radius-10-pixel aperture over
the tested subpixel phases. Use artificial-star truth and an independent
field for detection and flux comparisons.

The CANFAR DOLPHOT runner verifies the two CAL files and pinned upstream
archives before building in scratch. Build serially because the parallel
upstream Makefiles raced on the shared FITS object during the first attempt.
The verified DOLPHOT catalogue `m92` remains in the `canfar` output
directory of `/arc/projects/ots/torchsky-runs/psf-m92-20261203-210640-dolphot`.
Torchsky's five- and twelve-source ARC run directories under the same
parent are `psf-m92-20261203-210405-native` and
`psf-m92-20261203-211015-native`. The fit sources, dependency records and
output checksums are preserved with the outputs.
[DOLPHOT runner](../scripts/canfar/run_psf_m92_dolphot.sh) ·
[Native runner](../scripts/canfar/run_psf_m92_native.sh) ·
[DOLPHOT output checksums](../benchmarks/scorecards/20261203_m92_dolphot_canfar/output-SHA256SUMS)

### Test sensitivity to uncertainty in the PSF wings

Fit the same native patches with a fixed detector- and phase-dependent
F277W library and with an ensemble whose mean is exactly that library.
All three responses have unit flux in the radius-10-pixel aperture
centered on the nearest pixel. The variants transfer flux between the
core and wings, ramping the transfer over radii 2–4 pixels and scaling
the far wings by 0.75 and 1.25. These are controlled stress variations.
The ensemble fits one shared set of positions and fluxes and penalizes
disagreement between the kept pixels predicted by its PSFs. Both methods
use the mean PSF to predict the reserved dither. This holds the comparison
PSF itself fixed while changing the discovery and scene-fit objective.

The artificial-star test injects off-grid positions, three flux levels and
wing strengths halfway between the fit variants into two simulated noisy
dithers. It compares no mask and core mask radii of 1.5, 2.5 and 3.5 pixels,
including paired noise-only controls. This isolates wing-strength mismatch
within one PSF family. Independent optical or empirical PSFs and inserts
on real crowded backgrounds are needed to validate the selection rule.
[Benchmark](../benchmarks/bench_psf_m92_wings.py) ·
[DOLPHOT NIRCam and NIRISS calibration](https://arxiv.org/abs/2402.03504)

CANFAR job `uwh37eoc` recovered all 12 injected sources per core-mask
radius through 2.5 pixels with both methods. At 3.5 pixels, the single
library matched 8 of 12 within half a pixel and the ensemble matched 7.
The median absolute fractional flux error of the matched stars at 3.5
pixels was 9.6% and 10.8%, respectively. Neither method produced a
detection in the paired noise-only controls.

On the identical 1,666 reserved M92 pixels, the wide library reduced
standardized RMS from 1,122.61 with the compact spline to 20.04. The
ensemble reached 19.93, a 0.56% change from the single library. The
brightest fitted component in patch 8 was 786 µJy for the single library
and 739 µJy for the ensemble. The compact fit had assigned 174.5 Jy to a
component there. Omitting patch 8 after the fact gives 18.66 for the
compact spline, 19.62 for the library and 19.49 for the ensemble. This
replay removed the catastrophic tail. The compact-to-wide comparison
changes the response family, flux aperture and calibration path. The
single-library and ensemble comparison shares those choices. There is
still substantial residual structure in the other patches.

The single library matched 63 DOLPHOT stars within half a pixel. The
ensemble matched 61 and the compact spline had matched 53. All 12
searches reached the cap of 12 for both new fits. Keep the nominal wide
response as the baseline. Test wing uncertainty amplitudes measured from
independent calibrators and include sources outside the local search box
before reconsidering the default discovery objective.
[Verified CANFAR scorecard](../benchmarks/scorecards/20261203_m92_wings_canfar/m92-wings.json) ·
[Single-library catalogue agreement](../benchmarks/scorecards/20261203_m92_wings_canfar/agreement-library.json) ·
[Ensemble catalogue agreement](../benchmarks/scorecards/20261203_m92_wings_canfar/agreement-wing_ensemble.json)

For replay, stage the pinned `F277W.nrcb5.psf` with the native inputs and
run `run_psf_m92_native.sh RUN_ID --wings`. The verified bundle is stored
under `/arc/projects/ots/torchsky-runs/psf-m92-20261203-220000-native`.
For catalogue scoring, extract `.m92.results.library` and
`.m92.results.wing_ensemble` in turn and pass each result to the M92
catalogue scorer with the archived DOLPHOT `m92` and `m92.columns`.

### Fit outside neighbors on the same M92 score pixels

Freeze the original 12 score cores and the single wide F277W PSF. The
core-only arm searches within ±6 pixels and uses 19 × 19 training stamps.
The joint halo arm searches within ±12 pixels in 33 × 33 training stamps.
The fixed-halo arm freezes every outside-core component from the joint
fit, subtracts its predicted training flux and reruns the original core
discovery. It restores the outside components for native prediction. All
arms use the same two fitting dithers, per-exposure backgrounds and
1,666 disjoint reserved pixels. The expanded fitting stamps may overlap.

CANFAR job `kkvj0jzd` reproduced the core-only score of 20.04 in
pipeline-error units. The fixed halo reduced it to 6.47 and the joint
halo to 9.18. The corresponding native RMS values were 0.214, 0.056 and
0.091 µJy per pixel. Both halo arms improved all 12 patches. All searches
reached their caps. The fixed arm carried 358 fitted components across the
patches with a separate 12-source core budget. The joint arm carried 288
under its 24-source combined budget. The recovery comparison at a matched
source budget remains open.
[Verified halo scorecard](../benchmarks/scorecards/20261203_m92_halo_canfar/m92-halo.json) ·
[Halo benchmark](../benchmarks/bench_psf_m92_halo.py)

### Inject masked blends into the real M92 backgrounds

Use the harness `test` environment for staging. It requires Torchfits 1.4
or later for `write_subset` to update SCI, ERR, VAR_POISSON and DQ in
copies of the original multi-extension files.

The paired pilot renders a primary and companion per frozen patch into
each native exposure. It varies separation, contrast, phase, mask radius
and proximity to the local search boundary. Injection uses an independent
published STScI F277W `OVERDIST` image and integrates shifted fine pixels
into the original detector pixels. This reference is a representative LW
realization at A5 with fixed optical state and spectrum. Control and
injected CALs carry the same artificial mask. The injected CALs add
Poisson signal using the recorded photometric conversion and nominal
NRCBLONG gain. The shot-noise model operates at the calibrated image
level. FITS file identities and measured science planes are recorded
for both inputs.

The blind arms receive the two fitting exposures and discover their own
catalogues. In the forced track both methods receive the same injected
positions and nuisance positions from the original M92 DOLPHOT catalogue.
DOLPHOT uses a fixed-position warm start with its blind fit calibration.
Torchsky solves nonnegative fluxes in the native pixels with the same
position list. The scorer uses 0.5-pixel blind association and records
nearby original detections from the paired controls. For forced photometry
it subtracts the control flux where both flux estimates exist. Unmatched
new detections measure changes in the real catalogues with unknown blended
stars. Absolute false-discovery rates require independently verified
background truth.
[Injection staging](../benchmarks/stage_psf_m92_injections.py) ·
[Recovery scorer](../benchmarks/score_psf_m92_injections.py) ·
[STScI PSF simulation library](https://jwst-docs.stsci.edu/jwst-near-infrared-camera/nircam-performance/nircam-point-spread-functions) ·
[DOLPHOT warm starts](https://dolphot-jwst.readthedocs.io/en/latest/running_dolphot/definitions.html)

CANFAR returned verified outputs for all four control/injection and
blind/forced combinations for each fitter. The common blind set contains
nine companions after removing targets with an existing control detection
within 0.5 pixel in any method. The core-only, fixed-halo, joint-halo and
DOLPHOT runs recovered 2, 5, 5 and 3 of those nine as new detections.
Among the five common boundary companions, recovery was 0, 3, 3 and 2.
The same methods produced 15, 43, 24 and 25 unmatched new detections in
the common search windows. Those counts motivate carrying the joint halo
as the blind discovery baseline. Setting a matched false-detection rate
requires separate calibration data.

At fixed positions, torchsky returned paired fluxes for all 24 targets.
DOLPHOT returned usable AB fluxes on both images of the pair for seven
targets after the catalogue applies its combined-flux censoring. The
median absolute fractional flux errors for those same seven targets were
11.1% for torchsky and 13.6% for DOLPHOT. Use the reported source-level
results to inspect censoring and background subtraction. The cohort is a
small M92 pilot with one injection profile and observing visit.
[Recovery scorecard](../benchmarks/scorecards/20261203_m92_injection_recovery_canfar/recovery.json) ·
[Input truth and provenance](../benchmarks/scorecards/20261203_m92_injection_inputs_canfar/truth.json)

The paired CALs are archived at
`/arc/projects/ots/torchsky-runs/psf-m92-20261204-025000-injections/canfar/pairs`.
The checksummed raw fitter outputs are in the `canfar` directories of
`psf-m92-20261204-024300-injected-torchsky` and
`psf-m92-20261204-024300-injected-dolphot` under the same project root.

## Transfer a learned native PSF correction from LMC to M92

The training bundle combines seven registered F277W NRCBLONG exposures
of the same LMC sky field. The two original fit dithers supply source
positions from the pixels. The larger response-training set adds the
third original dither and one dither from each of two other visits. The
second dither from each of those visits is withheld. The 12 frozen 33 × 33
stamps are disjoint in every exposure. The M92 response evaluation uses
the original halo catalogue determined on the first two M92 dithers and
predicts the reserved third image. No M92 pixels enter PSF training.
[LMC bundle builder](../benchmarks/stage_psf_lmc_psf_transfer.py) ·
[Transfer benchmark](../benchmarks/bench_psf_native_transfer.py)

The model multiplies the wide, pixel-integrated library by a learned
relative correction with radial, elliptical, odd and sixfold modes. Project
each mode against the library-weighted constant and first moments inside
the common 10-pixel aperture. This preserves the library aperture flux
and photocentre at each source phase. The modes taper to zero by 8 pixels.
The coefficient L1 budget bounds the correction to ±50% everywhere and
preserves positivity. Compare a shared coefficient vector with a vector
that varies affinely over detector coordinates. The latter can learn
differences that a stationary correction averages across visits.

Fit the coefficients and nonnegative source fluxes by alternating weighted
least squares, profiling a constant sky term per stamp and applying a
fixed coefficient penalty. Every response arm holds the same centroids
and catalogue topology. For prediction, refit fluxes on the same two
allowed exposures per field, then predict the withheld pixels. Alongside
the learned responses, evaluate the unchanged DOLPHOT NRCBLONG library
and the published STScI `OVERDIST` F277W PSF integrated on the native
pixels. The optical reference uses a representative A5 field point and
wavefront. Its field and wavefront are fixed for this comparison.
[STScI NIRCam PSF library](https://jwst-docs.stsci.edu/jwst-near-infrared-camera/nircam-performance/nircam-point-spread-functions)

The first replay used radial rescaling of the unconstrained coefficient
fit whenever it exceeded the correction budget. The unchanged library
scored 11.521 and 12.120 in pipeline-error RMS units on the two LMC
dithers and 9.179 on M92. The shared five-exposure correction reached
11.498, 12.071 and 9.150, respectively. It improved 10 of 12 M92 patches
in those units, while raw M92 RMS rose from 0.09121 to 0.09134 µJy per
pixel. The spatial model trained on two exposures raised the standardized
RMS in all three evaluations. The representative STScI optical template
gave 12.485, 13.545 and 12.671 with the same scene and downstream fitter.
This comparison measures the optical template at a single representative
field point and wavefront against a detector-specific library.
[Verified first-pass scorecard](../benchmarks/scorecards/20261203_native_psf_transfer_canfar/transfer.json)

All four learned fits reached the correction budget. The revised optimizer
solves the coefficient quadratic subject to that same L1 budget and checks
the solution with a convex dual gap. Treat comparisons from that solver
revision as diagnostic replays on the same score pixels.

The constrained spatial fit from five exposures reached 11.304 and 11.948
on the two LMC holdouts. The constrained shared fit reached the lowest
standardized RMS on M92, 9.151. Its raw RMS increased by 0.73% relative to
the fixed library, and the standardized score improved in seven of twelve
patches. All learned fits still reached the L1 bound. The additional LMC
exposures cover three visits of the same field and do not measure transfer
across instruments or filters.
[Constrained replay](../benchmarks/scorecards/20261204_native_psf_transfer_constrained_canfar/transfer.json)

### Test transfer on matched forced injections

Reuse the 24 forced M92 targets, nuisance positions, and paired masked
control and injected images. Fit the unchanged library and four frozen LMC
corrections. The optical control supplied the injection PSF and is excluded
from this fit. All torchsky arms recover paired fluxes for all 24 sources.
The unchanged-library replay reproduces the previous source fluxes within
3 × 10⁻¹⁴ µJy. Torchsky errors are measured relative to the radius-10
aperture and the archived DOLPHOT errors use total injected flux. The
same seven IDs are retained for the paired DOLPHOT comparison.

With the initial optimizer, the unchanged library gave 12.74% median
absolute flux error across all 24 targets. The four transferred models
gave 13.21–13.70%. Across the six companions with masked primaries,
the two-exposure shared correction reduced the median from 10.74% to
7.15%. That small subgroup is sensitive to the injected profile and
individual blends.
[First forced-injection replay](../benchmarks/scorecards/20261204_native_psf_transfer_injections_canfar/transfer-injections.json)

The constrained correction yielded 12.87–14.85% median absolute error
over all 24, versus 12.74% for the unchanged library. The five-exposure
spatial model reached 7.99% on the six companions with masked primaries,
versus 10.74% for the library. On the seven targets with paired DOLPHOT
fluxes, the median errors were 10.79% for that spatial fit, 11.05% for
the library, and 13.59% for DOLPHOT. The unmodified library stays the
default for transfer. The masked-companion result motivates checking a
PSF correction conditioned on independent visit calibration, on a new
field with more masked primaries and measured encircled energy.
[Constrained forced-injection replay](../benchmarks/scorecards/20261204_native_psf_transfer_constrained_injections_canfar/transfer-injections.json)

CANFAR input bundles and outputs are archived under
`/arc/projects/ots/torchsky-runs` with a run ID recorded in each scorecard's
`canfar-job.json`. The first forced-photometry attempt stopped on a missing
scoring module. The corrected bundle passed archive import, input
checksums and paired baseline replay checks.

## Condition the transferred PSF on Sextans A guide stars

The fresh field is Sextans A, JWST program 01619, observation 015, MAST
observation 127171462. All four dithers are native NRCBLONG F277W images
with the CLEAR pupil. The first two provide the common catalogues. Guide
pixels from the first three update the PSF on 12 patches. The fourth contributes
guide pixels only to a common alignment and gain fit. The score uses 24
other patches on that fourth exposure. The 33 × 33 pixel footprints are
disjoint within each exposure. Guide and evaluation assignments are frozen
before fitting, using first-dither contrast and common DQ support.
[Frozen inputs](../campaigns/continuous_sky/protocol/in/psf_sextans_a_f277w_inputs.json) ·
[Published Sextans A observations](https://arxiv.org/html/2606.07421v1)

Compare the original DOLPHOT F277W library, the frozen LMC five-exposure
spatial correction, a locally learned correction with a zero prior, and
a locally adapted correction with the LMC vector as its prior. Every
learned arm uses the same 30 modes and 0.5 L1 radius. All methods use
the same guide-derived alignment and gain. Measure prediction residuals
on natural pixels with fluxes fit from dithers 1–2 and a
background from the unscored outer pixels of dither 4.

On the fourth exposure, inject one pair per evaluation patch with a
separate published STScI optical response. Cycle the 24 patches through
nine combinations of separations (1.2, 1.8 and 2.6 native pixels) and
companion-to-primary ratios (0.08, 0.18 and 0.35). Sweep core mask radii of
0, 1.5, 2.5 and 3.5 pixels over the same pairs. The injection and control
fits use the same positions and variance. The signal is deterministic
and additive at the calibrated image level. Compare paired flux recovery
in the 10-pixel aperture by mask size, including flux drift of nuisance
stars. The four masks reuse the same 24 physical patches.
[Visit benchmark](../benchmarks/bench_psf_visit_transfer.py) ·
[Injection protocol](../benchmarks/_psf_visit_injections.py)

The fixed DOLPHOT library supplies the response baseline. All four models
use the same discovery and forced-photometry pipeline. The injections
test aperture-flux recovery with known positions, using real calibrated
backgrounds and no additional photon-noise draw for the added sources.
Run the [CANFAR entry point](../scripts/canfar/run_psf_visit_transfer.sh)
with the archived inputs, frozen geometry, checksum manifest and torchsky
source archive.

On 3,942 valid central pixels in the 24 reserved patches, the fixed
library gave 0.006084 µJy per pixel raw RMS and 1.642 standardized RMS.
The frozen LMC correction lowered standardized RMS to 1.579 and
improved that measure on 20 of 24 patches. It raised raw RMS to
0.006215 µJy per pixel. Both visit-trained corrections lowered the
guide objective and increased held raw RMS to about 0.01029 µJy
per pixel and standardized RMS to 1.819. All three learned coefficient
vectors reached their L1 limit.

The fixed library's median absolute companion flux errors were 9.33%,
11.41%, 19.37% and 35.41% as the mask grew. The frozen LMC correction
raised the first three to 10.38%, 13.69% and 22.49%. At 3.5 pixels it
reduced the median to 34.38%, improved 14 of 24 pairs, and reduced the
paired median absolute fractional error by 1.16 percentage points.
Both visit-trained corrections lost to the fixed library at all four
mask sizes. Retain the fixed library as the default for this benchmark.
The largest-mask result covers one filter, detector, and evaluation visit.
[CANFAR scorecard](../benchmarks/scorecards/20261204_sextans_visit_psf_canfar/summary.json) ·
[Output checksum](../benchmarks/scorecards/20261204_sextans_visit_psf_canfar/output-SHA256SUMS)

### Choose PSF correction strength on independent guide patches

With `--select-guides`, partition the 12 guide patches into three folds
by their order in the frozen list. In each fold, learn the empirical
corrections on the other eight patches using dithers 1–3. Refit the dither
3 alignment and gain on those same eight patches. For each of the four
held guide patches, infer flux from dithers 1–2 and predict the central
pixels in dither 3. Only that patch's unscored outer ring estimates its sky
background. The 24 science evaluation patches play no role in PSF selection.

Compare the fixed DOLPHOT library, three amplitudes of the frozen LMC
correction (25%, 50% and 100%), and three amplitudes of each learned
update. The learned families are a stationary ten-mode correction, a
spatial 30-mode correction, and an LMC correction updated with 30 modes.
For update fraction $a$, the applied vector is
$c(a)=(1-a)c_{\rm start}+ac_{\rm fit}$. The first two learned families
start from zero, and the last starts from LMC. Convex interpolation
preserves the coefficient bound and the phase-wise aperture-flux and
centroid constraints of the original modes.

Accept candidates whose guide predictions improve or tie both pooled
raw squared error and the median paired change in chi-square per pixel,
relative to the fixed library. Select minimum pooled chi-square among
eligible candidates, with the library winning an exact tie. Refit the
chosen family on all guide patches, keeping the chosen update fraction.
Score dither 4 with the same natural-pixel predictions and forced pair
injections as the earlier test. The retained full-amplitude arms give
the same comparison as the Sextans A experiment.

Replay Sextans A as a development check. Evaluate the frozen selection
procedure on NGC 2403, GO-01638 observation 001 (MAST 96491190), using
four F277W NRCBLONG CLEAR exposures with the same CRDS context and
pixel-area and photometry references. The new box is centered on the
shared detector footprint. Its 12 guide and 24 evaluation patches are
frozen before the fit. [NGC 2403 manifest](../campaigns/continuous_sky/protocol/in/psf_ngc2403_f277w_inputs.json) ·
[Observing program](https://www.stsci.edu/jwst/phase2-public/1638.pdf#page=4) ·
[MAST dataset](https://doi.org/10.17909/vknr-3562)

The guide rule selected the full frozen LMC correction on both fields.
In the Sextans A replay, the four original arms reproduced their
natural-pixel scores exactly. The selected correction improved
companion flux recovery only at the 3.5-pixel primary mask.
[Sextans A replay scorecard](../benchmarks/scorecards/20261204_sextans_guide_selection_canfar/summary.json)

In NGC 2403, the selected correction reduced held raw pixel RMS from
0.030968 to 0.030089 µJy per pixel and standardized RMS from 10.813 to 10.474 on
4,003 central pixels. Raw squared error improved in 13 of 24 patches.
The full locally learned spatial correction reduced pooled raw RMS to
0.024871 µJy, with gains in 4 of 24 patches. The gain in one patch
exceeded the net reduction across all 24. Image residuals and
photometry therefore merit separate selection criteria.

On the same field, the fixed library's median absolute companion flux
error was 9.14% without an added mask and 27.02% at the largest mask.
With the selected correction these became 11.01% and 28.67%. With a
fully local fit they became 21.24% and 35.44%. The fixed library had
the lowest median error at all four mask sizes in NGC 2403. Keep it as
the default for crowded-field photometry and validate future model
selection on separate native image injections with known
companion flux and position. The present test is forced photometry on
image-level optical injections in a single held visit, without an
additional source-noise draw.
[NGC 2403 scorecard](../benchmarks/scorecards/20261204_ngc2403_guide_selection_canfar/summary.json)

### Choose a photometry PSF using held guide blends

`--select-companions` retains the 13 candidate corrections and the three
guide folds. Estimate the candidate shapes, shift and gain on the eight
training guides of each fold. Inject known-position blends into the
held guide dither and measure the flux increment against an otherwise
identical unmodified image. These injections enter candidate selection
after the pixel fit. Each guide patch contributes one pair and each pair
experiences all four primary mask radii and both injection responses.

Use the nominal STScI optical response and a separate jitter challenge.
Jitter averages equal and opposite shifts of one oversampled grid cell
(0.25 detector pixel) on a padded grid, preserving total flux and first
moments. The guide challenge shifts along detector x. The evaluation
challenge shifts along detector y. Both injection models share the STScI
optical reference. The experiment measures sensitivity to the specified
pointing perturbation.

For each injection response and mask, calculate the median over guide
patches of the change in absolute fractional companion flux error from
the baseline. Reject a candidate if any of these eight medians is positive.
Among the eligible candidates, minimize the equally weighted mean of the
eight stratum-wise absolute-error medians, with the library winning an
exact tie. Freeze the rule before evaluating NGC 253, GO-01638 observation
004 (MAST 101124630). Score the selected model, the guide-pixel selection
and their controls on the same separate dither 4 evaluation tiles. The
NGC 2403 replay provides a reference on an already measured field.
[NGC 253 manifest](../campaigns/continuous_sky/protocol/in/psf_ngc253_f277w_inputs.json) ·
[Observing program](https://www.stsci.edu/jwst/phase2-public/1638.pdf#page=10)

The fixed DOLPHOT library was the only eligible photometry candidate in
both fields. Pixel-based selection chose the full LMC correction on the
NGC 2403 replay and half the correction on NGC 253. On both visits,
the pixel-selected correction worsened median paired companion error in
all eight guide strata and in seven of eight strata on separate evaluation patches.
The fourth-exposure scores and nominal injections for the previous NGC
2403 arms reproduced exactly. [NGC 2403 replay](../benchmarks/scorecards/20261205_ngc2403_companion_selection_canfar/summary.json)

In NGC 253, the unmasked nominal median absolute flux error was 9.37%
with the fixed library and 10.74% with the pixel-selected correction.
At a 3.5-pixel primary mask, the nominal median went from 29.70% to
29.18% and 13 of 24 pairs improved. With the orthogonal jitter challenge
at the same radius, the median went from 18.73% to 19.52%. This preserves
the fixed library as the PSF default for the tested companion photometry.
These are forced measurements on 24 pairs per field, reused across masks
and response variants. The injections retain the original calibrated
image variance. [NGC 253 blind scorecard](../benchmarks/scorecards/20261205_ngc253_companion_selection_canfar/summary.json)

## Compare Fraunhofer propagation with POPPY

Torchsky and POPPY 1.2.1 each evaluated four monochromatic cases on a shared
64 by 64 focal grid. The cases include a circular aperture, an asymmetric
pupil with phase errors, and two sources propagated through a complex focal
mask and a Lyot stop. An explicit matrix discrete Fourier transform supplies
the reference. The largest absolute torchsky–POPPY pixel difference across
16,384 bins was 6.94 × 10⁻¹⁷ of incident energy. The modelled
coronagraph transmitted 5.37% for the on-axis source and 72.08% for the
off-axis source. The tolerance was 2 × 10⁻¹² of incident energy per
bin. [Measured products and tolerances](../benchmarks/scorecards/20261201_poppy_fraunhofer/execution.json) · [POPPY propagation](https://poppy-optics.readthedocs.io/en/latest/api/poppy.Wavefront.html)

The campaign uses the CANFAR rerun from job `lays5vj2`. The job built
torchsky from the staged source snapshot and used the harness's locked
Linux `bench` environment. Its largest torchsky–POPPY pixel difference was
4.16 × 10⁻¹⁷ of incident energy over the same 16,384 bins. [CANFAR score](../benchmarks/scorecards/20261201_poppy_fraunhofer_canfar/score.json) · [CANFAR runner](../scripts/canfar/run_psf_poppy.sh)

With the POPPY 1.2.1 wheel downloaded from PyPI, install it in the harness
test environment and use the same wheel for provenance.

```sh
pixi run -e test install-subject ../torchsky
pixi run -e test -- python -m pip install --no-deps --no-index /tmp/poppy-1.2.1-py3-none-any.whl
pixi run -e test -- python -m benchmarks.bench_poppy_fraunhofer \
  --poppy-wheel /tmp/poppy-1.2.1-py3-none-any.whl --out /tmp/new-poppy-comparison
pixi run -e test -- python -m benchmarks.score_psf_campaign \
  --runs /tmp/new-poppy-comparison/runs.json --tool poppy --track fraunhofer_common_grid
```

### Wide-field and high-angle stress tests

CANFAR job `n1gd3uc3` used a shared annular pupil with an asymmetric
transmission and a spider. At seven field angles from 0.50° to 30.63°, the
largest difference between POPPY and torchsky on the common direction-cosine
grid was 2.55 × 10⁻¹⁵ of incident energy per bin. The FFT assigns the tilted
source to the expected bin. To get an angular separation, transform the radial
direction cosine with arcsine. To position it on an ideal tangent plane,
divide the transverse direction cosines by the longitudinal direction cosine.
At 1.12° off axis, taking the linear FFT coordinate as an angle shifts the
source by 0.256 arcsec. Using that coordinate directly as the ideal
tangent-plane radius produces a 0.769 arcsec-equivalent error. [CANFAR report](../benchmarks/scorecards/20261201_poppy_wide_field_canfar/wide-field.json)

A second check propagated a pair of periodic plane waves at the same
angles and compared the interference image with a closed-form scalar
Helmholtz solution with longitudinal direction cosine
`sqrt(1 - l**2 - m**2)`. POPPY agreed with the quadratic Fresnel limit
within 1.1 × 10⁻¹³ in intensity relative to the mean. At 24 wavelengths of
propagation, its RMS difference from the exact scalar solution rose from
0.44% at 8.60° to 7.06% at 17.28° and 61.65% at 30.63°. The test uses
exactly sampled periodic modes and checks them directly against the
closed forms. The numerical values apply to this propagation distance,
wave pair, and contrast. Wide-field telescope aberrations require
instrument benchmarks. [Fresnel propagation in POPPY](https://poppy-optics.readthedocs.io/en/latest/fresnel.html) · [Exact scalar angular-spectrum propagation](https://qiweb.tudelft.nl/aoi/wavefieldpropagation/wavefieldpropagation/)

The [CANFAR runner](../scripts/canfar/run_psf_poppy.sh) takes `wide-field` as
its second argument and runs `benchmarks.bench_poppy_wide_field` from the
staged harness source.

### Compare exact scalar propagation against Fresnel

The `fresnel_common_grid` track compares torchsky angular-spectrum propagation
and POPPY 1.2.1 Fresnel propagation on the same complex input fields,
sample pitch and output grid. Direct complex matrix sums evaluate both
the square-root scalar Helmholtz phase and its quadratic Fresnel
approximation. Each package agrees with the corresponding direct calculation.
The simulations include a near-axis fringe, a high-angle fringe, a tilted
localized beam and two intersecting localized beams.

Torchsky's largest difference from the exact sampled reference was
1.02 × 10⁻¹⁶ of the incident squared-field sum per pixel. In the three
high-angle cases, POPPY's RMS intensity error against the same reference
was 29.6–46.8% of mean intensity. Both methods use periodic, equally
sampled planes. Physical accuracy for an isolated optical system still
depends on sampling, padding and the validity of its scalar description.
[Measured fixture errors](../benchmarks/scorecards/20261201_poppy_fresnel/execution.json)

```sh
pixi run -e test -- python -m benchmarks.bench_poppy_fresnel \
  --poppy-wheel /tmp/poppy-1.2.1-py3-none-any.whl --out /tmp/new-fresnel-comparison
pixi run -e test -- python -m benchmarks.score_psf_campaign \
  --runs /tmp/new-fresnel-comparison/runs.json --tool poppy --track fresnel_common_grid
```

### Check finite-aperture convergence

The continuous reference integrates the full scalar Rayleigh–Sommerfeld
kernel, including the term proportional to 1/r³. It samples 63 physical
output coordinates for each of three compact apertures. Increasing the
Gauss–Legendre order from 448 to 640 in each dimension changed the
reference complex field by at most 1.25 × 10⁻⁸ in relative L2. The two
renderers use the same physical inputs and output coordinates. [Finite-aperture results](../benchmarks/scorecards/20261202_poppy_finite_aperture/convergence.json) · [Scalar diffraction reference](https://www.diva-portal.org/smash/get/diva2%3A213907/FULLTEXT01.pdf#page=29)

On the 640×640 grid, the near-axis, high-angle and two-aperture intensity
errors were 0.00142%, 0.0337% and 0.0178% for torchsky and 0.742%, 133.7%
and 32.7% for POPPY Fresnel. These are relative L2 errors across the 63
probes. The high-angle torchsky error was 143.3% on the initial one-wavelength
pitch grid. The incident transverse direction lies beyond that grid's
Nyquist frequency. Separate pitch and extent sweeps expose sampling and
periodic wraparound errors even when the longitudinal phase is exact.

```sh
pixi run -e test -- python -m benchmarks.bench_poppy_finite_aperture \
  --poppy-wheel /tmp/poppy-1.2.1-py3-none-any.whl --out /tmp/finite-aperture.json
```

## Run PSF scale tests on CANFAR GPUs

The `gpu-scale` mode of the [CANFAR runner](../scripts/canfar/run_psf_poppy.sh)
uses the locked `cuda-bench` environment and a staged torchsky source
snapshot. It exercises coherent pupil propagation with and without a
coronagraph, including gradients with respect to optical path coefficients.
It also exercises sparse native-pixel transport with a field- and
wavelength-dependent, exactly pixel-integrated test profile. The largest
native case uses 65,536 sources, 1,638,400 source–pixel edges, and 16
wavelength nodes. The largest coherent case uses 96 wavefronts on
2048×2048 pupil grids in batches of four.

The GPU run checks CPU/CUDA agreement in float32 and float64 on small
problems, then checks energy conservation or retained throughput, chunk
invariance, and the native transport adjoint at scale. It reports synchronized
wall times per workload for forward and forward-plus-backward, one warmup and
three timed repeats, and the PyTorch allocator's peak allocated and reserved
bytes. Hardware, dependencies and source identity accompany the results.
These benchmarks measure individual operators. Archive-scale training and
end-to-end comparisons with the science specialists need their own runs.

CANFAR job `om6d2f6b` completed seven scale cases on one H100 NVL MIG
1g.12gb instance. In the largest optical case, the median forward time was
0.633 s and the median forward and backward time was 1.344 s, with
1.66 GiB peak allocated device memory for forward and backward. The largest
native case took 0.0537 s forward and 0.0781 s forward and backward, with
222 MiB peak allocated for the latter. CPU and CUDA gradients passed the
small float32 and float64 comparisons. The GPU cases passed flux, throughput
and numerical checks. [CANFAR measurements](../benchmarks/scorecards/20261201_psf_gpu_scale_canfar/gpu-scale.json)

CANFAR job `erzftdiu` exercised the angular-spectrum path on 64
1024×1024 complex fields on an H100 NVL MIG 1g.12gb instance. The
float32 result had a maximum absolute intensity error of 2.03 × 10⁻⁶
and a maximum absolute phase-gradient error of 5.36 × 10⁻⁷ against the
analytic two-wave fixture. The median forward-plus-backward time was
0.0968 s and the peak allocated memory was 580 MiB. [Exact propagation on CUDA](../benchmarks/scorecards/20261201_psf_exact_gpu_canfar/gpu-scale.json)

CANFAR job `ungncdci` measured source-conditioned shutter integration
on an H100 NVL MIG 3g.47gb instance. Its largest case had 131,072 sources,
81 native pixels each and 12 shutter nodes, or 127.4 million response
evaluations. Median forward and forward-plus-backward times were 0.168 s
and 1.268 s, with 168 MiB peak allocated for the latter. Smaller problems
passed CPU/CUDA flux and gradient agreement checks in both float32 and
float64. The large case preserved the analytic full-plane throughput
bound on finite native stamps. [Motion scale scorecard](../benchmarks/scorecards/20261205_psf_motion_gpu_canfar/gpu-scale.json)

Use the smoke profile for a small local simulation.

```sh
pixi run -e test -- python -m benchmarks.bench_psf_device_scale \
  --device cpu --profile smoke --repeats 1 --out /tmp/psf-smoke.json
```

## Run a specialist in its native environment

Prepare a trusted JSON recipe with `case`, `track`, paths named `input`, `split`, `protocol` and `reference`, and `methods` mapping tool IDs to argument arrays. Paths and commands resolve from the recipe's directory. Freeze the input asset manifest with checksums, calibration products, units, selection masks and input permissions, the split with field/visit/sequence IDs, and the protocol with reference versions, hardware budget, bin edges and thresholds. Pin versions of native tools and record the version or revision of every adapter, including paper-method reproductions. Each adapter should verify the identities of the assets it opens. The runner hashes the three shared control files, compares them with the evaluator's reference, and supplies their paths and a unique output path to each method. Blind truth stays with the evaluator. Store it outside the workers' readable inputs when running a formal blind challenge.

The frozen protocol JSON must include a `method_versions` object keyed by the method IDs, with an exact version or revision string for each program. Each argument array must contain `{input}`, `{split}`, `{protocol}` and `{product}` as whole arguments. Supply the installed program or adapter for the tool and its actual runtime. For example a pinned Python environment can launch an adapter as `["/path/to/env/bin/python", "export_piff.py", "{input}", "{split}", "{protocol}", "{product}"]`. This example requires a Piff exporter supplied by the campaign owner. The runner accepts Julia, compiled programs and separate instrument software environments through the same argument interface.

```sh
pixi run -e test -- python -m benchmarks.run_psf_comparisons --recipe /path/to/recipe.json --out /path/to/new-run
```

The runner writes command lines, working directory, wall time, exit status, product hashes, logs and scores. A missing executable or failed export leaves an explicit failure and a nonzero exit. Use a fresh output directory per attempt. Record fit and inference time separately, number of threads, hardware, peak memory, batch size and repetitions before interpreting throughput. Whole-process timings alone include interpreter startup and I/O.

## Score existing products

Use a JSON run index with relative paths. For example, after obtaining the actual AO products:

```json
{"batches":[{"case":"adaptive_optics","track":"withheld_ao_stars",
  "reference":"ao/reference.json","subject":"ao/torchsky.json",
  "comparators":{"tiptorch":"ao/tiptorch.json","prime":"ao/prime.json"}}]}
```

```sh
pixi run -e test -- python -m benchmarks.score_psf_campaign --runs /path/to/runs.json --json-out /tmp/psf-coverage.json
pixi run -e test -- python -m benchmarks.score_psf_science --help
```

Use a separate frozen index for each independent dataset/configuration or combine the trials into one product with unique observation IDs. The campaign report rejects duplicate case/track/tool submissions within an index. A batch compares peers with the same reference and subject output. For software with different instrument support, use separate matched batches. Report the supported domain for each result.

**Science products.** The [science scorer](../benchmarks/score_psf_science.py) documents every field and unit. All exports declare the case and SHA-256 digests of input, split and protocol. Tool exports give tool ID, version and executable, import path or versioned artifact, and the full set of observation rows. The evaluator adds truth, independent block and predeclared stratum for each row, and a track ID in the header. Examples of strata include galaxy colour, blend contrast, off-axis angle, companion separation, trail length and source electrons per video frame. Score both methods on the same rows, including unsuccessful detections and empty search fields. The output contains paired differences and block-jackknife intervals where identifiable. Failed forced fits must remain visible when assembling the index. A method unable to report the complete forced sample has missing coverage.

**Response and diagnostic products.** All software-specific component channels are listed in the inventory. Each science case also has mandatory secondary channels in the [campaign scorer](../benchmarks/score_psf_campaign.py). The evaluator reference declares each channel's unit, shape and SHA-256 of its ordered coordinate grid, including aperture/bins, masks, axes and weighting. Each method exports a real numeric NumPy array per channel and declares its path, file SHA-256, unit and grid SHA-256. Real and imaginary interferometric channels are paired separately. The scorer compares every sample on the frozen support, reporting signed bias, RMS and maximum absolute difference. Diagnostic tracks require independent truth or an explicitly declared null target for each channel and also score each method against it. A component reference without independent truth measures parity between products.

**Crowded fields with zero isolated calibrators.** The evaluator checks the isolated-calibrator count in every field. Both methods initialize positions from the pixels and record `source_initialization="pixels"`, `source_count_prior`, their `psf_fit` mode and their instrument `psf_prior` (use `"none"` if absent). Both must receive the same information about source count. A pilot can supply the number of blended sources per patch. The full-field discovery comparison must infer that number and count missed and spurious sources. Torchsky must report a PSF learned from the field with `psf_fit="joint_field"`. A specialist using a fixed library can serve as a labelled control. Withhold reference positions from fitting and use them afterward to identify and score blends. The forced-blend track can use supplied positions.

For response products, a dimensionless encircled-energy channel on 12 predeclared apertures has the following shapes. Replace each symbolic digest with the actual 64-character SHA-256. Paths are relative to the JSON header containing them.

```text
reference.channels.encircled_energy = {unit: "1", shape: [12], grid_sha256: GRID,
    truth: {unit: "1", grid_sha256: GRID, path: "truth.npy", sha256: TRUTH_FILE}}
product.channels.encircled_energy   = {unit: "1", grid_sha256: GRID,
    path: "prediction.npy", sha256: PRODUCT_FILE}
```

**Science tracks.** Supply known-shear ensembles and reserved star shapes for lensing, forced blend fits, zero-isolation fields and full-field searches for crowding, withheld stars and matched telemetry tiers for AO, blind searches and companion characterization for direct imaging, injected trails, independent ephemeris trails and tracking limits for trails, and simulated bursts, real bursts with injections and resolution/cadence diagnostics for video. Read-only raw observations, reference catalogues, instrument libraries, fake-source truth and external package installs are separate campaign inputs. Record when a control or component is unavailable, requires telemetry, or uses a shared downstream estimator. A common estimator cannot establish an advantage in that estimator.
