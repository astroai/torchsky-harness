# Sky subtraction in a crowded WIRCam field

On five later H-band exposures, Torchsky's protected local fit reduced
the median absolute difference between registered sky cells by **11.2%**
relative to SExtractor with repeat correction and **12.6%** relative
to Photutils with repeat correction. Both Torchsky local repeat fits
improved the median on **all four detectors**. The comparison includes
57,742 paired cells. The original development pass has 57,752.

![Registered repeat errors and injected diffuse signal recovery on the later pass](later.png)

## Later pass

The table gives median, 90th and 99th percentiles of absolute paired
differences in ADU. The last two columns give the recovered fraction
of an injected **diffuse** template. Higher recovery is better up to
100%. The [full scores](scores.json) include all 16 configurations,
both passes, individual detector results and point-source probes.

| Subtraction | Median | P90 | P99 | Persistent | One exposure |
| --- | ---: | ---: | ---: | ---: | ---: |
| Input control | 56.25 | 181.50 | 1359.00 | — | — |
| CFHT I‘iwi | 45.00 | 246.00 | 2277.80 | — | — |
| SExtractor | 27.57 | 80.49 | 298.28 | 39.57% | 39.57% |
| Photutils | 28.10 | 84.69 | 338.32 | 42.19% | 42.19% |
| Repeat template alone | 23.75 | 62.50 | 122.75 | 100.00% | 100.00% |
| I‘iwi + repeats | 25.25 | 75.25 | 468.40 | — | — |
| SExtractor + repeats | 11.94 | 32.71 | 88.06 | 39.50% | 39.57% |
| Photutils + repeats | 12.14 | 33.25 | 88.32 | 42.16% | 42.19% |
| Torchsky repeat + quadratic | 13.80 | 41.26 | 103.26 | 99.97% | 89.38% |
| Torchsky repeat + local | **10.54** | **29.67** | **71.70** | 99.94% | 63.62% |
| Torchsky repeat + protected local | 10.60 | 29.94 | 75.10 | 99.97% | 77.31% |

**Repeats explain much of the gain.** Giving SExtractor the repeat
template reduced its median from 27.57 to 11.94 ADU. On the development
pass the protected fit reached 8.44 ADU versus 9.56 with SExtractor
plus repeats. The later pass preserved the direction of the difference.
Transferring only a smooth detector model failed badly at 166.52 ADU
on the later pass. Without repeats, the Torchsky joint local model
reached 28.23 ADU, slightly worse than either single-image mesh.

**The choice depends on what needs protecting.** The unweighted local
repeat fit has the smallest scatter. Additional outlier downweighting
raised single-visit diffuse recovery from 63.62% to 77.31%. The smoother
quadratic version preserves more, at a cost in scatter. On single-visit
compact probes, the protected fit recovered 99.61% versus roughly
99.94% for both meshes. The PSF, transient and absolute photometry
questions remain open. Keep all three fits experimental and test
whole nights and other instruments [in the next comparison](vista.md).

## Inputs and split

The [CADC exposure manifest](../../../campaigns/continuous_sky/protocol/in/psf_wircam_bulge_20261213.json)
covers CFHT proposal 15AD91, field OGLE-2008-BLG-270, 5 May 2015.
All twenty 15-second H-band visits have four 2048 × 2048 detectors.
[CFHT's I‘iwi documentation](https://www.cfht.hawaii.edu/Instruments/Imaging/WIRCam/IiwiVersion2Doc.html)
describes the sky-retaining `s` and sky-subtracted `p` products.
Both are detrended. Torchfits decodes the FITS storage scale. Remove
`CHIPBIAS` once, exclude stored zero and saturation, and fit on the
`s` mask. Score all methods on the same live `s` and `p` pixels.
I‘iwi 2.1.200 uses neighbouring frames named by the `ODOSKY` cards.
It has a different calibration set and may include other processing.
Its archived images are dependent controls. We cannot reinject into
the pipeline from its outputs.

| Role | CFHT observation numbers | Use |
| --- | --- | --- |
| Calibration | 1801935–39 and 1801941–45 | Two five-position passes, reused for both tests |
| Development | 1801947–51 | Inspected during model development |
| Later | 1801977–81 | Selected after choosing the models, then evaluated separately |

Each evaluation fits its own changing sky. The later test uses no
development frames in the Torchsky or mesh fits. The telescope returned
to nearly the same detector coordinates, so this tests short-term
transfer within one night. The field, sources and calibration visits
are shared. A model can learn recurring PSF, sampling and registration
differences along with true background changes.

## What is measured

Phase correlation on the `s` images supplies integer translations.
The same alignment is used for every method and injection. For each
detector, form registered 32 × 32 pixel cells on the union of the
footprints, retaining complete cells with at least 512 live pixels.
Use a checkerboard of sky cells for evaluation. Fit Torchsky's
time-dependent terms on the other colour. Earlier calibration images
can supply the detector and dither templates at the evaluation locations.
Registration and the single-image mesh methods see the whole frame.

For each of ten dither pairs, difference corresponding cell medians
after background subtraction, then subtract the paired median to
remove the unconstrained zero level. Pool the absolute differences.
The reported median has no Gaussian rescaling. Pair counts are
dependent because the same sky and frames appear in multiple pairs.
A low error can result from erasing light, so it needs a second test.

We added two disjoint signals on a 384-pixel lattice. The diffuse
Gaussian has a peak of 200 ADU, σ of 48 pixels and radius of 144 pixels.
The Moffat star has a peak of 1,500 ADU, scale of 2.5 pixels, exponent
2.5 and radius of 12 pixels. They are applied together after detrending
with the original masks, without new shot noise, detector clipping or
spatial PSF variation. Centres fall in reserved cells. The diffuse
signal extends into fit cells. The compact cores do not.

For template `T` and change in estimated sky `ΔB`, report
`1 − ⟨T, ΔB⟩ / ⟨T, T⟩` on live pixels in complete reserved cells.
Sum projection terms before taking the ratio. Static probes are present
in every exposure including calibration. Single-visit probes are added
to just one evaluation image at a time, refitting and scoring that
image, then repeating for the other four. Sky corrections from either
probe can affect both projections. These numbers measure the response
of background subtraction. They do not test detection, PSF fitting,
aperture photometry or absolute sky accuracy.

## How the estimates differ

SExtractor 2.29.0 and Photutils 3.1.1 Background2D both use 64-pixel
meshes and a three-cell filter. The latter uses SExtractorBackground,
three-sigma clipping for up to five iterations and at most 50% excluded
pixels per mesh. Each mesh is subtracted on the native pixels. The
Torchsky experiment estimates one additive correction per registered
cell. All methods are scored at the cell scale.

The empirical template removes each calibration frame's median,
then projects out the mean over the available dither positions at
each sky cell. Average the resulting contrast at each dither across
the two calibration passes, using zero if either pass lacks support.
`repeat_only` subtracts this template with unit coefficient.
`sextractor_repeat`, `photutils_repeat` and `iiwi_repeat` apply the
same operation to the respective **background-subtracted** calibration
frames, then subtract the predicted contrast from the corresponding
test reduction. These are harness extensions of the named packages.

In the Torchsky repeat fit, solve

```text
z[i,e] = source[i] + amplitude × template[i,e] + polynomial[e](x_i,y_i) + error[i,e]
```

Here `i` indexes sky cells and `e` indexes the five visits. The scene
coefficient is free per cell. Each quadratic coefficient sums to zero
across visits. Torchsky's `profile_scene_background` solves the joint
problem by QR with two Huber reweightings. The local versions then
remove the shared scene from remaining residuals and call
`fit_local_background_planes` on 7 × 7 cell neighbourhoods. Use zero
local adjustment when the plane is unidentifiable. The protected
version applies Tukey bisquare weights using a separate robust scale
for each exposure before the local fit. This reduces absorption of
large changes in brightness.

The relative-only fit drops the empirical template. A separate
detector model uses shared cosine modes through total order eight,
estimated with relative visit planes on the calibration data. The
detector-only version transfers the modes directly. The joint version
refits relative quadratics after that transfer. All versions, including
the unsuccessful ones, appear in [the machine-readable results](scores.json).

## Reproduce

Run from the harness checkout with a noneditable subject. The
[staging command](../../stage_psf_wircam_bulge.py) checks file sizes,
CADC MD5, local SHA-256, target, times, filters, detector roster and sky
state. Omit `--download` when all forty files are present. The
[comparison](../../bench_psf_wircam_bulge.py) requires SciPy,
Photutils, Astropy and an executable SExtractor. Set `EXTRACTOR` to
its absolute path. The harness `smacs` environment provides Photutils,
and the `astrometry` environment provides SExtractor.

```sh
unset PYTHONPATH
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
ROOT=data/wircam/15AD91-OGLE-2008-BLG-270-H
pixi run -e smacs install-subject ../torchsky
pixi run -e smacs -- python -m benchmarks.stage_psf_wircam_bulge --root "$ROOT" --download
pixi run -e smacs -- python -m benchmarks.bench_psf_wircam_bulge \
  --root "$ROOT" --extractor "$EXTRACTOR" --output benchmarks_results/wircam/scores.json
```

The local CPU run used the noneditable installation recorded in
`scores.json`, with a working-tree build of Torchsky 0.6.0. We measured
the calibration, development and later images in batches and scored
their combined cell summaries. The CLI computes the same summaries
in one pass. No benchmark service or remote GPU job is required.
