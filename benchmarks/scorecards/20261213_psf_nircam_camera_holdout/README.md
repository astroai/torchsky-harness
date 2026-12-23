# Transfer to a third camera on M92

**The same frozen ground-based coefficients improve one NIRCam
measurement model and degrade another.** With bicubic templates they
reduce median magnitude differences by 43% and centroid differences by
18%. Applying them to the continuous pixel-integrated template more
than doubles the magnitude difference and raises the position
difference by 67%. Both directions persist when resampling regions.

![Magnitude and position changes by PSF model and calibration](transfer.png)

The [CANFAR run](canfar.json) used real F277W observations, with no
external source catalogue. It detected 22,572 peaks on the first
dither. After the reference cuts, 8,721 fell in scoring tiles. The
first two exposure masks left 699 candidates and the last exposure
mask left **278 stars**. Every one of those 278 passed the positive
flux and one-pixel shift cuts for all 16 configurations. The four
detector quadrants contributed 103, 82, 30 and 63 stars. The masks
exclude most candidates, so the conclusions apply to these supported
stars. Both renderers used 202 independent template candidates. A
separate 128 stars supplied the target corrections where applicable.

## Results on the same stars

All stellar columns are absolute differences between two dither
measurements after removing a common offset. Lower values are better.
The last column is the median relative prediction error on the last
dither, measured by alternating which pixels supply fit constraints.

| Template | Correction | Median mmag | P90 mmag | Median px | P90 px | Pixel error |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Bicubic | None | 21.00 | 45.09 | 0.03364 | 0.06411 | 0.6852 |
| Bicubic | Frozen DECam | 12.42 | 31.33 | 0.02714 | 0.05004 | 0.6987 |
| Bicubic | Frozen WIRCam | 12.61 | 30.89 | 0.03908 | 0.07234 | 0.6809 |
| Bicubic | Frozen pooled | 11.89 | 31.38 | 0.02765 | 0.04940 | 0.6881 |
| Bicubic | Local | 12.35 | 30.72 | 0.04154 | 0.07169 | 0.6814 |
| Bicubic | Adapted DECam | 13.66 | 29.78 | 0.03013 | 0.05504 | 0.6824 |
| Bicubic | Adapted WIRCam | 12.41 | 31.40 | 0.04366 | 0.08273 | 0.6821 |
| Bicubic | Adapted pooled | 13.52 | 29.76 | 0.03323 | 0.05996 | 0.6827 |
| Integrated | None | 11.19 | 27.96 | 0.03154 | 0.07987 | 0.6752 |
| Integrated | Frozen DECam | 30.46 | 72.59 | 0.05360 | 0.17744 | 0.7239 |
| Integrated | Frozen WIRCam | 19.12 | 43.81 | 0.05263 | 0.15881 | 0.6899 |
| Integrated | Frozen pooled | 23.27 | 59.20 | 0.05262 | 0.16113 | 0.7096 |
| Integrated | Local | 11.19 | 27.11 | 0.03433 | 0.08646 | 0.6750 |
| Integrated | Adapted DECam | 10.79 | 28.49 | 0.02497 | 0.10981 | 0.6761 |
| Integrated | Adapted WIRCam | 11.46 | 31.29 | 0.04146 | 0.14614 | 0.6758 |
| Integrated | Adapted pooled | 11.10 | 27.92 | 0.03383 | 0.11157 | 0.6756 |

The best median results among the 16 configurations came from the
integrated model with transferred DECam phase terms and local shape
coefficients. Its 90th percentile position difference reached
0.10981 px, over twice the 0.04940 px of the bicubic model with
frozen pooled parameters. Choosing by median alone would conceal that
loss. Choosing by the pixel score alone also gives a different ranking.

### How stable are the differences?

The [local replay](local.json) selected the same stars as CANFAR and
reproduced all median and P90 stellar statistics within 0.00005 mmag
and 0.000001 px. A [follow-up spatial audit](spatial.json) remeasured
the local stars and verified each statistic before resampling. For each
scale it drew 2,000 samples of occupied regions on the 00002 grid,
with replacement. All methods and both measurements of each source
stay together. Recompute the common offsets in every sample.

For 106 occupied 128-pixel tiles, the central 95% of differences between
the frozen pooled correction and each template's own control were

| Template | Change in median mmag | Change in median px |
| --- | ---: | ---: |
| Bicubic | −12.99 to −5.69 | −0.00938 to −0.00271 |
| Integrated | +9.03 to +16.42 | +0.01680 to +0.02976 |

Repeating this check with the 54 occupied 256-pixel tiles preserved
both signs. The median magnitude difference of the uncorrected
integrated template relative to corrected bicubic was −0.70 mmag,
with a 128-pixel interval from −2.44 to +1.24 mmag. That small
advantage is uncertain. The intervals condition on the fitted models
and these exposures. They cannot capture variation between visits
or errors shared across the field. The choice of contrasts was made
after the primary run.

### What to share across instruments

The result is consistent with learning a correction to the common
estimator, including interpolation and template construction. It
does not determine how much comes from the optics or detector.
The two shape coefficients fitted on NIRCam are about 0.110 and
0.055 with bicubic templates and 0.003 and −0.001 with integrated
templates. A static correction for the former can overcorrect the
latter. Do not promote one global residual vector as a default.

For the next comparison, learn the source-camera corrections afresh
with the integrated renderer and freeze them for another field.
Cross the training and evaluation renderers in both directions.
Keep a camera-specific adjustment whose zero setting is a valid
control. Test the tails with iterative recentering and contaminated
stamps separately. Use injected stars to measure flux and centroid
bias and check an independent visit before selecting a production
configuration. This study measures differential repeatability on one
field. It does not compare absolute photometry, background transfer,
blind detection completeness or speed across instruments.

## What was fixed in advance

The [protocol](protocol.json) pins hashes of the camera comparison code,
[ground-based parameters](../20261213_psf_cross_camera/complete.json) and
[MAST inputs](../../../campaigns/continuous_sky/protocol/in/psf_m92_f277w_inputs.json).
It was frozen before target scores. Use the nominal JWST programme 01334
F277W exposures 00001, 00002 and 00004 on NRCBLONG. Exclude the previously
inspected [M92 pilot](../20261203_m92_native_canfar/ingestion.json) rectangle
in each exposure, plus 15 pixels of padding. This study uses previously
unused stars in the same observations. It has one detector and one visit.

- Detect peaks on 00001 only. Project the reference coordinates through
  the FITS WCS onto the other two native grids. The coordinate maps and
  common footprint use the image headers. All image arrays stay native.
- Split reference coordinates into alternating 128-pixel tiles. Keep one
  parity for scoring. Split the other parity by tile column into template
  and calibration stars. Disallow shared native stamp pixels across roles
  on 00001 and 00002. Evaluation stamps may overlap one another. The
  template and correction each use only the pixel data from 00002.
- Use 15 × 15 stamps with all pixels valid through radius four and over
  90% valid at radius five or larger. Valid pixels have zero DQ, positive
  area and uncertainty, and finite measurements. The 00004 validity cut
  affects scoring only. Restricting to the intersection of exposures
  selects unusually clean data. No external catalogue is used.
- Verify the three FITS file hashes, calibration headers and SCI, ERR, DQ
  and AREA checksums. Convert SCI and ERR from MJy/sr to µJy per pixel
  with PIXAR_SR and AREA. Use diagonal inverse variances from ERR. There
  is no correction for correlated noise or uncertainty in the registration.

## Renderers and fits

**Bicubic** aligns and combines the template stamps with the same
median procedure as the ground-based comparison. Normalize the shifted
template over the stamp, as in that comparison. **Integrated** fits a
nonnegative continuous intensity distribution on a 25 × 25 lattice of
triangular basis functions separated by half a pixel. Torchsky's
`SplinePixelResponse` integrates each basis over the native pixel exactly
once. Normalize the pre-pixel masses, set their continuous centroid to
zero and preserve losses outside the stamp. Fit the masses and template
star offsets using up to 32 L-BFGS steps. Solve for the flux and sky plane
of each training star at each trial. The inverse-variance objective gives
each stamp unit weighted power after subtracting an outer median.

This comparison changes both template estimation and rendering. Its
differences cannot be attributed exclusively to pixel integration. The
finite spline support, stationary detector template and diagonal weights
are restrictions of this experiment.

For both templates compare eight settings. The uncorrected control has
no extra coefficients. Frozen DECam, WIRCam and equally weighted pooled
corrections import five coefficients. The local fit estimates all five
on 128 NIRCam stars. The three adapted fits import the three subpixel
phase coefficients and estimate the two shape coefficients on the same
128 stars. The modes preserve integrated stamp response and first
moments. A signed correction can yield negative model pixels. The
transfer test concerns the correction to a local template. There is
no zero-data NIRCam model.

For every star on both measurement dithers, fit the amplitude, two
linearized offsets and a tilted local sky. Form the position derivative
of the full model at ±0.001 pixel. No joint neighbour fit or iterative
centroid refinement enters this comparison. Map positions through the
native WCS into the second dither's pixel coordinates. Remove a common
median difference in each coordinate and in log flux. The resulting
metrics test relative repeatability across dithers, with no absolute
position or flux truth. The separate final-dither pixel score alternates
checkerboard halves, fitting the nuisance parameters on one half and
predicting the other. It is the weighted residual norm divided by the
weighted outer-median-subtracted data norm. The outer level and pixel
weights are fixed for that test.

## Reproduction

The [experiment](../../bench_psf_nircam_camera_holdout.py) uses an
explicitly installed Torchsky subject. Set `M92` to the directory
containing the three verified `_cal.fits` products. Run from the harness
root with the Astropy WCS, SciPy, Torchfits and Torch dependencies available.

```sh
unset PYTHONPATH
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pixi run -e test install-subject ../torchsky
pixi run -e test -- python -m benchmarks.bench_psf_nircam_camera_holdout \
    --input-dir "$M92" --output benchmarks_results/m92-camera/summary.json
```

To reproduce the [spatial audit](../../audit_psf_nircam_camera_holdout.py),
run the following on the recorded local inputs.

```sh
pixi run -e test -- python -m benchmarks.audit_psf_nircam_camera_holdout \
    --input-dir "$M92" --parent benchmarks_results/m92-camera/summary.json \
    --output benchmarks_results/m92-camera/spatial.json
```

The [CANFAR runner](../../../scripts/canfar/run_psf_nircam_camera_holdout.sh)
takes a frozen archive and its SHA-256. It retrieves public MAST products
directly to scratch. The archive contains the experiment, its harness
imports, the protocol, the input manifest, the parent result, the subject
installer and a noneditable Python-only Torchsky wheel. Only numerical
tensor operators are needed. The [run record](runs.json) identifies the
archive and the saved results.
