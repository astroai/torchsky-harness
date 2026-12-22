# Joint PSF calibration on two DECam visits

The shared response fit reduced the original Torchsky mesh repeat RMS
by **0.13 mmag** on the 301 held stars. The median barely changed and the
90th percentile got worse. The previously trained Unit Huber model still
gave the lowest RMS among the shape fits shown below. Piff gave the
lowest median. These differences do not establish which system measures
absolute flux most accurately.

![Repeat residuals for Piff and Unit Huber, and median and 90th percentile by method](repeats.png)

## What was independent

Use the [DECaPS-East development replay](../20261211_decam_r_repeat/README.md)
of `r` exposures 975928 and 1179801. The same 301 paired stars represent
all 61 active CCDs in both visits, including five pairs selected to complete
the detector roster. Source Extractor supplied candidate positions and
mesh subtraction. The archived responses come from
[Piff, PSFEx and two Torchsky fits](../20261212_psf_detector_response/README.md).
All four use the same measurement code here. No peer pipeline was retrained.

The first experiment below learns from **925 other pairs** in the original
training partition. Each centre on either visit must be more than 10 arcsec
from every scored centre on either visit. All 925 passed. The minimum was
10.46 arcsec. This guard applies to the new calibration. Original source
selection, mesh estimation and archived models retain their own procedures.

The second experiment holds out complete CCDs from the new correction.
It reuses the 301 pairs across folds. Both experiments use two previously
inspected visits. Independent nights, blind source discovery, variable
source classification and the true flux of each real star remain open.

## Transfer from separate stars

In the [transfer experiment](../../bench_psf_decam_repeat_precision.py),
estimate a relative count scale of 0.937909 for visit two from the median
ratio of unconstrained Torchsky mesh shape fits on the 925 pairs. With
this scale fixed, fit a common flux for each calibration source and one
shared response correction per visit. Include separate shift coefficients
and optionally a local plane on each stamp. Joint mesh keeps the original
mesh. Joint plane adds the plane during calibration only.

The response correction has four terms per visit. Three centred second
differences adjust width and shear. The last redistributes mass between
the nominal profile and four copies shifted by four native pixels along
the axes. Project out the change in stamp sum before fitting. All
profiles use the same 21 × 21 stamp flux convention. Coefficients are
signed. The resulting correction is a local model of the delivered PSF.
It has no absolute throughput or halo normalization beyond the stamp.

For each pair, divide the pixel weights by the pair's total weighted
image power. Apply a QR factorization to the augmented matrix containing
the source, nuisance, response and data columns. Retain its triangular
factor. Every trial residual lies in the span of these columns, so this
preserves the objective including its constant term. The tests compare
the fitted coefficients and loss against the direct native-pixel solve.
For the linked calibration this reduces 882 rows to 14 with mesh or 20
with a plane. The calibration uses blocks of 32 pairs and four
Gauss–Newton steps with backtracking. Training loss fell from 47.95 to
45.94 for mesh and from 39.46 to 38.40 with the plane.

On each scored visit independently fit a flux, two shift terms and three
shape terms to the mesh-subtracted pixels using the native weights. Form
the difference `−2500 log10(f2 / f1)` in millimagnitudes. Subtract each
method's median across scored pairs for the first three columns, as in
the historical study. The last column uses the **same fixed training
scale** for all methods instead of recentering. It includes any
method-dependent offset relative to the Torchsky mesh calibration.

| Profile | RMS | Median absolute | 90th percentile absolute | RMS with fixed scale |
|---|---:|---:|---:|---:|
| Torchsky mesh | 46.55 | 12.14 | 36.22 | 46.84 |
| Joint mesh | 46.42 | 12.14 | 37.51 | 46.84 |
| Joint plane | 46.50 | 12.22 | 36.55 | 46.73 |
| Torchsky Unit Huber | 45.73 | 10.94 | 36.36 | 45.72 |
| Piff | 45.84 | 10.18 | 38.45 | 45.92 |
| PSFEx | 47.01 | 11.06 | 38.02 | 52.08 |

Resample 61 detector groups with replacement 5,000 times, retaining
all paired method measurements and recomputing each median. For RMS,
Unit Huber minus Piff was −0.11 mmag with a percentile interval of
−0.80 to +0.52 mmag. Unit Huber minus PSFEx was −1.29 mmag with an
interval of −2.08 to −0.28 mmag. The joint mesh gain versus Torchsky
mesh was small, with a difference interval of −0.241 to −0.004 mmag.
These intervals condition on the fitted responses and two exposures.
They exclude calibration uncertainty, shared exposure effects and
selection among many experiments. On the original 296 stars, Unit Huber,
Piff and PSFEx gave 45.15, 45.19 and 46.47 mmag respectively.

### Check the largest repeat differences

Three stars on CCDs 54, 35 and 31 account for 46.2% of the squared
Unit Huber differences. They rank first through third in all six shape
fits. Centred differences in three unweighted square apertures on the
same mesh-subtracted pixels have the same signs and comparable sizes.

| CCD | Unit Huber | Piff | 7 × 7 | 13 × 13 | 21 × 21 |
|---|---:|---:|---:|---:|---:|
| 54 | −371 | −376 | −395 | −383 | −360 |
| 35 | −284 | −281 | −318 | −305 | −280 |
| 31 | +269 | +272 | +296 | +285 | +269 |

All differences are in mmag. The stars remain in every full-plane score.
The aperture agreement makes a method-specific explanation less likely.
Variability, blends, registration and shared image defects still require
independent visits or external measurements.

### Test residual weighting

Use only the 925 calibration pairs to estimate how much the Torchsky
mesh fit misses at each native stamp pixel per visit. Divide whitened
residuals by the square root of one minus the diagonal of the weighted
projection onto the fit. Estimate scale by median absolute residual about
zero divided by the Gaussian 75th percentile, with a floor of one.
The result is an empirical mismatch scale. It includes structured light,
crowding and calibration error. Use inverse scale squared to adjust the
original precision. Separately apply six Student-t reweightings with four
degrees of freedom. Keep held positions, pixels and flux freedom identical.

| Measurement | Unit Huber repeat RMS (mmag) | Simulated isolated RMS | Simulated blended RMS |
|---|---:|---:|---:|
| Native weights | 45.73 | 0.143% | 5.93% |
| Empirical scale | 46.62 | 0.162% | 6.29% |
| Student-t | 48.96 | 0.170% | 4.08% |
| Both | 49.99 | 0.162% | 4.19% |

The [independent simulator](../../bench_psf_detector_injections.py) gives
384 clean and 384 paired contaminated stamps. It uses a known integrated
Gaussian mixture at the nominal position, perturbed centroids, and a
companion with 20% of the primary flux at 4–8 pixels. Score fractional
primary flux error against injected stamp flux. The two simulated visits
contain different objects. The transfer here is the pixel weighting rule
and scale map, with the simulated nominal profile supplied to every arm.
Student-t reduced contamination at a cost on clean stars and real repeats.
None of the empirical scale fits improved real repeat RMS for the four
archived profiles.

## Detector holdout

The [detector experiment](../../bench_psf_decam_joint_calibration.py) uses
four folds by physical CCD number modulo four. The same star always stays
in its fold. Each calibration estimates its relative count scale on the
other folds using its nominal profile and sky choice. Use this fixed scale
when scoring its held detectors. Independent gives both calibration fluxes
freedom. Joint links them. The score always measures the fluxes separately
with the two linear shifts, **without** the three extra per-star shape
terms used above. The entries below are RMS differences in mmag and use
different zero-point and fitting conventions from the first table.

| Starting profile | Mesh | Plane | Independent + plane | Joint + plane | Joint + mesh |
|---|---:|---:|---:|---:|---:|
| Piff | 50.36 | 52.96 | 52.16 | 52.16 | 49.95 |
| PSFEx | 51.33 | 52.64 | 52.93 | 52.50 | 54.53 |
| Torchsky mesh | 51.62 | 52.96 | 51.26 | 51.15 | 49.77 |
| Torchsky Unit Huber | 50.50 | 53.04 | 51.24 | 51.14 | 49.59 |

For the ring test, transport the other visit's independently fitted
amplitude and fit shifts and optional sky on target pixels at radii below
4 or at least 9. Score the weighted RMS at radii from 5 inclusive to 8
exclusive, in both directions. Unit Huber with mesh gave medians 14.23
and 10.35. Joint mesh gave 14.53 and 10.64. Thus even an improvement
in the flux difference can coexist with worse prediction of withheld
pixels. Original detection and mesh estimation saw the whole image.
Native weights are used as supplied and have no demonstrated calibration
as noise significances.

## Evidence and reproduction

[Detector scores](joint.json.gz) · [Transfer and simulation scores](precision.json.gz) ·
[Paired intervals and original sample](audit.json) · [Audit script](../../audit_psf_decam_joint.py)

Use the [archived detector inputs](../20261212_psf_detector_response/README.md)
and a fresh output directory. `WORK` holds both visits and `FITS` points
to the directory containing `unit_huber.npz`. The install record identifies
the exact noneditable subject used for each replay.

```sh
unset PYTHONPATH
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2 MPLBACKEND=Agg
pixi run -e test install-subject ../torchsky
for name in joint_calibration repeat_precision
do
  pixi run -e test -- python -m benchmarks.bench_psf_decam_$name \
    --work "$WORK" --cache "$WORK/mesh-extra.npz" --fits "$FITS" \
    --out "$OUT/$name.json"
done
pixi run -e test -- python -m benchmarks.audit_psf_decam_joint \
  --joint "$OUT/joint_calibration.json" --precision "$OUT/repeat_precision.json" \
  --output "$OUT/audit"
```
