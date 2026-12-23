# Predicting DECam stellar light between five and eight pixels

We withheld a ring of 124 pixels per stamp from the flux, centroid and sky
fit. Across 4,885 reserved detections, the Torchsky models had the lowest
median weighted pixel residuals with both sky choices on each visit.
Learning a radial correction from the other detectors improved Piff and
PSFEx on this metric. Torchsky's changes were smaller and of mixed sign.

These are two **development** exposures of the same crowded field in
DECam r. The comparison uses all 61 active detectors on each visit. There
are 2,445 stamps on 975928 and 2,440 on 1179801, including the supplement.
Together they contribute 605,740 evaluation pixels. One star can appear
on both visits. These data informed earlier model development. They do
not support independent season transfer or a claim about absolute flux.

## Measurements

For each stamp compute the square root of the mean of the squared
residual times the archived pixel weight over the evaluation ring.
The table gives the median across stamps, lower is better. We use
native survey weights as supplied. The numbers are **not** calibrated
noise significances. [All values and per-CCD medians](scores.json)
also include the 90th percentile and the signed and absolute residual
sum in the ring divided by the fitted 21-pixel-square stamp flux.

| Visit | Archived response | Mesh | Mesh + transfer | Plane | Plane + transfer |
|---|---|---:|---:|---:|---:|
| 975928 | Piff | 16.71 | 15.60 | 18.84 | 15.31 |
| 975928 | PSFEx | 14.29 | 14.22 | 16.00 | 14.19 |
| 975928 | Torchsky mesh | 13.20 | 13.31 | 13.71 | 13.49 |
| 975928 | Torchsky Unit Huber | 13.34 | 13.22 | 13.40 | 13.50 |
| 1179801 | Piff | 12.85 | 11.96 | 16.59 | 11.60 |
| 1179801 | PSFEx | 14.42 | 10.70 | 10.55 | 10.41 |
| 1179801 | Torchsky mesh | 9.98 | 10.31 | 10.24 | 10.04 |
| 1179801 | Torchsky Unit Huber | 9.71 | 9.89 | 9.77 | 9.78 |

The tails change the interpretation. On 1179801 the 90th percentile
with the plane and no transfer was 28.16 for Piff and 29.24 for Unit
Huber. On 975928 the median absolute integrated ring residual with
the same fit was 2.56% for Piff, 2.02% for PSFEx, 1.42% for Torchsky
mesh and 1.41% for Unit Huber. Background errors, other stars, imperfect
registration and the PSF all enter these residuals. This is an inner
wing test. No extrapolation to a scattering halo beyond the cutout is
justified.

## Protocol

1. Use the previous [paired study](../20261212_psf_detector_response/README.md)
   detector inputs, the original reserved masks and the archived model
   predictions. Check detector hashes, the calibration data digest, the
   cached mesh and Unit Huber predictions against their parent records.
   No peer was retrained. Calibration and execution subjects are separate.
2. Normalize each model to unit sum in the complete 21 × 21 stamp. Fit
   the profile and two linear shift modes by weighted least squares on
   pixels at radius below 4 or at least 9, measured from the integer stamp
   centre. Score pixels with radius at least 5 and below 8. Leave a gap
   on both sides. Mesh uses the archived Source Extractor mesh subtraction.
   Plane fits an additional level and two slopes simultaneously. Original
   source detection, centroids and mesh estimation used the native image,
   so withholding applies only to this downstream fit.
3. For transfer, compute each calibration stamp's weighted mean residual
   per pixel in each of the three one-pixel radial bins and divide by its
   fitted flux. Use the median across the *other* 60 CCDs within the same
   exposure to predict a residual per unit flux on the target CCD. Correct
   only the ring prediction. This spends additional calibration pixels,
   leaves the primary fit unchanged and provides no full-plane normalized
   PSF. The per-CCD improvement count uses the median paired change within
   each CCD. It can differ from the change in the overall median.
4. Keep historical inputs frozen. The [script](../../bench_psf_decam_wing_transfer.py)
   uses the parent replay's WORK and cached detector fits, and an explicitly
   installed subject. The output must be a new file.

```sh
unset PYTHONPATH
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
pixi run -e test install-subject ../torchsky
pixi run -e test -- python -m benchmarks.bench_psf_decam_wing_transfer \
  --work "$WORK" --cache "$WORK/mesh-extra.npz" --fits "$OUT/fits" \
  --out "$OUT/new-wing-transfer.json"
```
