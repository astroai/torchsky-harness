# Held flux recovery for blended variable stars

With supplied positions, allowing both stars to vary reduced the primary's
held flux RMS from 33.77% to 7.53% at 0.95 px separation. The same temporal
freedom raised the constant companion's RMS from 12.42% to 19.19%. The
catalogue-free fit recovered all 16 primaries at that separation and missed
all 16 companions. Its primary RMS was 32.05% after fitting the light curves.

## Fixture and fits

Generate 16 pairs of sources at each of three separations and 16 isolated
variables. Pair the primary, latent companion flux, seeing, dithers,
backgrounds and noise draws across cases. The primary has a sinusoidal
semi-amplitude of 35–60% of its mean with random phase. The companion stays
constant at 26–55% of the primary's mean. Render exact Gaussian pixel
integrals with SciPy's normal CDF on 13 × 13 native stamps. The Gaussian PSF
width changes on each visit, with x sigma from 0.80 to 1.38 px and y sigma
from 0.84 to 1.16 times x sigma. The visits have different subpixel
translations and unknown constant skies. Gaussian sky and read noise has
known diagonal variance independent of flux.

Fit nine training visits. All arms receive the calibrated PSFs, the
translations and the noise model. Evaluate the predicted incident flux
against simulation truth at four other phases. The held phases supply no
pixels or fluxes to the fits. Each varying arm receives the period and fits
a sine and a cosine for every source it models. The phase, amplitudes and
identity of the variable are unknown to the fits.

- **Independent varying** fits each supplied position as the sole source in
  the patch, with a separate sky per visit.
- **Joint static** fits both supplied positions together with one flux per star
  across visits and a separate sky per visit.
- **Joint varying** uses the same positions and adds two periodic terms per
  star.
- **Discovered varying** runs the static-flux catalogue-free search on the
  training visits with a fixed geometry grid. Freeze the discovered
  positions and refit all its sources together with the same periodic
  terms. Match to truth within 0.45 px for scoring. Count any unmatched
  detection, including a misplaced source, as an extra.

## Held recovery

RMS below is the square root of the mean squared flux error in units of
each star's injected mean flux. Discovered flux metrics cover matched
sources. The match counts make the resulting selection explicit.

| Separation | Independent varying RMS, primary / companion | Joint static RMS, primary / companion | Joint varying RMS, primary / companion | Discovered varying RMS, primary / companion | Matched companions | Unmatched detections |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Isolated | 3.85% / — | 33.25% / — | 3.85% / — | 3.84% / — | — | 0 |
| 0.95 px | 30.00% / 229.04% | 33.77% / 12.42% | 7.53% / 19.19% | 32.05% / — | 0/16 | 0 |
| 1.65 px | 18.89% / 148.27% | 33.48% / 9.16% | 5.07% / 13.50% | 9.58% / 21.53% | 14/16 | 1 |
| 2.60 px | 6.62% / 55.17% | 33.30% / 6.69% | 4.05% / 11.49% | 4.50% / 11.89% | 16/16 | 0 |

All four cases had 16 matched primaries out of 16. At 0.95 px, the
paired mean per-scene primary RMS for discovered varying exceeded joint
varying by 24.85 percentage points, with a scene bootstrap interval of
21.78 to 27.83 points. For the constant companion, the known-position
varying fit gave a mean fitted semi-amplitude of 18.56% of its true constant
flux and covered 62 of 64 held fluxes in nominal 95% intervals. At 1.65 px,
the discovered companion intervals covered 43 of 56 matched fluxes. The
intervals condition on the supplied or discovered positions and the exact
calibration. They omit centroid uncertainty and selection. Coverage counts
within a scene share fitted coefficients.

The search uses a fixed training improvement threshold of 25 in
chi-square and a maximum of four detections. The counts describe these
simulated patches under that exploratory threshold. The Gaussian response
family and light-curve period are supplied in this test. Real PSF
calibration, period search, and non-sinusoidal variability are outside its
scope. The experiment was motivated by the crowded flux leakage in the
[detector-response scorecard](../20261212_psf_detector_response/README.md).

[Implementation](../../bench_psf_variable_blends.py) · [Scores and installed
subject identity](scores.json)

To reproduce after installing the subject with `pixi run -e test install-subject`:

```sh
env -u PYTHONPATH PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  VECLIB_MAXIMUM_THREADS=2 pixi run -e test -- python \
  -m benchmarks.bench_psf_variable_blends --scenes 16 \
  --output /tmp/psf-variable-blends.json
```
