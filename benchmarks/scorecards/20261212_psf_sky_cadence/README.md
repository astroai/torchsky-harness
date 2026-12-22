# How long should the sky stay fixed during stellar subtraction?

[Observed repeats](decam/scores.json) · [Recalibration](relearn/scores.json) ·
[Neighbour injections](injection/scores.json) · [Simulated fields](synthetic.json)

The [Torchsky solver](../../../../torchsky/src/torchsky/map/operators/stellar_photometry.py)
alternates subtraction of stellar light with scheduled sky estimation.
[Stetson (1994), p. 258](https://adsabs.harvard.edu/pdf/1994PASP..106..250S#page=9)
describes periodic local sky estimation after subtracting provisional
stellar profiles in ALLFRAME. We tested this idea in a different solver.
These runs contain no ALLFRAME measurements. In particular our sky
correction starts at zero over the existing mesh, and each source step
changes at most one candidate per patch.

## Controlled change to the fitter

Use inverse-variance weighted pixels. At fixed sky, project the data and
trial neighbours off the signed target design using thin QR. For a
unit-length projected neighbour with current amplitude $a$ and residual
correlation $c$, the feasible change is $d=\max(c,-a)$. Select the
largest eligible decrease $d(2c-d)$ in weighted squared error. Existing
neighbours may dim to zero. New neighbours must clear an entry threshold.
On each specified pass, after the stellar update, fit a sky increment
to the residual with one Cauchy weighting step about the current sky
prediction. For a standardized residual $r$, the weight multiplier is
$1/(1+(r/2)^2)$. Refit the signed target design at every change.

The experiments distinguish fitting a template's amplitude within a
patch from learning its shape across patches. Calibration streams
retain the fitted sky by removing only the stellar light. The learner
removes each visit's spatial mean and estimates six principal components
from the pooled residuals. The shape stays fixed during measurement.

## Two real DECaPS-East r visits

The [replay](../../bench_psf_decam_sky_cadence.py) preserves the
[prior experiment's](../20261212_psf_residual_learning/README.md)
training stars, detection coordinates, mesh, weights, masked pixels,
profiles and reciprocal matches from visits 975928 and 1179801. All 61
active CCDs contribute to both visits. The 301 bright pairs include five
added after inspecting detector coverage. The reused data support
development comparisons only. The per-visit fluxes are independent.
Each profile uses the same Torchsky solver and five signed, zero-sum
shift and shape modes. Piff and PSFEx supply archived profiles. Their
own end-to-end pipelines may give different results.

All iterative fits try nine integer-offset source steps using the local
PSF shifted by 4 through 10 pixels, zero outside the 21 × 21 stamp.
The strict entry threshold of 25 in weighted squared error is exploratory.
The native residuals include unmodelled structure and the trial bank
searches multiple positions. This threshold has no calibrated false alarm
interpretation here. The annular model fits a constant at radius at least
7 pixels. The six learned modes use the whole stamp. The initial templates
come from 96 calibration stars on every CCD in each visit after central
star and local level fitting, retaining the level in the residual.

### Repeatability

The first three columns of scores give RMS in millimagnitudes after
removing the median magnitude difference for each method. The last two
give Torchsky absolute residual quantiles in the same units. All fluxes
were positive in both visits. No clipping or pair selection was used.
[Individual fluxes](decam/matched.json.gz)

| Sky and neighbour treatment | Sky passes | Torchsky | PSFEx | Piff | Median | 90th |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Mesh alone | — | 46.55 | 47.01 | 45.84 | 12.14 | 36.22 |
| Mesh + neighbours | None | 48.00 | 49.84 | 48.20 | 12.38 | 44.98 |
| Annulus + neighbours | 1–9 | 48.62 | 49.89 | 48.81 | 14.30 | 47.06 |
| Annulus + neighbours | 1, 4, 7 | 48.55 | 49.66 | 48.47 | 12.72 | 47.56 |
| Annulus + neighbours | 3, 6, 9 | 48.27 | 50.14 | 48.49 | 12.69 | 45.96 |
| Annulus + neighbours | 3–9 | 48.61 | 50.25 | 48.42 | 12.59 | 45.66 |
| Annulus + neighbours | 9 | 47.99 | 49.84 | 48.20 | 12.41 | 44.43 |
| Six modes + neighbours | 1–9 | 48.63 | 50.39 | 48.92 | 11.78 | 45.33 |
| Six modes + neighbours | 1, 4, 7 | 48.46 | 49.83 | 48.70 | 11.41 | 45.75 |
| Six modes + neighbours | 3, 6, 9 | 47.73 | 49.55 | 48.53 | 10.69 | 44.30 |
| Six modes + neighbours | 3–9 | 47.99 | 49.73 | 48.95 | 11.76 | 42.94 |
| Six modes + neighbours | 9 | 47.98 | 49.97 | 48.34 | 12.19 | 45.20 |

For six learned modes, moving three Torchsky updates from passes 1, 4, 7
to 3, 6, 9 lowered RMS by 0.73 mmag. Relative to updating on every pass,
the latter schedule lowered RMS by 0.90 mmag with a paired delete-one-CCD
standard error of 0.65 mmag. It raised RMS by 1.18 ± 0.79 mmag relative
to the mesh alone. The median improved while the 90th percentile worsened.
Enabling neighbours without sky updates already costs 1.45 ± 0.56 mmag
relative to the mesh. The patch-level weighted residual sum went down
more with nine updates than with three, even as repeat scatter increased.
None of these comparisons measures absolute flux accuracy.

### Relearning the six templates

The [second pass](../../bench_psf_decam_relearn.py) streams the same
11,712 complete calibration stamps through the provisional fit, removes
the central star and adaptive neighbours, then learns a new basis for
each visit. A single refresh of the basis is performed per training
schedule. Measurement of the reserved pairs independently varies the
sky schedule and whether neighbours are allowed. Without trial
neighbours the only changing coefficients are the signed target and
the six sky amplitudes. In that case the two schedules differ only in
how many sky corrections they perform. The initial rows use the
original templates. The script verifies the original neighbour fits
before reporting results. [Paired fluxes](relearn/matched.json.gz)

| Training | Measurement | Target fit | Torchsky RMS | PSFEx RMS | Piff RMS | Torchsky median | Torchsky 90th |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| initial | every | central | 46.99 | 48.60 | 46.36 | 13.30 | 35.63 |
| initial | every | neighbors | 48.63 | 50.39 | 48.92 | 11.78 | 45.33 |
| initial | third | central | 46.78 | 47.71 | 46.02 | 12.72 | 35.60 |
| initial | third | neighbors | 47.73 | 49.55 | 48.53 | 10.69 | 44.30 |
| every | every | central | 46.60 | 49.51 | 46.56 | 12.08 | 35.29 |
| every | every | neighbors | 48.32 | 49.96 | 48.48 | 12.50 | 45.32 |
| every | third | central | 46.59 | 48.15 | 46.17 | 12.21 | 35.67 |
| every | third | neighbors | 48.15 | 49.80 | 48.36 | 13.10 | 44.66 |
| third | every | central | 46.54 | 49.24 | 46.50 | 12.31 | 35.73 |
| third | every | neighbors | 48.11 | 49.94 | 48.42 | 12.11 | 45.41 |
| third | third | central | 46.52 | 48.10 | 46.17 | 12.13 | 36.14 |
| third | third | neighbors | 48.23 | 49.91 | 48.42 | 12.72 | 44.80 |

Here “every” updates on each pass and “third” on passes 3, 6 and 9.
“Central” uses the signed target fit alone. With both schedules set to
“third”, training with neighbours followed by central photometry
reaches 46.524 mmag. Its change from mesh is −0.027 ± 0.120 mmag.
Adding neighbours in photometry raises this to 48.23 mmag. Even at the
same measurement settings, relearning the templates can hurt. The
“third” neighbour result worsened by 0.50 ± 0.46 mmag after retraining.
The several configurations use the same sky field and should be
confirmed on independent visits before changing defaults.

## How much of an added neighbour enters the target flux?

The [differential test](../../bench_psf_decam_neighbor_injection.py)
adds a companion to each of 602 real stamps. Its input flux is 10% of
the corresponding Torchsky mesh measurement. Draw independent offsets
per stamp uniformly in area between 4 and 8 pixels. Use the same offsets
and fluxes for all methods. Separately render Piff and PSFEx models by
clipping negative pixels to zero, normalizing, and translating their
piecewise constant pixel intensities with fractional overlaps. The finite
window retains a median 95.2% and 97.0% of their light, respectively.
A profile used both to inject and fit is a self-rendering control.
All fits use the original templates. Fix positions, weights, upstream
mesh and noise realization. We add no shot noise. This isolates the
response of the local fitter to a known perturbation.

For each stamp form $(f_{\rm after}-f_{\rm before})/f_{\rm added}$,
using flux before edge losses in the denominator. Report the RMS across
all stamps in percent. Ideal isolation gives zero. This statistic measures
contamination of the primary. It cannot measure companion completeness,
absolute bias or noise from fitting the original field.
[Individual responses, offsets and retained fractions](injection/responses.json.gz)

| Renderer | Fit | Torchsky | PSFEx | Piff |
| --- | --- | ---: | ---: | ---: |
| PSFEx | Mesh, central | 68.24 | 63.38 | 73.50 |
| PSFEx | Neighbours, fixed sky | 11.61 | 14.14 | 15.34 |
| PSFEx | Neighbours, every pass | 11.54 | 13.57 | 15.61 |
| PSFEx | Neighbours, every third | 11.21 | 13.53 | 14.99 |
| Piff | Mesh, central | 66.69 | 61.79 | 71.64 |
| Piff | Neighbours, fixed sky | 12.60 | 14.58 | 16.68 |
| Piff | Neighbours, every pass | 12.13 | 13.90 | 17.48 |
| Piff | Neighbours, every third | 12.43 | 14.14 | 16.44 |

The neighbour fit accounts for most of the reduction. For Torchsky the
difference between updating every third pass and every pass is
−0.33 ± 0.30 percentage points with PSFEx injections and +0.30 ± 0.29
with Piff injections. These errors use the dispersion of paired
differences after deleting each first-visit CCD and its associated
second-visit stamps, multiplied by $\sqrt{60}$ for 61 CCDs. The ordering
of the schedules changes with the renderer. The better response to an
added companion and worse unmodified repeat scatter can coexist.
The integer candidate bank, the threshold for admitting neighbours and
contamination of star-centered modes by PSF errors are open issues.

## Blind stellar subtraction during synthetic calibration

The [simulation](../../bench_psf_sky_cadence.py) uses the same two
dithered responses, three diffuse frequencies and Gaussian pixel noise
as the [structured sky study](../20261212_psf_structured_sky/README.md).
Form 2,048 calibration patches containing zero through five randomly
located stars. Their subpixel coordinates, fluxes and counts are hidden
from the fitter. Replay the identical patches in batches of 32. The
initial basis uses up to eight positive peak subtractions, with the
first-projection threshold set on 512 independent, structured blanks.
The scheduled fits reuse that cutoff on a centered bank of 289 positions,
allow downward corrections and take nine source steps. The threshold
is heuristic after the first subtraction. These training patches have
no signed central target. A final-only sky fit therefore cannot change
the retained source-subtracted pixels. Its projector must agree with
that of the frozen control.

Freeze each resulting basis and use the same downstream Torchsky
crowded-field fit for every method. Calibrate the maximum search gain on
512 independent primary-only patches at a nominal 5% false alarm rate.
Score false alarms on a different 512 primary-only patches. On a further
512 fields containing a 15,000-electron star and a 570-electron companion,
search the same 56 possible companion positions. Separately measure the
fractional flux error at the true positions on every injection, regardless
of detection. The PSF, visit geometry and rank are well specified and
the companion lies on the grid. This is a controlled training comparison.

| Training | Faint RMS | Mean error | Correct detections | Wrong location | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original eight-step subtraction | 16.52% | +1.08% | 505 | 6 | 13 |
| Frozen | 13.17% | +1.04% | 508 | 4 | 33 |
| 1–9 | 13.46% | +0.81% | 506 | 6 | 18 |
| 1, 4, 7 | 13.42% | +0.86% | 507 | 5 | 18 |
| 3, 6, 9 | 13.53% | +0.89% | 509 | 3 | 19 |
| 3–9 | 13.94% | +0.80% | 507 | 5 | 21 |
| 9 | 13.17% | +1.04% | 508 | 4 | 33 |

The 3, 6, 9 result improved on the original subtraction by 2.99 ± 0.41
percentage points of RMS. This comparison changes the coordinate
algorithm and step count in addition to fitting sky. Holding the source
solver fixed, the 3, 6, 9 result differed from every pass by +0.075 ± 0.090
percentage points. Paired standard errors use the first-order influence
of each injected source on the two RMS estimates, conditional on the
trained bases. They exclude retraining uncertainty. The lowest flux RMS
and highest false alarm count occur together in the frozen and final-only
controls. Every method used a separately calibrated detection cutoff.
The false alarm rates on the independent fields differ. Comparing the
number of recoveries alone would obscure that difference.

## Reproduction

Run from the harness root with an explicitly installed Torchsky subject.
Use the [parent input recipe](../20261211_decam_r_repeat/sky/README.md)
through the supplementary mesh cache. Set `WORK` to that local work
directory and `OUT` to a new output directory. Each script records the
installed package identity and source hashes. Preserve the recorded
parent measurements and original detector archives.

```sh
unset PYTHONPATH
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
pixi run -e test install-subject ../torchsky
mkdir -p "$OUT"
pixi run -e test -- python -m benchmarks.bench_psf_sky_cadence \
    --out "$OUT/synthetic.json"
set -- --work "$WORK" --archive benchmarks/scorecards/20261211_decam_r_repeat \
    --cache "$WORK/mesh-extra.npz" \
    --previous benchmarks/scorecards/20261212_psf_residual_learning/decam
pixi run -e test -- python -m benchmarks.bench_psf_decam_sky_cadence \
    "$@" --out "$OUT/decam"
pixi run -e test -- python -m benchmarks.bench_psf_decam_relearn \
    "$@" --control "$OUT/decam" --out "$OUT/relearn"
pixi run -e test -- python -m benchmarks.bench_psf_decam_neighbor_injection \
    "$@" --control "$OUT/decam" --out "$OUT/injection"
```

The observed replay checks the earlier mesh fits before evaluating the
schedules. The archive tests recompute repeat and injection statistics
on the original pairs. All runs here used local CPU execution.
