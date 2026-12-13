# What does it cost to separate stars from background?

[Experiment](../../bench_psf_structured_sky.py) · [Numerical results](scores.json) ·
[Earlier real DECam replay](../20261211_decam_r_repeat/sky/README.md)

This local CPU test separates two questions. In a linear instrument, how
much does putting the diffuse sky on the wrong side of the PSF matter?
In a nonlinear instrument, does a star have the same measured response
in darkness and on a known uniform sky? The numerical answers below are
conditional on synthetic scenes and chosen detector coefficients.

## Search and photometry

Inject before any fitting. Each 17 × 17 patch has a 15,000-electron star
and two dithered exposures with Gaussian PSF widths of 0.85 and 1.70
pixels. The sky combines a free level in each visit and three plane waves
with random phases and a common amplitude from 18 to 48 electrons per
pixel. Gaussian convolution multiplies each wave with angular frequency
$k$ by $\exp(-\sigma^2\|k\|^2/2)$. Integrate both stars and waves over
native square pixels. Add independent Gaussian noise with fixed standard
deviation 24 electrons. These conditions isolate PSF and template errors.

The experiment uses three independent sets of 512 fields. Calibrate the
threshold on fields containing only the primary and evaluate false alarms
on fresh fields of the same kind. Add a 570-electron companion to every
field in the third set. Search a bank containing the central position and
56 possible companion sites at separations from 3 to 5 pixels. A guard
requires the first peak to be the primary in every fit. Keep the best
positive second-source gain in chi-square after reprofiling the primary
flux, both offsets and the selected background modes. No continuous
centroid refinement is used. Every simulated test star is on the bank.

For each model, take the 488th smallest of 512 calibration maxima and
require strict exceedance. This targets a 5% false alarm probability per
search under exchangeable nulls. It does not guarantee exactly 5% on a
finite test set. Count an injected detection as correct only at its exact
bank location. Independently fit both fluxes at the true positions **on
every injection**, including misses. Report fractional flux RMS on the
faint star before any detection selection.

### Results

Each count is out of 512 fields. The first two numerical columns give
fractional errors in percent on the forced faint flux. The next three
report a blind search with a separately calibrated threshold for each row.
"False" counts null fields with a spurious companion. "Wrong" counts
injections with an above-threshold peak at an incorrect location. The
remaining injections are misses.

| Sky fit | RMS | Bias | Correct | Wrong | False | Cut on maximum gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant | 37.06% | −1.98% | 204 | 100 | 21 | 58.57 |
| Unblurred | 15.71% | −0.98% | 506 | 5 | 21 | 13.69 |
| Rendered | 12.19% | −0.54% | 511 | 1 | 25 | 9.43 |
| Image PCA | 34.88% | −1.59% | 210 | 51 | 22 | 48.13 |
| Foreground corrected | 32.69% | −0.81% | 280 | 64 | 21 | 43.58 |
| Residual PCA | 14.60% | −0.46% | 497 | 15 | 24 | 11.09 |

Learning modes after subtracting bright peaks gave the smallest faint
flux error among the learned models on these simulations. At the same
time, the correctly rendered known map still did better. The threshold
depends on the full background procedure. Copying the rendered-map cut
unchanged gave 61 false alarms for residual PCA and 484 for a constant
sky. Neither a fixed single-trial significance nor a cut borrowed from a
different model controls the false alarms in this example.

The residual fit was added after inspecting the other results and all
methods use the same evaluation draws. Treat this as a development test.
Recheck on fresh scenes, correlated stars and nebulosity, unknown source
counts, changing PSFs and real held-out visits. There are no results for
diffusion EM or the external crowded-field packages in this table.

### What each fit is told

* **Constant** fits a separate level per visit.
* **Unblurred** also fits the true spatial pattern with square-pixel
  integration but skips the optical blur. It uses a single free amplitude.
* **Rendered** uses the true pattern with each PSF and pixel response,
  fitting the same free amplitude. This is a known-morphology control.
* **Image PCA** estimates six shared modes from 4,096 other noisy two-visit
  patches. Each training patch has two stars with independent random
  positions and fluxes between 1,500 and 12,500 electrons. Center each
  visit and take the leading eigenvectors of the stacked image covariance.
* **Foreground corrected** subtracts the covariance of 4,096 independent
  simulated stellar fields with noise before computing the six modes.
  This estimates diffuse covariance when the training stellar foreground,
  noise and sky are independent and the control population is representative.
* **Residual PCA** uses the same training images as image PCA. In each
  pair of training exposures, select the best positive matched-filter
  peak on the pixel grid and subtract its fitted profile. Repeat once,
  then estimate the six modes from the residuals. This uses the training
  source count and PSF, but receives no source positions or fluxes. It can
  remove diffuse peaks or leave subpixel stellar residuals.

The learned fits receive no test-field phases, amplitudes or star catalogue.
The six-mode budget uses knowledge that three waves span at most six real
directions. Their native pixel bases are specific to this dither pair and
instrument state. The fit solves for a fresh set of shared coefficients
in each field. Changing the seeing, the training population or the sky
power spectrum is a separate transfer test.

## A sky pedestal can be invisible in residuals

For a finite stamp of $N$ pixels with $\sum_i p_i=1$, suppose a residual
constant $c$ contaminates each pixel of the unit-flux PSF before
renormalization. Then $p'=(p+c)/(1+Nc)$. Even in a linear detector, the
model $fp+b$ has an identical representation
$f(1+Nc)p'+(b-fc)$. A free sky absorbs the difference exactly. On a
21 × 21 stamp, $c=10^{-5}$ per pixel produces a **+0.441%** flux error
with zero residual. Here $c$ is a fraction of the calibration star's
flux per pixel. A shared constant error can also disappear into a
photometric zeropoint. Compare aperture growth, independent large-radius
calibration and differential bias by flux, sky and detector.
[Regression test](../../../tests/test_psf_structured_sky.py)

## Detector interaction

For an incident source $s=fp$ and sky $b$, compare the finite responses
$r_b=[M(b+fp)-M(b)]/f$ and $r_0$ for a 30,000-electron star. Supply its
true flux even when making the isolated template. The error in a
uniform-weight amplitude fit with perfect sky removal is
$\langle r_0,r_b-r_0\rangle/\langle r_0,r_0\rangle$.
The source has Gaussian width 1.1 pixels. No aperture renormalization
hides either charge loss or gain.

| Sky electrons/pixel | Affine | Quadratic readout | Brighter-fatter |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 |
| 100 | < 10⁻¹²% | +0.0398% | −0.00695% |
| 1,000 | < 10⁻¹²% | +0.3980% | −0.06942% |
| 5,000 | < 10⁻¹²% | +1.9902% | −0.34594% |

For quadratic readout of Poisson charge, $D(Q)=75+Q+aQ^2$ with
$a=2\times10^{-6}$ per electron. The exact expectation includes the
variance term and the unmodelled mixed term is $2asb$. The separate
brighter-fatter simulation uses a conservative mean-field edge coupling
of $2\times10^{-6}$ per electron in each axis. At the largest sky level
the amplitude error is −0.342%, −0.345% and −0.346% with 64, 128 and
256 time steps. The change in the response sum stays below $10^{-12}$
while the shape changes. These values characterize the test equations.
No sensor parameter was estimated from observed data.

## Reproduction

Use a non-editable installed Torchsky subject with structured templates.

```sh
unset PYTHONPATH
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=2
pixi run -e test -- python -m benchmarks.bench_psf_structured_sky --out "$WORK/sky.json"
```

Use a fresh output file. The report records the installation, source
hashes, seeds, calibration and test counts, thresholds and error components.
