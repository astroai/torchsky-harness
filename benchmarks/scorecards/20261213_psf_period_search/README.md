# Identify a variable in a blend without a supplied period

At 0.95 pixels, the search identified the bright variable in 31/32
on-grid injections and the faint variable in 13/32. Once one star passed
the search, fitting the period again while keeping the neighbour constant
reduced bright-star flux RMS from 14.16% to 6.94%. The same procedure
gave 34.74% RMS for the faint variable. It can make some faint cases worse.

## Results

Each row gives the variable star's held flux RMS divided by its mean
injected flux, including every missed variable. The fit treats a missed
variable as constant. There are 32 pairs per row. “Both” fits each
star at its own peak frequency. “Selected” keeps those peaks only for
stars passing the test. “Refined” also re-estimates frequency when
exactly one star passes. “Supplied” gives both stars the true frequency
and fits both amplitudes, without identifying the variable. “Half” shifts
the injected frequency halfway between adjacent samples.

| Separation (px) | Variable | Frequency | Found | Static | Both | Selected | Refined | Supplied |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 0.95 | Bright | Grid | 31 | 33.97% | 14.96% | 14.16% | 6.94% | 8.14% |
| 0.95 | Faint | Grid | 13 | 36.86% | 50.91% | 39.26% | 34.74% | 25.49% |
| 0.95 | Bright | Half | 30 | 34.36% | 20.77% | 20.58% | 12.72% | 8.41% |
| 0.95 | Faint | Half | 9 | 37.47% | 51.97% | 35.31% | 34.75% | 24.18% |
| 1.65 | Bright | Grid | 32 | 33.71% | 8.14% | 7.65% | 6.34% | 5.61% |
| 1.65 | Faint | Grid | 21 | 35.49% | 36.69% | 34.01% | 35.67% | 17.71% |
| 1.65 | Bright | Half | 32 | 34.20% | 14.94% | 14.61% | 11.70% | 5.89% |
| 1.65 | Faint | Half | 20 | 36.00% | 36.89% | 32.91% | 28.42% | 17.45% |
| 2.60 | Bright | Grid | 32 | 33.62% | 7.56% | 7.41% | 6.29% | 4.73% |
| 2.60 | Faint | Grid | 25 | 35.36% | 33.76% | 35.19% | 37.41% | 16.18% |
| 2.60 | Bright | Half | 32 | 34.19% | 15.45% | 15.25% | 11.65% | 4.86% |
| 2.60 | Faint | Half | 22 | 35.70% | 30.68% | 31.44% | 32.13% | 16.54% |

At 0.95 pixels with a bright on-grid variable, keeping the faint
companion static unless selected reduced its flux RMS from 28.85% to
15.03%. It was 15.06% after refinement. An incorrect alias still matters.
Among 32 on-grid faint variables at 2.60 pixels, 25 were detected but
only 12 were within half a frequency bin of the truth after refinement.
A static fit had lower RMS in that case.

For pairs of constant stars, at least one false variability detection
occurred in 6/128, 2/128 and 4/128 fields at 0.95, 1.65 and 2.60 pixels
respectively. Scene draws are paired across separations, variable identity
and frequency offsets. Constant pairs use a separate seed. These small
samples cannot certify survey false discovery rates.

## Measurement

1. Use the [independent Gaussian pixel simulator](../../bench_psf_variable_blends.py)
   with known positions, calibrated dithered PSFs and known diagonal
   Gaussian variances. Fit nine irregular visits and predict flux at four
   other times, including one after the last observation. Only the simulator
   and the supplied-frequency comparison receive the true frequency.
2. Fit each visit jointly for both stars and a sky level. For each star
   use its per-visit **marginal** variances to fit a constant, then a
   constant plus sine and cosine. The other star can vary freely each
   visit. A test compares the gain with a direct weighted pixel fit.
3. Test 61 frequencies from 0.5 to 2 cycles/day in steps of 0.025.
   For a fixed trial the improvement has a chi-square distribution with
   two degrees of freedom under this Gaussian null. Require a gain above
   `-2 log(0.05 / 122)` for a 5% family-wise bound over both sources
   and all frequency trials. This calculation assumes fixed positions,
   a known response and independent visits. It excludes a spatial search.
4. Freeze selection. With one detection, whiten the joint flux vector
   by its full per-visit covariance and fit one constant per star and one
   harmonic pair. Rescan the grid, then minimize the profiled loss between
   the grid neighbours of the best frequency. Fit the final model on
   native pixels. Conditional intervals omit selection and period error.
   These cases reuse development draws for refinement. Test a frozen
   pipeline with position, PSF and sky errors before generalizing.

The [refined results](refined.json) include both stars, coverage counts,
paired comparisons, frequency recovery, the subject identity and source
hashes. All 15 [initial control blocks](scores.json) reproduced exactly
when adding refinement. The [script](../../bench_psf_period_search.py)
writes a new file and preserves the existing records.

```sh
unset PYTHONPATH
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
pixi run -e test install-subject ../torchsky
pixi run -e test -- python -m benchmarks.bench_psf_period_search \
  --output /tmp/psf-period-replay.json
```
