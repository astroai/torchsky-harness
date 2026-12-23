# `measure_psf` against Piff and PSFEx on real exposures

`torchsky.experimental.psf.measure_psf` measures the blur of a detector from the stars on it. Here it is compared with
[Piff](https://github.com/rmjarvis/Piff) 1.7.0 and [PSFEx](https://github.com/astromatic/psfex) 3.24.2 on two public
exposures of CFHT's MegaCam, three detectors of each: one column of the camera, from its edge (ccd04) over ccd13 to near
its middle (ccd22).

| Exposure | Field | Stars per detector |
|---|---|---|
| 733439p, r, 360 s | COSMOS (D2), far from the Milky Way | 90 to 100 |
| 1728694p, r, 60 s | Barnard 143, in the Milky Way | 400 taken of 1,600 |

## The test

[`bench_measured_psf.py`](../../benchmarks/bench_measured_psf.py) gives the three programs the same stars, picked with
Source Extractor, and leaves a fifth of them out in turn. Stars whose stamps overlap are left out together, so no program
sees a pixel of a star that judges it. `measure_psf` also gets the list of all other sources, which the others cannot use.

Every left-out star is then fitted with each program's own blur: a free level, flux and place, and no weights. What
remains beyond the noise of the pixels, as a root of summed squares over 21 by 21 pixels and as a share of the star, is the
error of the blur. The error includes what is unlisted beside the star. This is the same for all programs, so their
difference star by star says more than the errors themselves. Only stars with a signal to noise above 200 are judged;
the noise hides the error of the rest.

`measure_psf` runs as it comes. Piff and PSFEx leave the order of their polynomials and the size of their cells to the
user, so four settings of each were tried (two of Piff's in the crowded field). To pick the best one **after** seeing the result
favours them.

## Results

Sparse field, 110 stars ([`sparse.json`](results/sparse.json)):

| Program | Median error | Squared error more than ours, 10⁻⁴ | Stars worse | Size | Seconds a fit |
|---|---|---|---|---|---|
| torchsky | 1.07% |  |  | +0.02 ± 0.10% | 39 |
| psfex, cells automatic, order 1 | 1.26% | 0.35 (0.26 to 0.45) | 77% | +0.51 ± 0.10% | 4 |
| psfex, cells 1.0, order 1 | 1.20% | 0.17 (0.10 to 0.25) | 71% | +0.18 ± 0.09% | 4 |
| psfex, cells automatic, order 2 | 1.70% | 1.56 (1.08 to 2.14) | 86% | +0.45 ± 0.09% | 4 |
| psfex, cells 1.0, order 2 | 1.67% | 1.63 (1.13 to 2.22) | 87% | +0.17 ± 0.09% | 4 |
| piff, cells 1.0, order 1 | 2.29% | 3.67 (3.26 to 4.09) | 100% | -0.22 ± 0.09% | 8 |
| piff, cells 1.5, order 1 | 1.86% | 1.93 (1.69 to 2.17) | 99% | -0.24 ± 0.09% | 16 |
| piff, cells 1.0, order 2 | 2.87% | 8.56 (7.22 to 9.98) | 100% | -0.22 ± 0.09% | 12 |
| piff, cells 1.5, order 2 | 2.32% | 4.12 (3.49 to 4.78) | 99% | -0.22 ± 0.09% | 20 |

Crowded field, 146 stars ([`crowded.json`](results/crowded.json)):

| Program | Median error | Squared error more than ours, 10⁻⁴ | Stars worse | Size | Seconds a fit |
|---|---|---|---|---|---|
| torchsky | 1.47% |  |  | +0.22 ± 0.10% | 174 |
| psfex, cells automatic, order 1 | 1.62% | 0.53 (0.40 to 0.68) | 84% | +0.65 ± 0.10% | 5 |
| psfex, cells 1.0, order 1 | 1.55% | 0.26 (0.16 to 0.38) | 72% | +0.41 ± 0.10% | 5 |
| psfex, cells automatic, order 2 | 1.64% | 0.56 (0.43 to 0.69) | 82% | +0.70 ± 0.10% | 5 |
| psfex, cells 1.0, order 2 | 1.60% | 0.32 (0.22 to 0.41) | 75% | +0.45 ± 0.10% | 5 |
| piff, cells 1.5, order 1 | 1.82% | 0.83 (0.69 to 0.97) | 88% | +0.40 ± 0.11% | 232 |
| piff, cells 1.5, order 2 | 2.00% | 1.68 (1.28 to 2.13) | 90% | +0.49 ± 0.10% | 262 |

- *Squared error more than ours* is the mean difference over the stars, with the 95% interval of a bootstrap. *Stars
  worse* counts the stars on which the program does worse than `measure_psf`. Both leave out the tenth of the stars that
  all programs predict worst.
- *Size* is the mean of how much wider the stars are than the blur, from adaptive moments, with its error. Nearest to
  zero is best. The mean ellipticities agree with zero for all programs, given their errors.
- `measure_psf` has the smallest error in both fields, against every setting. The lead over PSFEx with cells of one pixel
  is small: about a tenth of the error in the sparse field, less in the crowded one.
- It is the slowest in the sparse field and far slower than PSFEx in both. The times are rough: the programs shared four
  cores with each other and with other work. Times with a GPU are still to be measured.
- Two exposures of one camera in one filter say nothing yet about undersampled exposures from space, or about the shear
  of galaxies.

## To run it

```sh
python campaigns/measured_psf/submit.py --torchsky ../torchsky EXPOSURE.fits psf-sparse
```

sends the exposure and the code to one CANFAR session with a GPU: `measure_psf` runs on the GPU, the others on its cores.
Without a GPU, `python -m benchmarks.bench_measured_psf EXPOSURE.fits OUT.json WORK` does the same on a machine that has
Source Extractor and PSFEx. `--rounds 2` judges only two fifths of the stars; the crowded exposure was run so, because
Piff takes minutes for each fit there.
