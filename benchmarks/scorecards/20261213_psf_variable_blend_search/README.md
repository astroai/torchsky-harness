# Variable-aware discovery in blended stellar images

At 0.95 px separation with one topology move allowed, using the temporal
model during search raised the companion match count from 1 to 3 on the
original block and from 2 to 7 on the fresh block. At 2.60 px on the fresh
block, the temporal search also split one primary into nearly coincident
sources and amplified its held flux error.

This diagnostic compares a static-flux catalogue search with one that fits
sine and cosine coefficients during candidate scoring, centroid
refinement and topology trials. Both fit the same flexible light curves
to their full frozen catalogues using nine training visits and predict
incident flux at four held phases. The phase basis uses the supplied
period for every candidate. The variable's identity and light-curve
coefficients are unknown to both searches.

Use the same native-pixel fixture, search grid, source cap, match radius
and held metrics as the [static-search control](../20261213_psf_variable_blends/README.md).
Run each search greedily, then separately allow one split, merge or
removal. Recompute the static control with the same installed build as
the temporal arm. The threshold of 25 in training chi-square improvement
is fixed across arms. Candidate models have different numbers of
coefficients, so the runs do not establish performance at equal
false-alarm rates. Each case uses 16 paired scenes. The original seed
informed development, and a fresh seed draws another 16 scenes per case
from the same simulation.

## Companion detection and primary flux

Entries show static search / temporal search. All searches matched all 16
primaries in each case. No unmatched detections occurred in the isolated
or 0.95 px cases under these settings.

| Scene block | Separation | Greedy companion matches | One topology move companion matches | Greedy primary RMS | One topology move primary RMS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0.95 px | 0 / 0 | 1 / 3 | 32.05% / 32.04% | 31.63% / 30.65% |
| Original | 1.65 px | 14 / 14 | 15 / 15 | 9.58% / 8.23% | 8.77% / 7.04% |
| Original | 2.60 px | 16 / 16 | 16 / 16 | 4.50% / 4.38% | 4.50% / 4.38% |
| Fresh | 0.95 px | 0 / 2 | 2 / 7 | 32.80% / 31.04% | 31.80% / 24.19% |
| Fresh | 1.65 px | 13 / 16 | 13 / 16 | 9.55% / 7.61% | 11.99% / 7.61% |
| Fresh | 2.60 px | 16 / 16 | 16 / 16 | 3.76% / 3.67% | 3.76% / 31.03% |

The fresh 0.95 px topology run reduced the paired mean per-scene primary
RMS by 8.64 percentage points, with a scene-bootstrap interval of 3.62 to
13.66 points. It still missed 9 of 16 companions. Only one companion
matched in both searches, so those companion photometry samples mostly
contain different stars. At 1.65 px, temporal search found three more
companions in the fresh greedy run. On the 13 common companions, temporal
minus static paired mean RMS was +1.31 percentage points, with a
scene-bootstrap interval of −4.59 to +8.19 points.

## An erroneous split

The temporal search with one move produced two unmatched detections at
2.60 px on the fresh block. One came from a split in scene index 1 that
separated the primary into components 0.109 px apart and lowered training
chi-square by 25.205. The fitted semi-amplitudes then exceeded the
baselines of both components. The true primary baseline and semi-amplitude
were 1765.77 and 712.95 electrons per visit. The true companion had a
baseline of 882.95 electrons and zero amplitude.

| Fit and source | Baseline | Semi-amplitude | Minimum over training visits |
| --- | ---: | ---: | ---: |
| Greedy primary | 1773.52 | 719.41 | 1056.38 |
| Greedy companion | 872.80 | 40.50 | 832.32 |
| After the split, matched primary | 1600.56 | 2415.14 | −713.06 |
| After the split, unmatched component | 107.23 | 2759.48 | −2586.29 |
| After the split, companion | 922.87 | 44.91 | 880.09 |

In this patch, held primary RMS rose from 1.71% to 123.28%, despite
matching its position within the same fixed radius. The two fitted
components share the same temporal basis and can cancel in the image.
Catalogue match counts alone miss this photometric failure.

[Implementation](../../bench_psf_variable_blend_search.py) · [Scores and
installed subject identity](scores.json)

Install the subject with `pixi run -e test install-subject ../torchsky`.
Run the comparison with both seeds and both search budgets.

```sh
env -u PYTHONPATH PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  VECLIB_MAXIMUM_THREADS=2 pixi run -e test -- python \
  -m benchmarks.bench_psf_variable_blend_search --scenes 16 \
  --output /tmp/psf-variable-blend-search.json
```
