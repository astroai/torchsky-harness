# Rejecting negative fitted flux during variable-source discovery

The guard removed the false split at 2.60 px and reduced that block's
primary held-flux RMS from 31.03% to 3.49%. At 0.95 px in the same block,
the guard lost one companion match and the primary RMS rose from 24.19%
to 25.62%.

Replay both paired scene blocks from the [variable-aware search
comparison](../20261213_psf_variable_blend_search/README.md). Both arms
search with a common cosine and sine basis, use a training improvement
threshold of 25 in chi-square, and allow one topology move. The signed
control sets `allow_negative_visits=True`. The guarded search rejects
unconstrained trial fits that predict negative incident flux at any sampled
training visit. This tests sampled visit fluxes during discovery. The
predictions at held phases use the same signed, fixed-position light-curve
refit in both arms.

Each arm fits the same nine training images and is evaluated against
incident-flux truth at four other phases. The two scene blocks are reused
to compare outcomes directly. The improvement threshold has no global
false-alarm calibration, and the comparison does not establish performance
at equal false-alarm rates. Conditional flux errors and interval coverage
use matched stars. Catalogue misses change that set, so the scores also
report match counts and paired differences on common stars. The intervals
condition on recovered positions, known calibration and the specified
temporal basis. They omit position and selection uncertainty.

## Paired catalogue and flux results

Entries show signed / guarded. Both arms matched every primary. The
signed arm reproduced the previous temporal-search flux summaries
exactly. Across 128 scenes it accepted five detections with negative
training flux on one or more visits. The guarded arm accepted zero.
Unmatched detections fell from four to one.

| Scene block | Separation | Companion matches | Primary held RMS | Companion held RMS | Unmatched detections |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | Isolated | — | 3.84% / 3.84% | — | 0 / 0 |
| Original | 0.95 px | 3 / 3 | 30.65% / 30.65% | 69.71% / 69.71% | 0 / 0 |
| Original | 1.65 px | 15 / 15 | 7.04% / 7.04% | 17.21% / 17.21% | 1 / 1 |
| Original | 2.60 px | 16 / 16 | 4.38% / 4.38% | 11.43% / 11.43% | 0 / 0 |
| Second | Isolated | — | 3.51% / 3.51% | — | 0 / 0 |
| Second | 0.95 px | 7 / 6 | 24.19% / 25.62% | 43.13% / 43.74% | 0 / 0 |
| Second | 1.65 px | 16 / 16 | 7.61% / 7.14% | 24.54% / 21.96% | 1 / 0 |
| Second | 2.60 px | 16 / 16 | 31.03% / 3.49% | 17.05% / 11.61% | 2 / 0 |

At 0.95 px in the second block, primary conditional 95% coverage fell
from 14/64 to 11/64, and companion coverage changed from 12/28 to 11/24.
The six companions matched by both arms had a guarded-minus-signed mean
per-scene RMS difference of −0.76 percentage points. The guarded arm
missed one additional companion, so its aggregate RMS is over a different set.
At 2.60 px in that block, the guard increased primary coverage from 59/64
to 63/64 and companion coverage from 59/64 to 61/64 with all sources matched.

## Replay of the erroneous split

For the 2.60 px blend at scene index 1 of seed 2026121301, the signed
search accepts the same false split as the earlier run. Two components
0.109 px apart have minimum training fluxes of −2586.29 and −713.06
electrons. The guarded search rejects that split and retains the same
two positions that the signed greedy search found, with minima of
1056.38 and 832.32 electrons. Both true stars match in both arms.
The guarded search has a higher training chi-square, 1473.818 versus
1448.613, and a lower held RMS for both stars. The primary goes from 123.28%
to 1.71% and the companion from 5.45% to 3.21%. The replay in the score
file records the fitted baselines and semi-amplitudes for every source.

[Implementation](../../bench_psf_nonnegative_visit_search.py) · [Scores and
installed subject identity](scores.json)

Install the subject with `pixi run -e test install-subject ../torchsky`.
Run the two blocks with the default search budget.

```sh
env -u PYTHONPATH PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  VECLIB_MAXIMUM_THREADS=2 pixi run -e test -- python \
  -m benchmarks.bench_psf_nonnegative_visit_search --scenes 16 \
  --output /tmp/psf-nonnegative-visit-search.json
```
