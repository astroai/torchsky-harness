# One rule, trained on many public fields

One small network turns a sky record into a sky, for every filter and every kind of place. It learns from 106 public NIRCam
fields and is tested on 18 others. The record is `torchsky.experimental.record`.

| File | What it does |
| --- | --- |
| `nircam.json` | The fields: place, kind of sky, training or test, and the exposures of each filter |
| `filters.py`, `nircam.py` | The filters; where public exposures and blur tables are; how one exposure is opened |
| `prepare.py` | Makes a field ready: aligns its exposures, takes out backgrounds, stripes and cosmic rays, scales the noise |
| `batches.py` | Draws training samples: place, angle, flip, cell size, filters, and which exposures are given |
| `one_rule.py` | The network: 43,352 weights at width 32 |
| `train.py` | Trains it to predict the exposures that it was not given |
| `learned.py` | The rule as a prior of the record, and all the steps from exposures to one sky |
| `sure.py` | Learns how much of the last solve to take, and how large the error of the final sky is |
| `score.py` | Compares the rule with classical skies on the test fields |
| `summary.py` | Turns those scores into four tables over all filters of the test fields |
| `chart.py` | Draws the main result: the squared error of the final sky over that of the best classical sky, filter by filter |
| `picture.py` | One exposure per filter, what the rule makes of it, and all the other exposures |
| `submit.py`, `canfar.sh` | Run these steps in sessions on CANFAR |
| `test_many_fields.py` | Checks that need neither network nor real data |

## The fields

124 places with 4,613 exposures from 132 programs, in 28 filters:

| Kind of sky | Training | Test |
| --- | --- | --- |
| Blank | 22 | 3 |
| Nebulae | 19 | 4 |
| Spiral galaxies | 17 | 3 |
| Galaxy clusters | 14 | 2 |
| Stars | 14 | 2 |
| Compact galaxies and nuclei | 11 | 2 |
| Dwarf galaxies | 7 | 1 |
| Galactic centre | 2 | 1 |

- They come from the list of public, full-frame NIRCam images in MAST on 21 December 2026.
- Each place has six or more exposures in each of two or more filters. No two places are closer than 6 arcminutes.
- A field uses one short-wave detector (B1 or B2, which see little stray light) and the long-wave detector around it.
- A filter gives six to eight exposures, taken in turn from all of its visits. A field keeps six filters at most.
- I sorted the places into kinds by hand, from the names of the targets and programs, and set the 18 test fields aside
  before the first training.

Three filters of two fields could not be aligned and are left out: F187N of `f032`, F070W and F115W of `f067`.

## What the rule learns

Every step draws new squares of sky. Each has its own place, angle, flip and cell size, one to five filters, and a random
split of the exposures. Some are given to the rule, and it must predict the others, pixel by pixel. One filter in five is
hidden altogether. Seven training fields can be kept aside with `--dev` to follow the training.

Several sessions can share one training (`--team FOLDER --member N`). Each draws its own squares, and every 40 steps they
take the mean of their weights.

## Run it

From a torchsky checkout next to this repository. `CADC_USERNAME` and `CADC_PASSWORD` hold the account.

```sh
cd ../torchsky
many=../torchsky-harness/campaigns/sky_record/many_fields
pixi run -e test -- pytest -q $many
submit="pixi run -e test -- python $many/submit.py"
$submit fields $many/nircam.json
$submit --torchsky . --sessions 3 prepare nircam                                # one hour
$submit --torchsky . --name torchsky-rule --gpus 1 --cores 8 --ram 96 train -- nircam rule --all 124
$submit --torchsky . --name torchsky-sure sure -- nircam rule part1 --seed 1    # and part2, part3 ...
$submit --torchsky . --name torchsky-learn learn -- nircam rule
$submit --torchsky . --name torchsky-score score -- nircam rule part1 --names f009,f031
```

Everything lands in `/arc/projects/astroai/torchsky/onesky/many_fields/`: `nircam/prepared/` holds the fields, `trained/` the
rules and scores, and `logs/` one log per session. A session runs the code as it was when it was sent.
