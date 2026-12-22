# One rule, trained on many public fields

One small network turns a sky record into a sky, for every filter and every kind of place. It learns from 106 public NIRCam
fields and is tested on 18 others. Hubble saw 64 of these fields too, and its filters can be added. The record is
`torchsky.experimental.record`.

| File | What it does |
| --- | --- |
| `nircam.json` | The fields: place, kind of sky, training or test, and the exposures of each filter |
| `hubble.json` | The same for Hubble's filters of those fields |
| `filters.py` | The filters of NIRCam, ACS and WFC3 |
| `nircam.py`, `hubble.py` | Where public exposures and blur tables are; how one exposure is opened |
| `archive.py`, `cameras.py` | What the two share, and one way to ask either |
| `prepare.py` | Makes a field ready: aligns its exposures, takes out backgrounds, stripes and cosmic rays, scales the noise |
| `add_hubble.py` | Makes Hubble's filters ready and puts them on the frame of the NIRCam filters of a field |
| `batches.py` | Draws training samples: place, angle, flip, cell size, filters, and which exposures are given |
| `one_rule.py` | The network: 44,283 weights at width 32 |
| `train.py` | Trains it to predict the exposures that it was not given |
| `learned.py` | The rule as a prior of the record, and all the steps from exposures to one sky |
| `sure.py` | Learns how much of the last solve to take, and how large the error of the final sky is |
| `score.py` | Compares the rule with classical skies on the test fields |
| `summary.py` | Turns those scores into a few tables over all filters of the test fields |
| `chart.py` | Draws the main result: the squared error of the final sky over that of the best classical sky, filter by filter |
| `picture.py` | One exposure per filter, what the rule makes of it, and all the other exposures |
| `speed.py` | Times every step from exposures to the final sky on one processor core |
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

### Hubble

64 of the fields, 7 of them test fields, have Hubble images at their middle: 267 pairs of field and filter, from 0.22 to
1.67 micron, with 1,257 exposures of ACS/WFC, WFC3/UVIS and WFC3/IR from 117 programs.

- They come from the list of public images in MAST on 22 December 2026.
- A filter gives three to eight exposures, taken in turn from its visits. A field keeps six of Hubble's filters at most, as
  far apart in wavelength as they can be.
- An exposure of ACS or UVIS holds two chips, and each counts as an exposure of its own. Two or more exposures come from
  every visit, because a cosmic ray is told by the others of its visit.
- The filters are put in place one after the other, from red to blue. Each is tried on the three nearest in wavelength that
  are there, and goes on the one where its place comes out best. It is left out if that place is not known to an eighth of
  the width of its blur.
- The search for that place covers the whole image, because a pointing can be far off. JWST's positions of the cluster
  NGC 6440 (`f058`) are 46 arcsec from those of Hubble, which are tied to Gaia.
- The blur is the public table of the filter, or a mix of those of its two neighbours.

## What the rule learns

Every step draws new squares of sky. Each has its own place, angle, flip and cell size, one to five filters, and a random
split of the exposures. Some are given to the rule, and it must predict the others, pixel by pixel. One filter in five is
hidden altogether. Seven training fields can be kept aside with `--dev` to follow the training.

From coarse cells to fine ones, the rule predicts how far the light of a cell may be from what the coarser cells say. It
does so twice, for a quiet sky and for a cell with something in it, and the data of all filters decide between the two.
In the spiral galaxy NGC 1792, which no training read, compact spots at signal-to-noise 30 to 100 show 95% of the light that
the given exposure has there, and 87% with one answer for both. Other exposures see 101%.

Several sessions can share one training (`--team FOLDER --member N`). Each draws its own squares, and every 40 steps they
take the mean of their weights.

## How it is scored

On a test field, one or three exposures of every filter make the sky, and the others check it. The best of all coadds and
positive fits, picked afterwards for each filter and brightness, is what the rule has to beat.

Pixels are sorted by brightness in two ways:

- **By the light there is**, as all exposures together tell it. This asks how well a sky does at things of a given
  brightness. Even the best rule can lose here: where faint stars are rare, a spot is more often noise than a star, and what
  is right on average is too low at the stars.
- **By the light that the given exposures show** over one blur. It is all that a user can know, and the best rule wins
  everywhere.

The star cluster NGC 288, which no training read, shows the difference at signal-to-noise 3 to 10. The squared error of the
rule is 1.7 times that of the best classical sky by the light there is, and 0.65 times (one exposure) or 0.46 times (three)
by the light that is shown.

## Run it

From a torchsky checkout next to this repository. `CADC_USERNAME` and `CADC_PASSWORD` hold the account.

```sh
cd ../torchsky
many=../torchsky-harness/campaigns/sky_record/many_fields
pixi run -e test -- pytest -q $many
submit="pixi run -e test -- python $many/submit.py"
$submit fields $many/nircam.json
$submit --torchsky . --sessions 3 prepare nircam                                # one hour
$submit fields $many/hubble.json                                                # for both telescopes
$submit --torchsky . --name torchsky-add --cores 16 --ram 96 add -- hubble nircam both   # one to two hours
$submit --torchsky . --name torchsky-rule --gpus 1 --cores 8 --ram 96 train -- nircam rule --all 124
$submit --torchsky . --name torchsky-rule-0 --cores 8 --ram 100 train -- nircam rule-0 --all 124 --cells 491520 --team TEAM --member 0
$submit --torchsky . --name torchsky-sure sure -- nircam rule part1 --seed 1    # and part2, part3 ...
$submit --torchsky . --name torchsky-learn learn -- nircam rule
$submit --torchsky . --name torchsky-score score -- nircam rule part1 --names f009,f031
$submit --torchsky . --name torchsky-picture picture -- nircam rule some f148:F115W,F200W,F444W:12
```

The first of the two trainings runs on a GPU. The second runs on 8 processor cores with a quarter of the batch, at 1.3 steps
per second; 16 cores are no faster, so a team does more with the same cores. Give each member its own name and number.

Everything lands in `/arc/projects/astroai/torchsky/onesky/many_fields/`: `nircam/prepared/` holds the fields, `both/prepared/`
the same with Hubble's filters, `trained/` the rules and scores, and `logs/` one log per session. The other steps take
`both` in place of `nircam`. A session runs the code as it was when it was sent.
