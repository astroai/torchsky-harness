# One rule, trained on many public fields

One small network turns a sky record into a sky, for every filter and every kind of place. It learned from 99 public NIRCam
fields, 7 more followed the training, and 18 others test it. Hubble saw 64 of these fields too, and its filters can be added.
The record is `torchsky.experimental.record`.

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

124 places with 4,613 exposures from 124 programs, in 28 filters:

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
hidden altogether. Seven training fields were kept aside with `--dev` to follow the training.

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

## Results

On four squares of 16 arcsec in each of the 18 test fields, one or three exposures of each filter make a sky, and the others
check it. A square has two to eight filters. `../results/many_fields.json` holds the numbers behind the tables, and
`../results/many_fields_weights.json` says where the weights are.

![The final sky against the best classical one](../results/many_fields.png)

**Against the best classical sky.** The final sky has less error in 736 of 816 cases, a case being one filter of one field in
one class of brightness, for one number of exposures. The table divides its squared error by that of the best of eight
coadds and seven positive fits. It gives the median over the 92 filters, by the light that the given exposures show:

| Exposures | Sky | below 1 | 1 to 3 | 3 to 10 | 10 to 50 | 50 to 200 | above 200 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Rule, each filter alone | 0.58 | 0.59 | 0.79 | 0.87 | 1.06 | 0.59 |
| 1 | Rule, all filters | 0.43 | 0.46 | 0.53 | 0.66 | 0.87 | 0.53 |
| 1 | Final sky | 0.43 | 0.46 | 0.52 | 0.61 | 0.63 | 0.16 |
| 1 | Final sky: less error in | 62 of 74 | 68 of 77 | 75 of 79 | 73 of 77 | 53 of 58 | 34 of 36 |
| 3 | Rule, each filter alone | 0.73 | 0.71 | 0.72 | 0.74 | 1.03 | 1.02 |
| 3 | Rule, all filters | 0.68 | 0.64 | 0.55 | 0.66 | 0.94 | 0.83 |
| 3 | Final sky | 0.72 | 0.65 | 0.55 | 0.60 | 0.69 | 0.08 |
| 3 | Final sky: less error in | 54 of 70 | 63 of 71 | 71 of 75 | 73 of 78 | 60 of 69 | 50 of 52 |

By the light there is, the final sky has less error in 655 of 794 cases:

| Exposures | Sky | below 1 | 1 to 3 | 3 to 10 | 10 to 50 | 50 to 200 | above 200 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Rule, each filter alone | 0.17 | 1.03 | 0.97 | 0.87 | 1.10 | 0.59 |
| 1 | Rule, all filters | 0.09 | 0.89 | 0.77 | 0.73 | 1.00 | 0.53 |
| 1 | Final sky | 0.10 | 0.88 | 0.79 | 0.69 | 0.65 | 0.17 |
| 1 | Final sky: less error in | 62 of 70 | 47 of 74 | 66 of 78 | 71 of 77 | 47 of 58 | 35 of 37 |
| 3 | Rule, each filter alone | 0.70 | 0.74 | 0.99 | 0.83 | 1.10 | 1.02 |
| 3 | Rule, all filters | 0.60 | 0.70 | 0.90 | 0.69 | 0.96 | 0.83 |
| 3 | Final sky | 0.57 | 0.70 | 0.85 | 0.63 | 0.70 | 0.10 |
| 3 | Final sky: less error in | 47 of 60 | 50 of 68 | 51 of 75 | 72 of 78 | 59 of 69 | 48 of 50 |

It is better in every kind of sky, and least so where stars or dust crowd. By the light shown:

| Kind of sky | Fields | Less error in | Median ratio |
| --- | --- | --- | --- |
| Blank | 3 | 155 of 157 | 0.36 |
| Compact galaxies and nuclei | 2 | 70 of 71 | 0.42 |
| Galaxy clusters | 2 | 91 of 95 | 0.50 |
| Stars | 2 | 92 of 108 | 0.65 |
| Nebulae | 4 | 160 of 175 | 0.68 |
| Dwarf galaxy | 1 | 37 of 40 | 0.75 |
| Spiral galaxies | 3 | 107 of 134 | 0.79 |
| Galactic centre | 1 | 24 of 36 | 0.87 |

Hubble's filters are better in 45 of 57 cases from one exposure, and in only 13 of 24 from three.

**The other filters help.** Squared error of the rule with all filters over that with fewer, median, by the light shown. JWST
helps Hubble's filters. Hubble leaves JWST's as they were up to signal-to-noise 50, and costs them 3 to 11% above:

| Exposures | Filter of | Over | below 1 | 1 to 3 | 3 to 10 | 10 to 50 | 50 to 200 | above 200 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | JWST | the filter alone | 0.94 | 0.83 | 0.74 | 0.82 | 0.84 | 0.88 |
| 1 | JWST | all of JWST | 0.99 | 0.97 | 0.97 | 0.99 | 1.03 | 1.11 |
| 1 | Hubble | the filter alone | 0.80 | 0.85 | 0.64 | 0.81 | 0.56 | 0.84 |
| 1 | Hubble | all of Hubble | 0.91 | 0.91 | 0.94 | 0.94 | 0.74 | 0.89 |
| 3 | JWST | the filter alone | 0.98 | 0.91 | 0.82 | 0.88 | 0.90 | 0.86 |
| 3 | JWST | all of JWST | 1.00 | 0.99 | 0.99 | 0.99 | 1.03 | 1.05 |
| 3 | Hubble | the filter alone | 1.04 | 0.98 | 0.81 | 0.96 | 0.72 | 0.86 |
| 3 | Hubble | all of Hubble | 1.00 | 0.94 | 0.91 | 1.03 | 0.98 | 0.97 |

**The stated errors are right on average, not for every filter.** The stated variance is within a factor of two of the squared
error in 466 of 817 cases. At signal-to-noise 1 to 200 it is 1.13 times the squared error in the median. Before the last
solve it is within a factor of two in 595 cases, so what needs work is the small network after that solve (`sure.py`).
Stated over real squared error, median, by the light shown:

| Exposures | Sky | below 1 | 1 to 3 | 3 to 10 | 10 to 50 | 50 to 200 | above 200 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Rule | 1.16 | 1.10 | 1.01 | 0.96 | 0.83 | 0.26 |
| 1 | Rule: within a factor of two in | 50 of 74 | 65 of 77 | 66 of 79 | 59 of 78 | 40 of 58 | 13 of 36 |
| 1 | Final sky | 2.30 | 1.80 | 1.11 | 1.07 | 1.07 | 1.68 |
| 1 | Final sky: within a factor of two in | 26 of 74 | 40 of 77 | 57 of 79 | 47 of 78 | 23 of 58 | 7 of 36 |
| 3 | Rule | 0.92 | 0.88 | 0.99 | 1.17 | 1.20 | 0.41 |
| 3 | Rule: within a factor of two in | 46 of 69 | 55 of 70 | 63 of 75 | 69 of 79 | 53 of 69 | 16 of 53 |
| 3 | Final sky | 1.59 | 1.45 | 1.16 | 0.98 | 0.81 | 1.43 |
| 3 | Final sky: within a factor of two in | 43 of 69 | 45 of 71 | 61 of 75 | 62 of 79 | 40 of 69 | 15 of 52 |

Little of this scatter is chance: at signal-to-noise 1 to 200 it is a factor of 2.25, and two halves of the squares share a
factor of 2.0. After a first look at the test, `score.py` was changed to read the stated variance by straight lines between
the cells, because the spline used before can swing below zero beside a bright star. It gave 461 cases in place of 466.

**A filter with no exposure is still hard.** The other filters tell what it should show. Root of the squared error over the
root of the squared light, median, by the light there is. The rule is better than the power law in 373 of 654 cases, and
better than the nearest filter times the best constant, which is picked afterwards, in 174 of 654:

| Exposures of the others | Told by | 1 to 3 | 3 to 10 | 10 to 50 | 50 to 200 | above 200 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Rule | 0.57 | 0.44 | 0.41 | 0.43 | 0.73 |
| 1 | Power law | 0.65 | 0.51 | 0.49 | 0.56 | 0.72 |
| 1 | Best constant | 0.51 | 0.37 | 0.35 | 0.35 | 0.43 |
| 3 | Rule | 0.43 | 0.47 | 0.35 | 0.35 | 0.66 |
| 3 | Power law | 0.55 | 0.54 | 0.39 | 0.42 | 0.67 |
| 3 | Best constant | 0.33 | 0.38 | 0.30 | 0.33 | 0.37 |

Two causes were found on the seven fields that followed the training. For a filter without exposures the rule adds the change of
colour that its training fields had, which does harm in another kind of sky. And it takes its own guess, made from the
other filters, for a measurement of that filter's colour.

**Filters that no training field has.** These are Hubble's F658N, in the star cluster NGC 6397, and F547M, in NGC 253. With
exposures in them, the final sky has less error than the best classical one in 12 of 16 cases, and 0.87 times its squared
error in the median. The other filters of the same squares have 81 of 101 and 0.83 (`../results/many_fields_unseen_filters.json`).

**How many fields it needs.** Four rules were trained in the same way for 2,000 steps, on 3, 12, 40 and all 99 fields. Where a
filter has exposures, their squared errors on the seven fields that followed the training are 1, 0.90, 0.97 and 1.09 times
that of the first, and the full training has 0.52. So the length of the training counts more so far than the number of
fields. Long trainings on few fields were not tried (`../results/many_fields_diversity.json`).

**Tried and left out**, on fields kept for development:

- A state of its own for every filter, and messages between filters that depend on both. Neither lowers the error in trials of
  1,200 to 2,000 steps.
- A last solve that gives less weight to pixels that no sky explains. It helps at the brightest stars of one field, does harm
  there in two, and changes the rest by about 1%.

**What still fails:**

- Crowded fields below signal-to-noise 3, such as M 51 and the Galactic centre. The best coadd is often better there.
- An artefact that is left in a single exposure. The rule distrusts it, and the last solve brings it back.
- A bright line in one filter, which misleads its neighbours when they have few exposures.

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
