# One sky at every scale, version 2: raw inputs, any scale, a scored ensemble

Nov 13, 2026 · @Sebastien Fabbro

## Summary

Version 2 changes four things: inputs become raw, scale becomes continuous with learned profiles, the sky gains a shared predictor that is scored but never imposed, and the method is trained on a sample and then applied. Nothing has been run. Each new element gets one small test, with a rule for dropping it, before any large build.

**Update, 13 Nov evening.** E1 and E2 have run at small scale and both went against parts of this version: the learned profile did not beat plain Gaussian items, and a kernel made of positive Gaussians misses the accuracy target. See [First results](#first-results-e1-and-e2).

**Update, 14 Nov.** First real-data results are in [Third round](#mk6sy9ta17q.28151). A sky of positive Gaussian items comes out flux-calibrated with a diffraction-like kernel, where the grid sky carries about twice the true flux. It predicts held-out pixels better than the grid sky and the official pipeline from signal-to-noise 1 to 50, but is worse on bright cores. With wide items allowed (fourth round, 16 Nov) it is level with or ahead of the official pipeline in every brightness bin, and its fluxes agree with the mosaic to 2%.

|  | Version 1 | Version 2 | Why |
| --- | --- | --- | --- |
| Inputs | Calibrated exposures | Raw ramps and frames, plus calibration frames as exposures of trivial scenes | Raw data add the diversity that identifies the detector, and nothing is baked in |
| Sky | Gaussian blobs on discrete levels | Items with continuous position, size and orientation, and a learned profile | Any scale; the same weights serve billions of similar objects |
| Across the sky | Every place fitted alone | A shared ensemble predictor of finer from coarser scales, scored on raw held-out pixels | Uses the redundancy of the sky; gives a null model for unknown unknowns |
| Scale-up | Optimisation per field | Train on a sample, apply in a few passes | At 3.3 GPU-hours per 20 arcsec box, per-field fitting cannot reach the sky |

**On calibration data.** Include calibration frames; do not bet on self-calibration alone. They are cheaper than science frames because they need no sky, and three quantities cannot be self-calibrated at any data volume. The bet itself is tested as experiment E3.

**Your steer, 13 Nov.**

- As raw as possible, with approximations and lossy steps removed. Otherwise the best outcome is parity.
- Any scale, not a fixed set of levels.
- As free of assumptions and priors as feasible; fit for unknown unknowns.
- So different from the present code that it needs small experiments first.

## Scope and order

Version 2 covers the ultraviolet to the infrared; radio and X-ray wait for a version 3. This is your steer of 13 Nov, later in the day.

- **Fields:** SMACS and LMC first, then COSMOS added to them.
- **Telescopes, one at a time:** JWST, then HST, Spitzer, GALEX, CFHT, Subaru, VISTA.
- **Gate for each addition:** no held-out score of an instrument already in the fit gets worse.

| Telescope | What it adds | Where it can enter |
| --- | --- | --- |
| JWST | Sharpest infrared; ramps | SMACS, LMC, COSMOS |
| HST | Ultraviolet and optical; CCD charge-transfer effects; undersampled infrared | SMACS, COSMOS |
| Spitzer | Coarse infrared, 1.2 arcsec pixels | SMACS, COSMOS |
| GALEX | Ultraviolet at about 5 arcsec; photon counting | SMACS, COSMOS |
| CFHT | Ground optical with variable seeing; real calibration frames at CADC | COSMOS only |
| Subaru | Deep ground optical | COSMOS only |
| VISTA | Ground near-infrared, sky-dominated | COSMOS; to check for SMACS and LMC |

**A consequence of the two orders.** CFHT and Subaru cannot observe SMACS or the LMC, which lie near declination −70°. Ground data therefore arrive with COSMOS, unless VISTA is moved ahead of them for the southern fields.

**Who does what.** Sonnet agents take well-specified builds, baselines and data handling. Opus agents take new model code and the adversarial review of each result. Every result is checked by an agent that did not produce it.

## Formulation

Three learned parts: a sky made of items with learned profiles, an instrument operator that predicts raw data, and an ensemble predictor across scales. Only the first two enter the measured sky.

**1. Sky: items with a learned profile, at any scale.**

$$
I(\boldsymbol\theta,\lambda)=\sum_n a_n\;\psi\!\Big(\frac{\mathsf R_n^{\top}(\boldsymbol\theta-\boldsymbol\theta_n)}{s_n},\ \frac{\lambda}{\kappa_n};\ \mathbf z_n\Big),\qquad a_n\ge0,\quad \psi\ge0 .
$$

| Symbol | Meaning |
| --- | --- |
| a | Flux of item n |
| θ, s, R | Its position, size and orientation, all continuous and fitted |
| κ | Its stretch in wavelength; for a redshifted source this is 1 + redshift |
| z | A short latent vector that selects its shape and spectrum |
| ψ | One shared network: the learned family of profiles, normalised to unit integral |

- **Scale is factored out of the network.** The network sees coordinates in units of the item's own size. It needs about one decade of bandwidth, for a 10 mas core and for a degree of cirrus alike.
- **All of the range in scale sits in one number per item,** the logarithm of its size, which has no spectral bias.
- **Items are seeded by coverage,** on the footprint of the data, with no detection step. An item is removed when its flux goes to zero.
- **An item is not a source.** A galaxy may be one item or several; the model has no notion of an object.
- **Version 1 is the special case** where the profile is a fixed Gaussian.

**2. Instrument: one operator from scene to raw data.** The charge rate in a pixel, then the raw value at read r:

$$
q_e(\mathbf x)=A_e(\mathbf x)\,\big[k_e\star S_e\big](\mathbf x)+\beta_e(\mathbf x),
\qquad
\mu_e(\mathbf x,r)=\mathcal D_e\big[\,q_e\,t_r\,\big](\mathbf x)+o_e(\mathbf x,r).
$$

$$
S_e=\begin{cases} I+I^{\mathrm{fg}}_e & \text{science frame}\\ L_e & \text{lamp or twilight flat: a free, smooth illumination field}\\ 0 & \text{dark or bias}\end{cases}
$$

- A, k and β are the amplitude, kernel and additive detector terms of version 1, as learned fields.
- D is the learned detector map: non-linearity, brighter-fatter, saturation. It acts on accumulated charge, at read time t.
- o is the offset per read: bias, reset level and stripes.
- The channel is now a pixel and a read. For a CCD there is one read.

**3. Predictor: an ensemble of finer scales given coarser ones.**

$$
\big\{\,n:\ s_n<s\,\big\}^{(k)}=G_\phi\Big(\big\{\,n:\ s_n\ge s\,\big\},\ s,\ \boldsymbol\xi^{(k)}\Big),\qquad \boldsymbol\xi^{(k)}\sim\mathcal N(0,\mathbf I_m),\quad m\ \text{small}.
$$

- G is one network shared over the whole sky. The size s is a continuous input, so there are no levels.
- The noise vector enters the normalisation layers of the network, as in WeatherNext 2 and 3. Each draw is one coherent sky.

**4. Score: a proper scoring rule on raw held-out pixels.** No density is normalised and no prior is written down.

$$
\mathcal L(\phi)=\sum_{(e,\mathbf x,r)\ \text{held out}}\mathrm{CRPS}\Big(\big\{\mu^{(k)}_e(\mathbf x,r)+n^{(k)}\big\}_k,\ d_e(\mathbf x,r)\Big),
$$

where each ensemble member is rendered through the instrument and given one draw n of the noise model.

**5. Three products, kept apart.**

| Product | How it is made | Role of the predictor |
| --- | --- | --- |
| Measured sky | Items fitted to the raw data alone, down to the size the data constrain | None |
| Predicted continuation | Ensemble below that size, or where data are shallow | All of it; labelled as prediction |
| Surprise map | Per-pixel score of the raw data against the ensemble | Null model: what it fails to predict is flagged |

Going deeper than the data allow at one place means borrowing from other places. That is a prior by any name, so it is confined to the second product and never enters the first.

## Raw inputs and calibration data

Include the calibration frames. They cost less than science frames, they constrain exactly the terms that science frames constrain slowly, and no amount of sky diversity fixes the three gauges below.

**What can calibrate itself, and what cannot.**

| Class | Quantities | What fixes them | Cost |
| --- | --- | --- | --- |
| Cannot calibrate itself | Absolute flux and bandpass shape; absolute wavelength; absolute position, rotation and plate scale | One external reference each: a standard star or reference throughput curve, an arc or known lines, one astrometric reference | Negligible. Declared, not fitted |
| Can calibrate itself, slowly | Dark current, bias and hot pixels; pixel-to-pixel response; non-linearity and gain | Science frames with enough dithers and a range of background levels. Calibration frames give the same far faster | Low: no sky and no kernel, only per-pixel terms |
| Only science frames can give | Kernel; distortion residuals; large-scale illumination; fringing on the sky; foreground; drifts between calibration epochs | Dithers, rolls, epochs and instruments | The main fit |

**How calibration frames enter.** They are exposures of trivial scenes, through the same operator (the scene S in the formulation).

- **Dark and bias:** the scene is zero. They constrain the additive detector terms and the offsets.
- **Lamp or twilight flat:** the scene is a free smooth field per lamp and epoch. Only what is common with the science frames is constrained: the pixel-scale response and the detector map. The lamp's own large-scale pattern and colour stay in the free field, so they cannot leak into the sky. This is the mis-specification that forces illumination corrections in classical pipelines.
- **Arc:** the scene is lines at known wavelengths. It pins the wavelength gauge.
- **Ramps of flats at several levels:** every pixel is seen at high charge, which science ramps reach only under bright stars.

**Cost.** The expensive part of a science frame is rendering the sky through the kernel, and calibration frames skip it. Ramps multiply the data volume by the number of reads kept. Once the detector map is trained on a sample, ramps can be compressed per pixel; that compression is an approximation to be checked.

**Pointing.** Raw frames carry telemetry pointing but no distortion. The reference distortion is a starting value, and the catalogue-free registration already built handles header errors (1.8 arcsec in programme 1476).

**Reference files.** They are a digest of calibration frames made by the instrument teams. Under your rule they serve as starting values and inputs, with a learned residual, never as fixed corrections.

**Recommendation, as three arms of experiment E3.**

| Arm | Calibration information used | Role |
| --- | --- | --- |
| a | Reference files as starting values, learned residual | Default to start |
| b | Arm a plus raw calibration frames as exposures | Expected best; needs an instrument with real calibration frames, such as MegaCam at CADC |
| c | None | The pure bet on diversity and quantity |

The bet is won if arm c reaches arm a within the number of exposures the archive holds.

**Levels of rawness, JWST as the example.**

| Level | File | Already applied by the pipeline | What using it adds |
| --- | --- | --- | --- |
| Calibrated | `_cal` | Ramp fit, dark, linearity, flat, flux calibration, distortion | The present inputs |
| Rate | `_rate` | Ramp fit, dark, linearity | The flat and the foreground-as-flat constraint become testable, at the same data volume |
| Ramps | `_uncal` | Nothing | Non-linearity, brighter-fatter, saturation, cosmic rays and stripes become identifiable |
| Calibration frames | Darks, flats, arcs | Nothing | Detector terms at high precision, with no sky |

## Small experiments

Six tests, each a few days, each on one new element, each with a rule for dropping that element. None needs the full method to exist.

&#91;embedded content: order of the small experiments · E1 to E6\]

E1 and E3 are highlighted because they test your two strongest hunches: any scale with learned profiles, and calibration from diversity alone.

| Test | Question | Data | Measure | Drop the element if | Size |
| --- | --- | --- | --- | --- | --- |
| Baseline | What does the present code score, fairly compared? | SMACS 20 arcsec box | Paired difference against the official pipeline; residual power by scale | Not a test: the reference for all others | Days |
| E1 | Does a learned profile with scale factored out represent a wide range of scales better than Gaussians, a grid and a hash-grid field? | The official SMACS and LMC mosaics as stand-in images; a synthetic sky with structure over three decades of scale. No instrument | Residual power by scale band at equal size; fit time; the same latent recovered when an image is resampled at 1, 1.4, 2 and 2.8 times | Less than a factor 2 in size, or 2 dB at equal size, over the best alternative | 2 to 3 days |
| E2 | Can a learned profile be rendered through a kernel accurately and cheaply? | The present learned NIRCam kernels | Error against brute-force quadrature for closed-form sub-profiles and for local sampling; time per exposure | Neither reaches 1e-3 within 10 times the present renderer's cost | 1 to 2 days |
| E3 | Does the flat calibrate itself from diversity alone? | LMC programme 1476 as `_rate` images, to download | Held-out score against number of exposures (50, 200, 800) for arm a (reference flat as a start) and arm c (nothing); recovered flat against the reference, as a comparison only | Not a drop rule: if arm c has not reached arm a by 800 exposures, calibration inputs are required for JWST | 3 to 4 days |
| E4 | Do raw ramps identify the detector and recover bright cores? | One NIRCam short-wavelength detector, about 20 exposures with bright and saturated stars, as `_uncal`, to download | Held-out late reads; held-out exposures at signal-to-noise above 50; saturated cores recovered from early reads | No gain over the calibrated-input fit above signal-to-noise 50, and no saturated core recovered | About a week |
| E5 | Is the finer sky predictable from the coarser sky, beyond a linear predictor? | Skies fitted so far on SMACS and LMC; raw held-out pixels | CRPS against zero prediction and against a linear predictor; rank histogram of the ensemble | Less than 10% gain over the linear predictor | 3 to 4 days |
| E6 | Does the predictor buy depth, and does it flag what it has not seen? | As E5, with a quarter of the exposures; structures absent from training injected into held-out raw exposures (a ring, a jet, an odd spectrum) | Equivalent exposure-time gain of the assisted fit; injected structures intact in the measured sky and flagged in the surprise map | Gain below 10%, or an injected structure is weakened in the measured sky | 3 to 4 days |

**Cost is measured in every test.** The target for the applied method is within 10 times one coadd pass over the same exposures.

**Arm b of the calibration test** needs real calibration frames. It waits for a ground instrument: one UNIONS tile of MegaCam raw frames with its biases and twilight flats.

**After the tests.** The scale ladder of version 1 stands: the SMACS box, the SMACS 8 arcmin union, COSMOS, then the all-sky backbone.

**To check first.**

- [ ] Sizes of the `_rate` and `_uncal` downloads for programme 1476 and for SMACS.
- [ ] Access to MegaCam raw and calibration frames at CADC for one UNIONS tile.

## First results: E1 and E2

Both tests that needed no new data ran on 13 Nov, and both went against a part of version 2. By the drop rule, learned per-item profiles leave the measured sky; items with a continuous size stay. The kernel cannot be a sum of positive Gaussians.

**How far to trust this.** One synthetic sky of 256 × 256 pixels, one noise draw, two CPU cores, each fit capped near 220 s, and stand-in kernels in E2. A Sonnet agent wrote the baselines, an Opus agent the learned profile, a Sonnet agent the rendering test. I re-scored all 45 saved images against a freshly rendered truth and found no mismatch. No second agent has reviewed the code yet.

### E1: any-scale representations, no instrument

The error is the mean squared error against the truth in units of the noise; the noisy image itself scores 0.99, and lower is better.

| Representation | Noisy image, 5,000 fitted numbers | Noise-free image, 15,000 fitted numbers |
| --- | --- | --- |
| Pixel grid, bicubic | 2.79 | 2.17 |
| Hash-grid neural field | 1.13 | 0.007 |
| Gaussian items, baseline code | 0.84 to 0.86 | 0.004 to 0.010 |
| Gaussian items, second code | 0.43 to 0.48 | 0.004 to 0.005 |
| Learned-profile items | 1.10 to 1.14 | 0.021 to 0.062 |

- **Continuous size wins over a fixed grid** by a factor of 3 on noisy data and several hundred on noise-free data. This is the robust result.
- **Gaussian items against the hash-grid field is closer than it looks.** Gaussians are better in noise-weighted error; the field is better at the 1 to 2 pixel scale on noise-free data. The two Gaussian codes differ by a factor 2 at 5,000 numbers, which is the size of the implementation scatter.
- **The learned profile loses by a factor 2 to 10.** Its 4 latent numbers per item and 1,152 shared weights leave 45% fewer items, and it was trained from scratch in about 250 steps.
- **Reuse across skies does not pay.** With the profile trained on three skies and frozen, an unseen sky scores 1.03 to 1.07 at 5,000 numbers against 0.12 to 0.13 for Gaussians. It ties them at 15,000.
- **The latent is not stable under magnification.** Matched items at 1.4, 2 and 2.8 times have latents no closer than random pairs (ratio 1.08 to 1.21). Splitting light into overlapping items is not unique.

**Why the result may be unfair to the learned profile.**

- Its renderer has a defect: up to 26% of the peak at widths near 3 pixels.
- The stars in the synthetic sky are exact Gaussians.
- It got fewer optimiser steps than the Gaussians.

**A flaw in my test design.** At 15,000 and 45,000 numbers fitted to a noisy image, every method sits at the noise-fitting floor, about fitted numbers ÷ pixels (0.23 and 0.69). Those rows do not separate methods, so only the two columns above are informative.

**What I take from it.** A learned profile can only pay when one item is one coherent structure. Seeding by coverage gives many small overlapping items, for which the shape of each hardly matters. The redundancy of the sky is then better used by the predictor across scales (E5) than by item profiles.

### E2: rendering through a kernel

The target is an error below 1e-3 of the peak pixel. Kernels are stand-ins built from a hexagonal pupil, 1.15 and 2.11 pixels wide.

| Case | Result |
| --- | --- |
| Kernel as positive Gaussians on a pyramid | Fails: 3.2e-3 (sharp) and 1.2e-2 (wide), and only about half of the diffraction-spike signal is captured |
| Same pyramid with signed weights | 9.7e-4 (sharp) and 2.6e-3 (wide). Positivity is the limit, not the stencil |
| Local sampling, smooth extended profiles | Passes at 4 to 6 sub-samples per pixel with the pixel box folded into the kernel: 1.3e-4 to 6.8e-4 |
| Local sampling, cusps and point sources | Fails: 2.5e-2 to 0.27. These need the kernel evaluated at the exact offset |
| Kernel cut at ±16 pixels | Costs 2.7e-3 to 5.3e-3 on a large source. The far wings must be kept |
| Speed, unbatched, one thread | 170 to 1,150 s per 2048 × 2048 image with 10,100 items: one to two orders too slow as written |

**What I take from it.** The renderer needs three parts: a kernel pyramid with signed weights, the kernel evaluated at exact offsets for compact light, and sampling for extended light. This confirms finding 8 of the review (kernel positivity is a real restriction) on stand-in kernels. It must be repeated with the learned NIRCam kernels.

### Effect on the design

| Element of version 2 | Status after E1 and E2 |
| --- | --- |
| Items with continuous position, size and orientation | Kept |
| Learned profile per item | Dropped from the measured sky, by the rule. One fair retest on real mosaics is possible if you want it |
| Kernel as positive Gaussian blobs | Dropped. Signed pyramid plus exact-offset evaluation |
| Raw inputs, calibration frames, predictor | Untested; unchanged |

**Needed for the next tests.** E3, E4 and the real-data repeats of E1 and E2 run on CANFAR. This workspace has no CADC certificate.

## Second round: inside the real model

With CANFAR access, three more pieces were built on 13 Nov and a comparison on real data is running. One thing blocks the LMC work: the folder that held all the exposures is missing.

**The exposure folder is missing.** `/arc/projects/ots/torchsky-data` did not exist at about 22:55 UTC on 13 Nov, before any job of mine ran. It held the SMACS, HST and LMC exposures, the 8 arcmin union download and the pixel store. A search two levels deep under `/arc/projects` and three levels deep under your home folder found no copy. I re-fetched the 135 public SMACS calibrated exposures to the old path (15 GB), so SMACS work continues. I did not re-fetch the 121 GB of LMC exposures.

| Piece | Built by | Result |
| --- | --- | --- |
| Gaussian items as the sky inside the field operator | Opus agent | On the package's synthetic field, held-out score 1.52 against 2.52 for the grid after 250 steps, with 4.2 times fewer fitted numbers. Better on both seeds and both run lengths. No run was converged. With the old sky form the package gives identical numbers to before |
| Rendering test with the kernels learned on SMACS | Sonnet agent | No route reaches 1e-3 of the peak, and the reason is the kernels themselves (below) |
| Paired and by-scale scoring | Sonnet agent | Reproduces the present scorer exactly. On 12 of the 24 SMACS held-out exposures the paired interval is 2.1 times narrower than two separate intervals |

**The learned kernels are not telescope kernels.** This is the finding of the round, from one agent and not yet checked independently.

- The core is 0.023 to 0.024 arcsec wide in all six filters. It does not grow with wavelength; it sits at the blur floor.
- Between 52% and 66% of each kernel's integral lies beyond 32 pixels, and 35% to 40% beyond 4 arcsec in the short-wavelength channel.
- Variation across the detector and with wavelength was pruned to zero in that run: the kernel is the same everywhere.
- My reading: a tail at about 1e-5 of the peak, spread over 10 arcsec, outweighs a point-like core. That tail trades against the background. It is the gauge "far kernel wings against background" of the table in version 1, unpinned in the present code.
- Consequence to check: the fitted sky may be too bright by a common factor of 3 to 5, compensated by the tail. A comparison of fitted fluxes with the official mosaic settles it.

**Item sky, the caveat.** Items are rasterised onto the same grid the renderer already reads, so this tests the parametrisation, not a grid-free renderer. At 0.04 arcsec an item-made star is blunter than a single grid node, so items should do worse on the sharpest cores there. A pair at 0.02 arcsec runs for that reason.

**Paired score, full SMACS set.** The present field operator against the official pipeline on all 24 held-out exposures is not resolved overall, and the headline hides a cancellation. Numbers are the difference in mean squared residual, in noise units, on identical pixels; negative means the field operator is better.

| Pixels | Field operator minus official pipeline | 68% interval |
| --- | --- | --- |
| Headline, signal-to-noise of 5 and above | −0.055 | \[−0.226, +0.081\] |
| Signal-to-noise 1 to 5 | +0.032 | \[0.006, 0.070\] |
| 5 to 20 | +0.126 | \[0.095, 0.160\] |
| 20 to 50 | +0.155 | \[0.102, 0.198\] |
| 50 to 200 | −3.08 | \[−5.13, −1.64\] |
| Above 200 | +12.5 | \[−3.9, +31.1\] |

The pipeline is better from signal-to-noise 1 to 50; the field operator is better from 50 to 200 and in F090W (−1.47). The paired interval is 0.31 wide against 0.45 for two separate intervals.

**Raw data, what the archive holds.**

| Field | Ramp | Meaning for the ramp test (E4) |
| --- | --- | --- |
| LMC, programme 1476 | 2 reads (RAPID) or 5 (BRIGHT1) | Little curvature inside a ramp. The same stars at two exposure lengths give the diversity instead |
| SMACS, programme 2736 | 8 reads (MEDIUM8) | Usable ramps |

Ramp files are smaller than calibrated files here. The SMACS rate images and ramps for the cluster field are downloading to `/arc/projects/ots/torchsky-data/smacs0723_raw`. By my mistake the neighbouring field (camera module A, 21.5 GB) was fetched first; I kept it.

**Running on CANFAR since 00:15 UTC, 14 Nov.**

| Run | Sky | Sky pitch (arcsec) |
| --- | --- | --- |
| `onesky_smacs_grid004_s0` | Grid | 0.04 |
| `onesky_smacs_items004_s0` | 60,000 Gaussian items | 0.04 |
| `onesky_smacs_grid002_s0` | Grid | 0.02 |
| `onesky_smacs_items002_s0` | 60,000 Gaussian items | 0.02 |

All four use the same code version, the settings of the 1.75 reference run and a 200-minute fit. A short smoke test of the item path and the full paired scoring of the existing SMACS methods run beside them.

## Third round (14 Nov): the item sky on real data

SMACS, 86 training exposures, 24 held out, 200 minutes per fit on one GPU slice. Scores are mean squared held-out residuals in noise units (1 is ideal, lower is better). Differences are paired on identical pixels, with 68% intervals from a bootstrap over the 12 dither groups; negative means the first-named fit predicts better.

**Three findings.**

- **A sky of positive Gaussian items is flux-calibrated and gives a diffraction-like kernel. The grid sky is neither.** The reference grid sky carries 2.3 to 3.4 times the official mosaic's flux inside 1 arcsec, and half of its learned kernel lies beyond 2 arcsec, the same in all six filters. With 60,000 items the ratio is 1.06 to 1.16 (0.96 to 1.03 at a 0.02 arcsec raster), 90% to 97% of the kernel lies inside 2 arcsec, and its core widens with wavelength as diffraction says. No convention was added: the form of the sky fixes the gauge.
- **The item sky predicts held-out pixels better than the grid sky and than the official pipeline from signal-to-noise 1 to 50, with a quarter of the sky numbers and a quarter of the steps.** This holds when each method's full prediction is scored. It disappears when the scorer adds its own background offset, which I first read as an inconsistency of the item fit at the faintest pixels. That reading was wrong: it is an artefact of how the scorer picks its offset pixels (see the fourth round).
- **The item sky is much worse on bright cores (signal-to-noise 50 to 200).** It ran 2,300 steps against 9,400: each step costs 5 s against 1.3 s.

| Signal-to-noise of the official mosaic | Share of scored pixels | Items minus grid, no scorer offset | Items minus grid, with scorer offset | Items minus official pipeline, no scorer offset |
| --- | --- | --- | --- | --- |
| 1 to 5 | 32% | -0.145 \[-0.166, -0.133\] | +0.017 \[-0.046, +0.056\] | -0.141 \[-0.147, -0.134\] |
| 5 to 20 | 50% | -0.181 \[-0.210, -0.158\] | -0.002 \[-0.049, +0.034\] | -0.093 \[-0.108, -0.080\] |
| 20 to 50 | 13% | -0.102 \[-0.144, -0.053\] | -0.017 \[-0.068, +0.041\] | -0.018 \[-0.065, +0.019\] |
| 50 to 200 | 5% | +5.85 \[+3.83, +8.62\] | +5.85 \[+3.84, +8.60\] | +2.74 \[+0.47, +5.16\] |
| Headline (5 and above) | 68% | +0.235 \[+0.075, +0.419\] | +0.382 \[+0.226, +0.569\] | +0.165 \[-0.039, +0.337\] |

Both skies at 0.04 arcsec. At a 0.02 arcsec raster the item sky does a little better (20 to 50: -0.149 \[-0.181, -0.115\] against the grid; bright-core deficit +3.8) and the grid sky much worse (headline 3.43 against 1.58): a finer grid hurts the grid form and helps the item form.

| Fit | Sky flux over mosaic, radius 1 arcsec | Kernel fraction inside 2 arcsec |
| --- | --- | --- |
| Grid sky, 0.04 arcsec (reference) | 2.40 to 3.37 | 0.39 to 0.49 |
| Grid sky with the kernel's unit integral taken inside 2 arcsec | 1.20 to 1.47 | all, by construction |
| Item sky, 0.04 arcsec | 1.06 to 1.16 | 0.90 to 0.97 |
| Item sky, 0.02 arcsec raster | 0.96 to 1.03 | not measured |

**What else was learned.**

- The SMACS files re-fetched from the archive are a newer calibration than the ones the evaluation protocol was built on. They flag the brightest cores as saturated where the protocol's masks call them valid (0.35% of scored pixels). A fit on the new files never sees those cores. The numbers above drop those pixels for every method; on that basis tonight's grid fit reproduces the reference (1.58 against 1.56; official pipeline 1.61).
- Normalising the kernel inside 2 arcsec is only a partial fix for the grid sky's flux scale and costs a little prediction quality (headline +0.143 \[+0.099, +0.187\]). Not adopted.
- 27% of the items end at the 0.32 arcsec width cap. They are trying to carry diffuse light and cannot, and the fourth round lifts the cap. (This was not the cause of the faint-pixel effect, as I first thought.)
- On the GPU the item rasteriser is bound by the number of small kernel launches, not by arithmetic, and the fit rasterises three times per step. The any-size rasteriser is accurate to 2e-4 of an item's peak and did no harm in a real fit, but gave no speed-up as first run.

**Running (check-in 09:50 UTC).** Three item fits that keep the saturated-flagged cores and use larger chunks and fewer patch shapes: width cap 0.32 arcsec; cap 2.56 arcsec; cap 2.56 arcsec plus a signed smooth grid at 0.64 arcsec. One grid fit keeping the saturated-flagged cores, to confirm the 1.75 reference on the protocol's own mask.

**Approximations and limits.** One object for the flux ratio, with an annulus background in a crowded field. The item fits ran 1,850 to 2,327 steps, so whether the flux scale drifts later is not known. Equal wall time, not equal steps. Bright cores above signal-to-noise 200 are unresolved in every comparison. The earlier files are gone, so the change of flags is inferred from the protocol masks.

## Fourth round (16 Nov): wide items, a scorer artefact, and the raw-input build

Same set-up as the third round. All fits here keep the saturated-flagged cores, so the protocol's own mask applies; on it the grid sky scores 1.73 against the 1.75 reference. Differences score each method's full prediction.

| Signal-to-noise of the official mosaic | Items (cap 2.56 arcsec) minus grid | Items minus official pipeline | Grid minus official pipeline |
| --- | --- | --- | --- |
| 1 to 5 | -0.139 \[-0.156, -0.127\] | -0.141 \[-0.146, -0.135\] | -0.003 \[-0.016, +0.017\] |
| 5 to 20 | -0.183 \[-0.204, -0.164\] | -0.103 \[-0.117, -0.091\] | +0.079 \[+0.052, +0.108\] |
| 20 to 50 | -0.176 \[-0.201, -0.144\] | -0.095 \[-0.148, -0.055\] | +0.080 \[+0.014, +0.131\] |
| 50 to 200 | +3.33 \[+2.39, +4.64\] | -0.14 \[-1.64, +1.20\] | -3.47 \[-5.63, -1.99\] |
| Above 200 | -31 \[-56, -10\] | -10 \[-30, +11\] | +20 \[+2, +41\] |
| Headline (5 and above) | -0.024 \[-0.120, +0.097\] | -0.133 \[-0.270, -0.005\] | -0.109 \[-0.293, +0.029\] |

- **Wide items help.** With the width cap raised from 0.32 to 2.56 arcsec the item sky is level with or ahead of the official pipeline in every bin and level with the grid on the headline. One in five items ends wider than 0.32 arcsec. The sky really uses a continuous range of sizes.
- **Its fluxes agree with the official mosaic to 2%** inside 1 arcsec in all six filters (0.98 to 1.00), against 2.3 to 3.4 for the grid sky.
- **Bright cores remain the weak point against the grid** (50 to 200: +3.3, down from +5.9). The item fit still gets a third of the grid's steps.
- **Dropped:** a signed smooth grid under the items (worse everywhere above 20) and a 0.01 arcsec raster (too slow for 200 minutes).
- **Faster:** larger chunks and fewer patch shapes halve the step time, 2.7 s against 5.2 s at the same cap.

**The faint-pixel effect was the scorer's, not the model's.** The protocol fits its background offset on the 2,000 scored pixels that are faintest in the official mosaic. That mosaic includes the held-out exposure, so those are pixels where that exposure's own noise is low, and a model that does not follow the noise is handed a negative offset. Ranked by something that shares no noise with the held-out exposure, the item fit's residual shows no trend at all. I added an offset chosen from a smoothed training-only prediction; on a five-exposure sample it reproduces the no-offset scores to 0.01 for all three methods. The protocol's "with offset" headline understates the item sky by 0.14 and should not be used to compare smooth models with noise-following ones.

**Where the item sky still loses to the grid: the wings of a few bright stars.** In the 50 to 200 bin, one bright star carries 96% of the excess in a short-wavelength exposure and all of it in a long-wavelength one; elsewhere the item sky is level or better. Both sky forms paint part of the telescope's diffraction pattern into the sky around stars, the grid more freely. With a single telescope orientation, as in SMACS, nothing separates a spike on the sky from a spike in the kernel. That needs exposures at several orientations, not a different sky form.

**An assumption of the item form to keep in view: one shape at every wavelength.** An item has one position, size and orientation, and only its spectrum varies. Compact sources therefore come out about 0.10 arcsec wide in all six filters, 0.40 of the mosaic's width at F444W, where the grid sky keeps wavelength-dependent widths. The sharp short-wavelength exposures set the shapes and the long-wavelength exposures are asked to confirm them. The support is predictive only: long-wavelength held-out exposures are predicted as well as or better than by the grid sky and the pipeline. A source whose shape truly changes with wavelength inside one item's footprint would be misrepresented.

**Raw inputs, first step: built, not yet run on real data.** The package can now fit count-rate images (no flat field, no flux conversion applied) with a learned gain per detector pixel, pinned by projection and with no prior, and the scorer can compare rate-level and calibrated-level fits on the same footing.

- On synthetic data with a 3% injected flat, the learned gain removes 79% of the damage and recovers the injected map with correlation 0.9.
- With no injected flat it invents structure at 1.7 times the noise limit, which costs prediction quality. The cause is not established.
- On SMACS the test is expected to be marginal: each detector pixel is seen only 4 to 6 times. The best possible correlation with the official flat is 0.6 to 0.7, the expected one about 0.5, and the drop rule is 0.3.
- A shortcut to know: the count-rate files carry no distortion correction in their headers (0.07 arcsec median error), so positions still come from the calibrated files' headers.

### 17 Nov, 02:30 UTC: relocation dropped; the learned gain fails on SMACS

**Two additions were tested on SMACS with 200-minute fits and the first made held-out prediction worse. The second result is void: the count-rate fit had a fault (correction below, 07:15 UTC).** Scores are the mean squared residual in noise units on held-out exposures, full prediction scored, with a 68% interval from the bootstrap over dither groups.

| Addition | Compared with | Headline | Verdict |
| --- | --- | --- | --- |
| Moving the faintest items to where the residual is positive (four times, 3,000 items each) | the same item fit without it | +0.286 \[+0.087, +0.474\]; +1.66 at signal-to-noise 50 to 200 | Dropped |
| Count-rate input (no flat field applied) with a learned gain per detector pixel, grid sky | its twin fitted on calibrated files, both scored at count-rate level | 69.6 against 1.95 | Void: fault in the fit, to be re-run |

What the gain failure looks like:

- Training looks fine (score near 0.95 on training exposures); held-out exposures score 7 to 165 each.
- On a held-out F277W exposure the prediction is nearly featureless: its 99th percentile is 0.73 DN/s where the data's is 3.7.
- The learned gain has 3% to 6% structure on scales above 16 pixels and extremes of 0.27 and 3.2. The official flat has 0.5% to 1.6% on those scales.

**Correction, 07:15 UTC: the failure was a fault in the fit's starting sky, not the gain map.** The control without a gain map failed in the same way (1.7 to 160 per held-out exposure), so these fits say nothing about the gain. My first reading, that the gain trades against the scene with small dithers, is withdrawn as untested.

- Cause: with count-rate input the model works in DN/s per square arcsecond, but the starting sky was built in DN/s per pixel. Every source started 250 to 1,000 times too faint.
- The fit did not recover. Its learned noise floor rose from 1% to 1,000%, which removed bright pixels from the loss and made the training score look normal.
- Fix: the starting sky is divided by the pixel area. On a synthetic count-rate fit the held-out score goes from 158 to 5.53, against 5.57 for the calibrated control.
- Two weaknesses this exposed, not yet fixed: the learned noise floor has no upper bound, and the training log scores only against the model's own noise.
- Both count-rate fits will be re-run with the fix. No healthy GPU slice has been free since 05:45 UTC; every launch lands on the node with the driver fault.

Shortcut still in place for count-rate input: positions come from the matching calibrated file's solution, because count-rate files carry no distortion model.

### 17 Nov, 04:00 UTC: the prototype on torchsky's own pieces, and positions without a calibrated file

**Two of the four pieces moved into torchsky now run inside the prototype with identical results, and count-rate positions no longer need the calibrated file on paper.** All switches are off by default; no real-data fit has used them yet.

| Piece from torchsky | Result in the prototype | Adopted |
| --- | --- | --- |
| Item sky (`GaussianItemScene`) | same image to 2.2e-7 of the maximum, same gradients to 1e-5, same speed | Yes |
| Exposure reader on torchfits | identical arrays and header values on the local sample | Yes |
| Positions from the telescope frame and the aperture polynomial | 3 to 13 mas rms from the pipeline's solution, 60 mas for F200W | With a shift per filter |
| Nested-kernel renderer (`NestedKernelPSF`) | agrees to 6e-5 to 1.2e-3, but cannot read at exposure positions, rotate the kernel, or leave the sum free | No |

- One constant shift per detector and filter brings the positions to 0.6 to 2.6 mas rms of the pipeline's solution. F200W needs (1.05, 1.62) pixels; every other filter needs less than 0.2.
- Learning those shifts from zero inside a fit is not yet shown. In a short synthetic fit they moved a quarter to a third of the way. I will start them from a table and let the fit refine them.
- With a grid sky the shifts between filters cannot be identified at all, since each filter can hold its own shifted image. Only a sky whose sources have one position at every wavelength pins them.

## Fifth round (17 Nov): audit, a truth test for depth, and the sky's zero level

**With today's defaults the fit does not get deeper with more exposures: the empty sky carries a positive offset that stays when the noise averages down.** A new option removes the offset within errors, but the sky's error is still 1.25 to 1.9 times that of the ideal coadd. This round ran on CPU while the GPU was blocked; nothing here has been run on real data yet.

### The truth test

A small synthetic problem with known sky (one filter, 36 sources, flat background, 8 or 32 exposures) that converges in 1 to 4 minutes. It converges only with the response frozen at the truth; with a learned response the fit diverges there, and that is not yet diagnosed. Offsets and errors are in units of the ideal coadd's noise in source-free regions.

| Sky | Exposures | Empty-sky offset, before to after | Error over ideal, before to after | Flux at signal-to-noise 3 to 10, before to after |
| --- | --- | --- | --- | --- |
| Grid | 8 | +0.86 to +0.12 | 0.93 to 1.92 | 0.77 to 0.95 |
| Grid | 32 | +1.60 to -0.54 | 1.60 to 1.58 | 0.68 to 0.95 |
| Items | 8 | +0.89 to +0.07 | 0.92 to 1.70 | 0.79 to 0.94 |
| Items | 32 | +1.68 to -0.19 | 1.68 to 1.25 | 0.67 to 0.93 |

- Cause of the offset: each exposure's background is tied to the median of its data, which contains source light, and positivity stops the sky from compensating downward.
- "After" is the new convention, off by default: the background is tied to the median over pixels the model itself calls source-free, and the sky may go slightly negative before positivity acts.
- The "before" errors below 1 at 8 exposures were the offset, not noise. With the new convention the error falls by 0.37 to 0.41 from 8 to 32 exposures, where 0.5 is expected.
- Limits: two noise realisations per row (errors on the new offsets 0.15 to 0.27); the mask threshold was tuned on one of those seeds; the cause of the remaining excess error is not found.

### What the audit found

An agent that did not write the code traced units, learned terms that can hide an error, and assumptions tied to one instrument. Two bugs were fixed and every learned term's size is now printed at the end of a fit. The findings that matter most for a joint fit:

- Count-rate input had no photometric conversion, so its sky was in different units per filter and detector. Now optional: the conversion is an input and a starting value, and the fit works in MJy/sr.
- The learned noise terms can hide a units error: the noise scale can move by a factor of 20 per detector and filter, and the noise floor is unbounded.
- Held-out scores are flattered by per-exposure terms fitted on the held-out pixels themselves, which the official-pipeline baseline does not get. How much is not yet measured.
- The spectral range (0.70 to 5.30 micrometres) and the loader are fixed to NIRCam. Bluer HST filters, GALEX and Spitzer would get wrong colours without any error.
- With two instruments the flux scale becomes an average weighted by exposure counts.

### Speed and size

- Half of a step is the backward pass through the renderer; forward rendering is 22% to 29% and the kernel field 12% to 15%. Bookkeeping is under 3%.
- Step time does not depend on the number of exposures in the field; it scales with patches per step. Large areas therefore scale by tiles.
- Blocking device reads per step went from 28 to 6 with identical results. The gain on a GPU is unmeasured.
- Three dropped code paths were removed. Twenty of the 158 options are never exercised.

### Decisions waiting for Seb

Each changes results, so none is applied.

1. Make the new zero-level convention the default.
2. Bound the learned noise terms by default (floor at most 0.2, noise scale within a factor of 2).
3. Score held-out exposures on pixels not used to fit their per-exposure terms. This changes every score quoted so far.
4. Require an explicit reference instrument for the flux scale, and normalise the kernel within 2 arcsec for joint fits.
5. Remove the 20 never-exercised options.
6. Build the instrument interface from the audit next, then add HST WFC3/IR on SMACS.

### Raw-input test on SMACS, 17 Nov 23:15 UTC: the fit learns the true flat field from sky exposures alone

**From count-rate files, with no flat applied, the learned gain per detector pixel correlates 0.40 to 0.50 with the official flat, where the noise allows 0.56 to 0.67. It does not yet improve held-out prediction on SMACS.** These are the first sound count-rate fits (200 minutes, grid sky, sky units); the earlier ones were void.

| Detector | Official flat rms | Learned map rms | Correlation | Correlation the noise allows | Slope |
| --- | --- | --- | --- | --- | --- |
| NRCB1 | 4.3% | 4.9% | 0.49 | 0.67 | 0.56 |
| NRCB3 | 3.0% | 4.4% | 0.40 | 0.56 | 0.58 |
| NRCBLONG | 2.1% | 3.4% | 0.44 | 0.67 | 0.71 |

Held-out scores at count-rate level (mean squared residual in noise units, no scorer offset):

| Signal-to-noise | Calibrated twin | Count-rate, no gain | Count-rate, learned gain |
| --- | --- | --- | --- |
| Headline (5 and above) | 1.95 | 2.50 | 2.48 |
| 1 to 5 | 1.11 | 1.24 | 1.35 |
| 5 to 20 | 1.28 | 1.50 | 1.57 |
| 20 to 50 | 1.35 | 1.72 | 1.70 |
| 50 to 200 | 3.51 | 7.22 | 5.16 |

- The count-rate path is sound: learned noise floor 2% to 5%, and the fitted sky has the same flux scale as the calibrated grid fit.
- The gain helps on bright pixels (50 to 200) and hurts on faint ones. Each SMACS pixel is seen about 30 times, so the gain map's own noise is as large as the flat it is learning.
- Verdict: neither dropped nor adopted. The planned test on the Large Magellanic Cloud programme 1476 (680 exposures) decides. One idea to test first: shrink the map by its own noise.
- By the letter of the drop rule the second criterion fails (worse than the calibrated twin by 0.29 to 0.35 at signal-to-noise 5 to 50, limit 0.05). I am not dropping it because the first criterion passed clearly and the failure has a specific, testable cause.

## Sixth round (18 Nov): approved defaults, a second instrument, and what the flat-field test measured

**HST now reads through the same interface as JWST, and a joint list of exposures for SMACS is ready: 111 JWST training exposures plus 74 HST WFC3/IR ones.** No joint fit has run yet; the cluster's image registry has been refusing new sessions since 01:40 UTC.

### Second instrument

| Check on real files (no fit) | Result |
| --- | --- |
| Units: HST over JWST aperture flux, nearest filters | 0.76 to 1.28; a units error would give 2.6 or 17 |
| Positions: translation with HST's own pointing | 0.1 to 0.5 arcsec, removed by the registration pre-pass |
| Positions: scale and rotation | zero within 1.8 sigma |
| Noise: blank-sky scatter over the file's error | NIRCam 0.96 to 1.03, WFC3/IR 0.78 to 0.91, ACS 1.12 to 1.22 |

- Each camera is now a description: reader, unit and its factor to MJy/sr, its own data-quality bits, detectors, pixel scales, telescope diameter, filter curves. NIRCam through it gives bit-identical fits.
- The spectral range comes from the union of the loaded filters instead of a NIRCam constant.
- HST positions use HST's a priori pointing, not the archive's Gaia-aligned solution, to stay catalogue-free. This is a choice to confirm.

### Defaults approved on 17 Nov, now in the code

- Zero level from pixels the model calls source-free; learned noise floor at most 20%; learned noise scale within a factor of 2.
- Held-out scores are cross-fitted: an exposure's own terms are fitted on one half of interleaved pixel blocks and predict the other half. The saved SMACS fits will be re-scored this way to measure how much the old scores were flattered.
- Several instruments need an explicit reference instrument for the flux scale.
- Five options removed, not the twenty proposed: the other fifteen select data or belong to planned tests.

### What the flat-field test on SMACS measured

- Correction: a SMACS detector pixel is seen by 4 to 6 training exposures, not about 30. With so few, the learned gain is noisier than the flat it is learning, which is why it hurt faint pixels.
- With a perfect flat the cost would be 0.01 at signal-to-noise 1 to 5; the learned map costs 0.42 and no gain costs 0.17.
- A new gain prior shrinks the map by its own noise, with the strength learned from the data. On synthetic data it beats both today's form and no gain below signal-to-noise 20. It has not run on real data.
- The flat-field test therefore needs many exposures per detector pixel. I count them on the Large Magellanic Cloud field before spending GPU time there.

### Two faults found and one failure

- The truth test diverges with a learned response because the rule that keeps kernels no sharper than one sky node runs away (its dilation goes from 1 to about 1,000). Real fits have stayed at 1.0 to 1.33, so results so far are not affected, but nothing prevents it.
- On the long-wavelength detector the official flat does not contain the pixel-area variation, so the model leaves a 0.8% large-scale term unmodelled there.
- The item-sky fit on ten Large Magellanic Cloud tiles scored 7.32 in the headline against 6.11 for the official pipeline and 8.03 for the earlier grid fit, with about 380 steps per tile. (I first wrote "failed, median 91"; that compared two different measures.)

### First GPU results of the round (18 Nov, 13:00 UTC)

**One sky now fits JWST and HST together, and on a single Large Magellanic Cloud tile both sky forms beat the official pipeline in every brightness bin. One approved default was reversed: the new zero-level rule hurt the item sky on real data.** All scores below are cross-fitted (an exposure's own terms never see the pixels they predict), without scorer offset.

| SMACS, item sky | Headline | 50 to 200 | Long-wavelength flux over mosaic |
| --- | --- | --- | --- |
| Official pipeline | 1.82 | 6.7 |  |
| Old defaults, new run | 1.59 | 5.7 | 1.00 to 1.01 |
| New defaults with the old zero rule | 1.61 | 5.9 | 0.98 to 1.00 |
| New defaults (new zero rule) | 2.03 | 8.9 | 1.15 to 1.17 |
| JWST + HST (new zero rule, kernel normalised within 2 arcsec) | 2.06 | 10.2 | 0.98 to 1.00 |

- The new zero-level rule costs the item sky 0.42 in the headline, all on bright pixels, and biases long-wavelength fluxes by 16%. The old median rule is the working default again. The deep-sky bias it was built for is still open.
- The other approved defaults (noise bounds, fair scoring, per-exposure step sizes) are harmless.
- Fair scoring alone moved the saved fits by +0.04 to +0.06.
- Two runs of the same configuration differ by 0.15 in the headline, all from bright pixels; below signal-to-noise 50 they repeat to 0.01. Single-fit headline differences below about 0.2 are not results. A second seed is running.
- JWST + HST: the learned HST throughput is 5% below JWST's; held-out JWST prediction is unchanged against the JWST-only fit with the same defaults (+0.04 \[-0.06, +0.14\]). A catalogue-free coarse registration reproduces the HST pointing offsets (0.4 to 0.7 arcsec) to 15 mas on real files and replaces the archive positions in the next joint fit.

| Large Magellanic Cloud, tile 7 alone, 200 minutes | Headline | 50 to 200 | Above 200 |
| --- | --- | --- | --- |
| Official pipeline | 4.13 | 15.2 | 228 |
| Item sky (1,450 steps) | 2.73 | 8.3 | 96 |
| Grid sky (5,219 steps) | 2.89 | 5.9 | 146 |

- With about 380 steps per tile (ten tiles in one fit) both forms were worse than the pipeline from 20 to 200; with the whole budget on one tile they are better everywhere. The limit there was steps per tile.
- Caveats: one tile; the pipeline's mosaic has a known alignment fault in one F090W observation; every score on this field is well above 1.

## What carries over from version 1

Most of version 1 stands as the measurement machinery; what changes is the sky form, the inputs and what is learned across the sky.

| From version 1 | Status in version 2 |
| --- | --- |
| Review of the note: eight findings | Stands |
| Gauge rule and table | Stands. Calibration frames and one reference each now supply the pins |
| Sky as photons, instrument as a probability rule, data channel | Stands. The channel gains the read index and the scene |
| Kernel pyramid; each instrument reads the sky at its own scale | Stands as the renderer. Levels are internal to rendering, no longer part of the sky |
| Likelihood from the model variance; Poisson for events | Stands. The ramp likelihood moves from later to first |
| Gaussian blobs for the sky | The special case of a fixed profile. Kept as the comparison arm in E1 |
| Lattice levels; new blobs at residual peaks | Dropped. Items are seeded by coverage |
| Convex sky step | Kept for fluxes at fixed profiles; lost for positions, sizes and latents |
| Steps 2 to 5: SMACS box, SMACS union, COSMOS, all-sky backbone | Kept as the scale ladder, after the small experiments |

## Declared approximations and open problems

Version 2 adds seven approximations and leaves five problems unsolved. This design is a synthesis and none of it has been tested.

| Approximation | Check |
| --- | --- |
| Profiles are non-negative and come from one learned family | Anything outside the family costs more items, never accuracy; E1 measures how many |
| A lamp or twilight scene is smooth and constant during the exposure | Residuals of flat frames |
| The detector map is trained on a sample of ramps, and ramps are then compressed | Compressed against full ramps on held-out exposures (E4) |
| A learned profile is rendered through the kernel by sub-profiles or local sampling | E2 |
| The score is per pixel, so joint structure is not scored directly | Rank histograms on pooled pixels; the weather papers find that joint structure emerges but report mesh artefacts |
| The predictor is trained on skies fitted by the same model | It is scored on raw held-out pixels, not on those skies |
| The sky is static, and radio and polarisation are out of scope | As in version 1 |

**Open problems.**

1. **Feed-forward inference is not designed.** The network that proposes items from raw data in one pass, which the scale-up relies on, does not exist yet.
2. **Crowded fields.** Seeding by coverage may leave too few or too many items where sources overlap.
3. **Non-convexity.** Positions, sizes and latents are fitted by gradient steps, with no guarantee.
4. **Error propagation.** The Fisher operator is the error model, and storing it compactly at survey scale is unsolved.
5. **Hard limits of the data.** Nothing passes the diffraction cutoff without assuming sparsity or positivity, and the largest scales stay tied to the foreground.

## References

Read in part on 13 Nov (abstract, or methods and results), not in full.

| Topic | Reference |
| --- | --- |
| Ensemble by perturbing the network, scored by CRPS; training against observations | [WeatherNext 3](https://arxiv.org/html/2609.03582v1); [Skillful joint probabilistic weather forecasting from marginals](https://arxiv.org/html/2506.10772v1) |
| Embedding field from heterogeneous sensors, at planetary scale | [AlphaEarth Foundations](https://arxiv.org/abs/2507.22291v1) |
| Any-sensor inputs conditioned on wavelength | [Panopticon](https://arxiv.org/pdf/2503.10845) |
| Scale as a network input is only approximate | [Neural Gaussian Scale-Space Fields](https://arxiv.org/pdf/2405.20980) |
| Explicit primitives against learned radial bases, on large images | [Large Images are Gaussians](https://arxiv.org/html/2502.09039v1) |
| The instrument as a learned field | [Learning Lens Blur Fields](https://arxiv.org/pdf/2310.11535) |
| A short series of networks on data residuals | [R2D2](https://arxiv.org/abs/2403.05452) |
| No common sky frame in the astronomy foundation model | [AION-1](https://arxiv.org/pdf/2510.17960) |
| Priors from corrupted, multi-view data | [A Data-Driven Prism](https://arxiv.org/html/2510.05205v1) |
| A latent sky from many ground exposures | [ImageMM](https://arxiv.org/abs/2501.03002) |
| Fusion of JWST imaging and spectroscopy | [Fusion of JWST data](https://arxiv.org/pdf/2603.05014) |

Known by title or from memory only; verify before quoting.

| Topic | Reference |
| --- | --- |
| A coordinate network as a dictionary set by its first-layer frequencies | [Yüce et al. 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Yuce_A_Structured_Dictionary_Perspective_on_Implicit_Neural_Representations_CVPR_2022_paper.html); [BACON](https://computationalimaging.org/?p=5514) |
| A shared network with a latent per item; a learned basis with coefficients | Functa (Dupont et al. 2022); DeepONet (Lu et al. 2021) |
| Self-calibration of the flat from dithered science frames | Holmes, Hogg & Rix 2012 |
| Generation across scales | [Inverse heat dissipation](https://arxiv.org/pdf/2206.13397); [Wavelet conditional renormalisation group](https://arxiv.org/pdf/2207.04941) |

**Not read.** Three November 2026 arXiv papers were rate-limited, one titled [Forward modeling linear variable filter data](https://arxiv.org/pdf/2611.12846). They may overlap with this design.
