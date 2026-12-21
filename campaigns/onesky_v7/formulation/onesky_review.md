# Review of `onesky.md` against a target of 2 square degrees and 10 instruments

26 November 2026 · Claude, for Seb · local only (same rule as `onesky.md`: not for public repositories)

Read for this review: `onesky.md` (all of sections 1 to 12, appendix A by its headings and A.12), `onesky_v1.md`, `onesky_v3.md`, and
the formulation and the depth test of `onesky_v2.md`. Nothing was run. Each number is marked *measured* (with its source) or
*estimate* (mine, not checked).

## 0. Verdict

1. **The top of the formulation holds at the target.** A non-negative sky measure, one learned rule per exposure, a learned
   distribution of the data, the signal linear in the sky (equations G1 and G2). Nothing in it depends on the size of the field.
2. **Almost everything below it was written for one 20-arcsecond box**, and the document does not say at what scale each restriction
   stops being acceptable. Section 3 of this review lists fourteen of them. That is the mechanism of your complaint: restrictions
   enter as "pruned by the data on a small box", and the work then stays on the small box where they cannot be tested.
3. **Sky: yes, the sky of versions 1 and 3 is the more adequate one** (positive items, size as a coordinate, a shared linear
   dictionary of learned templates, an adaptive population on a tree). The latent decoder of section 2.11 should sit on top of it as
   a compression and a prior, not replace it.
4. **Instrument: section 2.10 is the right object** (everything that is not the sky, as one learned state on the light path). It
   has five gaps for the target (section 4 below), and nothing of it was ever fitted at a scale where it can show.
5. **Feasibility: memory yes, time no.** The sky table and ten instruments are small. The cost per pixel visit is 100 to 300 times
   too high and the fit does not converge; three levers, all already in the document and none built, close that gap.
6. **Deeper, more resolved: not shown, and the evidence so far is against both.**

## 1. The target, and what it costs

| Quantity | Value | Kind |
|---|---|---|
| Area | 2 square degrees = $2.6\times10^{7}$ arcsec² | — |
| Pixels of one coverage | $2.9\times10^{10}$ at 0.03 arcsec (JWST short wavelength); $9\times10^{8}$ at 0.17 arcsec (a ground camera) | arithmetic |
| Pixel values in all exposures of 10 instruments | $10^{11}$ to $10^{12}$ | *estimate*; I did not count exposures per instrument |
| Items, seeded blind at today's density (60,000 per box = 143 per arcsec²) | $3.7\times10^{9}$ items, $6\times10^{10}$ numbers | arithmetic from the code's default |
| Items, if the population follows the light | about $10^{8}$ ($3\times10^{6}$ sources × 30 items, plus a 1-arcsecond lattice for diffuse light): $1.4\times10^{9}$ numbers, 6 GB | *estimate*; the source density is from memory of the COSMOS-Web catalogue |
| Instrument | 10 networks of $10^{5}$ to $10^{6}$ weights, plus about 32 numbers per exposure: $10^{7}$ numbers | *estimate* |
| Cost today | 12 GPU-hours per box of 419 arcsec²: 85 GPU-years for 2 square degrees at that depth | *measured* cost × area |
| Cost per pixel visit today | 0.3 to 1 millisecond (5.4 s per step; 5 to 15 patches of 1,147 valid pixels per step) | derived from the fit logs; the factor 3 is whether a logged step is one batch or three |
| Cost per pixel visit, competing paper | 3 microseconds, instrument given, kernel nearly Gaussian | their paper, quoted in `onesky.md` section 6 |
| What makes it a plan | $10^{12}$ pixels × 3 passes × 3 microseconds = about 100 GPU-days | *estimate* |

So your guess is right for what must be stored and learned: the sky is a table that fits on one disk, and a finite number of
instruments is a finite, small set of networks. It is wrong, today, for time.

## 2. Your four questions

### 2.1 Do the representations scale with the amount and the diversity of data? Would a simple network be better?

**The sky.** The form is right; its capacity control does not exist.

- *What "scales properly" requires:* (i) capacity that grows where the data ask and nowhere else; (ii) locality, so that the sky
  splits into tiles and sums over exposures are computed where the exposures are; (iii) a cost per instrument that follows that
  instrument's pixels, not the finest structure any other instrument saw; (iv) a form that stays identifiable against a learned
  kernel.
- *Items meet (ii), (iii) and (iv) by construction.* They are local; a group of items smaller than a kernel acts as one merged item,
  so a coarse instrument need never read fine ones; and positivity with a continuous size is what stopped the sky and the kernel from
  trading flux (*measured* on real JWST exposures, 14 to 16 Nov: a grid sky with a free kernel put 2.3 to 3.4 times too much flux in
  the sky).
- *They do not meet (i) today.* The number of items is fixed and they are seeded blind. With more data the model cannot become
  more resolved or deeper; with more area it spends 143 items per arcsec² on empty sky. Growth and pruning (section 7.4) is designed
  and not built. **This is the first thing that fails at the target.**
- *The inductive bias on scale is right and is not used.* "Size is a coordinate" is in the equations. In the code every instrument
  reads extended items from one 0.04-arcsecond grid, and there is no merging by scale. The bias is written and not implemented
  where it pays.
- *One wrong bias:* one shape per item at every wavelength. Harmless for stars; for galaxies it holds only if a galaxy is many
  items with their own spectra. Across ten instruments from the ultraviolet to the mid-infrared it must be tested, not assumed.

**A simple network as the sky** (a function of position and wavelength, with or without a hash grid): no, for reasons of cost,
locality and identifiability. Not for reasons of fidelity: our one direct comparison is close (last row), so I do not claim a
network field represents the sky worse.

| Requirement | Network field | Items |
|---|---|---|
| Rendering through ten different kernels | the field must be sampled at the finest pitch for every instrument, then convolved: cost follows the sharpest instrument everywhere | closed form or tables per item; merged by scale |
| Capacity | set in advance (weights, table size); grows with area × resolution, not with content | one row per piece of light |
| Locality | shared weights: every tile moves every weight; no sums shipped between centres | exact |
| Positivity and compactness | soft at best; nothing stops flux trading with a free kernel | exact |
| Evidence here | on a synthetic image with no instrument (*measured*, 13 Nov, `onesky_v2.md`): error 1.13 on noisy data, against 0.84 to 0.86 and 0.43 to 0.48 for two item codes; a tie on noise-free data | kept on real data; the grid sky is the only alternative tried with a learned kernel |

**Where a network is the right tool:** (a) the instrument (below); (b) what items share: the spectral templates as continuous
functions of wavelength, later a prior on shapes; (c) an encoder that proposes items from pixels in one pass, which is the largest
single saving in passes over the data. (c) touches the self-supervised plan, which I have not linked to this work without your word.

**The instrument.** A finite set of instruments gives a finite set of networks, and more exposures constrain them better: this
scales in the right direction by construction. What must be true for "more accurate with more data and diversity" is that a
component opens when the data support it. That is the learned amplitude of section 2.10. In the code its prior has the weight of one
exposure's pixels (stated in 2.11 as too strong), so on the cluster it closed in both seeds; and a 20-arcsecond box spans a sixth
to a third of a NIRCam detector, so a field over the detector has little lever arm. The mechanism is the right one; it was never
given data that can move it.

### 2.2 Is it feasible computationally?

Storage and parameters: yes (section 1). Time: not as the fit is done today. Three changes, all in `onesky.md` and none built:

| Lever | Why the formulation allows it | What it removes |
|---|---|---|
| Train the instrument on a sample of the data (dense star fields, a few per cent of exposures), then hold it | with the instrument held, the signal is linear in the fluxes and the fit is convex | the fit of $10^{12}$ pixels becomes a few passes of a convex problem that stops by a criterion |
| Population follows the light; tree keyed by size and position; a coarse instrument reads merged items | "size is a coordinate" | a factor of about 40 in items; cost per instrument follows its pixels |
| A renderer whose cost per item-pixel pair is a few operations | compact items read from kernel tables at exact offsets (built); everything wider than a kernel core is nearly Gaussian and has a closed form | the oversampled transforms on image patches, which are most of the 0.3 to 1 millisecond |

The seed spread measured today (0.045 on held-out JWST for the control, 1 to 3 on held-out HST) is a symptom of the first row: Adam
on everything, stopped by a clock, does not reach the same point twice. A convex flux step would.

The open engineering risk is question 9 of section 12: the cheapest exact treatment of a structured, learned kernel. A kernel
network evaluated per detector cell, per wavelength node and per exposure is too expensive at the target. Proposed: the network
gives coefficients on a small set of kernel components per instrument, tabulated once with size as a coordinate; rendering then
interpolates tables and never calls the network per pixel. Not tested.

### 2.3 Are we going deeper, are we doing more resolved?

Not shown. What exists:

| Evidence | Says |
|---|---|
| Truth test, 17 Nov (`onesky_v2.md`, synthetic, instrument frozen at the truth): with the default zero-level rule the empty sky carries a positive offset that does not average down with more exposures; with the alternative rule the sky's error is 1.25 to 1.9 times the ideal coadd's | **not deeper**; and the alternative rule was reverted on real data (it biased long-wavelength fluxes by 8 to 17%) |
| HST sky predicting held-out JWST, 22 to 23 Nov: 4.9 against 1.65 at F150W | **not more resolved**: the HST-only sky "holds nothing usable below HST's resolution" |
| Compact sources come out about 0.10 arcsec wide in all six NIRCam filters | the sky is blurrier than the F090W data allow |
| Joint fit against JWST alone: +0.12 in both seeds | adding an instrument still costs |
| Held-out exposures predicted better than by the official mosaic below signal-to-noise 50 (by 0.08 to 0.12), and on the headline (1.22 to 1.34 against 1.64 on the cluster) | a better model of *new exposures* at sub-pixel offsets: necessary for both claims, sufficient for neither |

What the formulation gives in principle: information adds over exposures and instruments at each spatial frequency (equation 9), so
depth should add across bands when spectra are low-dimensional; dithers of an undersampled camera hold the scene up to the optical
cutoff; nothing is resampled. None of this is a result.

Two tests that would decide, neither run:

- **Depth.** Fit one quarter of the exposures. Score the faint items against the other three quarters, whose noise is independent:
  completeness and false items against signal-to-noise, beside a coadd of the same quarter with a standard detection.
- **Resolution.** Two fits on disjoint halves of the dithers of an undersampled filter. The coherence of the two skies against
  spatial frequency says how far real structure is recovered; coherence above the pixel's cutoff is resolution gained, and two
  half-mosaics give the reference curve. No sharper instrument is needed.

None of the experiments since 22 November was aimed at either question.

### 2.4 Is the sky of `onesky_v3.md` more adequate? Should the instrument be revised?

**Sky: yes.** Version 3 (and version 1 behind it):

$$
\nu=\sum_n a_n\,G(\boldsymbol\theta-\boldsymbol x_n;\Sigma_n)\sum_{k=1}^{K}w_{nk}\,T_k(\ln\lambda-\zeta_n),\qquad a_n,\,w_{nk},\,T_k\ge0 .
$$

| | Version 3 sky | Section 2.11 sky (latents through a non-linear decoder) |
|---|---|---|
| Signal as a function of an item's numbers | linear in $a_n w_{nk}$: the flux step is convex in all of them | linear in $a_n$ only |
| Adding an item where the residual asks | the optimality condition of a convex problem | no such condition |
| Sums over exposures shipped between tiles or centres | exact | amplitudes only |
| Rest frame | the shift $\zeta_n$ is in the form | not in the form |
| Numbers per item | 5 + 1 + $K$ | 5 + 1 + $d$ |
| Measured | 12 fixed bumps only; learned templates never run | latents with the state: −0.07 and −0.12 on held-out JWST (two seeds); level on the LMC; not resolved on HST |

The measured gain of the latents may be the gain of a low-rank spectrum, which a dictionary of 6 to 8 learned templates also has;
that comparison was not made. Keep from 2.11 one thing: templates that are continuous functions of wavelength (a small network of
$\ln\lambda$), so that any instrument reads them at its own wavelengths. Latents then become what section 2.8 first said: a
compression of $w_n$ and a prior for faint items, scored after the fit.

Also to take back from version 1, dropped on the way to `onesky.md`: one tree keyed by size and position (HEALPix order from the
size); lattice items for diffuse light beside free items for compact light; the population rule (add at the peak of the
back-projected residual in position, size and wavelength; remove at zero flux).

**Instrument: revise as "everything that is not the sky", at the target.** Keep the skeleton of section 2.10 (the order of the
light path, the state, the learned amplitudes). Section 4 below gives the five changes.

## 3. What in `onesky.md` is tied to the small box

| # | In the document or the code | Fails at the target because | Replace by |
|---|---|---|---|
| 1 | Geometry: header solution plus six numbers per exposure (equation 5) | distortion over a detector, differential refraction, per-exposure atmospheric distortion on the ground | a smooth map from sky to detector per exposure, evaluated at each item and linearised only across the item's own width |
| 2 | No pixel-area term. Version 1 had $\ln\lvert\det\partial\boldsymbol\theta/\partial\boldsymbol x\rvert$ in the amplitude; `onesky.md` lost it | pixel solid angle varies by per cent over a detector (2.4% *measured* on SPHEREx) and data are in surface brightness | the kernel lives in the detector frame; the pixel's solid angle comes from the model's own geometry |
| 3 | Throughput: published curve × smooth correction × one gain per exposure | bandpass shifts over the field, illumination errors, atmosphere with a colour term | a field of detector position, wavelength and time, read from the state |
| 4 | Kernel the same over a detector, across a band and in time | seeing varies per exposure and over the field; wide bands are chromatic | read from the state; rendered through tabulated components (2.2) |
| 5 | Background: six smooth terms per exposure per box, added after the optics | on the ground the foreground is orders of magnitude brighter than faint sources (from memory, not a number of ours), with fringes and scattered light | a foreground through the throughput, low-rank in (detector pattern × exposure) |
| 6 | Zero level: per filter, tied to each exposure's data median | biased where there is no blank sky; it is why the fit does not get deeper (2.3) | "light fixed on the sphere is sky"; the largest scale kept is the largest dither; stated as a limit |
| 7 | Flux scale: mean log-throughput of the reference instrument over *this box's* training exposures | a convention per box does not join across tiles | one reference system for the field; relative calibration from overlaps; catalogue rows as measurements (2.9) |
| 8 | Frame: training translations have zero mean, per box | same | Gaia rows as position measurements; this also fixes the common warp |
| 9 | One tangent plane; tiles "designed" | — | HEALPix tiles with a halo; a tree keyed by size |
| 10 | Fixed number of items, seeded blind | section 2.1 | adaptive population |
| 11 | Extended items rasterised on one 0.04-arcsecond grid for every instrument | cost follows the sharpest instrument everywhere | reading scales |
| 12 | Adam on everything, stopped by a clock | no convergence; results move with the seed | flux step with the instrument held |
| 13 | Noise: the pipeline's error rescaled | data-based variance biases fluxes (your rule); ten pipelines, ten conventions | variance from the model's signal, a learned tail; detector non-linearity as a map after the signal |
| 14 | The score: $\chi^2/N$ at signal-to-noise 5 and above, one box, one seed | 2.7% of the pixels carry 54 to 60% of it on HST (*measured* today) | scores by angular scale and by class; the depth and resolution tests of 2.3 |

Rows 1 to 8 are what you listed on 23 November. Section 2.7 of `onesky.md` names most of them as restrictions with a way out; what
it lacks is the scale at which each expires, and the order of work (section 11) puts tiles, reading scales and the flux step after
everything else. Since 22 November the work done is: an exact renderer for compact items, a kernel start from the official images,
the cross-instrument test, latent spectra, noise from the model's signal, a state on a box. The four items that decide scale (rows 9 to 12) were not started.

## 4. The formulation at the target

**Sky.** Section 2.4 above: positive items with a shared linear dictionary of learned templates, on a tree, with an adaptive
population. Static first.

**Instrument: everything that is not the sky.** For a channel $c$ (a pixel) of exposure $e$, with environment
$\phi_c=(\text{camera},\ \text{detector},\ \text{readout unit},\ \boldsymbol p_c,\ t_e,\ \text{metadata of } e)$ and one learned
vector $\boldsymbol\epsilon_e$ per exposure:

$$
\Lambda_e(c)=\frac{G(\phi_c)}{\omega_e(c)}\int d\ln\lambda\;A(\phi_c,\lambda)\Big[\sum_n a_n S_n(\lambda)\;
K\big(\boldsymbol p_c-D_e(\boldsymbol x_n,\lambda);\ J_{e,n}\Sigma_nJ_{e,n}^{\mathsf T};\ \boldsymbol h\big)+F(\phi_c,\lambda)\Big]+B(\phi_c),
\qquad d_e(c)\sim q\big(\cdot\mid\Lambda_e(c),\phi_c\big),
$$

with every learned factor read from one state $\boldsymbol h=\boldsymbol h(\phi_c,\lambda,\boldsymbol\epsilon_e)$.

| Symbol | What it is | Change from section 2.10 |
|---|---|---|
| $D_e$ | the map from the sky to the detector: the header solution with its distortion as the start, plus a learned displacement field. $J_{e,n}$ is its local Jacobian at the item | **not affine.** A rigid pose is only its lowest mode. Linearised across one item's width, nowhere else |
| $\omega_e(c)=\lvert\det J\rvert^{-1}$ | the pixel's solid angle, from the model's own geometry | **new.** Needed for data in surface-brightness units; pixel size then varies over the field with no extra parameter |
| $K$ | the kernel in the detector frame with the item's size as a coordinate, unit sum over pixels | components tabulated per instrument, coefficients from the state |
| $A$, $G$ | throughput per wavelength; gain per pixel | unchanged in form; both vary over the detector and in time |
| $F$, $B$ | foreground through the optics; additive detector terms | $F$ must exist from the start for ground data |
| $q$ | distribution of the datum: variance from $\Lambda$, a learned tail, the detector's non-linearity | non-linearity and unknown mis-specification live here, so $\Lambda$ stays linear in the sky |
| $\boldsymbol\epsilon_e$ | what this exposure is, in about 32 learned numbers | **new.** Section 2.10 has the exposure only as a label on scalars; seeing, focus and atmosphere are fields that differ per exposure |
| metadata | airmass, parallactic angle, temperatures, Sun and Moon angles | **new as inputs.** Version 1 had them; physics as input, not as constraint |

The five changes, in one line each: (1) geometry is a smooth learned map, not affine; (2) pixel solid angle from that map;
(3) a learned vector per exposure feeding every factor; (4) metadata as inputs; (5) conventions that hold over the whole field
(rows 6 to 8 of section 3), with catalogue rows as measurements where the pixels cannot decide.

**What makes it learn more as data grow.** Three mechanisms, one per part: items are added where the residual asks (sky);
templates are added while the held-out score improves (spectra); a component of the state opens when its learned amplitude leaves
zero, with a prior weighted by the number of exposures that constrain it (instrument). Unknown mis-specification shows as structure
in held-out residuals stacked on detector coordinates, signal or time; that structure is the signal to open a component.

**Approximations this formulation still makes**, each with the scale where it breaks: the geometry is linear across one item
(breaks for items as large as the distortion scale: arcminutes); the sky is static; one shape per item at every wavelength; the
foreground is smooth in wavelength within a band; pixels are independent given the signal.

## 5. What I would stop, and what would come first

**Stop:** 12-hour fits of single 20-arcsecond boxes; scans of the number of latents; reading state amplitudes from a box.

**First, in this order**, each on a test bed that can show it (at least one full detector footprint, three instruments, one of them
on the ground; that needs COSMOS exposures, which are not downloaded):

1. The cost: flux step with the instrument held; a renderer at 10 microseconds per pixel visit or better. Gate: the same sky from
   two seeds.
2. The population and the tree: items follow the light; a coarse instrument reads merged items. Gate: cost per instrument
   proportional to its pixels; cost per area flat.
3. The instrument of section 4 at detector scale. Gate: held-out exposures at other detector positions, epochs and seeing.
4. The depth and resolution tests of section 2.3, as the two headline numbers of the project.

**Rule for the document:** every restriction carries the scale (area, number of instruments) at which it must be dropped, and no
result is recorded from a test bed that cannot exercise the restriction it is about.

## 6. Points on which I am least sure

- Whether one shape per item at every wavelength survives ten instruments. If not, items local in wavelength (version 1) are the
  way back, at the price of positions no longer pinned across filters.
- Whether tabulated kernel components can hold a diffraction-limited kernel and a seeing-limited one in the same machinery.
- Whether the separation of foreground from sky on the ground leaves anything of the low-surface-brightness sky. It is set by the
  dither pattern, not by the model.
- The estimates of section 1: the pixel count of ten instruments and the number of items per source.
