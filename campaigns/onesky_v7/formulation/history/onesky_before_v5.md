# One sky: a single learned model of the sky and of the instruments that observe it

Sébastien Fabbro, with Claude · started 22 November 2026 · working document, not for publication or public repositories

**Purpose of this document.** It is the standalone reference for the "one sky" work: why we do it, what the model is, which approximations
it makes, why each formulation was chosen over its alternatives, which data it is built on, and how it will be judged. It is written to be
read cold, by a person or by another model, for checking and for brainstorming. Past experiments are in Appendix A and are cited from the main
text by section. Section 12 lists the questions on which criticism is most wanted.

**How to read the claims.** Every statement is one of three kinds, and the text says which:

- *measured*: a number we obtained, with the date and the data it came from;
- *designed*: a formulation we have written down and argued for, not yet run;
- *expected*: a consequence we believe follows, not yet tested.

Nothing in this document has been peer reviewed. Where a statement rests on memory of the literature it is marked.

**Formulation in force (26 November 2026).** Section 2 was replaced on 26 November by a formulation written for 2 square degrees and 10
instruments (rows read through one shared decoder, one response per instrument read from one state, closed-form overlaps, inference in
a few passes). It is *designed* and nothing of it has been run. The formulation of 22 to 24 November, which every fit in this document
used, is appendix E. Sections 3 to 7 describe the code and the earlier formulation; each says so at its head. The order of work under
the new formulation is at the head of section 11. The document as it stood before the change is `onesky_before_v4.md`.

---

## 1. Motivation

### 1.1 What is lost today

A survey pipeline turns exposures into products one instrument and one band at a time: calibrate, register to a catalogue, resample onto a
common grid, combine, detect, measure. Each step throws something away or freezes a choice.

- **Resampling** convolves the data with an interpolation kernel, correlates the noise and mixes pixels of different quality.
- **A coadd** has one effective point-spread function per band, which is an average over exposures that no single exposure had. Light is
  combined before anything is known about what it is.
- **Each band and each instrument has its own image.** Agreement between them is checked afterwards, through catalogues that were built
  independently at different resolutions and need not contain the same sources.
- **Calibration is done before the sky is known**, from separate calibration data, and is then held fixed. Errors in it (a background, a
  flat field, a point-spread function) become structure on the sky.
- **Spectra and images are processed separately**, although a spectrograph and an imager look at the same light.

The information lost is not negligible. Dithered, undersampled exposures contain spatial frequencies that a coadd on the detector pitch cannot
hold. Exposures taken through different point-spread functions constrain different spatial frequencies of the same scene. A filter and a
spectrum constrain the same spectral energy distribution at different resolutions.

### 1.2 The idea

There is one sky. Every exposure of every instrument is a different, known kind of measurement of it. So write down one function for the
sky, continuous in position and wavelength and free of any instrument's sampling, and one rule per exposure that says how that exposure
turns the sky into data. Fit both to the raw-as-possible pixels of everything at once.

$$
\text{data}_e \;=\; \mathcal R_e\big[\,\text{sky}\,\big] + \text{noise}_e ,\qquad e = 1\dots E \ \text{(all exposures, all instruments)} .
$$

Nothing is resampled, nothing is coadded, no catalogue is needed, and no instrument is privileged except where a convention must be declared
(section 4).

### 1.3 What we expect from it

1. **One formulation for all instruments.** An imager, a spectrograph and a photon-counting detector differ only in the rule
   $\mathcal R_e$. Adding an instrument adds exposures, not a new pipeline.
2. **The sky separated from the instruments.** Sky structure is fixed on the celestial sphere; instrument structure is fixed on the
   detector or changes from exposure to exposure. Dithers, rolls, epochs and different telescopes move one against the other, so the data
   themselves can tell them apart. This is the diversity argument, and it is why the instrument is *learned* here and not taken from
   calibration products.
3. **Higher resolution than any single input.** Many views of one scene, at sub-pixel offsets and through different point-spread functions
   and bandpasses, sample the scene more finely than any one of them. Section 5 states exactly how far this can go and where an assumption
   takes over.
4. **A representation that scales and compresses.** If the sky is a list of items with shared spectral building blocks, its size follows
   the information in the sky, not the number of pixels that looked at it. In the rest frame the building blocks are shared by sources at
   every redshift. Over a large area and a wide wavelength range, that compressed description is where regularities, and departures from
   them, would be searched.
5. **Honest uncertainty.** Held-out exposures are predictions that can be scored. Calibrated intervals are derived from those scores after
   the fit (section 8); they are a layer on top of the model, not a constraint on its form.

### 1.4 Standing rules

These are Seb's rules for the model and they decide several choices below.

- Learned and data-driven. Physics enters as an input or as a starting value, never as a constraint.
- Degeneracies are broken by the diversity of the data and by held-out tests, and otherwise by one declared convention each.
- Every approximation and shortcut is stated.
- Baselines are published methods, run under the same protocol.
- Priority, 22 November: the best sky model that scales comes first; calibrated uncertainty is added afterwards.

### 1.5 Neighbouring work

| Work | What it does | What it does not do |
|---|---|---|
| The Tractor (Lang et al. 2016), The Farmer (Weaver et al. 2023) | Parametric sources rendered through each image's own point-spread function | Sources are a catalogue with fixed profile families; the instrument is given |
| scarlet (Melchior et al. 2018); scarlet2 (Melchior et al. 2026, from memory) | Morphology times spectrum per source, several bands and resolutions | Per-source models on a detected catalogue; the instrument is given |
| Jolideco (Donath et al. 2024); Joseph et al. 2021 | Joint deconvolution of images with different point-spread functions | Grid sky; the instrument is given; small fields |
| Hyperspectral fusion (Guilloteau et al. 2020; Marquis et al. 2026) | Imaging plus an integral-field cube into one spatio-spectral cube | Needs a cube covering the whole field; arcsecond fields |
| Hutton et al. 2022 (from memory) | A neural field with joint registration, on simulated images | Simulated; no instrument learning |
| **Spectro-Spatial Survey Fusion** (Vassilakis, Cranmer & Belokurov, arXiv:2611.21798, 16 Nov 2026) | A continuous spectral surface-brightness field as adaptive Gaussians with spectra from a shared learned dictionary, fitted to 400 SDSS exposures and 800 fibre spectra over 84 arcmin, rendered in closed form through a Gaussian-mixture point-spread function; predicts HSC and DESI without refitting | Point-spread function, astrometry, background and calibration are taken from the survey and held (a wrong background became sky structure in their fit); no resolution gain is claimed (structure below the seeing "requires independent validation"); no uncertainty; one ground survey at 1.4 arcsec |
| **GalaxyGS** (Wu et al., arXiv:2611.24723, 18 Nov 2026) | 3-D Gaussian fields for stellar emission, dust attenuation and dust emission, fitted to 11 to 14 simulated views of a galaxy in up to 50 bands | Simulated galaxies only (Auriga, TNG50); no instrument, no noise model; needs several viewpoints, which the real sky does not offer |
| Saydjari et al. (arXiv:2611.12846, 9 Nov 2026), forward model of SPHEREx linear-variable-filter data | Each sky pixel (HEALPix, about 6 arcsec) gets a linear fit of six fixed spectral vectors (two PAH, three continuum, one recombination line) to every SPHEREx sample that falls on it; all-sky line maps at 8.5 arcsec without the striping of band-averaged maps; code public (read from the abstract and a summary of the text, 22 Nov; not studied in full) | No sources (stars are masked and filled in); the point-spread function is ignored at pixel level; the instrument and the zodiacal light are taken as given; one instrument; fixed spectral basis; static sky |

The second-to-last row is the closest competitor and it has published the framing "one continuous field through each instrument's operator"
together with spectra in the fit and a large area. What remains ours, and what this work must demonstrate on real data: the instruments
learned together with the sky; resolution gained and verified by an independent sharper instrument; space data with undersampled, structured
point-spread functions; several instruments in one fit; calibrated uncertainty. Section 10 says how the two competing representations are run
under our protocol.

---

## 2. The model

**Status, 26 November 2026.** This section is the formulation in force. It is *designed*: nothing in it has been run. It replaces the
formulation of 22 to 24 November, which is kept unchanged as appendix E because every fit of appendix A used it, in the restricted form of
appendix E.11. It was written after Seb's criticism of 26 November: the earlier work kept restrictions that hold only on a 20-arcsecond
box of one or two instruments, and tested them where they could not fail. The target here is 2 square degrees seen by 10 instruments, and
one HEALPix cell of order 5 (3.4 square degrees) of SPHEREx with its catalogues. Equations of this section are tagged (F1) to (F10);
(G1) and (G2) are kept from the earlier text. The proposal as first written and the exchange that corrected it are in `onesky_v4.md`;
the review that led to it is `onesky_review.md`.

### 2.0 What is exact, and the four learned objects

Three statements are exact for incoherent light and hold for every instrument in scope.

1. **The sky is a non-negative measure** $\nu$ over photon space $\omega=(\boldsymbol\theta,\ln\lambda,t)$: direction, wavelength and
   time. (Polarisation adds a fourth coordinate; out of scope.)
2. **Optics and atmosphere are linear in intensity.** Each photon at $\omega$ lands in channel $c$ of exposure $e$ with a probability
   $P_e(c\mid\omega)$, independently of the others. The photo-electrons generated in the channels of an exposure are then Poisson with
   rate

    $$
    \Lambda_e(c) \;=\; \int P_e(c\mid\omega)\,\big[\nu+\nu^{\mathrm{fg}}_e\big](d\omega) \;+\; \delta_e(c), \tag{G1}
    $$

   where $\nu^{\mathrm{fg}}_e$ is light that is not fixed on the sphere and $\delta_e$ is charge that never was light. This is the only
   place the sky enters, and it enters **linearly**.
3. **The recorded numbers are a random function of those counts**, through the detector and its electronics. The model of an exposure is
   a probability distribution of its data,

    $$
    p\big(d_e\mid\nu,\text{instrument}\big)\;\equiv\; q_e\big(d_e\mid\Lambda_e\big). \tag{G2}
    $$

"Noise" is therefore not a term added to a prediction: it is $q_e$. And because (G1) is linear, a sky splits into tiles, sums over
exposures are computed where the exposures are, and with the instrument held the fit of the fluxes is convex.

**Four learned objects, one loss.**

| Object | What it is | Size at the target (*estimates*) |
|---|---|---|
| The sky | A table of **rows** (also called items). A row is a pose (position, motion, scale, orientation, elongation), a rest-frame brightness, a stretch in wavelength and a short latent vector. One decoder shared by the whole sky turns the latents into a few positive Gaussian **parts** at each rest wavelength. Rows exist at every scale, and a coarse row also gives the expected population of finer rows | $10^{7}$ to $10^{8}$ rows of about 25 numbers |
| The instrument | Everything that is not the sky. Per instrument, one learned **response**: what one unit of light from a direction and wavelength gives in each pixel. It is read from one state over the detector, the focal plane, the field angle, wavelength, time and a learned vector per exposure. Its total is the throughput, its centre the geometry, its shape the kernel | 10 networks; about 32 numbers per exposure |
| The detector | The distribution of a recorded number given the expected signal: variance from the model, a learned tail, a learned non-linear map | a small network per instrument |
| The update | One network, shared by the whole sky, that reads the residual of a tile pushed back onto each row and returns a better row. It replaces thousands of optimiser steps by a few passes | one network |

**One loss:** the log-density of exposures that were not used to infer the sky (F10). It trains all four objects and it is the score.

**One calculus.** Sky parts and response components are Gaussians, so one datum is a sum of closed-form overlaps (F8). There is no sky
grid, no resampling, no affine transform and no transform on image patches.

**What is bold, and may be wrong:** (i) the response as a signed sum of Gaussians, which failed once in its positive form; (ii) a shared
decoder for rows, which lost its one small test; (iii) the update network, which has never been tried here; (iv) the population of
rows across scales, which is two paragraphs of design. Section 2.10 gives the evidence for and against each, and section 11 the first
test of each with its fallback.

### 2.1 Requirements, from the target

Two square degrees ($2.6\times10^{7}$ arcsec²), ten instruments from the ultraviolet to the mid-infrared, pixels from 0.03 to 6 arcsec,
on the ground and in space, $10^{11}$ to $10^{12}$ pixel values (*estimate*).

1. No restriction that holds only on a small field. Geometry is not affine. Throughput, kernel and pixel size vary over the detector,
   with wavelength and from exposure to exposure. Detectors are non-linear. Some of the instrument is unknown.
2. Cost per instrument proportional to its own pixels; cost per area flat; the sky splits into tiles.
3. Learnable: more accurate with more data and with more diverse data, without a change of form.
4. Differentiable end to end.
5. Physics is an input or a start (header geometry, published curves, official point-source images, metadata, a cosmology), never a
   constraint. Exact physical modelling is not the aim; an efficient model that predicts held-out data is.
6. The expected signal is linear in the sky's fluxes. Everything non-linear belongs to the detector.
7. Before any experiment: state what it says about the target, and check that the test bed can show the effect in question.

### 2.2 The sky: rows read through one shared decoder

Version 2 wrote the sky as rows read by one shared network, with scale factored out, and met two difficulties: rendering that network
through a kernel, and a first test it lost. The change here: **the shared decoder does not output a function to be sampled; it
outputs Gaussians.**

$$
\nu(\boldsymbol\theta,\ln\lambda,t)=\sum_n a_n\sum_{m=1}^{M}\pi_m(\boldsymbol z_n,u)\;
\mathcal N\big(\boldsymbol\theta;\ \boldsymbol x_n(t)+L_n\boldsymbol o_m(\boldsymbol z_n,u),\ L_nC_m(\boldsymbol z_n,u)L_n^{\top}\big),
\qquad u=\ln\lambda-\ln\kappa_n , \tag{F1}
$$

with $a_n\ge0$, $\pi_m\ge0$ and $\sum_m\int\pi_m\,du=1$.

| Symbol | Meaning |
|---|---|
| $\boldsymbol x_n(t)$ | the row's position on the sphere, with its motion (F4) |
| $L_n=s_n\,\mathsf R(\vartheta_n)\,\mathrm{diag}(1,b^{\rm el}_n)$ | scale, orientation, elongation. Continuous, fitted |
| $\kappa_n$ | the stretch: $1+z$ for a redshifted source; starts at 1 |
| $u$ | rest wavelength, in logarithm |
| $a_n=b_n\,s_n^{2}\,\kappa_n^{-3}$ | the flux. The row stores the rest-frame surface brightness $b_n$ (F3) |
| $\boldsymbol z_n\in\mathbb R^{d}$ | the latents; $d$ of order 8 to 16 |
| $\pi_m,\boldsymbol o_m,C_m$ | weights, offsets and shapes of the $M$ parts at rest wavelength $u$, in the row's own frame: outputs of **one decoder shared by the whole sky**, tabulated once per row on about 200 nodes in $u$ and interpolated |

- **Shape and spectrum are not factored.** A part may move, grow or fade with rest wavelength. The calculus needs only that, at each
  wavelength, a row is a sum of Gaussians in position; the wavelength integral is a sum over nodes anyway (F8).
- **One latent drives shape and spectrum together.** That is what lets a spectrum predict a shape and a shape predict a spectrum,
  which is the use of SPHEREx next to sharp imaging (section 2.12).
- **Scale is factored out of the network** (version 2's point). The decoder sees a row in units of its own size, orientation and
  stretch. The same weights serve a 10-milliarcsecond core and a degree of cirrus, at any angle and any redshift.
- **A plain Gaussian row is the special case** $M=1$, $\boldsymbol o=0$, $C=I$ with a free spectrum. Such free rows stay in the table
  for whatever the learned family does not hold, so the learned family can cost rows, never accuracy.
- **Positive, and linear in $a_n$.** Nothing in (F1) can be negative; with everything else held, the fit of the fluxes is convex.
- **A row is not a source.** It is whatever coherent piece of light one row describes well: a star, a clump, a galaxy, a patch of
  cirrus. There is no detection step and no catalogue.
- **Stored on a tree.** The key of a row is the HEALPix order given by its size and the cell given by its position. A position is a
  cell and an offset in that cell's own tangent frame; no tangent plane is shared by a field. From 10 milliarcseconds to the
  1.8-degree cell of order 5 is 20 orders. Tiles are cells of low order with a halo of one response reach.

**First restriction, with its expiry.** The cheapest member of (F1) holds offsets and shapes constant in $u$ and writes each part's
spectrum on $K$ shared templates:

$$
\boldsymbol o_m,\ C_m\ \text{independent of }u,\qquad
\pi_m(\boldsymbol z,u)=\pi_m(\boldsymbol z)\sum_{k=1}^{K}w_{mk}(\boldsymbol z)\,T_k(u),\qquad w_{mk}\ge0,\ T_k\ge0 . \tag{F2}
$$

Then the decoder is evaluated once per row and the signal is also linear in the spectral weights of free rows. A row is still a sum
of $M$ products, so colour gradients are held by a few parts. It expires where a velocity field moves a line across a row: at resolving
power 40 to 130 one element is 2,500 to 7,300 km/s wide and it cannot show; at 1,000 and above (NIRSpec, grisms, fibre spectra) it
does. Below that, (F2) is not wrong, only wasteful in parts.

**The rest frame: one number acts on four things.** For a source that emits $n$ photons per unit time and unit $\ln\lambda$, of size $r$, at
transverse distance $d(\kappa)$:

$$
\lambda_{\rm obs}=\kappa\,\lambda_{\rm rest},\qquad
\Delta t_{\rm obs}=\kappa\,\Delta t_{\rm rest},\qquad
s=\frac{\kappa\,r}{d(\kappa)},\qquad
a=\frac{n}{4\pi\,\kappa\,d(\kappa)^{2}}
\quad\Longrightarrow\quad
\frac{a}{s^{2}}=\frac{n}{4\pi r^{2}}\;\kappa^{-3}. \tag{F3}
$$

- **The distance cancels.** Surface brightness falls as a power of $\kappa$ whatever the cosmology (it needs only an expanding metric
  and conserved photons). **The power depends on what is counted** (*corrected 26 Nov after the outside review, section 2.14: the first
  version of this paragraph had 4 throughout*). For energy per unit $\ln\lambda$ it is 4, the textbook $(1+z)^4$. For **photons** per
  unit $\ln\lambda$, which is what the sky of (G1) is, and for brightness per unit frequency (MJy/sr, the unit of our files), it is
  **3**: a photon loses energy but is still one photon.
- **The stretch of the projected profile is one factor,** the same in every direction. The scale $s_n$ takes it exactly; the profile
  in the row's own units does not change.
- **The row stores $(b_n,s_n,\kappa_n)$** with $b_n=a_n\kappa_n^{3}/s_n^{2}$. This is a one-to-one change of variables: every sky that
  could be rendered still can, so it is not a constraint. It changes what the shared networks read: a brightness that means the same
  thing at every redshift, so the latents do not have to encode distance.
- **Reading $s_n$ as a physical size** needs the one function $d(\kappa)$, given by a cosmology as an input. The pixels cannot tell it.
  It is a labelling, used by the population (F5) and to read the latents.
- **What the rest frame does not undo.** Dimming puts the outer profile under the noise (a given brightness is 27 times fainter at
  redshift 2 and 343 times at redshift 6, in photons): there the model predicts and does not measure. An inclined disc is not a stretched
  face-on disc and a lensed arc is not a stretched source: the pose takes out what is affine (weak shear sits in it) and the rest stays
  in the latents. A deflection shared by all rows behind one lens would be the counterpart of redshift in position; not planned.

**Motion is part of the pose from the start.**

$$
\boldsymbol x_n(t)=\boldsymbol x_n+\boldsymbol\mu_n\,(t-t_0)+\varpi_n\,\boldsymbol\Pi(t) , \tag{F4}
$$

with $\boldsymbol\Pi(t)$ the parallax factor, known from the observer's position: three more numbers, zero at the start, with Gaia rows as
measurements. HST and JWST imaging of COSMOS are about 20 years apart (*from memory*): a star at 10 milliarcseconds per year moves
0.2 arcsec, seven short-wavelength NIRCam pixels.

**Rows at every scale, and their population.** Rows of (F1) alone are independent, so they can store the arrangement of galaxies in
position and redshift but not model it. One kind of row is therefore used at every scale. A row at a coarse order, with its own
stretch and latents, is a piece of the sky in position, scale and redshift. The shared decoder gives it two outputs: its own light, as
in (F1), and the expected number of finer rows per unit of position, stretch and latent,

$$
\bar\mu(\boldsymbol\theta,\ln\kappa,\boldsymbol z)=\sum_{p}\mathcal N\big(\boldsymbol\theta;\boldsymbol x_p,\Sigma_p\big)\;
\chi\big(\ln\kappa-\ln\kappa_p,\ \boldsymbol z;\ \boldsymbol z_p\big)\ \ge0 . \tag{F5}
$$

It does three jobs. It is the prior the update network gives to a faint row (galaxies cluster). Its part below the threshold at
which a row is born is the unresolved light, rendered through (F1) with the factor $\kappa^{-3}$: the density along redshift of appendix
E.9, equation (R1). And its coarse rows, over position and redshift, are the map of the large-scale structure. This is version 2's
predictor across scales, moved inside the sky. Redshift rows of a catalogue are its direct measurements. *Designed no further than
this.* The signal in brightness is far below the zodiacal light and flat-field errors.

**Why not a network of position and wavelength as the sky.** It would have to be sampled at the finest pitch for every instrument;
its weights are shared by every tile; nothing in it is positive or compact. On the one test we have (13 Nov, one synthetic sky, no
instrument) a hash-grid field tied with Gaussian items on fidelity; the case against it is cost, locality and identifiability, not
fidelity. Equation (F1) is a network too, with the structure put where the sky has it: a set of posed pieces, and a shared
description of what a piece can look like.

### 2.3 The instrument: one response, read from one state, in the frame of each cause

**The rule that separates sky from instrument.** The sky is a function of direction on the celestial sphere (and of time for what moves
or varies), and of nothing else. The instrument is a function of everything *except* direction on the celestial sphere. If the response
could read celestial coordinates it could absorb the sky. Foregrounds are the third class: each in the frame of its cause.

**The chain from the sky to a pixel.** Known steps are exact; learned steps are displacements that start at zero.

| Step | Frame reached | Exact or learned | Numbers |
|---|---|---|---|
| 0 | celestial unit vector at a reference epoch | exact | none |
| 1 | apparent direction at the exposure's time: motion (F4), parallax, aberration | exact (aberration changes the scale of a 1-degree field by up to 0.36 arcsec) | none |
| 2 | telescope frame: field angle from the optical axis | exact rotation on the sphere | 3 per exposure, from the header |
| 3 | focal plane | learned map of field angle, wavelength and the exposure's vector (focus, flexure, temperature); on the ground it includes refraction, which reads the horizon frame and wavelength (about 2 arcsec across 1 degree at 45 degrees from the zenith) | one map per instrument |
| 4 | detector: chip, column, row | placement of each chip (shift, rotation, tilt), slow in time; then pixel-level terms | a few per chip |

The map $D_e(\boldsymbol\theta,\lambda)$ from the sky to the detector is the composition of steps 1 to 4. It is not affine, and it may
depend on wavelength (refraction, dispersion). The header solution with its distortion is its start.

**The response** of pixel $c$ of exposure $e$ to a unit of light from direction $\boldsymbol\theta$ at wavelength $\lambda$:

$$
P_e(c\mid\boldsymbol\theta,\lambda)=\sum_{j=1}^{J}w_j(\boldsymbol h)\;
\mathcal N\big(D_e(\boldsymbol\theta,\lambda)-\boldsymbol p_c-\boldsymbol\delta_j;\ S_j\big),
\qquad \boldsymbol h=H_i\big(\phi_c,\lambda,\boldsymbol\epsilon_e\big). \tag{F6}
$$

| Symbol | Meaning |
|---|---|
| $\boldsymbol p_c$ | the pixel's position on the detector |
| $(\boldsymbol\delta_j,S_j)$ | a fixed pyramid of offsets and sizes in pixel units, per instrument: small stencils at each size, from a fraction of a pixel to the field |
| $w_j$ | weights of the pyramid, **signed**, read from the state. They are the response; the quadrature weights in wavelength are inside them |
| $\phi_c$ | the pixel in **every frame of the chain**: chip, readout unit, column and row, focal-plane position, field angle, rotator angle, altitude and parallactic angle, time, and the exposure's metadata (airmass, temperatures, Sun and Moon angles). Never celestial coordinates |
| $\boldsymbol\epsilon_e$ | a learned vector per exposure, about 32 numbers: what this exposure is (seeing, focus, atmosphere) |
| $H_i$ | the state network of instrument $i$: feature grids, each attached to one frame (a per-pixel table on the detector, a coarse grid on the focal plane times wavelength, a coarse grid on field angle), plus a small network. Each grid has a learned amplitude that starts at zero |

**Throughput, geometry and kernel are the moments of this one object**, not three modelling choices:

$$
\underbrace{\textstyle\sum_j w_j}_{\text{total}}=\text{throughput}\times\text{gain}\ \Big(\times\frac{1}{\text{pixel solid angle}}\ \text{for surface-brightness data}\Big),\qquad
\underbrace{\text{centre}}_{\text{first moment}}=\text{geometry},\qquad
\underbrace{\text{the rest}}_{\text{normalised, centred}}=\text{kernel}.
$$

Any response has a unique total, centre and centred shape, so writing it in these three parts loses nothing. All three vary with
everything in $\phi_c$, $\lambda$ and $\boldsymbol\epsilon_e$. Pixel size that varies over the field needs no parameter: it is the
Jacobian of steps 3 and 4.

**Where the throughput lives: not in one frame.** It is a product of causes, each fixed in its own frame.

| Cause | Its frame |
|---|---|
| Pixel sensitivity, quantum efficiency against wavelength | detector (chip, column, row) |
| Filter: the bandpass moves with position and angle of incidence; for SPHEREx the filter *is* the detector position | focal plane, jointly with wavelength |
| Vignetting, mirrors, optics | field angle (telescope frame) |
| Atmosphere, clouds | horizon frame and time, per exposure |
| Zodiacal light | direction from the Sun and time (a foreground, not throughput) |
| Extinction in the Galaxy | celestial: it is sky, not instrument |

Which frame an effect belongs to is decided by the diversity of the data: dithers separate detector from sky, rotations separate
detector from optics, airmass separates the atmosphere. Without that diversity two frames predict the same data and the choice does
not matter.

**Flat fields and stellar photometry agree by construction.** The response is indexed by the receiving pixel. Its sum over pixels for a
star is what photometry measures; its integral over the sky for one pixel is what a flat field measures. They differ by the pixel's
solid angle, which the chain gives (2.4% at stake on SPHEREx, *measured*).

**Additive terms.** A foreground $f(\phi_c,\lambda,\boldsymbol\epsilon_e)\ge0$ (light not fixed on the sphere: zodiacal light in the Sun's
frame, airglow and scattered moonlight in the horizon frame, stray light in the telescope frame) passes through the same total as the
sky, which ties the flat field to the background. A detector term $B(\phi_c,\boldsymbol\epsilon_e)$ (offsets, dark, read-ordered
patterns) is added after. Both are heads of the same state.

**The detector: where non-linearity and the unknown live.**

$$
d_e(c)\sim q\big(\,\cdot\mid \mathcal D_i[\Lambda_e](c),\ \boldsymbol\psi(\phi_c)\big),\qquad
\mathcal D_i[\Lambda]=\Lambda+\tau_{\mathcal D}\,\rho_i\big(\Lambda\ \text{in a small neighbourhood},\ \phi_c\big). \tag{F7}
$$

$\mathcal D_i$ is a learned local map of the *model's* signal (count-rate non-linearity, saturation, charge spreading with signal,
trails along the readout), with unit slope at low signal and an amplitude that starts at zero. $q$ has its variance from the model's
signal (blank level plus photon term; never from the datum), and a learned tail for what no term explains. Because $\mathcal D$ and
$q$ read the model and the detector coordinates, not the data, they cannot fit noise. The order in which $q$ is opened is the ladder
of appendix E.5.

**Calibration frames are exposures of trivial scenes** (version 2): a dark is the scene zero, a flat a free smooth field. They pass
through the same response and detector and constrain the gain, $B$ and $\mathcal D$ with no sky. Inputs as raw as each archive allows.

**One network family for all instruments,** with the instrument as an input, is the bold reading; ten separate networks of one
architecture is the safe one. Sharing is a test, not an assumption.

### 2.4 One datum, in closed form

Across one part the map $D_e$ is replaced by its tangent, with Jacobian $J$ at the part's centre $\boldsymbol\mu_{nm}$; nowhere else is
the geometry linearised. With $\Sigma_{nm}=L_nC_mL_n^{\top}$ and $Q$ wavelengths $\lambda_q$ per band, and the parts evaluated at
$u_q=\ln\lambda_q-\ln\kappa_n$:

$$
\Lambda_e(c)=\sum_{q}\sum_n a_n\sum_m\pi_{nm}(u_q)\sum_j w_j\big(\boldsymbol h_c(\lambda_q)\big)\;
\mathcal N\big(D_e(\boldsymbol\mu_{nm}(u_q),\lambda_q)-\boldsymbol p_c-\boldsymbol\delta_j;\ J\Sigma_{nm}(u_q)J^{\top}+S_j\big)
\;+\;F_e(c)+B_e(c). \tag{F8}
$$

- **No grid stands anywhere.** A pixel and a part meet at their exact offset.
- **Size is a coordinate, exactly:** only $J\Sigma J^{\top}+S_j$ appears. The common-blur degeneracy is a translation along it, fixed by
  one declared floor on the sizes of the sky's parts.
- **Each instrument reads the sky at its own scale.** For a response component of size $S_j$, parts much smaller than $S_j$ in a tree
  cell act as one part with their summed flux, mean position and total covariance (error of third order). A pixel reads each pyramid
  level against the tree at the matching order. A 6-arcsecond pixel never touches a 30-milliarcsecond part.
- **The same line covers** a spectrograph (a response narrow in wavelength, a $D_e$ that depends on wavelength), an instrument whose
  bandpass changes from pixel to pixel (SPHEREx), and a photon list (the expected count of a row is closed-form).

### 2.5 Inference: trained on a sample, applied in a few passes

**For a fixed response and Gaussian $q$, the sky sees the data only through two sums over exposures**: the residual pushed back through
the response, and the information. Both are closed-form, both are computed where the exposures are. For a trial part $\hat\omega$ (a
position, a size, a wavelength):

$$
\eta(\hat\omega)=\sum_{e,c}P_e(c\mid\hat\omega)\,\frac{d_e(c)-\Lambda_e(c)}{V_e(c)},\qquad
\iota(\hat\omega)=\sum_{e,c}\frac{P_e(c\mid\hat\omega)^2}{V_e(c)} . \tag{F9}
$$

$\eta$ is version 1's map: the sky is complete when it is below a threshold everywhere in position, size and wavelength. $\iota$ says
what the data constrain at each scale.

**One pass over a tile:**

1. Render (F8); form the residual with the detector's weights.
2. Push it back: for each row, $\eta$ and $\iota$ on a small stamp in the row's own frame (its scale, orientation and stretch), per
   filter; for the empty tree, $\eta$ at each order.
3. **Update network** $U$, shared by the whole sky: from a row's latents, its stamp, its parent's population (F5) and a summary of its
   neighbours, a better pose and latents, and whether to split or drop it. Where $\eta$ exceeds the threshold on the empty tree, a row
   is born at the largest scale that explains it.
4. An exact step on the fluxes with everything else held (convex, positive).

Passes repeat until $\eta$ is below the threshold: a criterion, not a clock. A few likelihood-only gradient steps may follow; the
distance they move the sky is reported as the error of the network.

Why this form: $U$ never sees a pixel of any instrument. It sees residuals already pushed onto the sky through each instrument's own
response, in the row's own frame. So an eleventh instrument adds terms to two sums and changes nothing in $U$; and the same weights
serve every row at every scale.

**Training, on a sample of tiles.** Split the exposures of a tile in two sets. Infer the sky from the first by a few passes. The loss is

$$
\mathcal L=-\sum_{e\,\in\,\text{held out}}\ \sum_c\ln q\big(d_e(c)\mid\mathcal D[\Lambda_e](c)\big), \tag{F10}
$$

with gradients through the passes into the decoder, the update network, the response and the detector. The vector
$\boldsymbol\epsilon_e$ of an exposure is read from that exposure by a small network (its bright sources against the current sky), then
refined. The fits of appendix A are the special case with no update network: rows moved by an optimiser.

**Three products, kept apart** (version 2). The *measured sky*: rows after the exact flux step and the likelihood-only steps, with
$\iota$ beside each, so that what the data do not constrain is visible. The *predicted continuation*: what the networks propose below
that. The *surprise map*: held-out pixels the model does not predict, which is also where a component of the instrument should open.

### 2.6 Catalogues as anchors

Appendix E.9 stands as written. A row of a catalogue is a datum made by a telescope and a pipeline; it enters through (G2) with its own
learned rule and its own learned noise, in three roles of increasing trust (seed, convention, measurement), and no row is a hard
constraint. In this formulation: Gaia rows measure the frame and the motion (F4); flux rows measure the flux scale; redshift rows
(zensus) fix the zero of the stretch and measure the population (F5); stars and the gas of the Galaxy are at stretch 1. A photometric
redshift made from photometry that is also in the fit is a seed only.

### 2.7 From below a pixel to degrees: what the form allows and what the data allow

**Below a pixel.** Positions and sizes are continuous and (F8) is exact at any offset. What the data allow is in two parts, reported
apart:

- *Up to the cutoff of the optics.* What undersampling folded back is recovered from dithers through an accurate response. This is
  measured resolution. SPHEREx (optics 3 to 5.5 arcsec, pixel 6.15), WFC3/IR and Euclid are undersampled, so the gain is real.
- *Beyond the cutoff.* The data hold nothing. What appears there comes from positivity, compactness and the decoder, or from a sharper
  instrument at another wavelength through the shared latent. It is the predicted continuation and is labelled so.

Our evidence so far is against us (compact sources 0.10 arcsec wide in every NIRCam filter; 4.9 against 1.65 from HST to JWST,
appendix A.7), and the cause is the accuracy of the response at the core, not the form of the sky.

**Diffuse light at degree scale.** Large rows at low order hold it at almost no cost. The limit is identifiability: an instrument
measures scales only up to its dither pattern, unless its zero level is known. With ten instruments, the one with an absolute level
and a wide field (SPHEREx) carries the large scales for the others, extended in wavelength by the spectra of the rows. That is a gain
only a joint model has.

**The arrangement of galaxies in position and redshift** is the population (F5), not a pattern of brightness.

**How it gets better with more data.**

| More of | What changes, without a change of form |
|---|---|
| Exposures of one place | $\iota$ grows at fine scales: rows are born smaller and fainter; pose and latents tighten |
| Area | more rows; the decoder, the population and the update network see more kinds of light |
| Instruments, filters, spectra | more terms in (F9); the decoder resolved more finely in rest wavelength; $M$ and $d$ raised while the held-out score improves; (F2) dropped where spectra resolve velocities |
| Dithers, rotations, epochs, seeing | amplitudes of the state's grids leave zero: finer structure of the response in each frame. The prior on each is weighted by the number of exposures that constrain it |
| Calibration frames, raw inputs | the gain, the additive terms and the non-linear map, with no sky in the way |
| Catalogue rows | the frame, the motions, the flux scale, the zero of the stretch, the population |
| Anything the model lacks | structure in held-out residuals stacked on detector coordinates, signal or time: the signal to open a component |

### 2.8 Conventions, for a field and not for a box

The rule of section 4 stands: one declared convention per exact degeneracy, none more.

| Degeneracy | Convention |
|---|---|
| Flux scale, a function of wavelength | one reference system for the whole field; catalogue fluxes enter as measurements with a learned zero-point per survey |
| Frame, rotation, scale, a common warp | Gaia positions and motions as measurements |
| Common blur | a floor on the size of sky parts; responses untouched |
| Centre of the response against the displacement | the pyramid's centre is zero (pinning it cost held-out score once on SMACS; to re-test) |
| Sky against instrument | the instrument never reads celestial coordinates (section 2.3) |
| Sky against foreground | light fixed on the sphere is sky. The largest scale kept by an instrument is its largest dither unless its zero level is known; stated as a limit, not hidden |
| Stretch against the decoder | stars and Galactic gas at stretch 1; redshift rows as measurements; without either, $\kappa=1$ |
| Distance function $d(\kappa)$ | not measured by pixels: a cosmology as an input, a labelling |
| Latents | none needed for prediction; any invertible map of the latents is absorbed by the decoder |

### 2.9 Approximations and restrictions of this formulation, each with its expiry

| Approximation | Breaks when | Way out |
|---|---|---|
| Each part is a shape times a spectrum on $K$ templates (F2), where it is used | a velocity field inside a row at resolving power above about 500; strong gradients that need many parts | (F1) in full |
| The pose is an affine map of the row's own frame | inclined discs, strongly lensed arcs | the rest stays in the latents; several rows along an arc |
| A part is a Gaussian in the tangent plane at its own centre | a part several degrees wide | split the part |
| The sky map is linear across one part | a part is as large as the distortion scale (arcminutes) | split the part |
| The response is a finite pyramid of Gaussians | structure finer than the smallest stencil; very long spikes | refine the pyramid; tables for the core (built: `direct_compact`) |
| The pyramid's weights are signed, so the expected signal can dip below zero beside a sharp core | the variance needs a non-negative signal | the variance reads $\max(\Lambda,0)$; a penalty on negative response if it grows |
| Merging parts below a response size keeps moments to second order | strongly skewed groups | read one order finer |
| The detector map is local and reads the model's signal only | persistence across exposures | history of the model's signal as an input |
| Variance from the model, Gaussian core with a learned tail | few counts | Poisson; the ramp likelihood on raw inputs (appendix E.5) |
| Fluxes are constant in time (positions are not) | variable sources; SPHEREx takes a source's channels on different dates | a flux that is a function of $(t-t_0)/\kappa_n$ per row; until then the surprise map |
| The population (F5) is a product of a Gaussian in position and a function of stretch and latents | filaments finer than the coarse rows | finer rows |
| Pixels are independent given the model: $q$ is a product over pixels (*added 26 Nov, evening*) | correlated read noise left after the additive patterns; inputs that were resampled; covariance from charge spreading | a covariance over a small neighbourhood in $q$; native, unresampled inputs |
| The detector map reads a *small* neighbourhood (*added*) | trails of charge-transfer loss and bleeding along a column, tens to hundreds of pixels long | an oriented strip along the readout direction, with the number of transfers as an input |
| One exposure is 32 numbers (*added*) | patterns that are random per exposure across the field: astrometric turbulence of the atmosphere (about 10 milliarcseconds on a minute, *from memory*), structured cloud | a coarse displacement and transparency grid per exposure, with a prior; otherwise it is a floor in the residuals |
| Wavelength is integrated on a few nodes per band (*added*) | throughput that oscillates over a few nanometres (fringing) acting on line emission of a *source*; fringes of airglow lines are held by the foreground head as detector patterns with an amplitude per exposure | nodes at the fringe period for the affected detectors and bands |
| Coordinates need double precision for the rotation of each exposure against each tree cell; offsets inside a cell can be single (*added*) | devices without double precision (Apple GPUs): single precision alone is limited to tens of milliarcseconds | rotations on the processor, offsets on the device; torchsky's WCS code already does the first |
| The update network is as good as its training sample | a kind of sky it never saw | the likelihood-only steps, and the surprise map says where |

### 2.10 Evidence for and against each element

| Element | For | Against |
|---|---|---|
| Positive Gaussians as the sky's calculus | *measured* on real JWST exposures (14 to 18 Nov, appendix A.3): fluxes within 2% of the mosaic where a grid sky carried 2.3 to 3.4 times too much | — |
| A shared decoder for rows | latent spectra gained 0.07 to 0.12 in held-out $\chi^2/N$ on JWST (two seeds, appendix A.12) | *measured*, 13 Nov (appendix A.2), one synthetic sky, no instrument: a learned profile lost to Gaussians by 2 to 10; trained on three skies it did not transfer at small size; its latents were not stable under magnification. The test had a renderer defect and few steps; here the family contains the plain Gaussian. Still: this is the element with the worst record |
| Response as signed Gaussians on a pyramid | *measured*, 13 Nov, stand-in kernels: $9.7\times10^{-4}$ and $2.6\times10^{-3}$ of the peak; the competing paper fits 873 million pixels in 8 GPU-hours this way | positive weights fail ($3\times10^{-3}$ to $10^{-2}$, half the spike signal lost). On the kernels learned on SMACS no route reached $10^{-3}$, and those kernels were themselves wrong at the time. Bright cores are where we lose today |
| Geometry as a chain with a learned map; total with the pixel's solid angle | 2.4% variation of pixel solid angle and 75 arcsec of distortion *measured* on SPHEREx files (section 9.4) | a distortion field was pruned on 20-arcsecond boxes, which could not show it |
| A state with learned amplitudes | on the LMC the kernel field stayed open at 4 to 5 times the per-exposure scale (appendix A.12) | closed on the cluster in two seeds; no change of held-out score anywhere yet |
| Rest-frame brightness; motion in the pose | exact relations (F3), (F4) | never run |
| Population across scales (F5) | galaxies cluster; catalogue redshifts exist for 76 million objects | not designed beyond two paragraphs; never run |
| Update network | published for radio imaging and as learned optimisers (read in part on 13 Nov, not verified) | never tried here; version 2 listed it as "not designed" |
| Held-out log-density as the training loss | it is already our score | the score is dominated by a few bright pixels (*measured* 26 Nov: 2.7% of pixels carry 54 to 60% on HST); the loss needs the detector's tail to be right first |
| Deeper and more resolved than a coadd | — | not shown. Against: the truth test of 17 Nov (`onesky_v2.md`: the error of the sky was 1.25 to 1.9 times that of an ideal coadd), HST to JWST at F150W (appendix A.7), the joint fit 0.12 worse than JWST alone on held-out JWST (appendix A.12) |

### 2.11 Cost at the target (*estimates*)

| | Count | Basis |
|---|---|---|
| Overlaps per pixel visit | about 200 | version 1's count for a 13 × 13 stencil on 6 to 7 sizes with merged reading; never measured |
| Time per pixel visit | 3 to 10 microseconds | the competing paper's measured 3, for a given response |
| Applying to $10^{12}$ pixels | 5 passes × (render + push back) × 5 microseconds = $5\times10^{7}$ s, about 100 GPUs for a week | — |
| Training on 1% of the area | $10^{10}$ pixels × 100 passes × 10 microseconds = $10^{7}$ s, about 120 GPU-days | — |
| Sky table | $10^{8}$ rows × 25 numbers: 10 GB | 3 million sources × about 30 rows; fewer if learned rows pay |

Today (*derived from the fits of appendix A; a factor of 3 uncertain*): 0.3 to 1 millisecond per pixel visit, 12 GPU-hours per
20-arcsecond box, 85 GPU-years for 2 square degrees. The whole plan rests on a speed we do not have; section 11, test 1, measures it.

### 2.12 The whole sky from SPHEREx: rest-frame latents and redshift at any spot

Facts are those of section 9.4. The first cell is the Extended Groth Strip (section 9.6: order 5, nested cell 2856, RA 214.20,
Dec +52.80; 426 SPHEREx images, 13,001 reliable redshifts below 0.6, HST and JWST imaging, one of zensus's two validation fields; files
looked at on 23 Nov). The north ecliptic pole (about 29,600 images) is the later cell where depth shows what the decoder can resolve.

**The form fits, better than it fits a camera.** A bandpass per pixel is a response that depends on pixel and wavelength jointly, which
(F6) is. Each exposure is a cut through position and wavelength. No cube is built and nothing is resampled. A row is then position,
brightness, stretch and latents, and fitting it is redshift by templates, with the templates learned. Sources at different redshifts
sample the rest-frame decoder finer than one channel.

| Need | Status |
|---|---|
| A value where there is no source | (F5) gives every direction a density over redshift and latents. Without it the answer is no |
| Positions at 6 arcsec | not from SPHEREx alone: blends are not separable at its pixel. Rows are seeded from sharper catalogues (Gaia, Legacy Survey, UNIONS, Euclid; the outer join of pensus) and SPHEREx's light is shared among them by the forward model |
| Shape latents | not constrained at 6 arcsec. The joint latent is trained where sharp imaging overlaps and is predicted continuation elsewhere |
| The zero of the stretch | stars and the gas of the Galaxy at stretch 1; 76 million spectroscopic rows of zensus as measurements, a share held out as the score |
| The foreground | zodiacal light is 75% to 92% of the blank level (*measured*): a model in the Sun's frame and time, not six numbers per exposure |
| Time | a source's 102 channels are taken on different dates: a variable source or an asteroid makes a false spectrum. Flux against time per row, or the surprise map |

**Kinematics: redshift, not velocities.** One resolution element is 2,500 to 7,300 km/s. A bright source's stretch can be centred to a
fraction of that; the mission states 0.003 in $\Delta z/(1+z)$ for its brightest galaxies, about 900 km/s (*from memory*). Redshift of
the Hubble flow, yes; rotation, velocities of stars or of gas in the Galaxy, no.

**What is honest to promise per spot.** At a detected source: a stretch and latents with an interval. In a coarse cell of position and
redshift: the density (F5), measured where lines and catalogue rows constrain it. In one empty 6-arcsecond pixel: nothing measured; a
continuum summed over all redshifts along the line of sight does not split by redshift. The map exists everywhere, and $\iota$ beside it
says where it is data and where it is prediction.

**Cost** (*estimate*, assumptions of section 2.11). The release holds $4.9\times10^{12}$ pixel values: × 5 passes × render and push back
× 5 microseconds = $2.5\times10^{8}$ s, about 400 GPUs for a week. A SPHEREx pixel reads few parts, so likely less. At today's speed,
470 to 1,560 GPU-years. One tile is one order-5 cell: $4\times10^{8}$ pixel values on average, about 6 GPU-hours. About $10^{9}$ rows:
100 GB. The baseline is the published per-pixel fit of six fixed spectral vectors (section 1.5), which has no sources and takes the
instrument as given.

### 2.13 What every fit to date used

No fit has used this section. The fits of appendix A used appendix E.11: 60,000 positive Gaussian rows per 20-arcsecond box, a
spectrum of 12 fixed bumps or decoded from a few latents, six affine numbers per exposure for the geometry, a kernel network with one
code per exposure and no variation over the detector, a published throughput curve with a smooth correction and a gain, six background
numbers per exposure, an optimiser stopped by a clock. The fourteen restrictions that held only because the box was small are listed
in `onesky_review.md`, section 3. The parts that decide scale (tiles and the tree, reading scales, births and deaths of rows, the
convex flux step) were never started. Results from those fits say what that restricted model does on a small box; they are evidence
for or against elements of this section only where section 2.10 says so.

### 2.14 Errors and weak points found by an outside review, 26 November

A second model ("neon") reviewed this section the evening it was written. Each point below was checked against this document and by
calculation. **Only the power of $\kappa$ in (F3) is corrected in the text above; the other rows are confirmed errors that still stand
in the equations**, because several of them depend on a choice that is Seb's (last table).

| # | Point | Verdict | Correction |
|---|---|---|---|
| 1 | The floor on the sizes of sky parts (2.8) does not fix the common blur: adding the same blur to every part and removing it from every response changes no datum and respects the floor | **confirmed** | a convention on both sides: sky parts may be exact points, and catalogue stars are pinned as points (appendix E.9 already had this as a prior; 2.8 lost it); a vanishing penalty on total size as the tie-breaker |
| 2 | The floor used in the fits (0.41 of a 0.04-arcsec node, 16.4 milliarcseconds) is wider than the optical core of F090W (12 milliarcseconds) | **confirmed, and it may explain our worst symptom**: the response must then be the optical kernel deconvolved by the floor, which needs a gain of about 700 at the optical cutoff (*calculated*). Compact sources came out 0.10 arcsec wide in every filter | points allowed; to check on saved fits before anything else |
| 3 | $(1+z)^{-4}$ against $(1+z)^{-3}$ | **confirmed**: 3 for photons and for MJy/sr | corrected in (F3) |
| 4 | The area of a row is $s^2$ times the elongation, not $s^2$; the angle is undefined for a round row | **confirmed** | elongation with unit determinant, or two ellipticity components |
| 5 | Nothing fixes the decoder's own centre and size, so latents and pose can trade shift, scale and elongation; this is the instability seen on 13 Nov (appendix A.2) | **confirmed** | the decoded parts have zero mean offset and unit second moment, by construction |
| 6 | The foreground through "the same total" loses the pixel's solid angle | **confirmed**: a wording error with a 2.4% consequence on SPHEREx | the foreground goes through the response integrated over the sky, which carries the Jacobian |
| 7 | Gaussians evaluated at pixel centres do not conserve flux with sub-pixel phase: ±18% for a width of 0.35 pixel, ±2.6% at 0.47 (*calculated*) | **confirmed**. Real pixels conserve it because they integrate over their area | the response is integrated over the pixel: a 2 × 2 sub-pixel stencil brings 18% down to $10^{-4}$ (*calculated*); or kernels stored already integrated |
| 8 | The optical kernel is indexed by the receiving pixel in (F6); it belongs to where the light comes from | **confirmed**; I had called this form exact | optics read at the source's place on the detector; gain and sensitivity read at the receiving pixel. This is the split by cause of section 2.3, which (F6) did not carry through |
| 9 | 200 nodes in rest wavelength is a resolving power of 62, below SPHEREx's 130; tabulating parts on them costs 24 GB per million rows | **confirmed** | no table: spectra are continuous functions evaluated at the wavelengths an exposure needs. The full form (F1) then costs a decoder call per row and wavelength |
| 10 | 3 microseconds per pixel visit was measured on SDSS with a nearly Gaussian kernel. The same recipe as we ran it on JWST took 110 to 270 (appendix A.6: 1.1 to 2.7 s per step of 10,000 pixels) and reached 0.5% to 1.2% on the kernel, not $10^{-3}$ | **confirmed**; our run used 64 wavelength nodes and no optimisation, so it is an upper bound, but the estimates of 2.11 have no support on JWST | the costs of 2.11 are withdrawn until test 1 measures them |
| 11 | Training the response and the noise on held-out exposures against a sky inferred from the others turns the sky's error into "detector noise" and blurs the response | **confirmed** (regression on a noisy regressor) | the response and $q$ are fitted on the full likelihood; held-out exposures score, set amplitudes and calibrate intervals |
| 12 | Stamps "per filter" contradict "an eleventh instrument changes nothing" | **confirmed** | stamps as a function of rest wavelength |
| 13 | The unresolved light of (F5) needs an integral over stretch and latents that is not closed-form | **confirmed** | unresolved light as a coarse positive field in observed wavelength; the population as a model on top of the fitted table |

**Where the review overstates** (my reading): its own renderer is quoted at 0.05 to 0.5 microseconds per pixel and $10^{-4}$, neither
measured; redshift found per row "in flux space" ignores the blends that are the whole difficulty at 6 arcsec; a coarse instrument
still needs fine parts merged before it reads them (a SPHEREx pixel holds hundreds); "free Gaussians beat decoded profiles" rests on
one test with a known defect; treating saturated pixels as "at least this bright" is sound but conflicts with a standing rule (the
loader drops them) and is Seb's call. Its guess for the LMC observations 1, 4 and 104 is our own untested guess of appendix A.10.

**Its three proposals, and my recommendation. The decision is Seb's.**

| Proposal | What it is | My recommendation |
|---|---|---|
| A. Sky | free positive Gaussians and exact points with spectra on shared templates and a shift, plus a coarse positive field for diffuse light. No shape decoder and no population inside the forward model; both become models trained on the fitted table | **adopt as the first stage.** It is the sky of version 3 with points and a diffuse layer, and our evidence favours it. The shared decoder of version 2, which Seb preferred, is then stage two: it enters the forward model only if test 2 shows it pays |
| B. Instrument | the factors of appendix E.10, each in its own frame: geometry, pixel gain, bandpass, kernel, foreground, detector. Kernel as a few free-form templates already integrated over the pixel, with smooth coefficients, applied per exposure on the detector's own grid by Fourier transform | **adopt the factoring and the pixel integration.** Decide the calculus (closed-form Gaussians against templates and transforms) by measuring both in test 1. Neither needs a sky grid |
| C. Inference | no update network: births where the pushed-back residual peaks, an exact convex step on the fluxes, pruning, a few second-order steps on positions and sizes | **adopt.** It is sections 7.3 and 7.4 of this document, and the fallback of test 4. The update network becomes an option for later |

---

## 3. What the baseline code is, exactly

*The code implements the formulation of appendix E, not section 2. Nothing of section 2 is built except the exact rendering of
compact items (`direct_compact`).*

`torchsky.map.exposure_fit` (the "minimal model" frozen on 18 November, appendix A.4) implements equations (3) with fixed bumps, (5), (6)
of appendix E, the lumped background and the noise model, with these differences from its equation (7), each of which is a declared approximation of the
*renderer*, not of the model:

1. The items are rasterised onto a grid of coefficients at 0.04 arcsec (each item integrated over a node's cell, the cell replaced by a
   Gaussian of equal variance).
2. The sky the instrument reads is the linear interpolant of that grid.
3. The kernel is tabulated on nested square grids (pitch doubling outwards from a sixth of a pixel, out to 10 arcsec) and applied by fast
   Fourier transforms on the interpolated sky.

*Measured, 22 November* (one item through a known kernel, closed-form answer): steps 1 and 2 widen every item by a fixed
$(0.04'')^2/4$ per axis. A point source at the smallest size comes out at 0.64 of its true peak under a short-wavelength NIRCam-like kernel
(error 38% of the peak), and items of 2 to 8 grid pitches still carry 5% to 0.4%. Section 6 gives the renderer that removes this.

Parameters in one 20-arcsecond box: 60,000 items × 17 numbers (1.02 million); about 33,000 network weights shared by everything; 29 numbers
per exposure (affine 6, background 6, gain 1, kernel code 16), plus stripes.

**What in the code stands in the way of dropping each restriction** (read from the source on 22 November):

| Restriction | State of the code | Work to drop it |
|---|---|---|
| kernel the same at every wavelength of a band | the kernel tables already have an axis for the wavelength nodes; the code is evaluated at the filter's pivot for all of them | one line; the kernel network is then evaluated 5 times more |
| kernel the same over the detector | the renderer already blends kernels evaluated at nodes on the detector; the network that made the code depend on position was deleted in the pruning | re-add it behind a learned scale |
| drifts with time; distortion fields; detector pattern | deleted in the pruning; the per-exposure terms remain | re-add behind learned scales, and test at detector size |
| likelihood N1 | written into two functions (`pix_loss`, `FieldOperator.sigma`) | make it one module with the interface (data, expected signal, pipeline error, context) → log-density |
| 12 fixed bumps | fixed basis; the spectral range is a global variable of the module, so two fits with different ranges in one process would collide | step 3; make the range a property of the fit |
| one box | the code for several tiles was moved from the prototype but `fit_sky` does not use it | step 4 |
| detectors up to 2,048 pixels | stripe and mask arrays are allocated 2,048 wide | size them from the instrument description (ACS is 4,096; ground mosaics are larger) |
| a channel is a pixel of an image patch | the renderer and the sampler work on image patches | channel types and pixel batches (steps 3 and 4) |
| static sky | none | appendix E.6 |
| three instruments | NIRCam, WFC3/IR, ACS/WFC descriptions | one description each for the next ones |
| the curvature product | its unknowns are the sky grid, which the new renderer no longer reads for compact items | superseded by section 8 |

---

## 4. Identifiability: every degeneracy and its convention

*The rule of this section stands for any formulation. Its table of conventions was written for appendix E; the conventions of the
formulation in force are in section 2.8.*

**The rule.** Any invertible linear map $G$ on skies, common to all exposures, that keeps each $\mathcal R_e G^{-1}$ inside the family of
allowed instrument rules, leaves every prediction unchanged:

$$
\nu \to G\,\nu, \qquad \mathcal R_e \to \mathcal R_e\,G^{-1}\quad\text{for all } e . \tag{8}
$$

A narrower instrument family leaves fewer such maps. Diversity removes a degeneracy only when it moves the instrument relative to the sky.
Each surviving one needs exactly one declared convention; more would be a constraint, fewer leaves the fit to drift.

| Degeneracy | What trades | Broken in part by | Convention in use | Status |
|---|---|---|---|---|
| Flux scale, a function of wavelength | sky × $c(\lambda)$, throughput ÷ $c(\lambda)$ | nothing | the reference instrument's mean log-throughput over its training exposures is zero at every node; its published curves define the scale | in the code |
| Common shift | sky shifted, translations shifted back | nothing | training translations have zero mean | in the code; an absolute frame needs one astrometric reference (a Gaia tie, not built) |
| Kernel centroid | kernel shifted against translations and sky | nothing | not fixed. Pinning it worsened held-out prediction on SMACS half fits and did not remove the 3 to 5 milliarcsecond difference between two fits | open |
| Common blur | sky convolved with $B$, every kernel deconvolved by $B$ | positivity on both sides; unresolved sources | today: no kernel sharper than one node of the sky grid, enforced by dilating all kernels together. Designed: a declared floor on item sizes, kernels untouched | the dilation rule reached 2.2 in one fit and ran away in a synthetic test; to be replaced (section 11, step 5) |
| Zero level | sky constant against background constants | foreground that varies in time or pointing | "median rule": per filter, the training exposures' background constants average to each exposure's data median | a stated convention; biased where there is no blank sky; a rule based on model-declared empty pixels biased long-wavelength fluxes by 8% to 17% on real data and was reverted |
| Kernel wings against background | wing light moved into a smooth additive term | bright sources at many detector positions | kernel integral is one inside 2 arcsec | in the code; pins sky flux to 0.98 to 1.00 of the mosaic in joint fits |
| Diffraction spikes against sky structure | a spike in the kernel or the same spike painted around every star | exposures at several roll angles | none; SMACS has one orientation | *measured*: one bright star carries nearly all of the loss against a grid sky at signal-to-noise 50 to 200 |
| Common rotation, plate scale, distortion | sky warped smoothly | dithers and rolls for distortion; nothing for rotation and scale | the header solution of the reference instrument | not examined |
| Detector gain against throughput field; detector slope against throughput | internal to the instrument | calibration frames | zero-mean field per detector; unit slope | relevant only with raw inputs |
| Amplitude against spectrum shape of an item (latent spectra, appendix E.11) | $a_n$ against a constant in $\ln S$ | nothing | the shape sums to one over the quadrature nodes | in the code (24 Nov) |
| Throughput field of the state against the flux scale | field mean against $c(\lambda)$ | nothing | the flux-scale rule above, with the field averaged on the 3 × 3 lattice | in the code (24 Nov) |
| Displacement field of the state against translations | field mean against $\boldsymbol t_e$ | nothing | the field has zero mean over each exposure's lattice and wavelength nodes | in the code (24 Nov) |
| Displacement field against a kernel that moves over the detector | internal to the instrument | nothing | none: only the sum is identified | open; harmless for prediction |
| Throughput in time against a variable sky | sky brightens, throughput falls | many sources at once | the sky is static: all of it goes to the instrument | a stated restriction |

The common-blur row matters most for the resolution claim. Only the Gaussian part of a common blur is exactly a translation along the size
axis ($\Sigma_n\to\Sigma_n+B$, kernel covariance $-B$); positivity of the kernel is expected to suppress the rest, which is not proven.

---

## 5. What "higher resolution from many views" can and cannot mean

*This section stands. Section 2.7 restates it for the formulation in force, from below a pixel to degrees.*

This section separates what the data contain from what a model adds, because the claim will be attacked here.

**One instrument, undersampled.** A telescope of aperture $D$ passes no spatial frequency above $D/\lambda$. A detector of pitch $p$
samples correctly only up to $1/(2p)$; above that, frequencies alias. $N$ exposures at different sub-pixel offsets give, at each frequency,
$N$ equations in the aliased unknowns, and the aliases separate. So dithered exposures contain the scene up to the optical cutoff, not the
pixel cutoff, and a model that never resamples can recover it (this is the classical argument of Lauer 1999 and of drizzle; from memory).
NIRCam short-wavelength pixels (0.031 arcsec) undersample F090W ($\lambda/D=0.029$ arcsec) by about a factor of two.

**Several instruments.** For a linear model with Gaussian noise the information on the sky at spatial frequency $\boldsymbol f$ and
wavelength $\lambda$ is the sum over exposures

$$
\mathcal I(\boldsymbol f,\lambda)\;=\;\sum_e \frac{A_e(\lambda)^2\,\big|\hat k_e(\boldsymbol f)\big|^2}{\sigma_e^2}\,n_e , \tag{9}
$$

with $\hat k_e$ the transfer function and $n_e$ the number of pixels per unit area. Each instrument contributes where its transfer function
is non-zero. Adding a blurrier instrument adds signal-to-noise at low frequencies and nothing beyond its own cutoff; the sharpest instrument
at a given wavelength sets the limit there. This is a real gain (depth at every scale each instrument reaches) and a real limit.

**Across wavelength.** A structure seen sharply at 0.9 micron says nothing, by itself, about the same structure at 4.4 micron, where the
telescope is five times blurrier. The model *does* transfer it, through the assumption that an item has one shape at every wavelength. That
is a low-rank assumption on the sky (shape × spectrum per item) and it is where "higher resolution from many views in position and
wavelength" comes from. It is an assumption, it is stated in appendix E.2, and it is testable: fit without one instrument or filter, predict
it, and compare with what a sharper instrument actually saw at that wavelength.

**Beyond the cutoff.** Positivity and compactness (a point source is one item at the floor) extrapolate beyond $D/\lambda$ for isolated
compact sources. This is super-resolution in the technical sense and it is only as good as the assumption that the source is compact.

**What we will claim, and how it is verified.** Not "sharper than the telescope", but: the sky recovered at the resolution the union of the
data supports, verified by an independent, sharper instrument that was held out. On SMACS: the sky fitted from HST alone (WFC3/IR at
0.13 arcsec pixels, about 0.15 arcsec resolution; ACS in the optical) predicts JWST NIRCam at matching wavelengths, with only JWST's own
instrument terms fitted. JWST is three times sharper and independent. The competing paper states that it could not do this validation.

---

## 6. Rendering: computing equation (7) of appendix E accurately and at a cost that follows the instrument

*This is the rendering of the earlier formulation, which the code uses: a kernel network tabulated on levels and applied by Fourier
transforms. Under section 2 one datum is the closed form (F8) and none of the tables below are needed; the exact rendering of compact
items described here is kept as the fallback of section 11, test 1.*

**Requirements.** (i) Error below $10^{-3}$ of the brightest pixel for items of every size, since bright cores are where the baseline loses.
(ii) Cost for one instrument proportional to its own pixels, not to the finest detail on the sky. (iii) Differentiable in every parameter.

**The kernel is split by radius into levels.** Level $l$ holds the part of the kernel between two radii, tabulated on a grid of pitch
$p_l=p_0 2^l$ in the detector frame ($p_0$ a sixth of a pixel). The parts sum to the kernel. Fine levels hold the core; coarse levels hold
wings, which are smooth.

**Each level reads the sky at its own scale** (step 1, coded on 22 November behind a setting that is off by default):

- *Compact items* (larger width below 2 sky pitches) are evaluated as exact Gaussians on the nodes of each fine level, in that level's
  frame. No sky grid, no cell average, no interpolation. The node sum is then a quadrature of kernel × item, accurate when the item is at
  least 0.7 of the level's pitch wide (aliasing of a sampled Gaussian: $2e^{-2\pi^2\sigma^2/p^2}=1.3\times10^{-4}$ at 0.7). A level qualifies
  when its pitch is at most the item floor divided by 0.7.
- *Extended items* are point-sampled on the sky grid (no cell average) and read through a cubic B-spline, fourth order in pitch over width
  where the linear interpolant was second order.
- *Outer levels*, whose pitch is two sky pitches or more, read the grid box-averaged, as before. A wing is smooth, so merging items there
  costs nothing: this is "a coarse instrument reads merged items".

*Measured, 22 November.* Error of one rendered item against the closed form, as a fraction of the brightest pixel:

| Item width (sky pitches of 0.04 arcsec) | Baseline, kernel core 0.018 arcsec | New | Baseline, core 0.045 arcsec | New |
|---|---|---|---|---|
| 0.41 (the floor) | 0.38 | $1\times10^{-5}$ | 0.14 | $6\times10^{-5}$ |
| 1.0 | 0.16 | $9\times10^{-5}$ | 0.093 | $8\times10^{-5}$ |
| 1.9 | 0.058 | $4\times10^{-5}$ | 0.047 | $2\times10^{-5}$ |
| 2.1 | 0.049 | $5\times10^{-4}$ | 0.041 | $3\times10^{-4}$ |
| 4.0 | 0.015 | $4\times10^{-5}$ | 0.014 | $6\times10^{-5}$ |
| 8.0 | 0.004 | $1\times10^{-5}$ | 0.004 | $4\times10^{-5}$ |

Gradients agree with central differences to $10^{-5}$. Cost on a CPU, one patch, forward plus backward: 1.8 times the baseline. No timing on
a GPU yet and no fit on real exposures yet (the first are running as this is written).

*Expected consequence.* In the baseline the learned kernel can absorb the renderer's blur by becoming sharper than the telescope's, which is
what the dilation rule then fights, and which cannot be right for both compact and extended light at once. With the blur gone, the kernel
should relax to the telescope's and the worst point-source residual in F090W (0.26 in an earlier fit) should fall. Not yet shown.

**Still to do in the renderer** (designed): outer levels reading items merged on a grid at the level's own pitch instead of the 0.04 arcsec
grid, so that a coarse instrument (Spitzer at 1.2 arcsec, GALEX at 5 arcsec, a ground imager in poor seeing) never touches fine structure;
pixel batches instead of image patches; the kernel evaluated per wavelength node when it is allowed to vary across a band.

**The alternative we are not taking.** Closed-form overlaps between sky Gaussians and a Gaussian-mixture kernel (version 1 of this design,
and the competing paper). It has no grid at all and is elegant. It was dropped because a diffraction-limited kernel needs signed terms
(*measured*, appendix A.2) and many of them, and because it fixes the kernel family, against the rule that physics is not a constraint. It
remains the right renderer when the point-spread function is nearly Gaussian, and it is how the competing representation is run (section 10).

**Cost at scale: where we are and what the formulation allows.**

*Measured, 22 November, SMACS box:* 99 training exposures hold 8.2 million valid pixels. The baseline does one step in 2.2 s on one GPU, and a
step renders about 37,000 pixels (three batches of five patches). A 200-minute fit therefore visits each pixel about 25 times, at about
60 microseconds per pixel visit. The competing paper reports 873 million pixels, 11 passes, 8 hours on one (newer) GPU: about 3
microseconds per pixel visit, with a given, nearly Gaussian point-spread function and no instrument to learn. We are about 20 times more
expensive per pixel visit today, and the new renderer is 1.6 times more expensive again. At today's cost a trillion pixels would take
about 50 GPU-years; that is not a plan.

What the formulation allows, in the order it would be used:

| Lever | Why the formulation permits it | Expected gain |
|---|---|---|
| Train the instrument on a sample, then apply it | the instrument is a few shared networks; with it held, fitting the sky is convex in the fluxes (rule 1) | the trillion-pixel regime becomes one to three passes of a cheap, convex problem; this is the main lever |
| Tiles with halos, exposures processed where they are | (G1) is a sum over items and the loss a sum over exposures | wall time falls with the number of GPUs; pixels never move |
| Each kernel level reads items merged at its own pitch | a wing is smooth, so merging is exact to the level's own accuracy | cost follows each instrument's pixels, not the finest structure on the sky |
| Pixel batches instead of image patches; kernel tables shared by the exposures of one configuration | nothing in (7) needs a patch | removes most of the oversampled transforms |
| A network that proposes items from the data in one pass, refined by a few flux steps | items are local and shared templates are global | removes most iterations; not designed yet |

*Expected, not shown:* a target of one GPU-minute per million pixels (25 times better than today) is what makes a survey-sized fit
conceivable, and none of the levers above changes the model.

---

## 7. Inference

*Sections 7.1 and 7.2 describe what the code does. The inference of the formulation in force is section 2.5; the designs of 7.3 and
7.4 are its steps 4 and 3.*

### 7.1 Likelihood

This is level N1 of the ladder of appendix E.5: the form in today's code, not the general one.

$$
-\ln L \;=\; \sum_{e,\boldsymbol\xi}\Big[\tfrac{1}{2}\,\rho_\delta\big(z^2\big)+\ln\frac{\sigma_e}{\sigma^{\mathrm{pipe}}_e}\Big],
\qquad z=\frac{d_e-\mu_e}{\sigma_e},\qquad \rho_\delta = \text{Huber},\ \delta=3 . \tag{10}
$$

Plus priors on the per-exposure random effects only (kernel code, gain, affine matrix, stripes), each weighted as one exposure's worth of
pixels. **There is no prior on the sky.** What constrains it is positivity, the finite list of items, the size floor and the smooth spectral
basis.

*Alternative considered:* the variance computed from the current model and held fixed in the gradient (the competing paper does this, and
version 1 proposed it). It avoids the downward flux bias of data-based errors. The baseline instead trusts the pipeline's error plane up to a
learned factor. To be compared once raw inputs are used.

### 7.2 Optimisation today

Adam on everything at once, with separate step sizes; 5 image patches of 2.5 arcsec per step, half of them drawn around bright peaks with
exact reweighting; two sky-only steps before each joint step; a registration pre-pass; damped expectation-maximisation updates of the
random-effect scales. The fit stops on a clock (200 GPU-minutes per 20-arcsecond box), not on a convergence criterion.

### 7.3 Designed: alternate a flux step and an instrument step

With the instrument held, equation (7) of appendix E is linear in $a_n w_{nk}$ and the problem is convex with positivity (non-negative least squares, or a
Richardson–Lucy step for Poisson data, over items). With the sky held, the instrument is fitted by gradient steps. Reasons to expect a gain:
(i) the fit would stop by a criterion; (ii) components that can compensate one another do so less when they are not moved together. The
GalaxyGS ablation measured this on its own problem (error 0.152 jointly against 0.067 staged), and our diffraction spikes painted into the
sky are the same disease.

### 7.4 Designed: an adaptive population

Items added where the back-projected residual peaks in position, wavelength and size (the optimality condition of the convex problem over
measures; the same step as CLEAN), removed when their flux goes to zero. The competing paper uses the clone/split/prune rules of Gaussian
splatting and reports streak artefacts from elongated components. One form of relocation was tested here and made prediction worse
(*measured*, +0.29 in the headline, 17 Nov); relocation that leaves the rendered image unchanged (3DGS-MCMC, used by GalaxyGS) is different
and is to be tested once.

---

## 8. Uncertainty and trust

**What can be trusted is what has been predicted.** The primary evidence for the model is the prediction of exposures it never saw, scored
pixel by pixel against their noise (section 9.3). Every claim of quality in this work is a held-out score.

**Calibrated intervals after the fit (designed).** Let $\hat\mu_i$ and $\hat\sigma_i$ be the predicted value and the predicted noise of
pixel $i$ of a held-out exposure whose own instrument terms were fitted on other pixels. Take the scores $s_i=|d_i-\hat\mu_i|/\hat\sigma_i$
on a calibration set of held-out exposures. For a target coverage $1-\alpha$ let $q$ be the $\lceil(n+1)(1-\alpha)\rceil/n$ quantile of the
scores. Then $\hat\mu\pm q\,\hat\sigma$ covers a new held-out pixel with probability at least $1-\alpha$, with no assumption on the model,
*provided the scores are exchangeable*. Two things to respect:

- pixels of one exposure are not independent, so the calibration unit is the exposure (or the dither group), not the pixel;
- coverage should hold in each brightness range, not only on average, so $q$ is computed per bin of predicted signal-to-noise and per
  filter (conformal prediction within classes).

This gives intervals for *data*. For the *sky* itself, which no one observes directly, the same construction uses two fits on disjoint
halves of the exposures: the scores are $|I_a-I_b|/\sqrt{\sigma_a^2+\sigma_b^2}$ per resolution element, and they calibrate the stated error
of a sky image against the fit-to-fit variation. This covers noise, optimiser scatter and what two fits disagree on. It does not cover what
both halves share: the conventions of section 4, the kernel family, an error common to all exposures.

**What exists.** A curvature estimate (`SkyFit.product`): the model linearised in the sky grid and the backgrounds around the fit, one
Gauss–Newton step and a standard deviation from the inverse curvature by conjugate gradients. *Measured:* on a synthetic problem with known
truth its pulls have rms 0.96 to 1.10. On real SMACS half fits it understates the half-to-half difference on bright sources by 3 to 6 times,
because the instrument is held fixed in it (appendix A.5). It is a tool for the baseline and is not on the critical path any more.

---

## 9. Data and protocol

### 9.1 Fields and instruments

| Field | Why | Instruments on disk or reachable | State |
|---|---|---|---|
| SMACS J0723 (cluster, programme 2736) | Deep, six NIRCam filters, HST overlap, spectroscopy in the same programme | JWST NIRCam: F090W, F150W, F200W (0.031 arcsec pixels), F277W, F356W, F444W (0.063). HST WFC3/IR: F105W, F125W, F140W, F160W; ACS/WFC. JWST NIRISS slitless and NIRSpec multi-shutter spectroscopy; MIRI | NIRCam calibrated exposures and count-rate images and ramps on CANFAR. 74 WFC3/IR exposures listed for joint fits. Spectroscopy: availability in our download not yet checked |
| Large Magellanic Cloud (programmes 1476, 4447) | Crowded stars: point sources, astrometry, many exposures per detector pixel (680 in 1476) for the flat-field test | JWST NIRCam | Ten tiles planned; one tile fitted (appendix A.3). State of the 121 GB download to be confirmed |
| COSMOS | Area; ground instruments with variable seeing; the competing paper's field | CFHT, Subaru HSC, VISTA, HST, JWST, Spitzer, GALEX; SDSS and DESI for a direct comparison | Not downloaded |

The engineering box so far: SMACS, centre RA 110.8268, Dec −73.4544, 20.48 arcsec square (data region 1 arcsec larger on each side). In
the protocol's dither split, 111 NIRCam exposures are for training and 24 are held out.

### 9.2 Levels of rawness

Calibrated exposures (`_cal`) are the present input. Count-rate images (`_rate`: no flat, no flux calibration) have been fitted with a
learned gain per detector pixel: the learned map correlates 0.40 to 0.50 with the official flat where the noise allows 0.56 to 0.67
(*measured*, SMACS, 17 Nov), but each SMACS pixel is seen only 4 to 6 times and prediction did not improve. Ramps (`_uncal`) and calibration
frames as exposures of trivial scenes are designed (version 2) and not run. The standing aim is as raw as possible; it waits for a field with
many exposures per pixel.

### 9.3 Protocol version 1

Fixed before the comparisons and shared by every method.

- **Splits.** Lists of training and held-out exposures per field, fixed once with a recorded seed: by dither position, and by filter (one
  filter held out entirely).
- **Masks.** For each held-out exposure: valid pixels, the signal-to-noise of the official mosaic at each pixel (used only to bin scores),
  and the pipeline error times a noise factor per detector.
- **A method writes** one predicted image per held-out exposure. On the held-out exposure it may fit only that exposure's own instrument
  terms (background, affine, gain, kernel code, stripes), never anything about the sky. Ours are cross-fitted: each pixel is predicted by
  terms fitted on the other half of interleaved 4 × 4 pixel blocks.
- **Score.** $\chi^2/N=\frac{1}{|\mathcal M|}\sum(d-\hat\mu)^2/(\nu\sigma^{\mathrm{pipe}})^2$ in bins of mosaic signal-to-noise (<1, 1 to 5, 5 to
  20, 20 to 50, 50 to 200, >200); the "headline" is signal-to-noise 5 and above. Paired differences between methods on identical pixels,
  with intervals from a bootstrap over dither groups. Residual cross-power by angular scale between disjoint exposure groups.
- **Known weaknesses of the score.** Two fits of one configuration differ by 0.15 to 0.17 in the headline, all from bright pixels: single-fit
  differences below 0.2 are not results. The scorer's optional background offset favours models that follow noise and is not used. The score
  cannot see how blur is split between sky and kernel; the cross-instrument test of section 5 is what does.

---

### 9.4 SPHEREx, first full data release (12 Nov 2026)

*What the formulation in force gives for SPHEREx, and the first cell (the Extended Groth Strip), are in section 2.12. The facts below
stand; "what it takes in the code" and "order" were written for appendix E.*

Facts gathered on 22 Nov from the archive's documents and from metadata queries (a research pass; the explanatory supplement, version 2.1,
is the source to re-read before any fit).

| | |
|---|---|
| What is released | Every exposure of surveys 1 and 2 (24 Apr 2025 to 14 May 2026), reprocessed: about 1.18 million detector images (945,725 wide, 233,681 deep). The later quick release 3 has the same processing. No ramps; no catalogues yet |
| One file | One detector of one exposure: 2040 × 2040 pixels of 6.15 arcsec, 113.6 s, in MJy/sr, with flags, variance, a zodiacal-light model (not subtracted), an empirical point-spread function per zone of the detector (33 × 33 samples at 5 times the pixel), and the wavelength of every pixel |
| Wavelength | Six detectors, 0.75 to 5.0 micrometres; the filter varies linearly across each detector, so every pixel has its own narrow band: resolving power 35 to 41 below 3.8 micrometres, 112 to 128 above. A sky position gets its 102 channels from 102 pointings |
| Sampling | The optics give 3 to 5.5 arcsec; the pixel is 6.15 arcsec: undersampled everywhere |
| Coverage of our fields | SMACS box: 381 detector images in the release plus 227 in quick release 3 (about two per channel per survey); outside the deep field. LMC astrometric field (RA 80.5, Dec −69.5), where our JWST tiles are: 846 wide plus 3,932 deep images, and 378 plus 1,930 in quick release 3 |
| Access | Cut-outs by position from the archive, or the whole files from a public cloud bucket; no account |
| Stated caveats | Zodiacal light, a helium airglow line at 1.083 micrometres and auroral lines are in the images; persistence is masked, not corrected; ghosts partly flagged; astrometry 0.3 arcsec rms; absolute calibration 1%, with 3% extra scatter on repeated stars that the variance does not hold |

**Why this instrument matters here.** It is the case the formulation was written for and that no broad-band camera tests: in equation (1) of appendix E
the throughput depends on the channel, $P_e(c\mid\boldsymbol\theta,\ln\lambda)$, and for SPHEREx it changes from pixel to pixel.
Wavelength is then a coordinate that the instrument samples by moving, exactly as it samples position by dithering. Each exposure is a
different cut through $(\boldsymbol\theta,\ln\lambda)$; a pixel of 6 arcsec at 102 wavelengths next to NIRCam's 0.03 arcsec in six bands is
the two-instrument problem at its extreme. The LMC field has both, deeply.

**What it takes in the code** (each a restriction of appendix E.7 to drop):

| Restriction today | For SPHEREx |
|---|---|
| One filter curve per exposure | One narrow bandpass per pixel. Over a cut of a few pixels it is one bandpass per cut: the centre moves by $1.8\times10^{-4}$ in $\ln\lambda$ per pixel, 0.7% of a channel width. Over a tile it is a field |
| Twelve fixed bumps in wavelength (resolving power about 5) | A dictionary resolved at the instrument's resolving power (order of work, step 3), or the decoder of appendix E.8 |
| A free background per exposure | In a 20-arcsecond box SPHEREx has 3 × 3 pixels: a free constant per exposure removes almost everything it measures. The zodiacal model in the file becomes a warm start with one learned scale, and the box must grow to arcminutes (step 4) |
| Kernel conditioned on a filter curve | Unchanged: the kernel network already takes wavelength and the curve as inputs. The delivered point-spread function is a warm start and a comparison, as for JWST |
| Static sky | Two years of visits: variable stars in the LMC (step T) |

**Order.** (i) Cut-outs of the release around the SMACS box and around one LMC tile, at 3 arcmin, with a manifest. (ii) The loader: an
instrument description with a bandpass per cut. (iii) First test, no new model: with the sky of a JWST fit held fixed (the response-only
fit of appendix A.7), fit only SPHEREx's response and predict held-out SPHEREx exposures. It asks whether six NIRCam bands predict 102
channels, and where they do not is the measure of what the latents of appendix E.8 must hold. (iv) The joint fit with the dictionary.

**Approximations in this section.** Counts are detector footprints that contain the position, before flags. The per-channel depth was not
found as a number. Nothing here was verified on a file yet.

---

**First look at real files (23 Nov; Groth Strip cell centre, RA 214.20, Dec +52.80; 18 cut-outs, one full frame, calibration files; 445 MB).**
The full notes, with every number tagged measured or documented, are in `onesky_spherex_data_notes.md` (local only). What changes the
plan, all *measured* unless said:

- **Coverage.** 426 images cover the cell centre (263 in the first data release, 163 in the third quick release, none deep), in three
  seasons, 113.58 s each. They sample each detector's whole wavelength range at a spacing of 0.16 to 0.33 of a bandwidth: that is the
  spectrum of a fixed sky position.
- **A cut-out is not one wavelength.** Wavelength runs along detector rows (0.18 to 0.86 nm per pixel); a cut-out of 0.25 degree spans
  more than one bandwidth. The bandpass is a property of the *pixel*, read from a separate per-detector file (documented as the one to
  use; the in-file table is for display). So a SPHEREx channel needs a bandpass per pixel, not per exposure.
- **The variance.** Its square root matches the blank-sky scatter to 3% and it contains source and sky photon noise, but it is computed
  from each pixel's own noisy value; inverse-variance weighting with it is biased low by 1% to 3% of the sky. The variance must come from
  the model image: level N2 of appendix E.5 is needed from the start.
- **The image includes the zodiacal light.** The file's zodiacal model is 75% to 92% of the blank-sky level and leaves a pedestal; the
  helium airglow line at 1.083 micrometres, aurora and shuttle glow are in the image and not in that model. A free smooth background per
  exposure is required (we have one).
- **Geometry.** A tangent projection with third-order polynomial distortion of up to 75 arcsec (12 pixels); pixel solid angle varies by
  2.4% over a frame, which matters for point sources because the image is surface brightness. Not yet tested against torchsky's WCS code.
- **Point-spread function.** A static effective function in 441 zones per detector (21 × 21), 33 × 33 stamps oversampled five times,
  pixel response included, full width 1.1 to 1.25 pixels: heavily undersampled, and it varies over the detector. Our kernel has no
  variation over the detector today (appendix E.7), so that slot must be re-opened for SPHEREx; the stamps can feed the kernel start of
  appendix A.8.
- **Flags.** 22 bits; one marks sources (30% of pixels), the others remove 3% to 8%; about 0.03% of unflagged pixels are still beyond
  5σ, so the likelihood needs a robust tail.

Not done: comparison with an external catalogue; the variance formula on detectors other than detector 3; the solid-angle convention for
point sources (a 1% to 3% effect).

### 9.5 Catalogues: zensus and pensus

Read on 22 Nov from `/arc/projects/hats` (listing and release files only; no table was opened).

| | |
|---|---|
| zensus, release 20261019 | 1,169,651,709 objects over the whole sky, merged from spectroscopic and photometric redshift sources. 6.5% (about 76 million) have a spectroscopic redshift, each with an error and a calibrated probability of being right (`wspec`, calibrated for 54 surveys); 10.4% (about 121 million) a photometric redshift with an interval; 94% have class probabilities (galaxy, star, active nucleus). A new release is being made |
| Format | HATS: Parquet files on HEALPix cells, order 5, with a 5-arcsecond margin copy for cross-matching; also one flat Parquet file |
| pensus | The outer join of the photometry catalogues of the major surveys; its folders were created on 11 Nov and are empty so far. Thirty-two survey folders sit beside it (Gaia, 2MASS, AllWISE, CatWISE, PS1, Legacy Survey, DES, HSC, Euclid, UNIONS, SDSS, GALEX, eROSITA and others) |
| In the code | `torchsky.catalogs` takes Arrow batches; reading Parquet stays at the application boundary |

---

### 9.6 Candidate cells for the rest-frame test

*Measured* on 22 Nov: every cell of zensus 20261019 was read (redshift and class columns only; `zensus_cells.py`, results in
`/arc/projects/ots/adass2026/onesky_v3/zensus_cells/`). "Reliable" means a spectroscopic redshift with `wspec` at least 0.9: 62.9 million
over the sky, of 76.5 million with a value. The median cell holds 76 reliable galaxy redshifts below 0.6; one cell in ten holds more than
3,000. SPHEREx counts are detector images that contain the cell centre, from the archive's metadata, release plus quick release 3.

| Cell (order 5, nested) | Centre (RA, Dec) | Ecliptic latitude | Reliable redshifts below 0.6 / all | SPHEREx images | Sharper instruments | Remarks |
|---|---|---|---|---|---|---|
| 6814, COSMOS | 150.47, +2.39 | −9° | 38,512 / 95,827 | 289 | HST, JWST, HSC and the rest of our ladder | Most redshifts (three quarters from one deep compilation, so mostly faint); thinnest SPHEREx coverage and the brightest zodiacal light; the competing paper's field |
| 2856, Extended Groth Strip | 214.20, +52.80 | +60° | 13,001 / 33,852 | 426 | HST, JWST | DESI, DEEP2 and DEEP3; one of zensus's two validation fields |
| 2538, ELAIS-N1 | 241.88, +54.34 | +72° | 9,522 / 25,660 | 505 | HSC deep | Mostly DESI |
| 2901, north ecliptic pole | 267.19, +66.44 | +89° | 6,493 / 22,278 | about 29,600 (28,700 deep) | Euclid's northern deep field (not checked what is public) | SPHEREx deep field: a hundred times the exposures. Galactic latitude +31°. Which surveys supply the redshifts was not listed |

**Reading.** The first test wants many anchors that SPHEREx actually detects, a sharper instrument to check against, and a cost that
allows many trials. The Groth Strip cell is the cheap one at the depth the whole sky has; the pole cell is where depth shows what the
decoder can resolve. zensus has no magnitudes, so "detected by SPHEREx" is not known per row; redshift below 0.6 stands in for it.
*Estimates, not measured:* cut-outs of half a degree are about 6 MB each (the point-spread-function table travels with every cut-out),
so about 3 GB for the Groth Strip and about 170 GB for the pole.

---

## 10. The competing representations, run under the same protocol

We do not compare with numbers quoted from papers on other data. Each competing representation is implemented and run on our exposures,
under protocol version 1, with the same held-out exposures.

| | Ours | Spectro-Spatial Survey Fusion | GalaxyGS |
|---|---|---|---|
| Sky | positive Gaussian items, fixed count, 12 bumps (dictionary with shift: step 3) | positive Gaussians grown and pruned; 32 learned templates on 96 knots with a shift per component | Gaussians with spectra confined to a principal-component basis from reference spectra; separate stellar and dust populations; an attenuation field |
| Instrument | learned kernel, throughput, registration, background, noise | given: point-spread function as a signed Gaussian mixture, header astrometry, background subtracted beforehand | none in the paper |
| Rendering | kernel levels, items at exact positions | closed form | 3-D splatting with opacity |
| How it is run here | as is | their representation and optimiser, with a point-spread function per filter supplied to it as a Gaussian mixture (fitted to the official JWST model and, as a second arm, to our learned kernel), header astrometry and a pre-subtracted background | its spectral parameterisation and its two-population geometry as arms inside our instrument model, since it has no instrument model and its 3-D geometry needs viewpoints the sky does not give |

**Axes of comparison.**

| Axis | Measure |
|---|---|
| Quality | held-out $\chi^2/N$ per brightness bin and per filter, paired; flux against the official mosaic; worst point-source residual; held-out filter prediction (their own test: they report 28 to 603 on source pixels and flux ratios of 0.45 to 1.16) |
| Resolution | cross-instrument prediction of a sharper instrument; residual power by angular scale |
| Uncertainty | coverage of calibrated intervals per brightness bin on held-out exposures; half-difference pulls. The competing papers give no uncertainty, so their residual scatter is used as their implied error |
| Scalability | GPU-hours and peak memory per square arcminute and per million pixels, at equal held-out score; number of sky parameters per unit area |
| Generalisation | prediction through an instrument never fitted (their HSC test; ours HST → JWST and JWST → HST); a filter never fitted; a new exposure under different conditions |

Being fair to them matters as much as beating them: where their choice is better (their cost per pixel, their spectra, their adaptive
population) it will show, and it tells us what to adopt.

**State of the two comparators (22 November).**

- *Spectro-Spatial Survey Fusion.* Their released snapshot (github.com/GeorgeVassilakis/survey-fusion-paper-code, Apache-2.0) was read, not
  run: it is tied to SDSS (data loaders, the point-spread-function eigenimages, the noise model, fused GPU kernels sized for their run).
  The comparator is an independent re-implementation of the representation and of the recipe, with every setting taken from their
  configuration (appendix D). Its renderer was checked against a separately written dense sum: agreement to $8\times10^{-5}$ of the peak
  (*measured*). The first three runs on SMACS ran out of GPU memory; fixed and relaunched 22 Nov, 23:32 UTC (appendix A.6).
- *GalaxyGS.* No public code was found (searched: the paper, GitHub by title, method name and authors). Its task, predicting a galaxy from a
  viewpoint that was not observed, has no counterpart on the real sky, which is seen from one place; a head-to-head on its own benchmark
  would need a 3-D version of our model and is not planned. What is comparable is tested as arms inside our instrument model: spectra confined
  to a low-dimensional basis with bounded scores, two populations with their own geometry, staged fitting. Not yet built.

---

## 11. Order of work

### 11.1 Under the formulation of 26 November (section 2)

Nothing is launched until Seb says so. No test is on a 20-arcsecond box: the smallest bed is one full detector footprint of each
instrument in the fit. Each test states what it says about the target of section 2.1.

| # | Question | Test bed | Measure | If it fails |
|---|---|---|---|---|
| 1 | Does a signed pyramid hold a diffraction-limited response, a seeing-limited one and an undersampled one, and how fast is (F8)? | the official point-source images of NIRCam (both channels), WFC3/IR, SPHEREx (441 zones per detector) and one ground camera; one full detector each | error at most $10^{-3}$ of the peak; microseconds per pixel visit on one GPU | compact parts read from tables at exact offsets (built), the pyramid kept for everything wider. If the speed is not within a factor of 10 of the estimate, the costs of section 2.11 are withdrawn |
| 2 | Does a shared decoder pay? | real exposures at full detector footprint (SMACS, the LMC) | held-out score against the number of numbers in the sky table: learned rows against free rows | free rows with learned templates (the sky of version 3); latents only as compression after the fit |
| 3 | Does the form hold a whole SPHEREx cell, in the rest frame? | the Extended Groth Strip cell (section 2.12): all its SPHEREx exposures, catalogue rows as seeds and measurements, one sharper survey | held-out SPHEREx exposures; held-out redshifts with their intervals; against the per-pixel fit of six fixed spectral vectors | rows without the population (F5): redshifts at sources only |
| 4 | Does the update network reach the optimiser's sky? | tiles it never saw | held-out score after 1, 3 and 5 passes against a long direct fit; the same sky from two starts | a direct fit with the exact flux step; the network kept as a start only |
| 5 | Does the response learn its structure at detector scale, in the frame of each cause? | exposures at other detector positions, rotations, epochs and seeing; ground data included | held-out exposures | none: this is the instrument; only a slower route |
| 6 | Deeper? More resolved? | a quarter of the exposures against three quarters; two half skies | depth at equal exposure time; coherence of the two halves against spatial frequency (`onesky_review.md`, section 2.3) | the project's claim is withdrawn, not the model |

Tests 1 and 2 need no new data. Test 3 needs the Groth Strip cell: 18 cut-outs and one full frame are in hand; the whole cell is about
3 GB (*estimate*). Tests 4 to 6 need area and a ground instrument: COSMOS exposures, not downloaded.

### 11.2 Before 26 November (appendix E), kept for the record

Steps of this table that were run on 20-arcsecond boxes are stopped. Steps 4, 5 and the adaptive population, which decide scale, were
never started; they are now parts of section 2.

Each step is scored on real exposures. Synthetic checks are limited to the numerical accuracy of the operator.

| # | Build | Gate |
|---|---|---|
| 1 | Compact items at exact positions; extended items point-sampled with a cubic read | Operator error below $10^{-3}$ (passed). SMACS: worst F090W point-source residual from 0.26 to below 0.05; held-out score not worse in any bin |
| 2 | Cross-instrument test (HST → JWST, JWST → HST, joint) and a held-out filter | Run 22 to 23 Nov (appendix A.7). JWST → HST and the joint fit are scored: both lose to each instrument fitted alone, and the spectrum between filters is the suspect, which moves step 3 forward. HST → JWST fails the gate even with the registration given (4.9 against 1.65 at F150W): the HST-only sky holds nothing usable below HST's resolution. Gate: an HST sky predicts held-out JWST at 0.9 and 1.5 micrometres no worse than the official JWST mosaic does; a JWST sky predicts held-out HST as well as HST's own fit. The loss on bright JWST pixels in joint fits (headline 2.35; 13.7 against 6.5 at signal-to-noise 50 to 200) is re-measured by the two joint runs |
| 3 | Wavelength: shared learned dictionary with a shift per item; NIRSpec shutters, then NIRISS slitless | Held-out spectra predicted; held-out filter better than with 12 bumps |
| 4 | Reading scales and tiles: outer levels read items merged at their own pitch; several tiles with one instrument model | Cost per instrument follows its pixels; one NIRCam footprint; LMC tiles beat the pipeline at equal budget |
| 5 | Flux step and the blur floor on the sky | The fit stops by a criterion; the dilation rule removed without loss |
| 6 | Calibrated intervals (section 8) | Coverage per brightness bin |
| 7 | COSMOS with ground instruments; compression of the item list in the rest frame | — |
| C | The two competing representations under the protocol (section 10), in parallel with steps 1 to 3 | Every axis of section 10 filled |
| L | The likelihood as one replaceable module; levels N2 and N3 of appendix E.5 first | Held-out log-density improves; the score against the fixed pipeline error does not get worse. 24 Nov: blank-sky noise plus photon noise from the model's signal (appendix E.11), not yet a module |
| S | Re-open the pruned slots (kernel across the detector and across the band, drifts in time, distortion) behind learned scales | Tested on a full detector and on a field with many epochs, not on a 20-arcsecond box. Built 24 Nov as one state with three decoders (appendix E.11); first fits are still on 20-arcsecond boxes (LMC: eight dates, 28 visits) |
| T | Time: variable and moving items | LMC stars across epochs: proper motions against Gaia |
| Z | Items as a few learned latents (appendix E.8): Z0 after the fit, then Z1 inside it | The held-out score against the number of latents; Z1 no worse than free spectra at the $d$ where Z0 flattens. Z1 built 24 Nov (appendix E.11), fits running (A.12) |
| R | The rest frame with anchors (appendix E.9): rows of zensus as seeds and as the convention for the shift; then rows as measurements | One HEALPix cell with dense spectroscopy: held-out redshifts recovered, their intervals calibrated; catalogue rows predicted |
| X | SPHEREx (section 9.4): cut-outs, loader, response-only test against a JWST sky, then the joint fit | Held-out SPHEREx exposures predicted in the LMC field; item spectra at resolving power 40 checked against NIRSpec where it exists |

---

## 12. Questions on which criticism is wanted

**On the formulation in force (section 2), 26 November.** Open with Seb: (a) the ten instruments and the field of 2 square degrees
(COSMOS is the obvious one; none of it is downloaded); (b) calibrated inputs first, or raw from the start as version 2 said. Criticism
most wanted: the four bold elements of section 2.0, and whether the population (F5) is the right way to hold structure across scales.
Question 2 below is answered by (F1); questions 8 and 9 are answered by (F6) and (F8) if test 1 of section 11 passes.

**Questions written for the earlier formulation (appendix E); most still stand.**

1. **The common-blur degeneracy.** Is a declared floor on item sizes, with positive kernels left free, enough to make the split between sky
   and kernel unique in practice when unresolved sources are present? What is the cleanest proof or counter-example?
2. **One shape per item at every wavelength.** It is what transfers resolution across wavelength (section 5) and it is false for real
   galaxies. What is the least restrictive replacement that keeps positions pinned across filters?
3. **The spectral dictionary with a shift.** With broad-band imaging only, shift and template mix are nearly degenerate. Which spectra, and
   how many, make the rest-frame reading identifiable? Is there a parameterisation in which the degenerate direction is explicit?
4. **Positivity bias.** A non-negative sky is biased upward in empty regions and its error is asymmetric. Is there a formulation that keeps
   positivity of the sky while letting noise be fitted symmetrically (for instance positivity on scales, not on amplitudes)?
5. **The zero level** when no blank sky exists in the field. Is there any convention better than "tied to the data median" before many
   tiles are available?
6. **Diffraction spikes with one roll angle.** Without a second orientation, is there a data-driven way to assign a spike to the kernel
   rather than to the sky, other than the fact that it repeats around every bright source?
7. **Conformal intervals with spatially correlated residuals.** What is the right exchangeable unit, and how many held-out exposures are
   needed for a useful guarantee per brightness bin?
8. **Rendering.** Is there a formulation of $K_e(\boldsymbol u;\Sigma)$, the kernel with size as a coordinate, that a network can represent
   directly with the scale-space consistency $\partial K/\partial t=\tfrac{1}{2}\nabla^2K$ built in, so that no level tables are needed?
9. **Scaling.** The competing paper fits 873 million pixels in 8 GPU-hours with a given, nearly Gaussian point-spread function. What is the
   cheapest exact treatment of a structured, learned kernel with wings to 10 arcsec?
10. **A learned noise model that cannot eat the signal.** With the sky and $q_e$ both free, what structure (training $q_e$ on held-out
    pixels only, hierarchical bounds, calibration frames) guarantees that a misfit of the sky is not explained away as variance?
11. **Keeping the flux step convex.** Which families of $q_e$ beyond Poisson and fixed-variance Gaussian keep the fit of the fluxes convex,
    or reducible to a short sequence of convex problems?
12. **What would falsify the approach?** Our list: adding an instrument makes another instrument's held-out prediction worse and no
    diagnosis by angular scale explains it; a sharper held-out instrument is predicted no better than by interpolating the blurrier one;
    the learned kernel does not converge to the same function from disjoint halves of the data.

---

## Appendix A. Past experiments

Numbers are mean squared held-out residuals in units of the noise (1 is ideal, lower is better) unless said otherwise. "Headline" is
signal-to-noise 5 and above. Sources: `onesky_v1.md`, `onesky_v2.md`, the handoff of 21 Nov, and the harness reports under
`torchsky-harness/campaigns/continuous_sky/`. Work before 12 November (the `smacs_four`, `opjoint` and `fieldop` series) is summarised in
`docs/continuous-sky-recap-2026-11-06.md` there and was not re-read for this document.

### A.1 Version 1, 12 November: the photon mixture (design only)

Sky and instrument both as clouds of non-negative Gaussian blobs in position, log wavelength and size; a datum as a double sum of closed-form
overlaps; the blur degeneracy as a translation along the size axis; a convex flux step with blobs added at residual peaks; nested HEALPix
cells as the key; a ladder from one SMACS box to the whole sky. It also reviewed the earlier formulation and found eight restrictions, of
which these are still open: wavelength treated as second class; one resolution per patch; the blur convention enforced on the instrument
side; kernel positivity as an undeclared approximation.

### A.2 Version 2 and its first tests, 13 November

Version 2 added raw inputs (ramps, calibration frames as exposures of trivial scenes), items with a learned profile, an ensemble predictor of
fine scales from coarse ones scored by a proper scoring rule on held-out pixels, and three separate products (measured sky, predicted
continuation, surprise map). Two tests ran the same day:

- *Representations with no instrument* (one synthetic 256 × 256 image; error against truth in noise units at 5,000 fitted numbers): pixel
  grid 2.79; hash-grid field 1.13; Gaussian items 0.43 to 0.86 (two codes); learned-profile items 1.10 to 1.14. Continuous size was kept; the
  learned profile was dropped by its own rule.
- *Rendering through a kernel* (stand-in kernels from a hexagonal pupil; target $10^{-3}$ of the peak): positive Gaussians on a pyramid
  failed ($3\times10^{-3}$ to $10^{-2}$, half of the spike signal); signed weights reached about $10^{-3}$; sampling the item passed for
  smooth extended profiles and failed for point sources (0.03 to 0.27), which need the kernel at the exact offset. Conclusion at the time:
  signed pyramid, exact offsets for compact light, sampling for extended light. The exact-offset part was not built until 22 November.

Never run from version 2: ramps, calibration frames, the predictor across scales, the surprise map, train-then-apply.

### A.3 Items on real data, 14 to 18 November

SMACS NIRCam, 200 GPU-minutes per fit, items rasterised onto the grid the old renderer read.

- Grid sky: 2.3 to 3.4 times the official mosaic's flux inside 1 arcsec, half of the kernel beyond 2 arcsec. Items: 1.06 to 1.16, then 0.98
  to 1.00 with wide items allowed; 90% to 97% of the kernel inside 2 arcsec, core widening with wavelength.
- Items against the official pipeline, paired: −0.141 at signal-to-noise 1 to 5, −0.103 at 5 to 20, −0.095 at 20 to 50 (all intervals
  exclude zero); level at 50 to 200; headline −0.133 [−0.270, −0.005].
- Where items lose to the grid: the wings of a few bright stars (one star carries 96% of the excess in a short-wavelength exposure).
- Dropped by a test each: a signed smooth grid under the items; moving faint items to positive residuals (+0.29); a rule tying the zero
  level to model-declared empty pixels (+0.42 and 16% flux bias at long wavelengths).
- Scorer artefact found: the protocol's optional background offset, fitted on the faintest mosaic pixels, hands a negative offset to any
  model that does not follow the held-out exposure's own noise. Scores without it are used.
- JWST and HST in one fit (18 Nov): learned HST throughput 5% below JWST's; held-out JWST unchanged within errors in one fit, but worse on
  bright pixels in three later joint fits (headline 2.35; 13.7 against 6.5 at signal-to-noise 50 to 200). Not diagnosed.
- LMC, one tile, 200 minutes: official pipeline 4.13, items 2.73, grid 2.89 in the headline. With ten tiles in one fit at the same budget
  both were worse than the pipeline: the limit was steps per tile.
- Count-rate input with a learned gain per pixel: recovers the flat with correlation 0.40 to 0.50 (noise limit 0.56 to 0.67); headline 2.48
  against 1.95 for its calibrated twin; neither adopted nor dropped.

### A.4 The minimal model and its move into torchsky, 18 to 21 November

Thirteen finished fits were read for which learned terms the data kept. Kept: kernel per (instrument, filter) with a per-exposure code,
throughput per (instrument, filter), gain, affine, quadratic background, stripes, noise scale and floor. Pruned (learned scale near
$10^{-6}$): kernel and throughput across the detector and with time, distortion fields, a detector pattern. All evidence from 20-arcsecond
boxes. The pruned model was moved into `torchsky.map.exposure_fit` with bit-identical fitted states (66 of 66 tensors). Two seeds of the
minimal model on SMACS: headline 1.646 and 1.819 against 1.822 for the official pipeline (four-seed reference 1.68 ± 0.11).

### A.5 The curvature uncertainty, 18 to 22 November

- Known-truth problem: pulls of the fit-plus-one-step sky have rms 0.96 to 1.10; the optimiser's own sky is biased by about 1.5 standard
  deviations in empty regions and under-dispersed.
- Real SMACS half fits: the first solver stalled (a preconditioner probed in a chip gap; nearly collinear background terms in single
  precision). A second solver converged (relative residual $2.5\times10^{-3}$ and $1.1\times10^{-3}$).
- Half-difference of the two products on the brightest 10% of pixels: pull rms 3.1 to 6.3 where 1 is asked; flux scales differing by
  −1.4% to +3.1% and positions by up to 7 milliarcseconds between the two fits. With a calibration term from the source-to-source spread:
  0.67 to 0.87 at long wavelengths, 1.5 to 2.9 at short wavelengths. The curvature holds the instrument fixed; what two fits disagree on
  dominates on sources.
- 22 Nov: the converging solver, a balanced half split and the calibration term were moved into torchsky and reproduce the prototype
  bit for bit on the known-truth problem (23 iterations where the first solver needed 60; pulls unchanged at 0.98).

### A.6 Step 1, 22 November

Section 6. The operator gate passed. The library path then ran on real files for the first time (short runs: 123 exposures loaded in
112 s; baseline 2.2 s per step and 7.7 GB on the GPU; new renderer 4.3 s per step before a speed-up; 64% to 70% of the items are compact).
Launched 22 Nov, 18:12 UTC, on SMACS, 200 GPU-minutes each unless said, scored by protocol version 1:

| Run | What |
|---|---|
| `lib_base_s0`, `lib_base_s1` | the baseline through the library, two seeds |
| `lib_direct_s0`, `lib_direct_s1` | the new renderer, two seeds |
| `lib_direct_s0_400m` | the new renderer at 400 minutes (about the baseline's number of steps) |
| `lib_direct_floor02_s0` | the new renderer with the item floor halved to 0.008 arcsec |
| `lib_base_noF200W`, `lib_direct_noF200W` | no F200W exposure in training; F200W predicted (the held-out-filter test) |
| `ssf_11ep` | the Survey-Fusion comparator, 11 passes over the pixels as published (about 9,000 steps here, so its growth phase, which they stop at step 15,000, never ends) |
| `ssf_40k` | the same for 40,000 steps: its whole published schedule (growth to 15,000, position step decayed by 30,000) plus 10,000 steps |
| `ssf_40k_noF200W` | the same with F200W held out |

Short run of the comparator (24 exposures, 800 steps): the official JWST point-spread function is fitted by 40 signed Gaussians to a
relative error of 0.5% to 1.2% (their acceptance gate is 1.5%); about 1.1 s per step on a 10.75 GB GPU slice; components grew from 60,000
to 95,868 in three events.

**First results (22 Nov, 21:40 UTC): the library baseline, and a flaw in how it was being scored.** By the protocol's table the two
library fits score 1.97 and 2.16 in the headline, against 1.81 for the official pipeline and 1.65 and 1.82 for the prototype's two fits;
below signal-to-noise 50 the library equals the prototype to the third decimal, and the whole gap is above 200 (199 and 222 against 75
and 96). Cause, *measured*: the protocol's masks were built on an older calibration of the files. The files now flag more pixels
(saturated cores, jumps), torchsky's loader drops flagged pixels, the prototype kept them. So 0.33% of the headline pixels (5.2% of those
above 200) are scored without the library fit ever having seen them. On the pixels the loader kept, identical for every method:

| Method | <1 | 1–5 | 5–20 | 20–50 | 50–200 | >200 | Headline (≥5) |
|---|---|---|---|---|---|---|---|
| Official pipeline | 1.193 | 1.092 | 1.106 | 1.235 | 6.27 | 58.6 | 1.640 |
| Prototype, seed 0 | 1.177 | 0.972 | 1.020 | 1.145 | 5.76 | 68.5 | 1.551 |
| Prototype, seed 1 | 1.181 | 0.976 | 1.022 | 1.139 | 6.44 | 71.9 | 1.607 |
| Library baseline (`lib_base_s0`) | 1.177 | 0.972 | 1.018 | 1.153 | 5.24 | 38.2 | 1.435 |

(No offset fitted; 1,428,568 headline pixels.) Consequences: every library run and the comparator, which reads the same loader, must be
compared on this common set; the protocol's table alone understates them. Whether the loader should keep saturated-flagged cores is a
separate decision, not taken.

**All seven 200-minute fits (22 Nov, 23:30 UTC), on the common pixels.** Tool: `score_common.py` (harness), which scores every method on
the protocol's pixels that the loader kept and that every listed method predicted, with a 68% interval from a bootstrap over the 12
dither groups and the paired difference from the official pipeline (negative = better than the pipeline).

| Method | Steps | <1 | 1–5 | 5–20 | 20–50 | 50–200 | >200 | Headline (≥5) | Headline minus pipeline |
|---|---|---|---|---|---|---|---|---|---|
| Official pipeline | | 1.193 | 1.092 | 1.106 | 1.235 | 6.27 | 58.6 | 1.640 [1.51, 1.80] | |
| Prototype, seed 0 | | 1.177 | 0.972 | 1.020 | 1.145 | 5.76 | 68.5 | 1.551 [1.37, 1.71] | −0.090 [−0.27, +0.05] |
| Prototype, seed 1 | | 1.181 | 0.976 | 1.022 | 1.139 | 6.44 | 71.9 | 1.607 [1.49, 1.74] | −0.033 [−0.15, +0.06] |
| Library baseline, seed 0 | 3,557 | 1.177 | 0.972 | 1.018 | 1.153 | 5.24 | 38.2 | 1.435 [1.34, 1.53] | −0.205 [−0.33, −0.11] |
| Library baseline, seed 1 | 3,632 | 1.181 | 0.970 | 1.022 | 1.180 | 6.74 | 44.5 | 1.563 [1.46, 1.67] | −0.077 [−0.20, +0.02] |
| New renderer, seed 0 | 2,235 | 1.184 | 0.974 | 1.030 | 1.166 | 6.90 | 105.9 | 1.741 [1.45, 2.07] | +0.100 [−0.17, +0.38] |
| New renderer, seed 1 | 2,093 | 1.194 | 0.972 | 1.033 | 1.198 | 6.34 | 52.3 | 1.568 [1.47, 1.68] | −0.073 [−0.19, +0.03] |
| New renderer, item floor halved | 2,397 | 1.185 | 0.970 | 1.026 | 1.166 | 5.57 | 38.9 | 1.467 [1.37, 1.57] | −0.173 [−0.31, −0.06] |

Headline per filter, same pixels:

| Method | F090W | F150W | F200W | F277W | F356W | F444W |
|---|---|---|---|---|---|---|
| Official pipeline | 2.562 | 1.648 | 1.367 | 1.499 | 1.572 | 1.921 |
| Prototype, seeds 0 / 1 | 1.440 / 1.827 | 2.041 / 1.705 | 1.540 / 1.552 | 1.251 / 1.292 | 1.181 / 1.252 | 1.315 / 2.216 |
| Library baseline, seeds 0 / 1 | 1.494 / 1.704 | 1.633 / 1.660 | 1.426 / 1.606 | 1.279 / 1.305 | 1.188 / 1.298 | 1.427 / 1.724 |
| New renderer, seeds 0 / 1 | 1.353 / 1.614 | 1.527 / 1.513 | 1.517 / 1.552 | 1.402 / 1.428 | 1.331 / 1.332 | 4.424 / 2.215 |
| New renderer, item floor halved | 1.529 | 1.334 | 1.504 | 1.359 | 1.271 | 2.026 |

Reading, all *measured*:

1. *Below signal-to-noise 50 every learned fit agrees with every other and beats the pipeline*, and the intervals exclude zero:
   −0.120 [−0.13, −0.11] at 1 to 5, −0.087 [−0.10, −0.07] at 5 to 20, −0.04 to −0.09 at 20 to 50.
2. *Above 50 the methods are not separated.* Two seeds of one method differ by 0.13 in the headline, as much as any two methods, and the
   paired intervals at 50 to 200 all contain zero. One exception: above 200 the library baseline is better than the pipeline in both seeds
   (−20 [−28, −11] and −14 [−21, −5]). Twelve dither groups and two seeds are too few to rank the learned fits on bright pixels.
3. *The library equals the prototype* (it is the same model): 1.44 and 1.56 against 1.55 and 1.61. The move into torchsky lost nothing.
4. *The new renderer does not beat the baseline at equal time.* It makes 60% of the baseline's steps in 200 minutes (5.0 to 5.7 s per
   step against 3.3). It is better where the pixels undersample the instrument (F090W 1.35 and 1.61 against 1.49 and 1.70; F150W 1.51 to
   1.53 against 1.63 to 1.66; 1.33 with the item floor halved), worse from F277W to F444W (1.33 to 1.43 against 1.19 to 1.31), and F444W
   is unstable from seed to seed in every method (1.3 to 4.4). Whether the long-wavelength loss is unfinished convergence is what the
   400-minute run answers; it is not yet known.
5. *F444W needs a look of its own*: the prototype (2.2), the baseline (1.7) and the new renderer (4.4, 2.2) each have a seed that fails
   there. Not examined.

**The new renderer at 400 minutes (23 Nov, 01:09 UTC; 4,249 steps).** On the common pixels: headline 1.325 [1.27, 1.38], against the
baseline's 1.435 and 1.563 at 200 minutes; paired difference from baseline seed 0: −0.110 [−0.16, −0.06]. By class: 5 to 20 1.017, 20 to
50 1.140, 50 to 200 4.04 (baseline 5.24; difference −1.2 [−1.9, −0.6]), above 200 29.4 (38.2). Per filter: 1.339, 1.355, 1.343, 1.280,
1.215, 1.381 from F090W to F444W: the best or equal best in every filter, and F444W no longer fails. So the long-wavelength loss at 200
minutes was unfinished convergence (same seed: 1.741 at 200 minutes, 1.325 at 400). *Not yet a fair win*: it had twice the baseline's
time. The baseline at 400 minutes (`lib_base_s0_400m`) was launched 05:10 UTC to settle it.

**F200W held out of training** (32 exposures; the protocol's table, which includes the pixels the loader masked; no common-pixel score yet
because these runs wrote no side files):

| Method | 1–5 | 5–20 | 20–50 | 50–200 | Headline (≥5) |
|---|---|---|---|---|---|
| Library baseline | 1.014 | 1.247 | 3.82 | 29.3 | 3.86 [3.60, 4.13] |
| New renderer | 1.006 | 1.150 | 2.88 | 21.6 | 3.51 [3.24, 3.80] |

Here the new renderer is ahead in every class from 5 to 200 and the intervals of the two do not overlap from 5 to 50. For scale: with
F200W in training its headline is 1.4 to 1.6, so predicting a filter never seen costs a factor of about 2.4; the competing paper reports
28 to 603 on source pixels for its own held-out band. Above 200 both are above 1,200, which mixes the masked cores with a real failure
on the brightest pixels; not separated yet. Not examined: which kernel and flux factor the library applies to a filter it never fitted.

**The comparator: three failures, one cause, fixed.** `ssf_11ep`, `ssf_40k` and `ssf_40k_noF200W` all stopped between steps 1,400 and
1,500 with the GPU slice (10.75 GB) full, at 112,000 to 119,000 components and 2.7 to 2.8 s per step (1.1 at the start). Cause,
*inferred, not measured*: its clones accumulate on bright cores and its pixel sampling favours bright pixels, so a piece of 1,000 sampled
pixels holds far more (pixel, component) pairs than the average. Fix in the comparator script (`--max-pairs`, 1.5 million): a piece with
more pairs is halved until it fits. The loss is a sum over pixels, so nothing else changes; on a small case the fitted parameters agree
to $5\times10^{-7}$ and the predictions to $2\times10^{-5}$ on a scale of 80 (*measured*). Relaunched 23:32 UTC:

| Run | What |
|---|---|
| `ssf3_11ep` | 11 passes, as published (about 9,000 steps; at 2.7 s per step, about 7 hours) |
| `ssf3_200m` | stopped at 200 minutes: the same time as our fits |
| `ssf3_11ep_noF200W` | 11 passes with F200W held out |

The 40,000-step runs are dropped: at the measured step time they would take 30 hours each on this GPU slice. That cost is itself a
result for the scalability axis of section 10, to be reported with the scores.

**First comparator result: equal time (`ssf3_200m`, 23 Nov, 03:36 UTC).** In 200 minutes it made 2,800 steps (3.4 of its 11 passes; 4.3 s
per step and rising; 120,000 components, its cap; 6.3 GB). On the common pixels, no offset fitted:

| Method | <1 | 1–5 | 5–20 | 20–50 | 50–200 | >200 | Headline |
|---|---|---|---|---|---|---|---|
| Survey Fusion, 200 min | 3.46 | 2.84 | 3.09 | 1.55 | 2.17 [1.95, 2.44] | 5.9 [5.2, 7.0] | 2.73 [2.35, 3.13] |
| Library baseline, 200 min, seeds 0 / 1 | 1.18 / 1.18 | 0.97 / 0.97 | 1.02 / 1.02 | 1.15 / 1.18 | 5.24 / 6.74 | 38 / 44 | 1.435 / 1.563 |
| New renderer, 400 min | 1.19 | 0.98 | 1.02 | 1.14 | 4.04 | 29 | 1.325 |
| Official pipeline | 1.19 | 1.09 | 1.11 | 1.24 | 6.27 | 59 | 1.640 |

Per filter (headline): Survey Fusion 1.33, 1.71, 2.70, 6.33, 3.30, 1.27 from F090W to F444W.

Two things, both *measured*:

1. **On bright pixels it is far better than we are**: 2.2 against 4.0 to 6.7 at 50 to 200, and 5.9 against 29 to 59 above 200, with
   intervals nowhere near overlapping. It is given the official point-spread function (as 40 Gaussians) and it piles components on bright
   cores; we learn a kernel and keep a fixed population. This is the largest gap on the board and it is against us. What to take from it,
   in order of how cheaply each can be tested: the official point-spread function as the *start* of our kernel (allowed by the rules: a
   warm start, not a constraint); the adaptive population of section 7.4; a kernel with more freedom in the core.
2. **On faint pixels it is far worse, and that is my adaptation, not their method.** The scorer's offset brings its faintest classes back
   (F277W at 1 to 5: 40.7 without the offset, 1.38 with it). I gave it "the median of the exposure's cut" as background; cuts of one box
   cover different parts of a cluster, so their medians are not one level, and the training exposures contradict each other at the faint
   end. Fixed in the comparator (`--fit-background 1`: one constant per exposure fitted with the field; a held-out exposure gets the
   median of its residual), stated as an addition in their favour. Relaunched 05:16 UTC at equal time: `ssf4_200m`,
   `ssf4_200m_noF200W`. The two 11-pass runs already going (`ssf3_11ep*`, at step 3,500 of 9,000, about ten more hours) keep the old
   background: their bright classes will be usable, their faint classes not.

**The comparator with a fitted background, equal time (`ssf4_200m`, 23 Nov, 09:22 UTC; 3,030 steps = 3.7 passes; 120,000 components).**
Fitted constants of the training exposures, in units of the band's median error: −4.3, −1.3, −0.1 at the 5th, 50th and 95th percentile,
so the median of a cut overestimates its background by up to four sigma, as suspected. On the common pixels:

| Method | <1 | 1–5 | 5–20 | 20–50 | 50–200 | >200 | Headline |
|---|---|---|---|---|---|---|---|
| Survey Fusion, 200 min, fitted background | 1.39 | 1.014 | 1.135 | 1.361 | 2.04 [1.87, 2.25] | 6.9 [6.0, 8.2] | 1.258 [1.23, 1.29] |
| Library baseline, 200 min, seeds 0 / 1 | 1.18 / 1.18 | 0.972 / 0.970 | 1.018 / 1.022 | 1.153 / 1.180 | 5.24 / 6.74 | 38 / 44 | 1.435 / 1.563 |
| New renderer, 400 min | 1.19 | 0.976 | 1.017 | 1.140 | 4.04 | 29 | 1.325 [1.27, 1.38] |
| Official pipeline | 1.19 | 1.092 | 1.106 | 1.235 | 6.27 | 59 | 1.640 |

Per filter (headline), Survey Fusion / our best fit: F090W 1.24 / 1.34; F150W 1.18 / 1.36; F200W 1.22 / 1.34; F277W 1.54 / 1.28;
F356W 1.32 / 1.19; F444W 1.15 / 1.38.

Reading, *measured*: (i) **in the headline the comparator is ahead of every fit of ours**, at equal time and at 3.7 of its 11 passes
(1.258 against 1.325 at best). (ii) The lead comes from the bright classes only: we are ahead at 1 to 5 (0.97 against 1.01), at 5 to 20
(1.02 against 1.14) and at 20 to 50 (1.14 to 1.18 against 1.36); it is ahead by 2 to 3 at 50 to 200 and by 4 to 6 above 200. (iii) By
filter it leads at F090W, F150W, F200W and F444W, and we lead at F277W and F356W; why the split falls there is not examined. (iv) Against the pipeline it is worse at 5 to 50 (+0.03, +0.13) where we are better (−0.09, −0.08).

**A filter never seen in training (`ssf4_200m_noF200W`, protocol table).** Headline on the 32 F200W exposures: Survey Fusion 42.7
[38.8, 46.1]; library baseline 3.86; new renderer 3.51. By class, Survey Fusion / new renderer: 5 to 20: 3.28 / 1.15; 20 to 50: 72 /
2.9; 50 to 200: 627 / 21.6. Its paper reports 28 to 603 for the same test on its own data, so the re-implementation behaves as the
original does. Here we are better by a factor of eleven: its 32 free templates on 96 knots are not constrained between the filters it
saw, our 12 smooth bumps are. The two results together say what each representation is: theirs fits what it has seen more closely
(given point-spread function, components added where the residual is), ours carries more across wavelength.

**The comparator's full published schedule (`ssf3_11ep`, 23 Nov, 16:20 UTC; 9,031 steps = 11 passes in 963 minutes; median background,
so only the bright classes are usable).** Metric: reduced chi-square χ²/N, common pixels. 50 to 200: 1.83 [1.65, 2.06] (2.17 at 200
minutes); above 200: 6.4 [5.5, 7.8] (5.9); 20 to 50: 1.42. Our official-start fit: 1.95 and 14.5 in 200 minutes, 1.81 and 10.6 in 400.
With F200W left out (`ssf3_11ep_noF200W`, 1,019 minutes, protocol table): headline 33.0 on F200W (42.7 at equal time; ours 3.2 to 3.9).
Cost: 16 to 17 hours against 3.5 to 7 for ours, on the same GPU slice; its step time ends above 7 s.

---

### A.7 Cross-instrument test and latent compression, 22 November (evening)

**Built in torchsky** (private; public names unchanged): a response-only fit, `_skyfit._fit_response_to_sky`. The sky of an earlier fit is
copied and held fixed; the kernel and throughput of every (instrument, filter) of the new exposures, their noise terms and their
per-exposure terms are fitted. A given sky fixes what a joint fit fixes by convention, so four conventions are off there: the throughput
keeps its mean (the learned mean log-throughput of a filter is then the flux offset between the sky and that filter's data, which is a
result); translations are not re-centred; background constants are free; the common-blur rule is off. New exposures are first registered
against the given sky by cross-correlation. Six tests (`tests/test_exposure_fit_response_only.py`); the baseline's reference step is
unchanged bit for bit.

Also built: a coarse registration whose reference is one visit, for an instrument fitted alone whose visits start several pixels apart.
*Measured* on the 59 HST training exposures: eleven visits found at 0.02 to 0.65 arcsec from the reference visit, with a scatter of 1 to
9 milliarcseconds inside each visit, and the offsets between visits agree with those found against JWST to about 15 milliarcseconds.

**Data.** The joint list of 18 Nov (135 NIRCam and 74 WFC3/IR exposures of the same box; F105W, F125W, F140W, F160W; epochs 2017, 2022
and September 2026), with 15 HST exposures now held out (one in four of each visit-and-filter group of three or more; `make_cross_splits.py`).
JWST held-out exposures are the protocol's. HST held-out exposures have no protocol mask; they are scored on identical pixels by
`score_cross.py`, in classes defined by HST's own fit, with one noise factor per exposure from blank sky.

**Runs** (launched 20:34 UTC; baseline renderer and new renderer for each):

| Run | Sky from | Fitted | Predicts |
|---|---|---|---|
| `x_hst_base`, `x_hst_direct` (100 min) | HST alone | sky and HST | held-out HST |
| `x_joint_base`, `x_joint_direct` (200 min) | JWST and HST | sky and both | held-out JWST and HST |
| `x_h2j_base`, `x_h2j_direct` (100 min, chained) | the HST fit, fixed | JWST's response only | held-out JWST. F150W lies inside HST's wavelengths and F090W half inside (it starts at 0.80 µm, HST's bluest filter here at 0.90); F200W and redder read coefficients that no HST datum constrained and are reported as extrapolation |
| `x_j2h_base`, `x_j2h_direct` (100 min, chained) | the JWST fit (`lib_base_s0`, `lib_direct_s0`), fixed | HST's response only | held-out HST |
| `lat_base_s0`, `lat_direct_s0` (chained) | the JWST fits | nothing | held-out JWST again with every item rebuilt from $d$ latents: principal directions $d$ = 1, 2, 3, 4, 6; learned bottleneck $d$ = 1 to 4; bottleneck over spectrum and widths $d$ = 2, 3, 4 (level Z0 of appendix E.8) |

**What to read from them.** (i) HST → JWST is the resolution test of section 5: a sky made from 0.13-arcsecond pixels, checked by an
instrument three to four times sharper that it never saw. The learned JWST kernel is free, so it is reported beside the kernel of the
JWST-only fit: a kernel that came out narrower than JWST's own would mean the HST sky is too smooth and the kernel is compensating.
(ii) The learned mean log-throughput per JWST filter is the flux scale between the two observatories as the sky model carries it; the
competing paper's held-out band has flux ratios of 0.45 to 1.16. (iii) JWST → HST against HST's own fit says what HST adds once JWST is
known. (iv) The joint runs re-measure the loss on bright JWST pixels with the library.

**Shortcuts in force.** One 20-arcsecond box. The throughput of the new instrument is free per filter, so absolute flux is not tested,
only reported. A static sky across nine years of HST epochs. The held-out terms of the latent variants are those fitted with the
uncompressed sky.

**Results so far (22 Nov, 22:25 UTC).**

*HST alone* (100 minutes, 59 exposures): both fits finished. Learned flux factors against the published curves: 0.996 to 1.016 over the
four filters. Learned kernel, radius holding half the light inside 0.5 arcsec: 79 to 90 milliarcseconds from F105W to F160W (81 to 93
with the new renderer). Held-out HST scores wait for the other two arms.

*Latent compression after the fit* (level Z0, JWST baseline fit, nothing refitted; protocol table, which includes the pixels the loader
masked, so read differences, not levels):

| Variant | Numbers per item | Headline | 5–20 | 20–50 | 50–200 |
|---|---|---|---|---|---|
| Uncompressed (re-predicted from the saved fit: identical to the original) | 17 | 1.972 | 1.087 | 1.155 | 5.70 |
| Principal directions, $d$ = 1 / 2 / 3 / 4 / 6 | 7 to 12 | 7.81 / 3.71 / 3.03 / 3.00 / 2.43 | 1.353 / 1.213 / 1.174 / 1.167 / 1.110 | 3.54 / 2.33 / 1.96 / 1.86 / 1.32 | 42.2 / 15.6 / 12.5 / 11.4 / 7.49 |
| Learned bottleneck, $d$ = 1 / 2 / 3 / 4 | 7 to 10 | 2.70 / 2.40 / 2.26 / 2.11 | 1.153 / 1.134 / 1.134 / 1.120 | 1.78 / 1.57 / 1.43 / 1.32 | 10.2 / 8.74 / 7.29 / 6.44 |
| Bottleneck over spectrum and widths, $d$ = 2 / 3 / 4 | 6 to 8 | 3.16 / 2.79 / 2.52 | 1.339 / 1.265 / 1.204 | 2.30 / 1.94 / 1.66 | 13.8 / 11.1 / 9.50 |

Reading: (i) a non-linear bottleneck is far ahead of a linear one: one learned latent does better than four principal directions.
(ii) Below signal-to-noise 20 the sky barely notices: four latents cost 0.03. (iii) Bright pixels pay: at 20 to 50, four latents cost
0.17. (iv) Putting the widths in the same latents costs more than the spectrum alone, so shape and spectrum are less tied than the
colours are among themselves. (v) None of this is the answer to "how few": the compression was trained on coefficients, not on what the
data see, and nothing was refitted. Level Z1 (the bottleneck inside the fit) is the test.

*The same compression on the new renderer's fit* (`lat_direct_s0`, 23:00 UTC), same table and caveats; its headline is dominated by the
masked cores, so the classes are the useful columns:

| Variant | 5–20 | 20–50 |
|---|---|---|
| Uncompressed | 1.099 | 1.168 |
| Principal directions, $d$ = 1 / 2 / 3 / 4 / 6 | 1.333 / 1.243 / 1.189 / 1.166 / 1.125 | 3.23 / 2.35 / 1.87 / 1.70 / 1.36 |
| Learned bottleneck, $d$ = 1 / 2 / 3 / 4 | 1.169 / 1.157 / 1.139 / 1.127 | 1.84 / 1.54 / 1.45 / 1.31 |
| Bottleneck over spectrum and widths, $d$ = 2 / 3 / 4 | 1.281 / 1.227 / 1.171 | 2.12 / 1.90 / 1.56 |

The pattern repeats on an independent fit: four learned latents cost 0.03 at 5 to 20 and 0.14 at 20 to 50; one learned latent equals
three principal directions; widths in the same latents cost more.

**Cross-instrument results (23 Nov, 00:35 UTC).** All eight runs finished.

*Held-out HST* (15 exposures in 13 groups; classes from HST's own fit, which favours it slightly; one noise factor per exposure, 0.75 to
0.91; identical pixels; 68% intervals over groups). Baseline renderer:

| Class | pixels | HST alone | JWST sky, HST response fitted | Joint |
|---|---|---|---|---|
| <1 | 344,217 | 1.058 | 1.128 | 1.069 |
| 1–5 | 75,703 | 1.146 | 1.274 | 1.169 |
| 5–20 | 30,801 | 1.464 | 3.10 | 1.89 |
| 20–50 | 5,221 | 5.23 | 41.8 | 9.42 |
| 50–200 | 1,005 | 88.4 | 958 | 178 |
| Headline (≥5) | 37,039 | 4.46 [3.73, 5.21] | 44.8 [39.7, 50.2] | 7.97 [7.60, 8.35] |
| Headline, new renderer | | 4.55 [3.84, 5.29] | 38.3 [33.5, 43.5] | 7.42 [7.22, 7.61] |

Headline per filter (baseline renderer), with the learned flux factor against the published curve in brackets:

| Filter | HST alone | JWST sky | Joint |
|---|---|---|---|
| F105W | 2.81 (0.998) | 75.7 (0.843) | 7.71 (0.951) |
| F125W | 3.15 (1.014) | 55.3 (0.828) | 8.17 (0.928) |
| F140W | 2.53 (0.997) | 45.8 (0.891) | 6.88 (0.940) |
| F160W | 7.27 (1.000) | 24.8 (0.951) | 8.92 (0.964) |

(Flux factors: "HST alone" is 1 on average by convention; in the joint fit NIRCam is 1 by convention, so 0.93 to 0.96 is HST's flux scale
against JWST's as the sky model carries it; the new renderer gives 0.965 to 0.980.) Learned HST kernel, radius of half the light: 79 to 90
mas alone, 77 to 99 joint, 94 to 103 on the JWST sky.

*Held-out JWST*, on the common pixels of A.6 (headline; difference from the JWST-only baseline, seed 0):

| Method | 5–20 | 20–50 | 50–200 | Headline | Minus JWST-only |
|---|---|---|---|---|---|
| JWST only, baseline, seeds 0 / 1 | 1.018 / 1.022 | 1.153 / 1.180 | 5.24 / 6.74 | 1.435 / 1.563 | 0 / +0.13 |
| Joint with HST, baseline | 1.047 | 1.313 | 9.79 | 1.944 [1.76, 2.12] | +0.51 [+0.42, +0.61] |
| Joint with HST, new renderer | 1.063 | 1.332 | 7.42 | 1.748 [1.63, 1.88] | +0.31 [+0.23, +0.41] |
| HST sky, JWST response fitted | 22 to 44 | 320 to 760 | 1,700 to 2,700 | 213 and 388 | invalid, see below |

Reading, *measured* unless said:

1. **JWST sky → HST registers well and still predicts badly.** Its translations agree with the joint fit's to 6.7 mas in the median (17
   at worst; an HST pixel is 130). The loss is ten times the HST-only score on bright pixels, worst at F105W and F125W, which lie between
   JWST's F090W and F150W, and least at F160W, which overlaps F150W; the flux factors follow the same order (0.83 to 0.95). *Inferred, not
   isolated by a test*: twelve spectral bumps fitted to six filters do not fix the flux at wavelengths between them, item by item, and one
   factor per filter cannot repair a per-item colour error. This is the case for the learned dictionary of step 3.
2. **The joint fit is worse on both instruments than each fitted alone**: +3.5 [+2.95, +4.05] on HST, +0.3 to +0.5 on JWST, from
   signal-to-noise 20 upward. The prototype had shown this on JWST; the library reproduces it. Not separated: fewer steps per exposure
   (170 exposures in 200 minutes against 111 in 200 and 59 in 100), the same spectral stiffness as in point 1, or the static sky across
   nine years of HST epochs.
3. **HST alone fits its own bright pixels poorly** (88 at 50 to 200, where JWST alone has 5 to 7). Not examined; HST's pixels undersample
   its kernel by more than JWST's do.
4. **HST sky → JWST: the registration failed, but that was not the main cause** (corrected 23 Nov, 05:00 UTC, by the control below; the
   first version of this point blamed registration alone). Against the joint fit, the JWST exposures ended a median 59 mas (two
   short-wavelength pixels) from where they belong, 46 of 123 beyond 100 mas; 14 were refused by the cross-correlation and left where the
   header put them; the long-wavelength detector is displaced as a block by 150 to 160 mas. Why this direction and not the other: the
   starting cross-correlation compares the exposure with the given sky *unblurred*; a sky made from HST alone has no reliable structure
   below HST's resolution (start error 74 mas in the median, against 13 mas for HST on the JWST sky); the fit then moved exposures by 24
   mas in the median, not enough.

**Control launched (00:34 UTC): `x_h2jk_base`, `x_h2jk_direct`.** The same HST sky and the same response-only fit, but every JWST exposure
starts at the translation the joint fit found for it, carried into the HST sky's frame (frame offset (+76, −175) mas from the 74 HST
exposures present in both fits, which agree to 6 to 7 mas); no search. This separates the question of section 5 (what a sky made from HST
holds at JWST's resolution) from the search for the registration. Built for it: an optional known-shift pair of header cards
(`TSSHIFTX`, `TSSHIFTY`, with two tests) and the runner's `--shifts-from`. Stated: the held-out exposures' starting translations also come
from the joint fit, which fitted them on those exposures' own pixels, as every held-out nuisance fit does.

**To build, found here:** registering a *sharper* instrument on a given sky needs the comparison made against the model's own prediction
(the sky through the kernel as learned so far), alternated with the kernel, and a refused exposure should fall back on its visit, not on
the header. The blurrier-on-sharper case (HST on a JWST sky; SPHEREx on any of them) works as is.

**Control result (23 Nov, 02:31 UTC): with the registration given, the HST sky still does not predict JWST.** The JWST exposures now end
12 to 14 mas (median) from the joint fit's positions, none beyond 60. Scores and kernels barely move:

| | First run | Control, baseline renderer | Control, new renderer | JWST alone | Official pipeline |
|---|---|---|---|---|---|
| F150W headline | 5.28 | 4.94 | 4.71 | 1.36 to 1.66 | 1.65 |
| F090W headline (half extrapolation) | 6.77 | 5.31 | 6.48 | 1.34 to 1.70 | 2.56 |
| Learned JWST kernel, half-light radius, F150W / F090W | 82 / 99 mas | 81 / 100 | 81 / 99 | 25 to 36 (joint fit) | |
| Learned flux factor, F150W | 0.945 | 0.946 | 0.952 | 1 (convention) | |

F150W by class, the one JWST filter wholly inside HST's wavelengths (control, baseline renderer / JWST alone / pipeline):
1 to 5: 1.050 / 0.978 / 1.082; 5 to 20: 1.19 / 1.02 / 1.11; 20 to 50: 4.15 / 1.34 / 1.50; 50 to 200: 69 / 11.7 / 10.9.

Reading. *Measured*: on faint pixels the HST sky predicts a JWST exposure slightly better than the official JWST mosaic does (1.05 against
1.08) and worse than JWST's own fit; from signal-to-noise 20 upward it fails by a factor of three and more; and the kernel the JWST data
choose on that sky has the width of HST's own kernel (81 to 100 mas against 79 to 90), three times wider than JWST's. The gate of step 2
(no worse than the official mosaic at 0.9 and 1.5 micrometres) fails. *Inferred, not isolated*: the wide kernel is the data's way of
discarding the fine structure of the HST-only sky, which means that structure, below HST's resolution, is not information: the fit puts
compact items (floor 16 mas) wherever the HST data allow, and JWST shows they are not where the light is. It is not an over-sharpened sky
traded against HST's kernel, since HST's kernel is the same in the joint fit (77 to 99 mas), where JWST fixes the sky's sharpness. So on
this field and with this model, a sky fitted from HST alone holds nothing usable beyond HST's own resolution: the answer to section 5
for one instrument alone is no. The claim that remains open is the weaker and more useful one: what many dithered exposures of one
instrument recover *up to* its optical limit, which needs a test where the truth is known at that scale (HST against JWST degraded to
HST's limit, or half of the JWST dithers against the other half).

Also to check: this result uses a sky that was fitted for 100 minutes with nothing discouraging structure the data do not support. The
uncertainty of section 8, or a penalty on unsupported sharpness, should make the HST-only sky *say* that it does not know; today it does
not.

Other results: to be added here.

---

### A.8 The kernel started from the official point-spread function, 23 November

Why: the comparator, which is *given* the official point-spread function, is two to five times better than us above signal-to-noise 50
(A.6). Seb's go-ahead, 23 Nov: test the official function as the *start* of our kernel. A start is allowed by the rules (physics as input
or warm start, never as a constraint): nothing holds the kernel there afterwards and every convention on it is unchanged.

**Built in torchsky** (private; public names unchanged; the baseline's reference step is unchanged bit for bit):
`_fit._start_target`, a `starts=` argument of `warm_kernel`, and `_skyfit._fit_sky_with_kernel_start`. The kernel field is fitted, before
the main fit, to the log of a given image of a point source per filter instead of the generic round profile. The image is read as its
point reflection (the kernel weights the sky at offset $+v$, and light from there lands at $-v$). Beyond the stamp (2 arcsec here) the
generic profile continues, joined in level. A stamp that matches no filter, or is not a positive square image, is refused. Four tests
(`tests/test_exposure_fit_kernel_start.py`).

Approximations, stated: one stamp per filter, the mean over the six wavelength nodes and over the detectors of the official model (STPSF
2.3.0, date of the observation, pixel response included, four times oversampled); detectors differ by 1.5% in pixel scale and their
stamps are averaged in pixel units. WFC3/IR is not started this way yet.

*Measured* before the runs: the kernel learned by the joint fit correlates only weakly with the official image in its azimuthal structure
between 0.08 and 0.55 arcsec (0.10 to 0.26 over the six filters, radial profile removed), in the best of the eight orientations; the four
orientations that exchange the detector axes are excluded (negative). So the learned kernel has not found the diffraction pattern, which
fits the size of the gap on bright pixels.

**Runs** (launched 05:55 UTC, JWST only, protocol split; 4,000 warm-start steps instead of 400):

| Run | Compare with |
|---|---|
| `ks_base_s0`, `ks_base_s1` (baseline renderer, 200 min) | `lib_base_s0`, `lib_base_s1` |
| `ks_direct_s0` (new renderer, 200 min) | `lib_direct_s0` |
| `ks_direct_s0_400m` (new renderer, 400 min) | `lib_direct_s0_400m` |

What decides: the classes above signal-to-noise 50 on the common pixels, paired, and whether the learned kernel stays near the official
one or leaves it.

*Measured* at the start of the four runs (06:03 UTC): the kernel field takes the official stamps in 4,000 steps (about 190 s on the GPU)
to a mean squared error of 0.012 to 0.028 in log density inside the stamp, that is 11% to 17% rms in density, over the six filters.

**Results of the three 200-minute fits (23 Nov, 09:33 UTC), common pixels.**

| Fit | Start | 5–20 | 20–50 | 50–200 | >200 | Headline |
|---|---|---|---|---|---|---|
| New renderer, seed 0 | generic | 1.030 | 1.166 | 6.90 | 106 | 1.741 [1.45, 2.07] |
| New renderer, seed 0 | **official** | 1.024 | 1.094 | 1.95 [1.70, 2.29] | 14.5 [11.7, 18.6] | **1.138 [1.12, 1.16]** |
| Baseline, seed 1 | generic | 1.022 | 1.180 | 6.74 | 44 | 1.563 |
| Baseline, seed 1 | official | 1.015 | 1.107 | 3.74 | 29 | 1.297 [1.21, 1.37] |
| Baseline, seed 0 | generic | 1.018 | 1.153 | 5.24 | 38 | 1.435 |
| Baseline, seed 0 | official | 1.015 | 1.136 | 6.70 | 63 | 1.595 [1.42, 1.76] |
| New renderer, 400 min (previous best) | generic | 1.017 | 1.140 | 4.04 | 29 | 1.325 |
| Survey Fusion, 200 min, fitted background | given, fixed | 1.135 | 1.361 | 2.04 | 6.9 | 1.258 [1.23, 1.29] |

Per filter (headline), new renderer with the official start / Survey Fusion: F090W 1.20 / 1.24; F150W 1.16 / 1.18; F200W 1.11 / 1.22;
F277W 1.22 / 1.54; F356W 1.12 / 1.32; F444W 1.05 / 1.15.

Did the kernel stay near the official one? Correlation of the learned mean kernel with the official image in azimuthal structure
(0.08 to 0.55 arcsec, radial mean removed), and rms difference in log density inside 0.3 arcsec, F090W to F444W:

| Fit | Correlation | rms log difference in the core |
|---|---|---|
| Joint fit, generic start | 0.04, 0.11, 0.26, 0.16, 0.12, 0.10 | 0.5 to 0.95 |
| New renderer, 400 min, generic start | −0.16, 0.19, 0.47, 0.44, 0.43, 0.29 | 0.8 to 1.4 |
| New renderer, official start | 0.61, 0.76, 0.84, 0.92, 0.94, 0.91 | 0.25 to 0.54 |
| Baseline seed 1, official start | 0.41, 0.69, 0.76, 0.91, 0.92, 0.89 | 0.36 to 1.2 |
| Baseline seed 0, official start (the one that got worse) | 0.25, 0.34, 0.39, 0.19, 0.03, 0.00 | 1.05 to 1.3 |

Reading, *measured* unless said:

1. **With the new renderer the official start is the largest single gain so far**: 1.741 to 1.138 for the same seed and time, bright
   classes divided by 3.5 (50 to 200) and by 7 (above 200), faint classes unchanged. It is the best fit on the board, ahead of the
   competing method in the headline (intervals [1.12, 1.16] and [1.23, 1.29]) and in every filter, level with it at 50 to 200, and still
   behind above 200 (14.5 against 6.9). **One seed**: two more and a 400-minute run are fitting.
2. **The kernel moved but did not leave.** It ends 25% to 54% rms from the official image in the core and keeps its diffraction pattern.
   Left to itself, with the generic start, the kernel never finds that pattern in 400 minutes.
3. **With the baseline renderer the gain is not reliable**: one seed gains (1.563 to 1.297), the other loses (1.435 to 1.595), and the
   one that loses is the one whose kernel left the official shape. In that fit the common-blur rule dilated the kernel by up to 2.34
   (1.00 in the seed that gained). *Inferred from this one case*: the rule, which the new renderer does not have, pushes a sharp kernel
   away from where it started.
4. The rule "physics as a start, never as a constraint" holds: nothing was held fixed, and the fit chose to stay near.

Launched 12:10 UTC: `ks_direct_s1`, `ks_direct_s2` (two more seeds), `ks_direct_noF200W` (F200W left out of training; its kernel then
comes from the start alone), `x_joint_direct_ks` (the joint fit with HST, new renderer, official start for NIRCam only).

**The same at 400 minutes (`ks_direct_s0_400m`, 12:54 UTC; 4,206 steps).** Headline 1.102 [1.09, 1.12]; 5 to 20: 1.012; 20 to 50: 1.059;
50 to 200: 1.81 [1.58, 2.14]; above 200: 10.6 [8.6, 13.7]; per filter 1.18, 1.12, 1.09, 1.11, 1.09, 1.03 from F090W to F444W. It confirms
the 200-minute fit (same seed) and gains a little more: against the generic start at 400 minutes, 1.325 to 1.102.

**Three seeds (15:50 UTC).** Headline of the new renderer with the official start, 200 minutes: 1.138, 1.178, 1.193 (seeds 0, 1, 2;
intervals about ±0.02 each), against 1.741 and 1.568 with the generic start and 1.258 for Survey Fusion. At 50 to 200: 1.95, 2.44, 2.42
(Survey Fusion 2.04); above 200: 14.5, 15.6, 19.3 (6.9). Per filter the three seeds are within 0.06 of each other. The result is firm:
ahead of the competing method in the headline in every seed, level or slightly behind at 50 to 200, behind above 200.

**F200W left out of training, with the official start (`ks_direct_noF200W`).** Headline on F200W 3.21 [2.96, 3.46], against 3.51 with
the generic start; by class 1.18, 2.72, 22.5 at 5–20, 20–50, 50–200 (generic: 1.15, 2.88, 21.6). The kernel of the unseen filter comes
from the start alone here, and it changes little: what limits a filter never seen is the spectrum, not the kernel.

**The joint fit with HST, official start for NIRCam only (`x_joint_direct_ks`).** No gain: held-out JWST 1.753 (1.748 without the
start), held-out HST 10.8 [9.7, 11.9] (7.42 without; HST alone 4.55). Per JWST filter, joint with start / JWST alone with start: F090W
1.32 / 1.20; F150W 1.97 / 1.16; F200W 1.91 / 1.11; F277W 1.85 / 1.22; F356W 1.49 / 1.12; F444W 1.30 / 1.05. The filters that suffer
most are those HST overlaps (F150W, F200W next to F140W and F160W). *Inferred*: HST's kernel, still started from the generic profile and
never having found its own structure, forces errors into the shared sky at those wavelengths. Test launched 15:59 UTC: `x_hst_direct_ks`
(HST alone) and `x_joint_direct_ks2` (joint), with WFC3/IR's kernel started from Anderson's published point-source images (mean over
nine positions, central 4 pixels each side, floored: beyond that radius a quarter of the published values are negative noise).

**HST's kernel started from its published images (19:38 UTC).** The kernel field takes Anderson's WFC3/IR images to a mean squared error
of 0.001 in log density. Metric: reduced chi-square χ²/N, headline; held-out HST from `score_cross.py` (classes from HST's own fit),
held-out JWST on the common pixels.

| Fit (new renderer unless said) | Held-out HST | HST, 50–200 | Held-out JWST | JWST, 50–200 |
|---|---|---|---|---|
| HST alone, generic start | 4.55 [3.84, 5.29] | 91 | | |
| HST alone, published start | 4.79 [3.88, 5.73] | 102 | | |
| JWST alone, official start | | | 1.138 | 1.95 |
| Joint, generic starts | 7.42 | 145 | 1.748 | 7.42 |
| Joint, official start for NIRCam only | 10.8 | 283 | 1.753 | 7.30 |
| Joint, published starts for both | 8.49 [7.89, 9.06] | 190 | 1.578 [1.48, 1.67] | 5.81 |
| Joint, baseline renderer, 200 / 400 min | 7.97 / 7.51 | 178 / 178 | 1.944 / 1.685 | 9.79 / 7.38 |

Reading: (i) the published start does nothing for HST alone (+0.25 [−0.2, +0.7]): HST's bright pixels are badly fitted whatever the
start, about 45 times worse than JWST's at the same class. (ii) In the joint fit, starting both kernels recovers part of the loss on
JWST (1.75 to 1.58) and doubling the time recovers part (1.94 to 1.69); neither brings the joint fit near the single-instrument fits.
(iii) So the joint loss is now attributed, *by elimination and not by a direct test*, to HST's own misfit entering the shared sky. HST's
pixel is 130 mas for a kernel about one pixel wide: sub-pixel registration (7 mas of scatter is 5% of a pixel), the pixel response and
the variation of the kernel over the detector all matter far more than for JWST. Not examined which.

Further results: to be added here.

---

### A.9 More spectral bumps in the joint fit, 23 November

A direct test of the inference of A.7 (the spectrum between filters). Every fit so far has 12 bumps over 0.7 to 5.3 micrometres, spaced by
0.184 in log wavelength, whatever the instruments (the HST-only fit too: its domain is the same). JWST alone puts six filters on them. The
joint fit puts ten, six of which lie between 0.8 and 1.7 micrometres on about five bumps: there an item has fewer coefficients than
fluxes. Runs (launched 06:03 UTC, baseline renderer, 200 minutes, same settings as `x_joint_base`): `x_joint_base_k24` and
`x_joint_base_k36` (24 and 36 bumps). Read: held-out HST and held-out JWST against `x_joint_base` and against each instrument alone. If
the joint loss shrinks with the number of bumps, the spectral basis is the cause and step 3 comes first; if not, the cause is elsewhere
(steps per exposure, the static sky across nine years). Stated: more bumps than filters leaves coefficients that only the smoothness of
the basis constrains.

**Result (23 Nov, 09:33 UTC): more bumps do not cure the joint loss.**

| Joint fit | Steps in 200 min | Held-out HST, headline | Held-out JWST, headline | JWST 5–20 | JWST 20–50 | JWST 50–200 |
|---|---|---|---|---|---|---|
| 12 bumps | 3,419 | 7.97 [7.60, 8.35] | 1.944 | 1.047 | 1.313 | 9.79 |
| 24 bumps | 2,550 | 12.4 [11.0, 13.7] | 1.938 | 1.091 | 1.378 | 8.84 |
| 36 bumps | 1,950 | 12.5 [10.9, 14.2] | 1.913 | 1.119 | 1.492 | 7.13 |
| Each instrument alone, 12 bumps | | 4.46 | 1.435 and 1.563 | 1.02 | 1.15 to 1.18 | 5.2 to 6.7 |

HST gets worse, JWST's headline does not move (faint classes worse, 50 to 200 better). So the inference of A.7, a spectrum too stiff
between filters, is **not supported** in the form tested. Not separated from it: with more bumps the fit makes fewer steps in the same
time (3,419, 2,550, 1,950) and has coefficients no filter constrains. What the three runs do show is a joint score that falls with the
number of steps, which points at convergence: the joint fit has 170 exposures against 111 and 59, at the same or a smaller number of
steps. Next test, not launched: the 12-bump joint fit at 400 and 800 minutes.

---

### A.10 Seb's list of suspects, 23 November: what was measured

Seb, 23 Nov: χ²/N may not be expected to be 1 where the source's own Poisson noise dominates, so compare with the expected distribution of
the residuals and use other metrics; name the metric in every table; show residual images; and a list of suspects (kernel resolution,
geometry, background, spatial variation, overfitting, flux conservation, HST against JWST treatment, non-linearities, time drifts). Tools:
`diag.py` and `diag_shift.py` (scratchpad `summary/`, to move to the harness). Held-out JWST exposures of SMACS, common pixels.

**Is 1 the expected value?** *Measured*: the protocol's noise is 1.036 times the pipeline error (median) and contains the source's
Poisson term: its median relative to blank sky is 1.04, 1.10, 1.24, 1.58 and 3.25 in the classes 1–5, 5–20, 20–50, 50–200 and above 200.
So a perfect model scores 1 in every class. What χ²/N hides is where the excess sits:

| Class | Metric: χ²/N · robust pull width · share beyond 5σ | Pipeline | Ours, generic start | Ours, official start | Survey Fusion |
|---|---|---|---|---|---|
| 5–20 | | 1.11 · 1.03 · 0.03% | 1.03 · 0.99 · 0.03% | 1.02 · 0.98 · 0.03% | 1.14 · 1.03 · 0.04% |
| 20–50 | | 1.24 · 1.04 · 0.14% | 1.17 · 1.01 · 0.16% | 1.09 · 1.00 · 0.09% | 1.36 · 1.09 · 0.19% |
| 50–200 | | 6.27 · 1.20 · 1.5% | 6.90 · 1.11 · 1.2% | 1.95 · 1.09 · 0.6% | 2.04 · 1.18 · 0.7% |
| above 200 | | 58.6 · 2.35 · 19% | 106 · 1.94 · 11% | 14.5 · 1.83 · 8% | 6.9 · 1.67 · 4.7% |

(Robust pull width = 1.4826 × median absolute deviation of (data − prediction)/σ; share beyond 5σ is 6 × 10⁻⁷ for a Gaussian.) Up to
signal-to-noise 200 the bulk of our residuals is at the noise and χ²/N is a statistic of about 1% of the pixels; above 200 the bulk is off
for every method. On faint pixels the width is 0.96 to 0.98: the protocol's σ is about 3% too large there. **From now on tables carry the
robust width and the tail share beside χ²/N.** The robust fractional residual equals its noise-only value in every class up to 200 (0.014
against 0.014 at 50–200) and is 0.007 against 0.004 above 200.

**Flux conservation.** Metric: Σ(prediction − sky)/Σ(data − sky) over pixels at signal-to-noise 20 and above, sky = median of the
faintest fifth of each exposure. F090W to F444W: official start at 400 minutes 0.993, 0.998, 0.999, 0.997, 0.999, 1.000; baseline 0.986,
1.000, 1.000, 0.997, 0.999, 1.002; Survey Fusion 0.979, 1.003, 1.006, 0.997, 0.999, 0.999; pipeline 0.994, 1.018, 1.020, 1.004, 1.007,
1.019. Ours is within 0.7%; the pipeline's mosaic is 2% high in three filters.

**Geometry.** Residual stamps at the brightest cores show pairs of lobes of opposite sign: position offsets, not widths. Metric: the shift
of the prediction that best explains data − prediction on pixels at signal-to-noise 20 and above (linearised, finite-difference
gradients), per held-out exposure:

| Method | Whole exposure, median | largest | Scatter between the four quarters of the cut, median | χ²/N there, before → after |
|---|---|---|---|---|
| Pipeline | 2.5 mas | 12.4 | 4.2 mas | 2.91 → 2.46 |
| Ours, generic start | 2.3 | 14.0 | 2.9 | 3.45 → 3.24 |
| Ours, official start, 200 / 400 min | 1.5 / 1.2 | 4.4 / 3.8 | 2.5 / 2.4 | 1.40 → 1.37 / 1.31 → 1.29 |
| Survey Fusion (header astrometry untouched) | 0.9 | 2.1 | 0.5 | 1.56 → 1.55 |

The whole exposure is registered to 1.2 to 1.5 mas and its shift explains 2% of χ²/N. Inside an exposure our offset varies by 2.4 mas
between quarters, five times Survey Fusion's. Our fitted 2 × 2 matrices have rms 2.0 × 10⁻⁴ per entry on JWST (2 mas at 10 arcsec; 3.7 ×
10⁻⁴ on HST), under a prior of scale 0.01 that does not bind. *Inferred*: the matrix fits noise and adds position error that the header
solution does not have. Test launched 14:04 UTC: `ks_direct_s0_aff`, the same fit with the prior at 5 × 10⁻⁵ (0.5 mas at 10 arcsec).
**Result (17:41 UTC): the inference does not hold as the cause.** With the prior at 5 × 10⁻⁵ the scatter between quarters falls from 2.45
to 1.77 mas (whole-exposure shift 1.7 mas median) and the score does not move: reduced chi-square, headline, 1.134 [1.11, 1.16] against
1.138; 50 to 200: 2.03 against 1.95; above 200: 12.8 against 14.5, all inside the intervals. The matrix accounts for about a quarter of
the position scatter and for none of the score. Where the remaining 1.8 mas comes from (Survey Fusion has 0.5) is not found: candidates
are the item positions themselves and the kernel's centroid per filter.
Not modelled and not examined: proper motions, residual distortion between epochs and instruments, chromatic terms.

**The rest, from the code unless said.** Kernel and throughput do not vary across the detector; the background is a quadratic surface
per exposure plus row and column stripes for NIRCam; no non-linearity is modelled in any instrument and saturated-flagged pixels are
dropped; nothing drifts in time beyond one gain, kernel code, affine and background per exposure; HST and JWST share the forward model and
the form of the noise, and differ in which flags drop pixels, in the conversion of HST counts to surface brightness (one factor from the
header; flat-fielded images are surface brightness, so no pixel-area map is needed while the geometry is right), in HST's guide-star
astrometry and in stripes. Not handled for WFC3/IR: persistence, the variable helium background, error arrays 10% to 25% too large
(*measured*, A.7). Overfitting: every score is on unseen exposures; the fitted-against-held-out gap per class and a half-split test are
not done. Fields: SMACS only until today; LMC box 0 launched 13:58 UTC (`lmc_direct_s0`, `lmc_ks_direct_s0`); COSMOS not started.

**LMC, two failed attempts (my errors), third running.** Box 0 of the LMC field has 234 exposures of 28 visits over 14 months, both
NIRCam modules. Attempt 1 (`lmc_*`): out of GPU memory at step 100 (10.75 GB slice; the new renderer on twice SMACS's exposures).
Attempt 2 (`lmc2_*`, with activation checkpointing, peak 5.7 GB): finished but invalid. Reduced chi-square, protocol table, headline 465
and 1,460, where predicting zero scores 33, the official mosaic 6.1 and the prototype on its tiles 2.7 to 7.3; a few exposures score 1.2
to 2.8 and most score 30 to 10,000. Cause: the visits' header positions differ and the registration between visits (`coarse_reg`) is
off by default; I had switched it on for HST and not here. Attempt 3 (`lmc3_*`, 18:24 UTC): the same with the registration between
visits on, reference = the visit with most exposures.

**LMC, attempt 3 also invalid; the cause measured; attempt 4 running (23 Nov, 23:45 UTC).** Attempt 3 finished (213 min, 2,130 steps)
with a reduced chi-square of 460 (protocol table, headline, both fits). The registration between visits searched 1.5 arcsec; it placed
150 of 220 exposures and refused 70, 62 of them with the correlation peak at the search boundary. The library then left a refused
exposure in the training set at its header position, so the sky held every star twice. A probe with an 8 arcsec search (`lmc_regprobe_r8`)
placed 219 of 220. *Measured* offsets from the reference visit (04447002001), mean per visit, and scatter within the visit (standard
deviation over its exposures):

| Visits | Offset (X west, Y north) [mas] | Length [arcsec] | Scatter within a visit [mas] |
|---|---|---|---|
| 1476 observation 1, ten visits (commissioning, 2022) | (+1357 to +1363, −1231 to −1236) | 1.84 | 3 to 8 |
| 1476 observation 3, visit 4 | (−1044, +1428) | 1.77 | 0.5, 2.9 |
| 1476 observation 3, visit 1 | (+248, +716) | 0.76 | 3.6, 3.3 |
| 1476 observation 103 / 104 | (+762, +451) / (+692, +302) | 0.89 / 0.76 | 2 to 8 |
| 1476 observation 6, visit 3, three of its four exposures | (−927, −486) | 1.05 | 2 |
| the other thirteen visits | within 30 of zero | < 0.04 | 1 to 5 |

One exposure of observation 6, visit 3 (`jw01476006003_05101_00002`, both its detectors) sits at (+1.79, +0.54) arcsec, 2.7 arcsec
from the rest of its visit, with a correlation peak of 0.64 where the others have 0.95, and its two detectors disagree by 42 mas where
others agree to 5. So exposures of one visit do not always share one pointing error. I have not looked at its pixels; a guiding fault
during the exposure is my guess, not a finding. It is in the fit; its residuals are to be checked afterwards.

**Library change (working tree, not committed): an exposure the registration refuses no longer stays in the fit silently.** New
private setting `coarse_reg_refused`: `error` (default) stops the fit and names the exposures; `visit` gives an exposure whose
correlation could not decide (weak or ambiguous peak) the median shift of the accepted exposures of its visit, and still stops for a
peak at the search boundary or a visit with nothing accepted; `keep` is the old behaviour. None of the earlier HST and JWST fits had a
refusal (74 of 74 and 58 of 58 placed), so no earlier result changes. Attempt 4 (`lmc4_direct_s0`, `lmc4_ks_direct_s0`): search
3 arcsec, `coarse_reg_refused:visit` (one exposure at ratio 1.49 against the threshold 1.5 took its visit's shift in the probe).

**LMC, attempt 4: the first valid result on a second field (24 Nov, 02:25 UTC).** Both fits placed 220 of 220 exposures, none refused.
200 minutes each, one seed, 2,077 and 2,135 steps (5.8 and 5.6 s per step), 214 training exposures in 17,259 patches (the cluster field:
99 exposures, 3,259 patches, 2,170 to 2,240 steps, so this fit saw each patch about five times less often). *Measured*, reduced
chi-square $\chi^2/N$ on the 20 held-out exposures, no offset fitted, on the pixels common to all methods (`score_common.py`; 68%
interval from a bootstrap over 17 dither groups):

| Signal-to-noise class | pixels | official pipeline | prototype (`fieldop`) | new renderer, generic start | new renderer, official kernel start |
|---|---|---|---|---|---|
| below 1 | 1,066,679 | 2.18 | 1.99 | 1.97 | 1.97 |
| 1 to 5 | 1,251,912 | 1.99 | 1.83 | 1.83 | 1.82 |
| 5 to 20 | 1,574,080 | 2.14 | 1.97 | 1.98 | 1.93 |
| 20 to 50 | 242,197 | 3.66 | 3.08 | 3.10 | 2.57 |
| 50 to 200 | 112,759 | 15.0 | 13.1 | 8.74 | 4.39 |
| above 200 | 16,265 | 193 | 212 | 57.8 | 32.1 |
| 5 and above (headline) | 1,945,301 | 4.68 [3.82, 5.97] | 4.51 [4.06, 5.19] | 2.98 [2.64, 3.53] | 2.41 [2.19, 2.73] |

Paired difference from the pipeline on the headline: −1.70 [−2.49, −1.12] (generic start) and −2.27 [−3.30, −1.53] (official start).
Headline per filter (pipeline / generic / official start): F090W 24.0 / 16.8 / 12.3; F150W 2.96 / 1.89 / 1.80; F200W 2.71 / 2.30 /
1.96; F277W 15.5 / 6.03 / 3.52; F356W 6.57 / 5.89 / 5.39; F444W 3.39 / 3.14 / 2.06. So the ordering found on the cluster holds on a
crowded star field: library below pipeline in every class and every filter, the official kernel start below the generic one.

Limits, stated. (1) No method is near 1: below signal-to-noise 5 every method scores 1.8 to 2.2 where the cluster gave 1.0 to 1.2.
Pipeline errors too small by about 1.4, or unresolved stars in every pixel; not examined. (2) 15.1% of the protocol's headline pixels
are left out (0.3% on the cluster) because the loader drops saturated-flagged pixels; the comparison is on equal pixels but says
nothing about saturated cores. On the protocol's own pixels the table reads pipeline 6.11, generic 5.25, official start 4.77 (without
offset), the same order with a smaller gap. (3) The learned noise fraction is at or near its bound of 0.2: [0.2, 0.2] (generic) and
[0.14, 0.199] (official start), against 0.079 and 0.040 on the cluster. The fit cannot model bright stars to better than 14 to 20%
and down-weights them; the scores use the pipeline's error and are not affected, but $\chi^2/N$ above signal-to-noise 200 is still 32
to 58. (4) One seed; the spread between seeds on this field is unknown, so the 0.57 between the two starts is not established here.
(5) Which prototype version wrote the protocol folder `fieldop` I could not identify (it has no row in the protocol's table).

**The odd exposure is a bad exposure, and it was in both fits (24 Nov).** New diagnostic (`diagnostics/train_resid.py` in the harness
campaign, run as job `lmc4_resid` on the saved fit `lmc4_ks_direct_s0`): for each of the 234 exposures, the model rendered with the
fit's own terms of that exposure and $\chi^2/N$ over its valid pixels with the pipeline's error. For a training exposure this is a
residual on pixels the fit saw. *Measured*: training exposures, median 1.69, 16 to 84% range 1.40 to 2.32 (held-out: 1.67, 1.31 to
2.90). `jw01476006003_05101_00002` is the worst of the 214 on both detectors: 35.6 (NRCA4, F150W; its filter's median 1.66) and
22.4 (NRCALONG, F277W; median 2.13); the next worst exposure has 7.3. It has no pixel at all with data / error above 50, where the
other exposure of the same pair (`_00001`, taken 193 seconds earlier) has 949 and 525. So the fitted sky does not
reproduce it at the position the registration chose, and it holds no sharp bright star. That is what a trailed image would give; I
still have not looked at its pixels. The other six files of its visit are fitted normally (1.24 to 1.87). Consequence:
both attempt-4 fits trained on about 550,000 pixels (1% of the training pixels) of a bad exposure. Relaunched 15:26 UTC without it
(`lmc5_ks_direct_s0`, split file `scripts/onesky_v3/splits_LMC_noodd.json`, the exposure removed from every training list), together
with a second seed of the fit that has it (`lmc4_ks_direct_s1`), so that the effect of removing it can be read against the spread
between seeds. Open design question: the registration accepted it with a correlation peak of 0.64 against 0.95 for every other
exposure; the library has no rule that rejects an exposure on its residual, and I have not added one.

*Result, 24 November 19:15 UTC.* Both fits ended normally (200 minutes, 2,101 and 2,121 steps, every exposure placed). Reduced
chi-square χ²/N on the same common pixels as the table above (20 held-out exposures; 1,945,301 headline pixels), with paired
differences against the fit of seed 0 that has the bad exposure:

| Class of the mosaic's signal-to-noise | pixels | Seed 0, bad exposure in | Seed 1, bad exposure in | Seed 0, bad exposure removed | Seed 1 minus seed 0 | Removed minus seed 0 |
|---|---|---|---|---|---|---|
| below 20 (three classes: below 1, 1 to 5, 5 to 20) | 3,892,671 | 1.82 to 1.97 | 1.82 to 1.97 | 1.82 to 1.97 | below 0.002 | below 0.002 |
| 20 to 50 | 242,197 | 2.57 | 2.61 | 2.55 | +0.04 [+0.02, +0.07] | −0.02 [−0.04, −0.01] |
| 50 to 200 | 112,759 | 4.39 | 4.93 | 4.71 | +0.54 [+0.23, +0.91] | +0.32 [+0.13, +0.55] |
| above 200 | 16,265 | 32.1 | 32.0 | 28.9 | −0.06 [−1.15, +1.10] | −3.2 [−4.8, −1.8] |
| **5 and above (headline)** | 1,945,301 | 2.41 [2.19, 2.73] | 2.45 [2.22, 2.80] | 2.40 [2.18, 2.71] | +0.04 [+0.01, +0.07] | −0.01 [−0.03, +0.01] |

Reading: on the headline, removing the bad exposure changes the score by less than changing the seed (−0.01 against +0.04): the
held-out score does not see it. On the brightest class (above 200) the fit without it is better by 3.2, where the two seeds differ by
0.06 with an interval of about ±1.1: that is the only class where its removal shows. Limits: the spread between seeds is one
difference between two fits, not a distribution; the 15.1% of headline pixels dropped by the common-pixel rule are the same as before;
no method is near 1 on this field. The long fits of appendix A.12 use the split without the bad exposure. Numbers:
`notes/onesky_latent_sky/work/canfar/lmc/common_lmc5.json`.

**Three observations are fitted several times worse on bright pixels, cause not found.** Same diagnostic, bright pixels (data /
error above 50), median over training exposures of $\chi^2/N$ per observation: programme 1476 observation 1 (49 training files,
11 July 2022, module B) 1,716; observation 4 (9 files, 15 Feb 2023, module A) 2,060; observation 104 (9 files, 24 May 2023, module A)
733; against 79 to 93 for observations 3, 6, 103 of 1476 and both observations of 4447. On the held-out exposures the bright pixels have
the same median signal-to-noise (65) everywhere, and the fractional residual $(d-m)/d$ has NMAD 0.14 to 0.57 and rms 0.39 to
0.67 in observation 1 (13 exposures), NMAD 0.11 to 0.56 and rms 0.27 to 0.55 in observations 4 and 104 (3 exposures), against NMAD
0.09 and 0.10 and rms 0.12 in the two held-out exposures of the well-fitted observations; its sign in observation 1 is mixed
(median −0.06, mean +0.18). It is not the module (module B is fine in observations 3, 103 and 4447), not the date alone, and not
the roll angle in any simple way (observations 103 and 104 are nine days and nine degrees apart). The three observations have far
fewer bright pixels per exposure (about 50 to 250 against 430 to 1,100), which suggests shorter exposures in which the bright pixels
are the cores of the brightest stars, saturated and dropped in the deeper exposures; then those stars are constrained by few
exposures. *This is a guess; exposure times were not read.* It matters for the score: 14 of the 20 held-out exposures are from
observation 1, so the headline on this field is dominated by the group that is fitted worst.

---

### A.11 Review of 23 November: the formulation against the code, and four questions

**Seb's criticism.** "I have a suspicion you did work around and completely dismissed our more generic formulation: your transformations
are just affine, your noise model is basic, your psf seems basic, and background model as well. Wavelength dependence on the instruments
are ignored, the transmission is factored out [...] I still like implicit modelling, or else you seriously need to revisit the physical
explicit formulation." **He is right about the code.** Section 2 (now appendix E) still states the general operator; appendix E.7 and section 3 list what the
code keeps. Since the pruning of 18 November (20-arcsecond boxes, one field) all work has been inside the restricted model. State of each
part, and what the results of 22 to 23 November say about its restriction:

| Part | Formulation | Code | Evidence |
|---|---|---|---|
| Geometry | smooth map of detector position, wavelength, time | header + six numbers per exposure; distortion field removed; achromatic; no proper motions | the six numbers add about 2 mas inside an exposure (A.10, inferred; `ks_direct_s0_aff` running) |
| Kernel | implicit network of the offset, conditioned on position, wavelength, time | implicit, conditioned on filter, instrument and exposure only; pivot wavelength; same over the detector | from the generic start it never finds the diffraction pattern (A.8); SPHEREx varies over the detector (9.4) |
| Throughput | field of pixel, wavelength, time | published curve × smooth learned correction (5 nodes per filter) + one gain per exposure | flux conserved within 0.7% (A.10); SPHEREx needs a bandpass per pixel |
| Background | foreground through the response | quadratic surface per exposure, additive; row and column offsets for NIRCam | the comparator's faint classes moved by more than a factor of two on the background alone (A.6) |
| Noise | predicted distribution | pipeline error × learned factor per detector and filter + learned fraction × model signal; Huber | fraction 8% and 4% (10%, 6%, 9% in the joint fit): it dominates above signal-to-noise 12 to 25, so the fit down-weights the bright pixels it models badly |
| Time | sky and instrument vary | static sky; per-exposure numbers | not examined |

**Superseded the same day by appendix E.10** (Seb: not one field at a time; one formulation over focal plane, readout unit, wavelength and time). First proposal, kept for the record: order of re-opening, each behind its learned scale and scored on held-out exposures: (1) noise: variance from the model's
expected signal with learned gain and read-noise terms per detector; (2) geometry: one distortion field per detector shared by its
exposures, rigid terms per exposure, then proper motion per item; (3) kernel conditioned on wavelength inside the band and on detector
position, with starts that follow (the official images come at six wavelengths and several positions); (4) a foreground through the
response and a bandpass per pixel. Explicit physics stays where it is exact (header geometry, published curves and images), as starts.
Awaiting Seb's word on the order.

**Noise, as the code has it.** $\sigma^2=(\nu_{d,f}\,\sigma^{\mathrm{pipe}})^2+(f_c\,S)^2$ with $S$ the *model's* source signal: the first term
is the pipeline's data-based error (Neyman), the second is model-based (Pearson), recomputed at every step with its gradient and the
$\ln\sigma$ term; Huber beyond 3σ. No gain, read noise or sky level is assumed by us. *Measured* on `ks_direct_s0`: $\nu$ = 0.96 to 1.05,
except 1.19 for F277W (1.62 in the joint fit; HST 0.81 to 0.91); $f$ = 0.079 (short), 0.040 (long). 1/f noise: one offset per row and
per column of each NIRCam exposure with a quadratic penalty, a pattern removed rather than a correlated noise. Seb's experiment, launched
16:33 UTC on the best fit (seed 0): `ks_direct_flatnoise` (one noise value per exposure, its blank-sky median; no signal term) and
`ks_direct_nofloor` (pipeline error, no signal term). Reason he gave: ignoring the source's noise has in practice removed flux biases.

**Masks.** White pixels in the cut-outs inside the box are pixels with any pipeline flag (jumps with grown neighbours, saturated, bad):
the NIRCam policy drops every flagged pixel. *Measured*: 10% to 13% of the pixels in the box, per filter. Seb, 23 Nov: saturated cores
stay dropped; calibrated data are bias and dark subtracted and we have no model for saturated pixels there (different on raw data).

**Invented items.** Controlled only by positivity, a fixed count seeded from the data and a smallest width. Measured once, indirectly:
the HST-only sky checked by JWST (A.7). Three seeds of `ks_direct` agree to 0.1% to 0.3% of image power at every blur scale, but they
share data and starting items, so that is the optimiser's noise, not a test. The test to run: two fits on disjoint halves of the
exposures, flux without a counterpart counted by brightness.

**Invented structure: first metrics (23 Nov, 17:15 UTC; `diag_invented.py`).** Two fits A and B of the same sky, on the sky grid
(40 mas), central 16 arcsec, per filter (range over filters given). Noise of the comparison: $\sigma_d$ = NMAD(A − B)/√2 after a 40 mas
blur. *Unreproduced fraction* $U(s)=\sum(A_s-B_s)^2/\sum(A_s^2+B_s^2)$ after a Gaussian blur $s$. *Unmatched-peak fraction* $F(k)$: share
of local maxima above $k\sigma_d$ for which the other sky has less than 30% of the peak within 120 mas. *Unmatched flux fraction*:
flux above $5\sigma_d$ where the other sky has less than a third, over the flux above $5\sigma_d$.

| Pair | $U(0)$ | $U(160\ \mathrm{mas})$ | $F(5)$ | $F(10)$ | Unmatched flux fraction |
|---|---|---|---|---|---|
| Same data, another seed | 0.1% to 0.4% | 0.0% to 0.1% | 0.0% to 1.0% | 0.0% to 0.3% | 0.00% to 0.05% |
| Same data, kernel start or not | 0.8% to 2.2% | 0.1% to 0.4% | 0.0% to 0.5% | 0.0% to 0.1% | 0.00% to 0.03% |
| Same data, other renderer and start | 0.6% to 1.7% | 0.1% to 0.3% | 0.2% to 0.9% | 0.0% to 0.3% | 0.00% to 0.06% |
| HST alone against HST with JWST (frames registered: shift (+72, −176) mas) | 0.6% to 0.9% | 0.2% to 0.3% | 0.1% to 3.1% | 0.0% to 1.7% | 0.02% to 0.19% |

No gross invention: 97% to 100% of the peaks above 5σ are matched. The disagreement sits at small scales (U falls by 3 to 6 with a
160 mas blur) and is largest between fits that differ in their kernel. Limits, stated: power-weighted, so bright extended light
dominates; nothing below the 40 mas grid is seen; all pairs but the last share the data and hence the noise. This table also qualifies
the reading of A.7: on the grid, the HST-only sky differs from the joint sky by under 1% of the power, so what JWST rejected in it is a
small part of the power at the smallest scales, not sources. The pair with independent noise is running: `ks_direct_h0`,
`ks_direct_h1` (disjoint halves of the exposures, launched 17:04 UTC with the blank-sky noise as the weight).

**Independent halves (20:44 UTC; `ks_direct_h0` 54 exposures, `ks_direct_h1` 45; blank-sky weights).** Same metrics, per filter:

| Filter | $U(0)$ | $U(160\ \mathrm{mas})$ | $F(5)$ | $F(10)$ | Unmatched flux | Held-out χ²/N, half 0 / half 1 |
|---|---|---|---|---|---|---|
| F090W | 1.9% | 1.4% | 4.2% | 5.5% | 0.73% | 1.70 / 1.32 |
| F150W | 2.5% | 2.9% | 0.8% | 0.7% | 0.11% | 1.29 / 3.94 |
| F200W | 4.2% | 4.4% | 0.3% | 0.2% | 0.07% | 1.27 / 7.12 |
| F277W | 0.1% | 0.0% | 0.2% | 0.0% | 0.02% | 1.31 / 1.33 |
| F356W | 0.1% | 0.0% | 0.3% | 0.0% | 0.02% | 1.30 / 1.31 |
| F444W | 0.2% | 0.1% | 1.6% | 0.6% | 0.12% | 1.25 / 1.25 |

In the long-wavelength filters, where one detector covers the whole box and both halves fit well, independent data reproduce the sky
as well as two seeds do. In the short-wavelength filters the test is confounded: four detectors each cover part of the box, the halves
(taken as every second exposure of each filter and detector) do not cover it equally, and half 1 fails on held-out F150W and F200W. The
unreproduced fraction there does not fall with the blur, so it is a difference of level over regions, not of fine structure: where a
half has no exposure of a filter, its sky in that filter is a prediction from the other filters. *Inferred*, not checked region by
region. A split that equalises coverage per filter is needed before the short-wavelength numbers mean anything.

**Seb on noise, 23 Nov (second message).** The Neyman form (variance from the data) biases flux estimates: not to be used. Mighell's
work on χ² statistics for Poisson data is the reference to read; which form is best is not settled. In SNLS the weight was the
spatially variable rms times the mask. Consequence: the default weight becomes the blank-sky scatter with the mask (first step: one
value per exposure, as in `ks_direct_flatnoise` and the half fits), and the comparison of appendix E.10 decides the rest.

**The noise experiment: result (20:13 UTC).** Same fit three times (new renderer, official kernel start, seed 0, 200 minutes), weights
changed only. Metrics: relative flux residual Σ(data − prediction)/Σ(signal) per class, signal from the official mosaic, positive =
prediction too low, no error model involved; NMAD of the pulls and reduced chi-square under the protocol's (data-based) noise.

| Weights in the fit | Rel. flux residual 1–5 | 5–20 | 20–50 | 50–200 | NMAD of pulls 1–5 / 5–20 | χ²/N headline |
|---|---|---|---|---|---|---|
| Pipeline error + learned signal term (`ks_direct_s0`) | +1.31% | +1.06% | +0.24% | −0.03% | 0.961 / 0.984 | 1.138 |
| Pipeline error, no signal term (`ks_direct_nofloor`) | +1.23% | +1.07% | +0.28% | −0.02% | 0.962 / 0.989 | 1.166 |
| Blank-sky median per exposure, no signal term (`ks_direct_flatnoise`) | −1.54% | +0.32% | +0.25% | 0.00% | 0.985 / 1.029 | 1.341 |
| Survey Fusion (its own model-based variance), for reference | −1.00% | +0.78% | +0.07% | −0.06% | 0.979 / 1.030 | 1.258 |

Flux ratio on sources (signal-to-noise 20 and above) is unchanged within 1% in the three fits. Reading, *measured*: (i) Seb's statement
holds: with data-based weights the prediction is about 1% low on faint source pixels, and blank-sky weights remove two thirds of it at 5
to 20. (ii) Blank-sky weights cost precision in this fit: larger residual scatter in every class, the faintest class 1.5% high (a
level, not examined), headline 1.14 to 1.34. *Inferred*: the cores are still wrong at the few-percent level and, with no down-weighting,
dominate the gradient. (iii) The learned signal term alone is not what matters (1.138 to 1.166). (iv) The scores themselves use a
data-based σ, so reduced chi-square and NMAD are biased judges of this experiment; the relative flux residual is not. Next: the variance
from the model's $\mu$ (appendix E.10), which should keep the efficiency and lose the bias.

**Metric names** (Seb): one metric per column, under its statistical name: reduced chi-square χ²/N (mean squared pull), NMAD of the pulls
(1.4826 × median absolute deviation), outlier fraction (|pull| > 5).

---

### A.12 One latent sky through each exposure's environment: first long fits, 24 November

Design: appendix E.11. Code: `torchsky` branch `onesky`, commits `0d2e56db` (the three fits without latents) and `06b4d127` (the six with
latents; one commit later, same numbers, the decoder runs on the items of a window only). Runner `run_library_fit_v14.py`, job script
`run_job_v3.sh`, launcher `torchsky/notes/onesky_latent_sky/launch_os4.sh`. Every fit: one 20-arcsecond box, new renderer, kernel started
from the official point-source images, 60,000 items, seed 0, one GPU, the same time budget.

| Run | Field and data | Item spectra | Instrument state | Weights |
|---|---|---|---|---|
| `os4_smacs_ctrl` | SMACS, JWST NIRCam (6 filters) + HST WFC3/IR (4 filters): 158 training, 39 held-out exposures | 12 free coefficients | none | pipeline error |
| `os4_smacs_lat` | same | 6 latents | none | pipeline error |
| `os4_smacs_lat11` | same | 11 latents (added after the probes, see below) | none | pipeline error |
| `os4_smacs_state` | same | 12 free coefficients | 16 numbers | pipeline error |
| `os4_smacs_lat_state` | same | 6 latents | 16 numbers | pipeline error |
| `os4_smacs_full` | same | 6 latents | 16 numbers | blank-sky noise + photon noise from the model |
| `os4_lmc_ctrl` | LMC, NIRCam (6 filters), the bad exposure removed: 212 training, 20 held-out files | 12 free coefficients | none | pipeline error |
| `os4_lmc_lat_state` | same | 4 latents | 16 numbers | pipeline error |
| `os4_lmc_full` | same | 4 latents | 16 numbers | blank-sky noise + photon noise from the model |

Why these: `ctrl` is the best configuration of 23 November given the same time, so that time is not confused with the model; `lat` and
`state` separate the two halves of appendix E.11 on the field with two instruments; `full` against `lat_state` isolates the weights.
Number of latents: ten filters constrain at most nine numbers of a spectrum's shape, six NIRCam filters five; 6 and 4 are below both, so
the bottleneck is real (pitfall of appendix E.8). Not varied: the size of the state, the seed. The number of latents is varied once
(`os4_smacs_lat11`).

**Probes before the launch** (six-minute fits, about 100 steps, one seed, SMACS, same commit and runner as the long fits). A fit this
short says how a model starts, not where it ends; and the step-size schedule follows the fraction of the time budget used, so a probe
compares only with a control of the same budget. Reduced chi-square χ²/N with the pipeline error, on the pixels valid in all five runs
(NIRCam: 24 held-out exposures, 2,569,937 pixels; WFC3/IR: 15 held-out exposures, 456,959 pixels), all brightness classes together:

| Probe | χ²/N NIRCam | χ²/N WFC3/IR | NMAD of the pulls, NIRCam | NMAD of the pulls, WFC3/IR |
|---|---|---|---|---|
| control (free spectra, no state, pipeline error) | 3.16 | 2.99 | 1.21 | 0.94 |
| instrument state only | 3.10 | 2.88 | 1.21 | 0.94 |
| 6 latents only (400 start-up steps) | 5.76 | 8.27 | 1.23 | 0.94 |
| model noise only | 5.70 | 2.73 | 1.36 | 0.95 |
| latents + state + model noise | 8.88 | 2.99 | 1.39 | 0.93 |

What the probes say, and no more:

- Everything runs end to end on both fields (two earlier probes, one per field, on the commit before the frame fix), at 3.4 to 4.5 seconds
  per step, no slower than the control.
- **State**: starts as the control and stays with it. Its three amplitudes followed the same shrinking path as the per-exposure scales in
  these 100 steps; nothing can be read from that yet.
- **Latents**: start behind. The NMAD is unchanged, so the bulk of the pixels is fitted as well; the loss is in the tails, the bright
  sources. Cause found: the start-up fit of the latents to the warm-start spectra left 10 to 11% rms on the main coefficients (6 latents,
  400 steps), where the control starts from those spectra exactly.
- **How many latents a fitted sky needs.** Test on the items of the joint fit of 23 November (`x_joint_direct_ks2`, 60,000 items,
  12 coefficients each), rms error of the log of the coefficients that carry at least 5% of an item's flux:

  | Latents | Decoder (templates, width) | Start-up steps | rms, all items | rms, brightest 1% |
  |---|---|---|---|---|
  | 6 | 16, 64 | 400 | 0.183 | 0.179 |
  | 6 | 16, 64 | 3000 | 0.100 | 0.081 |
  | 6 | 32, 128 | 3000 | 0.094 | 0.069 |
  | 11 | 32, 128 | 3000 | 0.009 | 0.009 |

  Six latents do not reproduce the spectra of a fit with free coefficients to better than about 10%, whatever the decoder; eleven (as
  many as a 12-point shape has free numbers) do to 1%. Either the free spectra carry noise that six latents rightly refuse, or real
  variety that six latents lose: the held-out score of the long fits is what tells them apart. Two changes followed: every long fit with
  latents runs 3000 start-up steps (`item_latent_fit_steps:3000`), and a ninth fit, `os4_smacs_lat11`, has eleven latents with the
  default decoder (16, 64; the row above used the larger one, so its 1% is not guaranteed for this run: read its `latent sky:` line).
  With eleven latents the dimension is no longer a restriction, so that run isolates the cost or gain of the shared decoder itself.
- **Model noise**: the photon-noise constant is right. In the noise-only probe the median ratio of the model's noise to the pipeline
  error is 1.04 to 1.19 on NIRCam and 1.07 to 1.24 on WFC3/IR up to three times the faint-pixel error, rising to 1.4 to 1.8 on the few
  brightest pixels. After 100 steps the fit with these weights is behind on NIRCam (5.70 against 3.16) and level on WFC3/IR (2.73
  against 2.99); its blur dilation rose to 1.35 before settling near 1.2. A known price of taking the variance from the model: while
  the model under-predicts a bright source, its variance there is under-predicted too, and those pixels dominate the gradient. The
  held-out lines printed in the log of such a fit use the blank-sky noise and are not comparable with the others (they read 70 where
  the table above reads 5.70).

**Launched**, 24 November, 12 hours of fit each (720 minutes), one GPU each. Expected end: about 08:15 UTC on 25 November (fit, plus
about 20 minutes of loading and start-up, plus prediction and scoring).

| Run | CANFAR session | Launched (UTC) | Source |
|---|---|---|---|
| `os4_smacs_ctrl` | `gcgtxo5f` | 19:07 | `0d2e56db` |
| `os4_lmc_ctrl` | `eazccb04` | 19:07 | `0d2e56db` |
| `os4_smacs_state` | `hnmd5ppn` | 19:07 | `0d2e56db` |
| `os4_smacs_full` | `z1il1dzb` | 19:10 | `06b4d127` |
| `os4_lmc_full` | `dlaha0o0` | 19:10 | `06b4d127` |
| `os4_smacs_lat_state` | `max9qoaa` | 19:10 | `06b4d127` |
| `os4_lmc_lat_state` | `fvp5ihv6` | 19:10 | `06b4d127` |
| `os4_smacs_lat` | `llfhycin` | 19:10 | `06b4d127` |
| `os4_smacs_lat11` | `czsdpfz0` | 19:10 | `06b4d127` |

Outputs: `/arc/projects/ots/adass2026/onesky_v3/<run>/` (`session.log`, `fit.log`, `fit/`, `xpred/`). Results: not yet.

**First steps, 19:30 UTC.** All nine fits passed step 50 with no error. Start-up fit of the latents (rms error of the log of the main
coefficients against the warm-start spectra, 3000 steps): 0.056 to 0.070 with 6 latents on SMACS (0.10 to 0.11 with 400 steps in the
probes), 0.095 and 0.098 with 4 latents on the LMC, 0.0013 with 11 latents. GPU memory at step 50: fits with latents use about 1 GB
more than their control on both fields (SMACS 3.4 to 3.7 GB against 2.75; LMC 6.1 to 6.2 GB against 5.07), so the decoder change did
not remove the extra; the memory risk below stands.

Risk known at launch: GPU memory. The joint fit of 23 November peaked at 8.66 GB of the 10.75 GB slice; at 100 steps the probe with
everything on used 1.1 GB more than its control (before the decoder change, which should reduce it). A fit that runs out of memory
loses its 12 hours: there is no checkpoint during a fit.

#### Results, 25 November

All nine fits ended normally between 07:28 and 07:42 UTC (`done rc=0`), none stopped early, none ran out of memory. Scored on
25 November with `notes/onesky_latent_sky/work/score_os4.sh` (inputs fetched by `fetch_os4.sh` beside it). One seed per fit: a
difference between two fits is one draw. The only seed spread measured is for JWST alone at 200 minutes (three seeds: 1.138, 1.178,
1.193); none exists for a joint fit or for 12 hours. (A second seed of two of the SMACS fits was added on 26 November: see "Second
seed, 26 November" at the end of this appendix. It confirms the gain of the latents on held-out JWST at a smaller size, and withdraws
the statements below about differences between fits on held-out HST.)

| Run | Steps | Seconds per step | Peak GPU memory (GB) | Largest blur dilation | Start-up error of the latents (rms of the log of the main coefficients) |
|---|---|---|---|---|---|
| `os4_smacs_ctrl` | 7,389 | 5.85 | 3.83 | 1.62 | – |
| `os4_smacs_state` | 7,204 | 6.00 | 4.04 | 1.50 | – |
| `os4_smacs_lat` | 7,940 | 5.44 | 4.19 | 1.00 | 0.056 |
| `os4_smacs_lat11` | 7,668 | 5.63 | 4.22 | 1.00 | 0.0013 |
| `os4_smacs_lat_state` | 8,149 | 5.30 | 4.44 | 1.06 | 0.070 |
| `os4_smacs_full` | 7,582 | 5.70 | 4.46 | 1.42 | 0.066 |
| `os4_lmc_ctrl` | 7,387 | 5.85 | 5.66 | 1.34 | – |
| `os4_lmc_lat_state` | 6,842 | 6.31 | 6.61 | 1.20 | 0.095 |
| `os4_lmc_full` | 7,026 | 6.15 | 6.79 | 1.21 | 0.098 |

The memory risk did not materialise: the peaks are 3.8 to 4.5 GB on SMACS and 5.7 to 6.8 GB on the LMC, of 10.75 GB (the 8.66 GB of
the joint fit of 23 November was not reached again; I did not look into why). Fits with latents use 0.4 to 0.6 GB more than their control on SMACS and about 1 GB more on
the LMC. Equal time is not equal steps: the fits with latents ran 4 to 10% more steps than the control on SMACS and 5 to 7% fewer on
the LMC. Each log has one warning, near step 500: a learned noise term at its bound (the noise scale of one detector and filter on
SMACS, the fractional noise term of one channel on the LMC); at the end the fractional terms are inside their bound on both fields.

**SMACS, 24 held-out JWST exposures.** Reduced chi-square $\chi^2/N$ with the pipeline error, no offset fitted, on the pixels common to
every method (1,428,568 headline pixels; classes are the official mosaic's signal-to-noise; intervals are 68% from a bootstrap over the
12 dither groups; the difference is paired, fit minus control). The three reference rows are earlier fits scored on the same pixels.

| Fit | Headline (5 and above) | Difference from the 12-hour control | below 1 | 1–5 | 5–20 | 20–50 | 50–200 | over 200 |
|---|---|---|---|---|---|---|---|---|
| official pipeline mosaic | 1.640 [1.51, 1.80] | +0.302 [+0.190, +0.453] | 1.19 | 1.09 | 1.11 | 1.24 | 6.27 | 58.6 |
| JWST alone, free spectra, 200 min | 1.138 [1.12, 1.16] | −0.200 [−0.260, −0.131] | 1.19 | 0.97 | 1.02 | 1.09 | 1.95 | 14.5 |
| JWST alone, free spectra, 400 min | 1.102 [1.09, 1.12] | −0.236 [−0.294, −0.172] | 1.17 | 0.97 | 1.01 | 1.06 | 1.81 | 10.6 |
| JWST + HST, free spectra, 200 min | 1.578 [1.48, 1.67] | +0.240 [+0.190, +0.288] | 1.19 | 0.98 | 1.06 | 1.30 | 5.81 | 54.5 |
| control: free spectra, 12 h (`ctrl`) | 1.338 [1.26, 1.41] | reference | 1.18 | 0.97 | 1.01 | 1.13 | 3.97 | 38.6 |
| free spectra + state (`state`) | 1.278 [1.22, 1.34] | −0.060 [−0.077, −0.043] | 1.17 | 0.97 | 1.01 | 1.11 | 3.54 | 28.5 |
| 6 latents (`lat`) | 1.248 [1.19, 1.30] | −0.090 [−0.122, −0.056] | 1.17 | 0.97 | 1.01 | 1.13 | 3.08 | 28.9 |
| 11 latents (`lat11`) | 1.246 [1.19, 1.29] | −0.093 [−0.117, −0.065] | 1.17 | 0.97 | 1.01 | 1.11 | 3.12 | 28.2 |
| 6 latents + state (`lat_state`) | 1.223 [1.17, 1.28] | −0.115 [−0.142, −0.082] | 1.17 | 0.97 | 1.01 | 1.11 | 2.84 | 27.4 |

Pixels per class: 11,287; 664,410; 1,043,065; 283,221; 98,484; 3,798. Headline per filter (F090W, F150W, F200W, F277W, F356W,
F444W): control 1.35, 1.48, 1.41, 1.23, 1.14, 1.10; 6 latents + state 1.20, 1.36, 1.20, 1.19, 1.15, 1.11; JWST alone at 400 minutes
1.18, 1.12, 1.09, 1.11, 1.09, 1.03.

**SMACS, 15 held-out HST WFC3/IR exposures.** HST has no protocol mask: classes are the signal-to-noise of the control's own
prediction, and the noise is the pipeline error times one factor per exposure (0.75 to 0.92, median 0.84) that gives blank sky unit
scatter (`score_cross.py`). 36,914 headline pixels, 13 dither groups; there is no class over 200.

| Fit | Headline (5 and above) | Difference from the 12-hour control | below 1 | 1–5 | 5–20 | 20–50 | 50–200 |
|---|---|---|---|---|---|---|---|
| HST alone, free spectra, 200 min | 4.78 [3.87, 5.70] | −1.08 [−1.90, −0.25] | 1.06 | 1.13 | 1.45 | 4.89 | 101 |
| JWST + HST, free spectra, 200 min | 8.49 [7.88, 9.08] | +2.64 [+1.84, +3.39] | 1.08 | 1.16 | 1.76 | 9.61 | 181 |
| control: free spectra, 12 h | 5.86 [5.54, 6.21] | reference | 1.06 | 1.15 | 1.58 | 6.92 | 123 |
| free spectra + state | 6.15 [5.77, 6.49] | +0.30 [−0.13, +0.65] | 1.06 | 1.14 | 1.59 | 7.39 | 124 |
| 6 latents | 5.71 [5.45, 5.96] | −0.15 [−0.37, +0.05] | 1.06 | 1.14 | 1.57 | 7.24 | 114 |
| 11 latents | 6.02 [5.78, 6.25] | +0.17 [−0.10, +0.38] | 1.06 | 1.14 | 1.58 | 7.60 | 123 |
| 6 latents + state | 5.42 [5.08, 5.74] | −0.44 [−0.75, −0.18] | 1.06 | 1.14 | 1.55 | 6.91 | 107 |

Pixels per class: 344,332; 75,713; 30,727; 5,170; 1,007.

**LMC, 20 held-out exposures.** Same metric and pixels as section A.10 (1,945,301 headline pixels, 17 dither groups).

| Fit | Headline (5 and above) | Difference from the 12-hour control | below 1 | 1–5 | 5–20 | 20–50 | 50–200 | over 200 |
|---|---|---|---|---|---|---|---|---|
| official pipeline mosaic | 4.68 [3.82, 5.97] | +2.49 [+1.70, +3.63] | 2.18 | 1.99 | 2.14 | 3.66 | 15.0 | 193 |
| free spectra, 200 min, bad exposure removed | 2.396 [2.18, 2.71] | +0.210 [+0.138, +0.318] | 1.97 | 1.82 | 1.93 | 2.55 | 4.71 | 28.9 |
| control: free spectra, 12 h | 2.186 [2.02, 2.42] | reference | 1.96 | 1.82 | 1.92 | 2.40 | 3.21 | 17.7 |
| 4 latents + state | 2.165 [2.00, 2.39] | −0.021 [−0.055, +0.008] | 1.96 | 1.81 | 1.92 | 2.40 | 3.30 | 14.8 |

Pixels per class: 1,066,679; 1,251,912; 1,574,080; 242,197; 112,759; 16,265. Paired difference of 4 latents + state from the control
in the class over 200: −2.9 [−5.1, −0.9]. Headline per filter: control 7.47, 1.76, 1.93, 2.90, 4.60, 1.92; 4 latents + state 8.46,
1.75, 1.93, 2.56, 4.56, 1.92.

**The four questions of appendix E.11.**

1. *Are latents no worse than free spectra at equal time?* Yes on held-out JWST: all three fits with latents are below the control
   (−0.09, −0.09, −0.12), by more than their paired intervals and more than the three-seed range at 200 minutes (0.055). The gain is
   in the classes above 50. On held-out HST the four fits scatter by about ±0.3 around the control and only 6 latents + state is
   outside its interval. On the LMC, 4 latents + state equals the control on the headline and is better only above 200. Six and
   eleven latents give the same score (1.248 and 1.246) although their start-up errors were 5.6% and 0.13%: after 12 hours the
   start-up error no longer shows, and six numbers per item lose nothing measurable against eleven or against twelve free
   coefficients. Not shown: that this holds for another seed.
2. *Is each instrument no worse in the joint fit than alone?* No on JWST. The best joint fit (1.223) is above JWST alone at 400
   minutes (1.102): paired difference +0.121 [+0.075, +0.164], with almost twice the time. Below signal-to-noise 20 the joint fits
   are level with or slightly below JWST alone (−0.007 at 1–5 and at 5–20 for 6 latents + state); the loss is all above 20 (2.84
   against 1.81 at 50–200, 27 against 11 over 200), and by filter it is largest at F150W (1.36 against 1.12), the JWST filter inside
   HST's wavelengths. On HST the best joint fit is 5.45 against 4.81 for HST alone at 200 minutes, scored with the classes of that
   fit: paired difference +0.65 [−0.22, +1.43], not resolved, and not at equal time. What 12 hours did do: the joint fit with free
   spectra went from 1.578 to 1.338 on JWST and from 8.49 to 5.86 on HST, so much of the joint loss of 23 November was a fit stopped
   early.
3. *Do the three badly fitted LMC observations improve?* See the per-observation table below.
4. *Which amplitudes of the state did the data open?* See the amplitude table below.

**Amplitudes of the state at the end** (root mean square of each field; the per-exposure scales of the same fit beside them; the
amplitudes are held at their start until 35% of the budget, then updated with the scales):

| Fit | Kernel field (start 0.30) | Per-exposure kernel scale | Throughput field (start 2.0%) | Per-exposure throughput scale | Displacement field (start 5 mas) |
|---|---|---|---|---|---|
| SMACS, free spectra + state | 0.014 | 0.028 | 0.42% | 0.17% | 0.12 mas |
| SMACS, 6 latents + state | 0.00005 | 0.026 | 0.07% | 0.15% | 0.00 mas |
| SMACS, everything on | 0.00002 | 0.024 | 0.04% | 0.14% | 0.00 mas |
| LMC, 4 latents + state | 0.122 | 0.027 | 0.06% | 0.19% | 1.35 mas |
| LMC, everything on | 0.144 | 0.026 | 0.22% | 0.16% | 0.93 mas |

On the cluster the data closed the state: with latents its three fields end at zero, and with free spectra a kernel field half the
size of the per-exposure scale and a throughput field of 0.4% remain. On the LMC the kernel field stays open at four to five times
the per-exposure scale, with a displacement field of about 1 mas. The LMC has 28 visits on eight dates and many stars; the cluster
box has one epoch of JWST and few point sources. Stated limits: the amplitude is what the update of section 4 leaves, under a prior
on the fields known to be stronger than its proper weight; an amplitude near zero says the data did not pay for the field under that
prior, not that the instrument has no such structure. The fit with the state and latents is nevertheless the best on SMACS (1.223
against 1.248 for latents alone): since its state ended closed, that difference of 0.025 is either the state's effect on the first
35% of the fit or the scatter between two fits; I cannot tell which from one seed.

**LMC, per observation** (the residual diagnostic of A.10 run on each saved fit: jobs `os4_lmc_ctrl_resid`, `os4_lmc_lat_state_resid`,
`os4_lmc_full_resid`; table printed by `notes/onesky_latent_sky/work/os4_obs.py`). Median over the training exposures of an observation
of $\chi^2/N$ on bright pixels (data over pipeline error above 50), pipeline error:

| Observation | First date | Training files | Free spectra, 200 min (23 Nov) | Control, 12 h | 4 latents + state, 12 h | Everything on, 12 h |
|---|---|---|---|---|---|---|
| programme 1476, observation 1 | 11 Jul 2022 | 49 | 1720 | 1510 | 1510 | 1510 |
| programme 1476, observation 3 | 6 Nov 2022 | 23 | 87 | 32 | 22 | 22 |
| programme 1476, observation 4 | 15 Feb 2023 | 9 | 2060 | 1980 | 1980 | 1990 |
| programme 1476, observation 6 | 2 Nov 2022 | 30 | 93 | 28 | 22 | 23 |
| programme 1476, observation 103 | 15 May 2023 | 8 | 80 | 30 | 21 | 20 |
| programme 1476, observation 104 | 24 May 2023 | 9 | 733 | 691 | 683 | 686 |
| programme 4447, observation 1 | 6 Sep 2023 | 40 | 83 | 30 | 20 | 21 |
| programme 4447, observation 2 | 3 Aug 2023 | 44 | 79 | 35 | 26 | 25 |
| all training exposures | | 212 | 102 | 46 | 32 | 30 |

The same median over all valid pixels: 1.68, 1.39, 1.26, 1.27 over all training exposures (observation 1: 1.85, 1.78, 1.79, 2.13).
Per training exposure, the bright-pixel $\chi^2/N$ with 4 latents + state is 0.87 of the control's in the median (16 to 84%: 0.60 to
1.00). The answer to question 3 is no: observations 1, 4 and 104 do not move with twelve hours, latents, the state or the model's
noise, while the five others go from about 85 to about 30 with time and to about 21 with latents and the state. Their misfit is not a
matter of convergence nor of the terms added here. The guess of A.10 (short exposures whose bright pixels are the cores of stars
saturated, and so dropped, in the deeper exposures) is still untested. Note that these are training exposures: the gain of the latent
fit on the bright pixels of the training set (32 against 46) does not appear in the held-out headline (2.165 against 2.186), 14 of
whose 20 exposures belong to observation 1.

**The two fits weighted by the model's noise (`os4_smacs_full`, `os4_lmc_full`).** Their first scores were wrong through two faults
in my prediction step, not in the fits. A held-out NIRCam exposure gets one offset per detector row and per column, solved in closed
form as a weighted mean of the residual (`predict_exposure` in `_fit.py`).

1. The weights were $1/\sigma_{\mathrm{in}}^2$ with $\sigma_{\mathrm{in}}$ the input noise, which in these fits is the blank-sky level alone
   (one number per exposure). The misfit of a bright star then entered its whole row and column at full weight: lines along the
   detector axes through every bright star of the prediction. Fix, commit `c24a66ab`: when the model's photon noise is on, the weights
   use the noise the fit itself used, $\sigma^2 = (\nu\rho_e)^2 + \kappa_e e^{\eta} \max(S,0) + (fS)^2$.
2. On the LMC the lines stayed. Cause: pixels the model does not know about. Example, exposure `jw01476001004_02101_00006_nrcblong`,
   column 386: two valid pixels with data 654 and 619 MJy/sr where the model has 0.3; the pipeline's error there is 3.7, the model's
   noise 0.29, so each is about 2,000 σ and moves its column by 2.5 MJy/sr (ten times the blank-sky noise). The pipeline's error is
   large where the data are bright, and had been shielding the weighted mean from such pixels without anyone asking it to. Fix, commit
   `c686d2bc`: when the model's photon noise is on, the rows and columns minimise the fit's own Huber loss (the same alternation,
   each pixel reweighted by $\min(1, \delta/|z|)$, $\delta = 3$, eight passes).

Both changes are inactive when `noise_poisson` is off, so every other fit predicts as before; each has a test
(`tests/test_exposure_fit_latent_state.py`). The two fits were predicted again from their saved state, no refitting (jobs
`os4_*_full_p2` after the first fix, `os4_*_full_p3` after the second; launchers `launch_os4_repredict.sh` and
`launch_os4_repredict_p3.sh`). Reduced chi-square $\chi^2/N$, same pixels and error as the tables above:

| Fit weighted by the model's noise | Headline (5 and above) | Difference from the 12-hour control | below 1 | 1–5 | 5–20 | 20–50 | 50–200 | over 200 |
|---|---|---|---|---|---|---|---|---|
| SMACS, held-out JWST, first prediction | 1.449 [1.35, 1.54] | +0.111 [+0.073, +0.144] | 1.52 | 1.15 | 1.24 | 1.23 | 3.31 | 26.1 |
| SMACS, held-out JWST, after both fixes | 1.257 [1.19, 1.31] | −0.082 [−0.099, −0.061] | 1.28 | 0.98 | 1.00 | 1.13 | 3.33 | 26.3 |
| SMACS, held-out HST (no rows or columns: unchanged) | 6.13 [5.73, 6.48] | +0.27 [−0.11, +0.58] | 1.06 | 1.14 | 1.56 | 7.72 | 125 | – |
| LMC, first prediction | 2.927 [2.56, 3.41] | +0.741 [+0.506, +1.023] | 3.18 | 2.56 | 2.65 | 3.41 | 4.15 | 14.5 |
| LMC, after the first fix only | 2.926 [2.54, 3.41] | +0.740 [+0.495, +1.038] | 3.15 | 2.56 | 2.65 | 3.39 | 4.12 | 14.6 |
| LMC, after both fixes | 2.195 [2.01, 2.44] | +0.009 [−0.037, +0.057] | 2.37 | 1.90 | 1.95 | 2.44 | 3.42 | 14.2 |

What the corrected scores say. With the same model, weights from the model's noise score 1.257 against 1.223 with pipeline weights on
the cluster, and 2.195 against 2.165 on the LMC: slightly behind on a score computed with the pipeline's error, which is not what
that fit minimised. It is worse in the faintest class on both fields (below 1: 1.28 against 1.17 on 11,287 pixels of the cluster;
2.37 against 1.96 on 1,066,679 pixels of the LMC, paired difference +0.41 [+0.27, +0.48]) and better in the brightest (LMC, over 200:
14.2 against 17.7, −3.5 [−5.6, −1.4]). Why the faintest class is worse is not examined; it may be more of the same fault (pixels
unknown to the model acting on other closed-form or per-exposure terms) or a real cost.

**Pulls of the held-out pixels** (all pixels valid in every fit of the field; pull = (data − model) / pipeline error unless stated):

| Field, instrument | Fit | Pixels | Median pull | NMAD of the pulls | Fraction beyond 5σ | NMAD of the pulls, fit's own noise | $\chi^2/N$, fit's own noise |
|---|---|---|---|---|---|---|---|
| SMACS, NIRCam | control | 2,569,937 | +0.052 | 1.017 | 0.12% | 0.968 | 1.04 |
| SMACS, NIRCam | 6 latents + state | 2,569,937 | +0.049 | 1.015 | 0.10% | 0.974 | 1.04 |
| SMACS, NIRCam | everything on | 2,569,937 | −0.019 | 1.016 | 0.11% | 0.968 | 1.09 |
| SMACS, WFC3/IR | control | 456,959 | +0.040 | 0.856 | 0.15% | 0.982 | 1.06 |
| SMACS, WFC3/IR | 6 latents + state | 456,959 | +0.043 | 0.855 | 0.15% | 0.987 | 1.07 |
| SMACS, WFC3/IR | everything on | 456,959 | +0.008 | 0.855 | 0.15% | 0.981 | 1.06 |
| LMC, NIRCam | control | 5,186,877 | +0.025 | 0.893 | 0.13% | 0.972 | 1.96 |
| LMC, NIRCam | 4 latents + state | 5,186,877 | +0.025 | 0.891 | 0.12% | 0.970 | 1.96 |
| LMC, NIRCam | everything on | 5,186,877 | −0.003 | 0.893 | 0.13% | 0.924 | 55 |

Two things to read here. First, the median pull: fits weighted by the pipeline's error sit 0.03 to 0.05 σ below the data on a typical
pixel, on both instruments and both fields; the fit weighted by the model's noise does not (−0.02 to +0.01). That is the sign and
size expected when the weight is a variance computed from each pixel's own value (appendix E.10 and Seb's rule against such weights);
it is consistent with that cause, not a proof (the per-exposure background of a held-out exposure is fitted with the same weights, so
the offset may arise there alone). Second, the last column on the LMC: with its own noise the fit weighted by the model's noise has
$\chi^2/N = 55$ while the bulk is fine (NMAD 0.92): the model's noise has no term for a pixel the model does not know about (an
unflagged cosmic ray, a star it misses), and a few such pixels carry everything. The fit's loss is Huber, which bounds their pull on
the fit; the closed-form rows and columns were not, hence fault 2. Open: whether those pixels should be flagged before the fit, or
the noise model given a term for them.

**Shortcuts and limits of this appendix.** One seed per fit. One 20-arcsecond box per field. Equal time, not equal steps. The
references for "alone" are 200 and 400 minutes, not 12 hours, which favours the joint fits. HST classes come from the control's own
prediction, which favours the control slightly, with the pipeline error rescaled per exposure on blank sky. The size of the state
and its three corrections are not ablated; the number of latents is varied once, on SMACS. The photon-noise constant $\kappa_e$ is
one number per exposure, the median over bright pixels of (pipeline variance − blank-sky variance) / signal, so it inherits the
pipeline's gain. The fix of the rows and columns is active only with the model's noise: with pipeline weights the plain weighted mean
is kept so that earlier scores stay comparable; making the robust solve the rule for every fit is a decision not taken here.

**Where it leaves the model of appendix E.11.** Kept: latent item spectra (no loss against free spectra on either field, a gain on held-out
JWST on the cluster, fewer numbers per item). Not established: the instrument state (closed on the cluster; open on the LMC with no
change of the held-out headline). Not passed: the joint gate on JWST (+0.12 against JWST alone). Promising but unfinished: noise from
the model (removes the offset of the median pull; level on the headline; worse on the faintest class, unexplained). Next, in order of
what each would tell: (1) a second seed of `ctrl` and `lat_state` on SMACS, since every claim above rests on one draw; (2) JWST alone
and HST alone for 12 hours with latents, to put the joint gate at equal time; (3) why F150W carries the joint loss; (4) the faintest
class of the fit weighted by the model's noise; (5) the three LMC observations.

#### Second seed, 26 November

Item (1) above, done. Two of the SMACS fits were run again with seed 1 and nothing else changed (`os4_smacs_ctrl_s1`,
`os4_smacs_lat_state_s1`; launcher `notes/onesky_latent_sky/launch_os4_seed1.sh`): same runner, same splits and so the same held-out
exposures, same source archive as each first seed, 12 hours, one GPU. The seed sets the start of the items, the order of the
mini-batches and the start of the networks. Both ended normally (`done rc=0`, 06:27 and 06:30 UTC): 7,787 and 7,837 steps, peak GPU
memory 4.36 and 5.11 GB, largest blur dilation 1.10 and 1.06, start-up error of the latents 0.055 rms. Scored with
`notes/onesky_latent_sky/work/score_os4_seeds.sh` on the same pixels and with the same pipeline error as above.

**Held-out JWST** (24 exposures, 1,428,568 headline pixels; reduced chi-square $\chi^2/N$ at signal-to-noise 5 and above; intervals 68%
from a bootstrap over the 12 dither groups; differences are paired):

| Fit | Seed 0 | Seed 1 | Seed 1 − seed 0 |
|---|---|---|---|
| control, free spectra | 1.338 [1.26, 1.41] | 1.293 [1.23, 1.35] | −0.045 [−0.066, −0.021] |
| 6 latents + state | 1.223 [1.17, 1.28] | 1.226 [1.17, 1.28] | +0.002 [−0.010, +0.013] |
| latents + state − control, same seed | −0.115 [−0.142, −0.082] | −0.068 [−0.092, −0.042] | |
| latents + state − JWST alone at 400 min (one seed, 1.102) | +0.121 [+0.075, +0.164] | +0.124 [+0.075, +0.168] | |

The same quantity by class of signal-to-noise and by filter (seed 0 / seed 1):

| Fit | below 1 | 1–5 | 5–20 | 20–50 | 50–200 | over 200 |
|---|---|---|---|---|---|---|
| control | 1.18 / 1.18 | 0.97 / 0.97 | 1.01 / 1.01 | 1.13 / 1.13 | 3.97 / 3.63 | 38.6 / 29.0 |
| 6 latents + state | 1.17 / 1.18 | 0.97 / 0.97 | 1.01 / 1.01 | 1.11 / 1.11 | 2.84 / 2.97 | 27.4 / 24.4 |

| Fit | F090W | F150W | F200W | F277W | F356W | F444W |
|---|---|---|---|---|---|---|
| control | 1.35 / 1.24 | 1.48 / 1.40 | 1.41 / 1.33 | 1.23 / 1.28 | 1.14 / 1.15 | 1.10 / 1.13 |
| 6 latents + state | 1.20 / 1.18 | 1.36 / 1.41 | 1.20 / 1.20 | 1.19 / 1.20 | 1.15 / 1.13 | 1.11 / 1.05 |
| JWST alone, 400 min (one seed) | 1.18 | 1.12 | 1.09 | 1.11 | 1.09 | 1.03 |

What it says, with two seeds per fit (two draws give a range, not a spread):

1. **The gain of latents + state over free spectra on held-out JWST is reproduced, and is smaller than first reported.** All four
   pairings of a latent fit with a control are negative (−0.115, −0.113, −0.070, −0.068) and each interval excludes zero. The mean of
   the two same-seed differences is −0.09; the first seed alone gave −0.115.
2. **The control moves more from seed to seed than the fit with latents** (0.045 against 0.002). The whole movement is in the two
   brightest classes; below signal-to-noise 50 the two seeds agree to 0.01 for both fits.
3. **Differences smaller than about 0.05 between two of the six cluster fits on held-out JWST are not established.** That covers the ordering of 6 latents,
   11 latents, latents + state and the noise-weighted fit among themselves (1.223 to 1.257), and most of the gain of the state alone
   over the control (−0.060, against a control that moves by 0.045).
4. **The joint gate is still not passed, and the gap does not depend on the seed**: +0.12 against JWST alone at 400 minutes for both
   seeds. JWST alone has one seed at 400 minutes; at 200 minutes its three seeds span 0.055.
5. **The gain at F150W in the first seed (1.48 to 1.36) is not reproduced** (1.40 against 1.41). The gains at F200W (−0.21, −0.13)
   and F090W (−0.15, −0.06) are. F150W remains the filter where the joint fit loses most against JWST alone.
6. **The state closed again**: at the end of the second seed the kernel field is 0.0006 (per-exposure scale 0.029), the throughput
   0.08%, the displacement zero.

**Held-out HST** (15 WFC3/IR exposures, 36,914 headline pixels, classes from the first-seed control's own prediction, pipeline error
rescaled per exposure on blank sky; $\chi^2/N$ at signal-to-noise 5 and above):

| Fit | Seed 0 | Seed 1 | F105W | F125W | F140W | F160W |
|---|---|---|---|---|---|---|
| control | 5.86 [5.54, 6.21] | 6.78 [6.43, 7.07] | 5.59 / 5.34 | 4.39 / 7.37 | 5.63 / 7.68 | 6.59 / 6.63 |
| 6 latents + state | 5.42 [5.08, 5.74] | 8.15 [7.31, 8.89] | 4.31 / 5.93 | 4.81 / 10.18 | 5.39 / 11.03 | 6.19 / 6.42 |
| HST alone, 200 min (one seed) | 4.78 [3.87, 5.70] | – | 2.73 | 4.01 | 2.42 | 7.95 |

7. **On held-out HST the seed moves the score by more than any difference between fits.** Paired with the first-seed control, the
   second-seed control is +0.92 [+0.47, +1.31] and the second-seed latents + state +2.30 [+1.23, +3.23]. The differences reported
   above between the six cluster fits on HST (5.42 to 6.15) are inside that range, so **the statement that latents + state is better than the
   control on held-out HST (−0.44) is withdrawn**: with the second seed it is worse than both controls. No fit is separated from
   another on HST.
8. **Why the HST headline is this unstable.** The 1,007 pixels of the class 50 to 200 (2.7% of the headline pixels) carry 54 to 60% of
   its chi-square in every fit ($\chi^2/N$ there: 123 / 149 for the control, 107 / 180 for latents + state). On residual images of two
   held-out exposures (`notes/onesky_latent_sky/work/summary/os4_seeds_hst_resid.png`) the misfit is a handful of compact bright
   sources, and it is these that change with the seed, mostly at F125W and F140W, hardly at F160W. Below signal-to-noise 20 the two seeds
   agree to 0.05. Refitting a scale, an offset and a sub-pixel shift per exposure removes little of it (worst exposure: 9.6 to 7.2,
   against 4.6 to 4.1 for the first seed), so it is the shape of those sources at these two filters, not a flux scale or a
   registration error. I did not look further: which sources, and whether the kernel of these two filters or the spectra of these
   items differ between the seeds, is open.

**Shortcuts of this subsection.** Two seeds, two fits, one field: a range, not a variance. The other seven fits and both LMC fits
still have one seed. The HST classes come from one fit's own prediction. Items (2) to (5) of the list above are unchanged and not
started; item (8) here adds one: why a few compact sources at F125W and F140W are fitted differently from one seed to the next.

---

## Appendix D. The competing recipe as implemented

Settings read from the authors' configuration (`configs/train_sdss_cosmos_full84_paper.yaml` and the modules it drives) and used unchanged:

| Element | Setting |
|---|---|
| Component | centre, two log-sigmas, one angle, flux = softplus (start −4), 32 spectral weights through softplus, one shift in log wavelength (start 0, no bound) |
| Dictionary | 32 templates × 96 knots uniform in log wavelength over the union of the bandpasses, softplus, end knots pinned to their neighbours, linear in wavelength between knots, zero outside; start: exponential slopes from −2 to 2 |
| Point-spread function | signed Gaussian mixture fitted by Adam (step 0.025, cosine to 10%, 3,500 steps, three seeds) with weights by constrained ridge least squares; offsets up to 10 and sigmas 0.25 to 5 native pixels; the stamp holds the pixel response, so the model is evaluated at pixel centres |
| Pairs | a pixel and a component interact when within 18 native pixels plus 8 sigma |
| Loss | Gaussian, variance from the current model held in the gradient, data variance beyond 10 sigma; no prior of any kind |
| Sampling | 10,000 pixels per step; exposure in proportion to its pixels, pixel in proportion to its clipped significance with a 5% uniform share; exact reweighting |
| Optimiser | Adam (0.9, 0.999, 1e-8), only the components touched in a step are updated; steps: position 0.1 native pixel decaying to 1% by step 30,000, log-sigma 5e-3, angle 1e-3, flux 5e-2, spectral weights 2.5e-3, shift 1.25e-4, dictionary 2.5e-3 with gradient clip 1 |
| Population | every 100 steps from step 600: components whose mean position gradient exceeds a threshold (frozen at the 70th percentile of the first event) are cloned if smaller than 3 point-spread-function widths, else split in two (sigmas ÷ 1.6, flux halved); growth stops at step 15,000; numerically dead components removed |
| Start | peaks of the background-subtracted exposures (7 × 7 local maxima, merged within 3 pixels), components of 1, 2, 4, 8 pixels on each |
| Length | 11 passes over the fitted pixels |

Adapted, because their code has no counterpart for our data: one mixture per (detector, filter) with 40 terms, fitted to the official JWST
model (STPSF, with pixel response, mean over the band); the variance model $\mathrm{var}(\mu)=\mathrm{ERR}^2+a_e(\mu-d)$ with $a_e$ the
slope of the pipeline's variance against the data in exposure $e$ (theirs needs a gain and a read noise); the background is the exposure's
median in the box; 60,000 starting components and a cap of 120,000 (theirs: 100,000 and 10 million for 2 square degrees; the cap bounds the
cost, since every pixel interacts with every component within 0.6 to 1.1 arcsec); band averages by a 64-node quadrature. Each adaptation is
either neutral or in their favour, except the cap, which is reported with the result.

## Appendix B. Where things are

| What | Where |
|---|---|
| Baseline code | `torchsky/src/torchsky/map/exposure_fit/` (step 1 behind the private setting `direct_compact`) |
| Tests | `torchsky/tests/test_exposure_fit_*.py` |
| Frozen prototype and its reports | `torchsky-harness/campaigns/continuous_sky/` (`fieldop_min/`, `*.md`, `docs/`) |
| Real-data runner for the library | `torchsky-harness/campaigns/continuous_sky/onesky_v3/` |
| Protocol, splits, masks, scorer | CANFAR `/arc/projects/ots/adass2026/protocol/v1/` |
| Runs | CANFAR `/arc/projects/ots/adass2026/fieldop/` (prototype) and `/arc/projects/ots/adass2026/onesky_v3/` (library) |
| Earlier design documents | `torchsky/onesky_v1.md`, `onesky_v2.md`, `onesky_v3.md` (the short plan this document absorbs) |
| The change of 26 November | `torchsky/onesky_review.md` (review at the target), `onesky_v4.md` (the proposal and the exchange that corrected it), `onesky_before_v4.md` (this document before the change) |
| SPHEREx file notes | `torchsky/onesky_spherex_data_notes.md` |

## Appendix C. Notation

*This table is the notation of appendix E and of sections 3 to 7. The symbols of section 2 are defined in its own tables.*

| Symbol | Meaning |
|---|---|
| $e$, $c$, $\boldsymbol\xi$ | exposure; a channel of it; a pixel of it |
| $\boldsymbol\theta$, $\lambda$ | sky position on the tangent plane (arcsec; X west, Y north); wavelength |
| $\nu$ | the sky: a non-negative measure over position and log wavelength |
| $a_n,\boldsymbol x_n,\Sigma_n,\sigma_n$ | flux, position, covariance and spectrum of item $n$ |
| $T_k$, $w_{nk}$, $\zeta_n$ | shared spectral templates; an item's weights; its shift in log wavelength |
| $k_e$, $K_e(\boldsymbol u;\Sigma)$ | kernel of exposure $e$; the kernel convolved with a Gaussian of covariance $\Sigma$ |
| $\Omega_e$, $A_e$, $B_e$ | geometry, throughput, additive background of exposure $e$ |
| $\Lambda_e(c)$ | expected signal of channel $c$: linear in the sky (equation G1) |
| $q_e$, $D_e$ | distribution of the data given the expected signal; the detector part of it |
| $\sigma^{\mathrm{pipe}}$, $\nu_{d,f}$, $f_c$ | pipeline error; learned noise scale per detector and filter; learned fractional floor |
| headline | held-out $\chi^2/N$ over pixels with mosaic signal-to-noise of 5 or more |

---

## Appendix E. The formulation of 22 to 24 November 2026: what every fit to date used

This appendix is section 2 of this document as it stood until 26 November 2026, unchanged except for its numbering (section
2.N is now E.N) and its cross-references. It is kept because every fit of appendix A used it, in the restricted form of E.11,
and because parts of it still stand and are cited from section 2: the noise ladder (E.5), catalogues as anchors (E.9) and
the table of restrictions (E.7). Where it differs from section 2, section 2 is the formulation in force. Its equations keep
their tags: (1) to (7), (R1), (I1) to (I4), (L1) to (L3).

### E.0 What is exact, what is learned, and what is only a restriction

The formulation is built so that every approximation made today is a *restriction of a general object to a subset*, never a different
model. When the data grow to billions and trillions of pixels, to more instruments, a wider wavelength range, finer resolution and many
epochs, a restriction is dropped by widening the subset, and nothing else changes. This section states the general objects; appendix E.7
lists every restriction in force and what dropping it takes.

Three statements are exact for incoherent light and hold for every instrument in scope.

1. **The sky is a non-negative measure** $\nu$ over photon space $\omega=(\boldsymbol\theta,\ln\lambda,t)$: direction, wavelength and
   time. (Polarisation adds a fourth coordinate; out of scope.)
2. **Optics and atmosphere are linear in intensity.** Each photon at $\omega$ lands in channel $c$ of exposure $e$ with a probability
   $P_e(c\mid\omega)$, independently of the others. Thinning and displacing a Poisson process gives a Poisson process, so the photo-electrons
   generated in the channels of an exposure are Poisson with rate

    $$
    \Lambda_e(c) \;=\; \int P_e(c\mid\omega)\,\big[\nu+\nu^{\mathrm{fg}}_e\big](d\omega) \;+\; \delta_e(c), \tag{G1}
    $$

   where $\delta_e$ is charge that never was light (dark current). This is the only place the sky enters, and it enters **linearly**.
3. **The recorded numbers are a random function of those counts**: $N_e\sim\mathrm{Poisson}(\Lambda_e)$, then $d_e\sim D_e(\cdot\mid N_e,\text{state})$, where $D_e$ is
   the detector and its electronics (charge diffusion, non-linearity, saturation, persistence, read-out, cosmic-ray hits, sampling up the
   ramp, quantisation).

The model of an exposure is therefore a probability distribution of its data,

$$
p\big(d_e\mid\nu,\text{instrument}\big) \;=\; \int D_e(d_e\mid N)\,\mathrm{Poisson}(N\mid\Lambda_e)\,dN \;\equiv\; q_e\big(d_e\mid\Lambda_e\big), \tag{G2}
$$

and the fit maximises $\sum_e\ln q_e(d_e\mid\Lambda_e)$ on training exposures and is judged by the same quantity on held-out ones. Three
families are then chosen, and everything in this document is such a choice:

| Object | What it is | Learned? |
|---|---|---|
| $\nu$ | the sky | yes: appendix E.2 |
| $P_e$ | optics, atmosphere, geometry, throughput: how light reaches a channel | yes: appendix E.1 and E.3 |
| $q_e$ | detector and noise: the distribution of the data given the expected signal | yes: appendix E.5 |

Two consequences shape the rest.

- **"Noise" is not a term added to a prediction.** It is $q_e$. Writing $d=\mu+n$ with Gaussian $n$ is the second-order summary of (G2),
  valid when counts are large and the detector is linear. It is a restriction like the others (appendix E.5).
- **Linearity of (G1) is what makes scale possible.** Contributions of items add, so a sky splits into tiles, sums over exposures can be
  computed where the exposures are, and with the instrument held the fit of the fluxes is convex for any $q_e$ that is log-concave in
  $\Lambda$. Detector non-linearity must therefore live in $q_e$, never in $\Lambda_e$.

### E.1 Photons, channels and the rule

Let $\omega = (\boldsymbol\theta, \ln\lambda)$ be a point of photon space: a direction on the sky and a log wavelength (time is added in the
same way when variability matters; the sky is static in this version). The sky is a non-negative measure $\nu$ on photon space: an amount of
light per unit solid angle and per unit log wavelength.

A **channel** $c$ of exposure $e$ is whatever one number of the data refers to: a detector pixel, a spectral bin of a fibre, a pixel of a
dispersed image, or a single detected photon. The **rule** $P_e(c\mid\omega)$ is the expected response of channel $c$ to a unit of light at
$\omega$. The expected datum is

$$
\mu_e(c) \;=\; \int P_e(c\mid\omega)\,\big[\nu + \nu^{\mathrm{fg}}_e\big](d\omega) \;+\; \beta_e(c) . \tag{1}
$$

- $\nu^{\mathrm{fg}}_e$ is foreground light of that exposure: light that is not fixed on the celestial sphere (zodiacal light, airglow, stray
  light). It passes through the same optics as the sky.
- $\beta_e$ is what does not pass through the optics: detector offsets, dark current, read-out stripes.

The rule factorises into three parts that are learned separately because they are constrained by different things:

$$
P_e(c\mid\boldsymbol\theta,\ln\lambda) \;=\; \underbrace{A_e(c,\lambda)}_{\text{throughput}}\;
\underbrace{k_e\big(\boldsymbol\theta-\Omega_e(c,\lambda);\ c,\lambda\big)}_{\text{kernel, unit integral}} , \tag{2}
$$

with $\Omega_e(c,\lambda)$ the **geometry**: where on the sky, and for a spectrograph at which wavelength, channel $c$ looks. The total of
the rule is the throughput, its mean is the geometry, its shape is the kernel.

*Why this form.* It is the form X-ray astronomy already uses (effective area, redistribution, point-spread function), extended to every
instrument. It makes "pixel" a special case, so photon lists and spectra need no separate theory. It makes the three parts of the instrument
the three moments of one object, which is what lets section 4 enumerate every degeneracy from a single rule.

### E.2 The sky: positive items in position, size and wavelength

$$
\nu(d\boldsymbol\theta, d\ln\lambda) \;=\; \sum_{n=1}^{N} a_n\; G\big(\boldsymbol\theta-\boldsymbol x_n;\ \Sigma_n\big)\; \sigma_n(\ln\lambda)\;d\boldsymbol\theta\,d\ln\lambda ,
\qquad a_n \ge 0 . \tag{3}
$$

Each item is a two-dimensional Gaussian with its own continuous position $\boldsymbol x_n$ and its own covariance $\Sigma_n$ (two widths and
an angle), carrying a non-negative spectrum $\sigma_n$. An item is not a source: a galaxy is many items, a star is one item at the smallest
allowed size, and the model has no notion of an object, no detection step and no catalogue.

**The spectrum of an item** (designed; today's code is a special case):

$$
\sigma_n(\ln\lambda) \;=\; \sum_{k=1}^{K} w_{nk}\; T_k\big(\ln\lambda - \zeta_n\big), \qquad w_{nk}\ge0,\quad T_k \ge 0 . \tag{4}
$$

$T_k$ are $K$ templates shared by the whole sky and learned from the data. $\zeta_n$ is a shift in log wavelength for item $n$. When
$\zeta_n=\ln(1+z_n)$ the templates live in the rest frame, and an item is: a position, a shape, a shift and a few weights.

*Today's code* (measured to work, appendix A.3): $T_k$ are 12 fixed Gaussian bumps uniform in $\ln\lambda$ that sum to one, $\zeta_n=0$,
and the twelve weights per item are free and positive.

**Why Gaussian items with continuous size.** Tested, appendix A.2 and A.3:

- against a pixel grid, a hash-grid neural field and items with a learned profile, on a synthetic image with structure over three decades
  of scale, items with a continuous size were better than a fixed grid by a factor of 3 on noisy data (*measured*, one sky, one noise draw);
- on real JWST exposures a grid sky fitted with a free kernel put 2.3 to 3.4 times too much flux in the sky, compensated by kernel wings
  that traded against the background; 60,000 positive items gave fluxes within 2% of the official mosaic and a kernel whose core widens
  with wavelength as diffraction requires (*measured*, SMACS, 14 to 16 Nov). The form of the sky fixed a degeneracy that the grid left open;
- items pin one position per source at every wavelength, which is what lets registration between filters and instruments be learned without
  a catalogue;
- a learned per-item profile lost to plain Gaussians by a factor of 2 to 10 at equal size (*measured*, with a caveat that its renderer had a
  defect; one fair retest is possible).

**Why positive.** Positivity is the only regulariser that is certainly true of the sky. It bounds the solution without choosing a scale or a
smoothness, and for positive measures super-resolution needs no separation condition (Schiebinger, Robeva & Recht 2018, from memory).
Its cost: a non-negative fit follows noise in one direction only, so empty sky is biased upward (*measured*: about 1.5 standard deviations
in the baseline, appendix A.5), and a sharp hole in smooth light must be built from the items around it.

**Declared approximations of the sky.**

| Approximation | Consequence | How to remove it |
|---|---|---|
| An item has one shape at every wavelength | A source whose shape changes with wavelength inside one item's footprint is misrepresented. *Measured:* compact sources come out about 0.10 arcsec wide in all six NIRCam filters, 0.40 of the mosaic's width at F444W; predictive support only | Items local in wavelength (equation 3 with a Gaussian in $\ln\lambda$ per item, as in version 1), or two populations with their own shapes (the GalaxyGS ablation: shared geometry for stars and dust was its worst variant) |
| A smallest item size (the floor) is declared | Sets the finest scale the sky can hold; it is the statement about resolution | The floor is a parameter of the fit, lowered until held-out prediction stops improving |
| The number of items is fixed and they are seeded blind | Wasteful in empty sky, possibly too few in crowded fields | Growth and pruning (section 7.4) |
| The sky is static | Variable and moving sources leave residuals | Items with an extent in time |

### E.3 The instrument

**Geometry.** The header solution of the exposure, then a small learned correction:

$$
\Omega_e(\boldsymbol\xi) \;=\; (I+M_e)\big[\boldsymbol\theta^{\mathrm{hdr}}_e(\boldsymbol\xi)-\boldsymbol c_e\big]+\boldsymbol c_e+\boldsymbol t_e . \tag{5}
$$

Six numbers per exposure. For a second telescope the translation starts from a cross-correlation against the starting sky; no catalogue is
used (*measured*: 74 of 74 HST exposures registered within 15 milliarcseconds of the archive's Gaia-aligned solution). *Approximation:* no
distortion beyond the header; a learned distortion field was pruned by the data on 20-arcsecond boxes and must be re-tested at detector size.

**Kernel.** One network for every instrument, filter and exposure:

$$
k_e(\boldsymbol u) \;=\; \frac{\exp \ell_\vartheta\big(R_e^{\mathsf T}\boldsymbol u;\ h_e\big)}{Z_e},\qquad
h_e \;=\; \bar h\big(\lambda_{\mathrm{pivot}},\ T_f,\ \text{instrument}\big) + \tau_k\,\boldsymbol z_e ,\quad \boldsymbol z_e\sim\mathcal N(0,I) . \tag{6}
$$

$\ell_\vartheta$ is a small network of the offset in the detector frame, in a log-polar encoding (sharp core and long wings at uniform
relative resolution), modulated by a 16-number code. The code is a smooth function of the filter's transmission curve and of the instrument,
plus a per-exposure random effect whose scale $\tau_k$ is itself learned. The kernel is the *effective* kernel: optics, pixel response,
jitter and charge diffusion in one function, with no separate pixel integration.

*Why a network and not a basis.* Tested (appendix A.2): a kernel made of positive Gaussians misses the accuracy target and captures about
half of the diffraction-spike signal; signed Gaussians reach it. A free-form field needs no such choice and its positivity is exact. The
competing paper represents a ground point-spread function with 40 signed Gaussians; for a diffraction-limited space telescope the count
would be much larger.

*Approximations (all removable, all pruned by the data on small boxes):* the kernel is the same everywhere on a detector, at every epoch,
and at every wavelength inside one filter. The last one means the kernel does not depend on the colour of the source within a band.

**Throughput.** $\ln A_e(\lambda)=\ln T_f(\lambda)+\bar\gamma(\lambda, T_f,\text{instrument})+\tau_g u_e - m(\lambda)$: the published
curve, a smooth learned correction, a per-exposure gain with a learned scale, and the convention term of section 4.

**Background and detector terms.** Six Legendre terms per exposure in detector coordinates, plus row and column stripes for instruments that
declare them. *Approximation:* this is $\nu^{\mathrm{fg}}_e+\beta_e$ lumped into one smooth additive term that does not pass through the
throughput; a foreground through the response, which would tie the flat field to the background, is designed and not built.

**Noise.** $\sigma^2=(\nu_{d,f}\,\sigma^{\mathrm{pipe}})^2+(f_c\,\mu)^2$: the pipeline's error rescaled per detector and filter within a factor
of 2, and a fractional floor of at most 20% that is read as an indicator of misfit (4% to 10% on SMACS), not as physics.

### E.4 One datum

Putting (1) to (6) together for an imaging pixel $\boldsymbol\xi$, with the kernel constant across the band:

$$
\mu_e(\boldsymbol\xi) \;=\; \sum_{n} a_n\,\bar\sigma_{n,e}\; K_e\big(\boldsymbol x_n-\Omega_e(\boldsymbol\xi);\ \Sigma_n\big) + B_e(\boldsymbol\xi),
\qquad K_e(\boldsymbol u;\Sigma) \;=\; \big(k_e * G_\Sigma\big)(\boldsymbol u), \tag{7}
$$

$$
\bar\sigma_{n,e} \;=\; \int A_e(\lambda)\,\sigma_n(\ln\lambda)\,d\ln\lambda \;\approx\; \frac{1}{Q}\sum_{q=1}^{Q} e^{\gamma_e(\lambda_q)}\,\sigma_n(\ln\lambda_q) .
$$

$K_e(\boldsymbol u;\Sigma)$ is the kernel with **size as a coordinate**: the response of the instrument to a Gaussian of covariance $\Sigma$
at offset $\boldsymbol u$. Equation (7) has no grid in it. A pixel and an item meet at their exact offset; an instrument with coarse pixels
or a wide kernel is insensitive to the fine items individually and can read them merged (section 6).

The wavelength integral uses $Q=5$ nodes at equal quantiles of the filter curve. *Approximation:* accurate for spectra that are smooth
across the band; a line inside a band is seen only as its integral.

**A spectrograph** is the same equation with a different channel. For a fibre or a shutter, the kernel is the aperture convolved with the
seeing and the channel is narrow in wavelength (a line-spread function instead of a filter). For a slitless spectrograph, $\Omega_e$ depends
on wavelength: the geometry maps (direction, wavelength) to a detector position along a trace. None of this is built (section 11, step 3).

**A photon list** uses the Poisson likelihood of events, $-\ln L=\sum_n a_n E_e(n)-\sum_{i}\ln\mu_e(c_i)$, where the exposure of an item
$E_e(n)$ is closed-form. Designed, out of the first scope.

### E.5 Noise is a distribution, and it is learned

The general object is $q_e(d\mid\Lambda,\text{context})$: any proper conditional density of the data of an exposure given its expected
signal, possibly with correlations between pixels and reads. Each line below contains the one above it as a special case.

| Level | Form of $q_e$ | What it adds | State |
|---|---|---|---|
| N0 | independent Gaussian, variance = the pipeline's | — | the usual assumption |
| N1 | Gaussian with $\sigma^2=(\nu_{d,f}\sigma^{\mathrm{pipe}})^2+(f_c\Lambda)^2$, Huber tails at 3 | a learned scale per detector and filter, a learned floor | **today's code** |
| N2 | variance from the model, $\sigma^2=\sigma_r^2+\Lambda/g$, held fixed in the gradient | no flux bias from data-based errors | the competing paper; designed here |
| N3 | a learned tail: Student or a positive-only outlier component whose scale does not grow with the signal | cosmic rays and bad pixels without touching bright cores | designed |
| N4 | exact counting statistics: Poisson for photon lists; the up-the-ramp likelihood for reads; censoring at saturation | faint and saturated regimes; raw inputs | designed |
| N5 | structured covariance: diagonal plus low rank (row and column stripes, inter-pixel coupling, 1/f) | correlated noise as noise, not as extra parameters | stripes are nuisance parameters today |
| N6 | a learned conditional density (a small network giving location, scale, tail and local correlation from $\Lambda$ and the pixel's context; or a flow) | whatever the detector does that no formula above says | designed |

- **How it is learned.** By the held-out value of $\ln q_e$ (or of a proper scoring rule such as the continuous ranked probability score):
  the noise model is fitted on pixels the sky was not fitted on. Calibration frames (darks, flats at several levels) are exposures of
  trivial scenes and constrain $q_e$ with no sky at all.
- **The pitfall.** A free variance can swallow signal. *Measured:* in a faulty fit of 17 November the learned floor rose from 1% to 1,000%,
  which removed the bright pixels from the loss and made the training score look normal. So: every freedom of $q_e$ is bounded or
  hierarchical, it is trained on held-out pixels, and a score against the fixed pipeline error is always reported beside the model's own.
- **What stays true whatever $q_e$ is.** The sky enters through $\Lambda$ only; calibrated intervals (section 8) are built on top of any
  $q_e$ and repair what it gets wrong on average.

### E.6 Time

Time is the third coordinate of photon space and is treated like the other two.

- **The sky in time.** An item's flux becomes $a_n(t)$ and its centre $\boldsymbol x_n(t)$: a small basis in time for variable sources, a
  linear motion plus parallax for moving ones, a compact support for transients. These are added only where residuals ask, behind a
  learned scale, as every other freedom. Today: static.
- **The instrument in time.** Every per-exposure term (kernel code, gain, affine map, background) is already indexed by time. A smooth
  function of time under them (a drift of focus, a slow loss of throughput) is the mean of those random effects, $\boldsymbol z_e\sim\mathcal N(f(t_e),\tau^2)$:
  pruned on SMACS, where all exposures were taken within hours.
- **Inside an exposure.** A channel has a time window. Reads of a ramp are channels with nested windows; pointing jitter and trailed moving
  objects are kernels that depend on the window.
- **The degeneracy it brings.** A sky that brightens and a throughput that rises are the same data. It is pinned by the majority of
  sources that do not vary (a convention to add to section 4 when time is switched on).

### E.7 Every restriction in force, and what dropping it takes

The mechanism is the same for all of them. A freedom enters as *base + scale × field*, the scale is learned from the data (the
expectation-maximisation update of section 7.2), and a scale that falls to zero switches the freedom off. Today's "minimal model" is the
general model with most scales at zero. It is not a different model, and the evidence that put the scales at zero comes from 20-arcsecond
boxes of one field. The slots must therefore exist in the code even when they are off (section 3 says which do).

**Sky**

| General object | Restriction today | Dropped by | Identified by | Pitfall when dropped |
|---|---|---|---|---|
| any number of items, anywhere | fixed number, seeded blind | growth and pruning from the residual | residual peaks in position, wavelength and size | streaks from elongated items (seen in the competing paper); many descriptions of one sky |
| shape may depend on wavelength | one shape per item at every wavelength | items with an extent in $\ln\lambda$, or a drift of shape with wavelength | sharp data at two or more wavelengths | positions are no longer pinned across filters unless centres are shared |
| a spectrum on continuous $\ln\lambda$, with lines | 12 fixed bumps, 5 nodes per filter | shared learned templates with a shift; more nodes; narrow templates | spectra; medium and narrow bands | shift and template mix nearly degenerate with broad bands only |
| $\nu(\boldsymbol\theta,\lambda,t)$ | static | appendix E.6 | several epochs | variable sky against variable throughput |
| positions on the sphere, any area | a tangent plane of one 20-arcsecond box | tiles keyed by HEALPix cells, each with its own tangent plane and a halo of one kernel reach | — | seams; the conventions of section 4 must hold across tiles (relative calibration from overlaps) |
| foreground as a measure through the optics | lumped into a smooth additive background | a learned field of focal-plane position, wavelength and time through the throughput | flat field and background constrain each other | sky against foreground: "light fixed on the celestial sphere is sky" |

**Instrument**

| General object | Restriction today | Dropped by | Identified by | Pitfall when dropped |
|---|---|---|---|---|
| geometry $\Omega_e(c,\lambda,t)$: any smooth map, chromatic, moving within the exposure | header solution plus six numbers per exposure | a distortion field per detector; a term in wavelength (refraction, dispersion along a trace); a path in time | dithers, rolls, stars, airmass range | a common warp of every exposure is invisible |
| kernel $k_e(\boldsymbol u;\ \text{position},\lambda,t)$ | one per exposure; same over the detector and across the band | the code evaluated per position node and per wavelength node (cost × nodes) | stars over the detector; sources of different colour | a chromatic kernel against a source whose shape depends on colour |
| a response that depends on the signal (brighter-fatter, charge-transfer losses) | none: the pipeline's corrections are trusted | lives in $q_e$ and the detector map, so $\Lambda$ stays linear | ramps; the same stars at several exposure lengths | slope of the detector against throughput |
| throughput $A_e(\text{pixel},\lambda,t)$: gain per pixel, bandpass varying over the field, atmosphere | published curve × smooth correction × one gain per exposure | a gain map with a prior that shrinks it by its own noise; a bandpass shift field | many exposures per detector pixel; standard stars | gain map against the sky when dithers are small |
| a channel of any kind | a pixel of a calibrated image | channel types: read of a ramp, spectral bin behind an aperture, pixel of a dispersed image, photon event | raw data; spectra | — |
| any telescope | three instrument descriptions | one description per instrument (reader, units, detector layout, aperture, curves); the networks are shared and take the instrument as input | — | each new instrument can move the flux and position conventions: one reference each |

**Statistics and numerics**

| General object | Restriction today | Dropped by |
|---|---|---|
| $q_e$ of appendix E.5 | level N1 | the likelihood as one replaceable module |
| exact rendering of (G1) | compact and extended items exact to $10^{-4}$ (step 1); far wings read on a 0.04-arcsecond grid | outer kernel levels reading items merged at their own pitch |
| a fit that ends when it has converged | Adam on everything, stopped by a clock | alternate a convex flux step and an instrument step; then train the instrument on a sample and apply it |
| intervals with guaranteed coverage | a curvature estimate with the instrument held | conformal calibration on held-out exposures and half splits (section 8) |

**Three rules that keep every row droppable at scale.**

1. $\Lambda$ is linear in the sky, always. Anything non-linear belongs to $q_e$.
2. Instrument freedom is shared networks plus a few numbers per exposure. Its size grows with the number of exposures, never with the
   number of pixels.
3. A new freedom brings a new degeneracy. Its row is added to the table of section 4, with its convention, before the freedom is switched on.

---

### E.8 An item as a few learned latents

**The question** (Seb, 22 Nov): how far can the sky be described by a few "concept" numbers per item, which need not be today's physical
parameters?

**Statement.** An item has an extrinsic part (where it is, how it is turned, how bright it is: $\boldsymbol x_n$, $\theta_n$, $a_n$, and its
shift $\zeta_n$) and an intrinsic part (its two widths and the shape of its spectrum: $2 + (K-1)$ numbers today). The intrinsic part is made
a function of $d$ latents through one decoder shared by the whole sky:

$$
\big(\ln\boldsymbol w_n,\ \ln\sigma_n(\cdot)\big)=D_\psi(\boldsymbol z_n),\qquad \boldsymbol z_n\in\mathbb R^{d},\qquad
\text{numbers per item: } 4+1+d .
$$

Nothing asks $\boldsymbol z$ to be mass, age, dust or redshift. The dictionary of appendix E.2 is the special case of a decoder that is
linear in the weights; GalaxyGS's spectra, $\mathrm{softmax}(\bar X+B\boldsymbol z)$ with bounded $\boldsymbol z$, are the linear case in
log space. The measure of "how few" is a curve, not an opinion: the held-out score as a function of $d$, on the same pixels and under the
same protocol as every other comparison. What a small $d$ buys: a sky that is a table of short rows (the compressed, rest-frame
representation of section 1.3), a prior that lets a faint item borrow from the population, and a definition of surprise in data space: an
item (or a pixel) that no $\boldsymbol z$ predicts.

**The ladder.**

| Level | What | State |
|---|---|---|
| Z0 | After a fit, with nothing refitted: replace every item's spectrum shape (and widths) by its reconstruction from $d$ numbers, by flux-weighted principal directions or by a small learned bottleneck; predict the held-out exposures again | Built 22 Nov; running on the SMACS fits (appendix A.7). A lower bound on what a fit with the bottleneck in place would reach |
| Z1 | The bottleneck inside the fit: $\boldsymbol z_n$ and $D_\psi$ learned with the instrument. This is also how GalaxyGS's spectral form enters as an arm (section 10) | Built 24 Nov for the spectrum (appendix E.11; the widths stay free); first fits running (appendix A.12) |
| Z2 | With the shift $\zeta_n$, and a decoder resolved at spectrograph resolution | Needs spectra: SPHEREx (section 9.4), NIRSpec, NIRISS |
| Z3 | Latents of objects, not of items: the items of one galaxy share a few numbers and a smooth field of the rest | Open |
| Z4 | An encoder from pixels to $\boldsymbol z$, so that a new field starts from a prediction | Open; touches the self-supervised plan, not linked without Seb's word |

**Pitfall, stated now.** Six broad filters constrain at most five numbers of a spectrum's shape. A bottleneck trained on what the data see
(band fluxes) is therefore lossless at $d\ge5$ on NIRCam alone, and its curve measures how correlated the colours of the sky are, not how
compressible its spectra are. Z0 as built on 22 Nov compresses the twelve coefficients instead, which also asks the latents to carry
coefficients that no filter constrains: it is not lossless at any $d$ below twelve and is a pessimistic bound (appendix A.7). The
question becomes sharp only with a hundred channels per position, which is why SPHEREx is the data for it.

---

### E.9 The rest frame, and catalogues as anchors

Seb, 22 Nov: the interest in SPHEREx is a rest-frame representation; the redshift compilation (zensus) and the cross-matched photometry
(pensus) are the anchors of the field-based model; the mathematics should be prepared on that ground. Section 9.5 says what the two hold.

**The sky one level down.** The sky of appendix E.2, a measure over position and observed wavelength, is the image of a more primitive
measure over position, shift and latents:

$$
\nu(d\boldsymbol\theta,\ln\lambda)=\int \mu(d\boldsymbol\theta,d\zeta,d\boldsymbol z)\;S_\psi(\ln\lambda-\zeta;\boldsymbol z),\qquad \mu\ge0,
\tag{R1}
$$

with $S_\psi(\cdot;\boldsymbol z)$ the emitted spectrum decoded from the latents (appendix E.8) and $\zeta=\ln(1+z)$. Items are the atoms of
$\mu$; light that is not resolved into sources is a density of $\mu$ along $\zeta$. For a given decoder, every pixel is still linear in
$\mu$, so rule 1 of appendix E.7 stands. Observed wavelength is no longer a coordinate of the sky; it is what an instrument sees of it.
Two consequences: redshift dithers the rest-frame spectrum across an instrument's channels, so the decoder can be learned finer than any one
source samples it; and depth matters less, because the decoder is learned from the sum of the bright sources and a faint one needs only a
shift and a few latents.

**A catalogue row is a channel.** Equation (G2) says a datum is drawn from a distribution given a functional of the sky. Nothing in it says
the datum is a pixel. A row of a catalogue is a datum made by a telescope and a pipeline, and it enters the same way, with its own learned
rule and its own learned noise:

| Row | Functional of the sky | Distribution | What it pins |
|---|---|---|---|
| Flux of object $j$ in band $b$ of survey $s$ (pensus) | $\int W_j(\boldsymbol\theta)\,\gamma_b(\lambda)\,e^{g_{sb}}\,\nu(d\boldsymbol\theta,d\ln\lambda)$: linear. $W_j$ is the row's window (its aperture, or the survey's profile-weighted window); $g_{sb}$ a learned zero-point per survey and band | The row's error times a learned scale, plus a learned fraction of outliers per survey | The flux scale of every filter against one reference system |
| Position (and motion) of object $j$ (Gaia and others) | The centroid of $\nu$ in the row's window at the row's epoch | The row's error times a learned scale | The frame of each tile, without needing tiles to overlap; motion (step T) |
| "This object is a star" (class probability, parallax, motion) | The size of the item | A prior with learned trust | The common blur: the kernel is what a known point source looks like. This replaces the dilation rule |
| Redshift of object $j$ (zensus) | $\bar\zeta_j$: the flux-weighted mean shift of $\mu$ in the row's window | $w_j\,\mathcal N\big(\ln(1+\hat z_j);\bar\zeta_j,\sigma_j^2\big)+(1-w_j)\,U$, with $w_j$ the catalogue's own calibrated probability that the value is right | The rest frame: without it, shifting every item one way and the decoder the other changes nothing |

A flux row needs no cross-match: it integrates the field inside its window, so two surveys that split a blend differently are both right.
The outer join of pensus is what seeds the items; the likelihood does not depend on it.

**Three roles, in order of trust.**

1. *Seed.* Rows give starting values (positions, fluxes, shifts, classes). A tile can start without a first pass over its pixels.
2. *Convention.* Where the model has an exact degeneracy (section 4), an anchor chooses the representative. This adds nothing the pixels
   could have decided. The zero level has no anchor: catalogues are background-subtracted, so it stays with the pixels.
3. *Measurement.* Rows as data, with the response and the trust learned, and a share of the rows always held out.

No row is a hard constraint. Every anchor term carries a learned or switchable scale, and with every term of role 3 removed the fit must
stay defined. The test of an anchor is the usual one: leave rows out and predict them. The residuals of the rows are a product in
themselves: zero-points, colour terms, aperture corrections and astrometric offsets per survey, and redshifts flagged by the pixels.

**"In between."** Three levels, not equally solid. (i) A source without a redshift gets its shift through the learned decoder: template
fitting with learned templates. (ii) A fainter source near known ones gets a prior on its shift from its neighbours, because galaxies
cluster; the gain per object is modest and largest for groups. (iii) Light below detection is the density of $\mu$ along $\zeta$, split by
the lines that fall in each channel: intensity mapping written as a forward model, limited by zodiacal light, stray light and flat-field
errors rather than by noise. (iii) is the long aim and is not planned yet.

**Pitfalls and their handling.**

| Pitfall | Handling |
|---|---|
| A row derived from data that is also in the fit is counted twice (a photometric redshift made from the same photometry; a catalogue made from the same exposures) | Such a row is a seed only |
| Featureless spectra (stars, power laws) carry no shift | The interval on the shift must come out wide; a star's class probability starts it at zero |
| Spectroscopic samples are selected (bright, by colour): the decoder is learned mostly where anchors exist | Held-out redshifts from deeper and differently selected surveys; calibrated intervals (section 8) |
| A fibre holds several items | The window average $\bar\zeta_j$ is an approximation. Way back: the spectra themselves, which are linear functionals |
| Profile-weighted catalogue fluxes are not a fixed window | Aperture fluxes first; a learned aperture correction per survey and band otherwise |
| Blending in 6-arcsecond pixels lets a flexible decoder fit a wrong shift | The capacity of the decoder is the thing to scan, with held-out redshifts as the score |

**Standing-rule check.** A redshift or a flux in a catalogue is a measurement, not physics imposed on the model. The decoder is still
told nothing about what a galaxy is.

**Scale.** zensus is tiled on HEALPix at order 5 (12,288 cells of 3.4 square degrees), which is also the tiling of SPHEREx's all-sky
cube. The tile of step 4 can be the cell of that tree, with the catalogue's 5-arcsecond margin as the overlap. The first real test is
one cell with dense spectroscopy: its SPHEREx exposures, its rows, a decoder with a shift, and held-out redshifts as the score.

---

### E.10 The instrument as one state on the focal plane, the readout unit, wavelength and time (proposal, 23 November)

Seb, 23 Nov: not one field re-opened at a time. The non-sky part factors into multiplicative and additive terms and perhaps non-linear
corrections; it should be formulated as variable in space, wavelength and time on the focal plane and on the readout unit, with a
flexibility in each of those directions that adapts to the amount and the diversity of the data. This section is a proposal for that
formulation, for criticism. Nothing of it is built beyond what section 3 lists.

**Coordinates of a datum.** A channel $c$ of exposure $e$ has: a position $\boldsymbol x$ on the focal plane (one frame for the whole
camera, so that optics are continuous across detectors); a readout unit $r$ (detector and output amplifier) with its pixel
$\boldsymbol p$ and its read time $s$ inside the frame; a wavelength $\lambda$; a time $t$. Write
$\phi=(\boldsymbol x, r, \boldsymbol p, s, \lambda, t)$ and $e$ for the exposure as a label.

**The skeleton is explicit: the order of the light path.** Which operation follows which, and on which coordinates each may depend, is
physics and is written down:

$$
\mu_e(c)\;=\;\mathcal N_{r}\!\Big[\,G(r,\boldsymbol p,t)\int\! d\lambda\;A(\boldsymbol x,\lambda,t)\Big(\int\! d^2u\;
k(\boldsymbol u;\boldsymbol x,\lambda,t,r)\;\nu\big(\Omega(\boldsymbol x,\lambda,t)+\boldsymbol u,\lambda,t\big)+F(\boldsymbol x,\lambda,t)\Big)\Big]
\;+\;B(r,\boldsymbol p,s,t), \tag{I1}
$$

$$
d_e(c)\;\sim\;q\big(\,\cdot\mid \mu_e(c),\ \psi(r,\boldsymbol p,t)\big). \tag{I2}
$$

| Factor | Kind | May depend on | Holds |
|---|---|---|---|
| $\Omega$ | geometric | focal plane, wavelength, time; a rigid pose per exposure | distortion, differential refraction, dispersion along a trace, pointing drift |
| $k$ | linear, on the sky | focal plane, wavelength, time (optics); readout unit (pixel response, charge diffusion) | the effective point-spread function |
| $A$ | multiplicative, per wavelength | focal plane, wavelength, time | filter curve, its shift over the field (a linear variable filter is the extreme case), contamination, atmosphere |
| $F$ | additive, before the detector | focal plane, wavelength, time | zodiacal light, airglow, scattered light: light that is not fixed on the sphere |
| $G$ | multiplicative, per pixel | readout unit, pixel, time | flat field, amplifier gain |
| $\mathcal N$ | non-linear | readout unit, the signal itself | count-rate non-linearity, saturation; brighter-fatter enters $k$ through the local signal |
| $B$ | additive, after the detector | readout unit, pixel, read time, time | bias, dark, 1/f pattern |
| $q,\psi$ | distribution | readout unit, pixel, time | read noise, gain: variance $=\rho^2(r,\boldsymbol p)+\mu/g(r)$ from the *model's* $\mu$, with tails |

$\Lambda$ stays linear in the sky (rule 1 of appendix E.7): $\mathcal N$ and $q$ are the only non-linear parts and act after it.

**The content is implicit: one state of the instrument.** Every factor is read by its own small decoder from one latent state
$\boldsymbol h(\phi, e)\in\mathbb R^m$:

$$
\boldsymbol h(\phi,e)\;=\;\boldsymbol h^{0}(\text{instrument},\lambda)\;+\;\sum_{\ell}\ \sum_{j}\ \tau_{\ell j}\;\boldsymbol z_{\ell j}(\phi_\ell),
\qquad \phi_\ell\in\big\lbrace\boldsymbol x,\ (\boldsymbol x,\lambda),\ r,\ (r,\boldsymbol p),\ (r,s),\ t,\ (\boldsymbol x,t),\ e,\dots\big\rbrace, \tag{I3}
$$

$$
k=K_\vartheta(\boldsymbol u;\boldsymbol h),\quad \ln A=\ln T_f+a_\vartheta(\lambda;\boldsymbol h),\quad \Omega=\Omega^{\mathrm{hdr}}+D_\vartheta(\boldsymbol h),\quad
F=f_\vartheta(\boldsymbol h),\quad \ln G=g_\vartheta(\boldsymbol h),\quad B=b_\vartheta(\boldsymbol h),\quad \psi=n_\vartheta(\boldsymbol h). \tag{I4}
$$

Each term of (I3) is a *variance component*: a smooth random field $\boldsymbol z_{\ell j}$ on a subset $\phi_\ell$ of the coordinates, at
resolution $j$ (octaves, coarse to fine), with an amplitude $\tau_{\ell j}$. $\boldsymbol h^0$ is what is known beforehand (header geometry,
published curves and point-source images, flats): physics as the base and the start, never as a constraint.

**Flexibility follows the data.** The amplitudes are learned (the expectation-maximisation step that already learns the two
per-exposure amplitudes, checked on held-out exposures). A component the data do not support has $\tau\to0$ and costs nothing; one they
support grows. For a component seen through $n_{\mathrm{eff}}$ independent constraints of noise $\sigma$, the estimate is shrunk by
$\tau^2/(\tau^2+\sigma^2/n_{\mathrm{eff}})$, so the resolved resolution $j$ rises with the amount of data, and *which* components open
depends on its diversity: dithers and rotations open $\boldsymbol x$; sources of several colours open $(\boldsymbol x,\lambda)$; epochs open
$t$; many exposures per pixel open $(r,\boldsymbol p)$; read-ordered patterns open $(r,s)$. Today's minimal model is (I1) to (I4) with every
amplitude at zero except the per-exposure ones. Rule 2 of appendix E.7 holds: the state grows with exposures and with resolved field
modes, not with pixels, except $G$ and $\rho$ per pixel, which open only with many exposures per pixel.

**One state or several?** One shared $\boldsymbol h$ lets a single physical cause move several factors together (focus changes the kernel
and the distortion; contamination changes throughput and kernel wings), which is where the elegance and the statistical strength are.
The cost is that a badly learned component contaminates every factor. Proposed: one state, with decoders that read only the components
their row of the table allows (a mask on (I3) per decoder), so the skeleton, not the network, decides who may depend on what.

**Degeneracies each component brings** (to be added to section 4 before it is switched on): flat field against a gradient of the sky
(broken by dithers and rotations); distortion against a common warp of the sky (invisible to images alone: fixed by a convention, or by
position anchors, appendix E.9); kernel against the blur of the sky (the blur convention; broken by an instrument with a sharper
kernel); throughput over the field against colour gradients of the sky; foreground against diffuse sky ("light fixed on the sphere is
sky": broken by time and by rotation); variable sky against variable throughput (broken by many sources at once).

**What exists** (as of 23 Nov; appendix E.11 adds two components and three decoders on 24 Nov). Two levels of (I3): instrument and filter ($\bar h$, $\bar\gamma$) and exposure ($\boldsymbol z_e$, $u_e$), plus six
geometric and six background numbers per exposure outside the state. Missing: every component on $\boldsymbol x$, $(\boldsymbol x,\lambda)$,
$r$, $(r,\boldsymbol p)$, $(r,s)$ and $t$; $F$, $G$, $\mathcal N$; the variance from the model. The renderer already blends kernels across
detector nodes and carries wavelength nodes, so (I1) needs no new machinery for $k$ and $A$.

**Noise, after Seb's remarks of the same day.** The pipeline's data-based variance (Neyman) biases fluxes and is not to be used as the
weight. Candidates, to be compared on the flux ratio and on held-out scores: weights from the blank-sky scatter with a mask (the choice
made in SNLS); the variance from the model's $\mu$ (Pearson), updated with the fit; Mighell's modified statistic for Poisson data
(Mighell 1999); the Poisson likelihood itself where counts can be reconstructed. (I2) is the place where each of them lives.

**Questions for criticism.** (i) One state or one per factor? (ii) Amplitudes by expectation-maximisation, by held-out likelihood, or
both? (iii) Should $F$ pass through $G$ only (as written) or also through part of $k$ (scattered light does, zodiacal light is
smooth)? (iv) Is the focal-plane frame the right home for $A$ when the filter sits in a pupil rather than near the focal plane?

---

### E.11 One latent sky, rendered through the environment of each exposure (24 November; first version built)

Seb, 24 Nov: "time to be more ambitious": a model with all filters and exposures that learns one set of latent variables for the sky,
which render differently for each exposure and its environment (its coordinates in several dimensions). This section joins 2.8 (an
item as a few latents) and E.10 (the instrument as one state) into one statement, says what of it was built that day, and what is still
restricted. It replaces nothing in appendix E.0 to E.7: it is equation (G1) with both of its learned families written as decoders.

**Statement.** The sky is a table: one row per item, $(\boldsymbol x_n,\Sigma_n,a_n,\boldsymbol z_n)$, position, shape, amplitude and $d$
latents. Nothing in the table refers to a filter, an instrument or an exposure. A datum has an environment
$\phi=(\text{instrument},\ r,\ \boldsymbol p,\ \lambda,\ t,\ e)$: instrument, detector, position on it, wavelength, time, and the exposure as
a label. The expected signal is

$$
\Lambda_e(\boldsymbol\xi)\;=\;\sum_n a_n\int d\ln\lambda\;\underbrace{A(\lambda;\phi)}_{\text{throughput}}\;
\underbrace{S_\psi(\ln\lambda;\boldsymbol z_n)}_{\text{spectrum from the latents}}\;
\underbrace{K\big(\boldsymbol x_n-\Omega(\boldsymbol\xi;\phi);\ \Sigma_n,\ \boldsymbol h(\phi)\big)}_{\text{kernel at the item's size}}\;+\;B_e(\boldsymbol\xi),
\qquad d_e(\boldsymbol\xi)\sim q\big(\cdot\mid\Lambda_e(\boldsymbol\xi),\phi\big). \tag{L1}
$$

One set of latents is read by every exposure; what differs between two exposures of the same item is only $\phi$. $\Lambda$ is linear in
the amplitudes $a_n$ for fixed latents and instrument (rule 1 of appendix E.7 holds; it is not linear in $\boldsymbol z_n$, which is the
price of a non-linear decoder, and the flux step of section 7.3 then acts on $a_n$ alone).

**The sky's decoder: a spectrum implicit in wavelength.**

$$
\ln S_\psi(u;\boldsymbol z)\;=\;\frac{1}{\sqrt{H}}\sum_{h=1}^{H}B_h(\boldsymbol z)\,T_h(u)+b(u)\;-\;\ln\!\sum_{k}\exp(\cdot)\big|_{u_k},
\qquad u=\frac{\ln\lambda-\ln\lambda_{\min}}{\ln\lambda_{\max}-\ln\lambda_{\min}} . \tag{L2}
$$

$B$ is a small network of the latents, $T$ and $b$ small networks of the wavelength coordinate. So the model holds $H$ templates that are
continuous functions of wavelength, shared by the whole sky, with coefficients that are a non-linear function of an item's latents: the
dictionary of equation (4) with learned templates, and GalaxyGS's form when $B$ is linear. The shape is normalised over the $K$ nodes of the
spectral quadrature (the last term), so the latents carry shape only and $a_n$ carries flux. Wavelength is an input, not an index: any
instrument asks the same networks at its own wavelengths, and the number of quadrature nodes is no longer a number of parameters.
Parameters per item: 2 position + 2 widths + 1 angle + 1 amplitude + $d$ (14 with $d=8$, against 17 before with twelve free coefficients,
and independent of the spectral resolution).

**The instrument's decoder: one state over the environment.** Equations (I3) and (I4) with two variance components beyond the
per-exposure one:

$$
\boldsymbol s(\phi)=f_x(r,\boldsymbol p,\lambda)+f_t(\text{instrument},r,t,\lambda)\in\mathbb R^{m},\qquad
\boldsymbol h=\bar{\boldsymbol h}+\tau_k\boldsymbol z_e+\tau_{sk}W_k\boldsymbol s,\quad
\ln A=\ln T_f+\bar\gamma+\tau_g u_e+\tau_{sg}W_g\boldsymbol s-m(\lambda),\quad
\Omega=\Omega^{\mathrm{aff}}_e+\tau_{sd}\big(W_d\boldsymbol s-\langle W_d\boldsymbol s\rangle_e\big). \tag{L3}
$$

$f_x$ and $f_t$ are small networks; $W_k,W_g,W_d$ are linear decoders that start at zero, so a fit starts as the model without the state.
The kernel therefore depends on the detector, the position on it, the wavelength inside the band and the time; the throughput and the
geometry likewise (a chromatic distortion field per detector, a bandpass that varies over the detector, drifts). Each amplitude $\tau$ is
learned by the damped update that already learns $\tau_k$ and $\tau_g$: the decoded field is kept at unit root-mean-square over the
training exposures and $\tau$ carries its size; a unit Gaussian prior on the decoded values shrinks a factor the data do not need.

**The distribution.** $\sigma^2=(\nu_{r,f}\,\rho_e)^2+\kappa_e\,e^{\eta_{r,f}}\max(\Lambda^{\mathrm{src}},0)+(f_c\,\Lambda^{\mathrm{src}})^2$: $\rho_e$ is the
blank-sky noise of the exposure (one number, the median pipeline error of its faintest fifth of pixels); the second term is the photon
noise of the sources computed from the *model's* signal, with one constant $\kappa_e$ per exposure and a learned factor per detector and
filter; the third is the learned fraction as before. Nothing in the weights is a per-pixel function of the data (Seb's rule of 23 Nov).
*Shortcut, stated:* $\kappa_e$ is estimated once from the pipeline's error array of that exposure, as the median over its bright pixels
of $(\sigma_{\mathrm{pipe}}^2-\rho_e^2)/(d-\text{blank level})$, because the loader does not read gains and exposure times. It is one number
per exposure, so it cannot bias one pixel against another.

**Conventions the new freedoms need** (rule 3 of appendix E.7; added to section 4):

| New freedom | Trades against | Convention | 
|---|---|---|
| amplitude against shape of an item's spectrum | $a_n$ against a constant in $\ln S$ | the shape sums to one over the quadrature nodes |
| throughput field over detector, wavelength, time | the flux scale $c(\lambda)$ | the reference set's mean, taken with the field on the 3 × 3 lattice, is the published curve at every node (the existing rule, extended) |
| a pattern of throughput fixed on a detector | a gradient of the sky | none; broken by dithers and rotations, shrunk by the prior otherwise |
| displacement field | the translation of an exposure | the field has zero mean over each exposure's lattice and wavelength nodes |
| displacement field common to all exposures | a warp of the sky | none; the prior shrinks it; invisible to images of one orientation |
| kernel that moves over the detector | the displacement field | none: only their sum is identified. Predictions do not depend on the split |
| time dependence of throughput | a variable sky | the sky is static, so today all of it goes to the instrument |
| latents | any invertible map of $\boldsymbol z$ absorbed by $B$ | none needed for prediction; the latents have no preferred axes until anchors (E.9) give them one |

**Built on 24 November** (`torchsky` branch `onesky`, private settings, all off by default; the default fit is unchanged bit for bit):
`item_latents` (equation L2; latents and decoder fitted first to the warm-start spectra), `state_dim` (equation L3), `noise_poisson`
(the distribution above). New optional header cards `TSMJD` and `TSKAPPA`. Tests: `tests/test_exposure_fit_latent_state.py`.

**Restrictions still in force in this first version**, each with its way out:

| Restriction | Way out |
|---|---|
| An item's two widths and angle are its own, not decoded from the latents, and are the same at every wavelength | decode $\Sigma_n(\lambda)$ from $\boldsymbol z_n$ too; needs the rasteriser to take a shape per wavelength node |
| No shift $\zeta_n$: the templates live in the observed frame | level Z2 with anchors (appendix E.9) |
| No prior on the latents; no encoder | a population prior once the latents are seen to be stable between halves |
| The focal plane is "a detector and a position on it"; nothing ties two detectors | one frame per camera from the detector layout |
| Time is one number per exposure, scaled by the span of the fit's exposures | read times inside a ramp; a longer baseline |
| The background, the stripes and the flat field do not read the state ($F$, $G$, $B$ of equation I1) | the next decoders of the same state |
| One state for the three decoders, no mask per decoder | masks once $G$ and $B$ are added (they must not read wavelength) |
| The prior on the decoded fields has the weight of one exposure's pixels, stronger than its proper weight for a field shared by many exposures | weight it by the number of exposures that constrain it |
| One sky box per fit: the decoder is not yet shared between fields | several tiles with one decoder and one instrument (step 4) |
| The blur rule and the kernel start use the mean kernel of a filter, without the state | — |

**What would show it works.** (i) Held-out $\chi^2/N$ no worse than free spectra at equal time, with fewer numbers per item (the gate of
level Z1). (ii) In a joint fit of two instruments, each instrument's held-out exposures predicted no worse than when fitted alone (the
gate that failed on 22 Nov). (iii) On the LMC, the three observations fitted ten times worse on bright pixels (appendix A.10) improve,
if their misfit is an effect of the environment. (iv) The learned amplitudes: which fields the data open, and which they close.
