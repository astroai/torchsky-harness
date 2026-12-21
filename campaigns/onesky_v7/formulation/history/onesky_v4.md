# One sky, version 4: learned items, one response per instrument, a closed-form calculus, inferred in a few passes

26 November 2026 · Claude, for Seb · a proposal for criticism · local only, not for public repositories

**Superseded the same night:** two outside reviews found errors in this formulation (list in `onesky.md` 2.16) and section 2 of
`onesky.md` was reworked as version 5. This file is the record of version 4.

**Folded into `onesky.md` on 26 November (evening):** with Seb's agreement this formulation, with the corrections of section 13 worked
in, is now section 2 of `onesky.md`, where equations are tagged (F1) to (F10). This file is kept as the proposal and the exchange.

**Status.** Designed; nothing here has been run. It is written for the target of 2 square degrees and 10 instruments, not for a
20-arcsecond box. It takes the sky of version 2 (items read through one shared learned decoder, scale factored out), the calculus of
version 1 (everything a Gaussian overlap, size as a coordinate, a tree), the instrument state of `onesky.md` section 2.10, and adds
the piece version 2 named as missing: inference trained on a sample and applied in a few passes. Every statement is *measured*
(with its source), *designed* or *expected*; estimates are marked. `onesky.md` is not changed by this document.

## 0. The proposal on one page

**Four objects, one loss.**

| Object | What it is | Size at the target |
|---|---|---|
| The sky | A table of **items**. A row is a pose (position, scale, orientation, elongation), a flux, a stretch in wavelength and a short latent vector. One shared decoder turns the latents into a few positive Gaussian **parts**, each with its own spectrum | about $10^{7}$ to $10^{8}$ rows of about 20 numbers (*estimate*) |
| The instrument | Everything that is not the sky. Per instrument, one learned **response**: what one unit of light at a sky position and wavelength gives in each pixel. It is read from one state over detector, position, wavelength, time and a learned vector per exposure. Its total is the throughput, its centre the geometry, its shape the kernel | 10 networks; about 32 numbers per exposure |
| The detector | The distribution of a recorded number given the expected signal: variance from the model, a learned tail, a learned non-linear map | a small network per instrument |
| The update | One network, shared by the whole sky, that reads the residual of a tile pushed back onto each item and returns a better item. It replaces thousands of optimiser steps by a few passes | one network |

**One loss:** the log-density of exposures that were not used to infer the sky. It trains all four objects, and it is the score
by which the result is judged.

**One calculus.** Sky parts and response components are Gaussians, so one datum is a sum of closed-form overlaps (equation 5).
There is no sky grid, no resampling, no affine transform and no transform on image patches. A part's size and a response
component's size add; that sum is "size as a coordinate", exactly.

**What it drops from today's model:** free Gaussians with 12 fixed spectral bumps as the only sky; the kernel as a free network
tabulated on levels and applied by Fourier transforms; six affine numbers and six background numbers per exposure; conventions
defined per box; Adam on everything, stopped by a clock; the spectrum-only latent decoder of section 2.11 (subsumed: here the
latents decode shape and spectrum together, as in version 2).

**What is bold, and may be wrong:** (i) the response as a signed sum of Gaussians, which failed once in its positive form;
(ii) a shared decoder for items, which lost its one small test; (iii) the update network, which has never been tried here. Section 8
gives the evidence for and against each, and section 9 the first test of each with its fallback.

## 1. Requirements, from the target

Two square degrees ($2.6\times10^{7}$ arcsec²), ten instruments from the ultraviolet to the mid-infrared, pixels from 0.03 to
6 arcsec, on the ground and in space, $10^{11}$ to $10^{12}$ pixel values (*estimate*).

1. No restriction that holds only on a small field: geometry, throughput, kernel, pixel size, foreground all vary over the
   detector, with wavelength and from exposure to exposure.
2. Cost per instrument proportional to its own pixels; cost per area flat; the sky splits into tiles.
3. Learnable: more accurate with more data and with more diverse data, without a change of form.
4. Differentiable end to end.
5. Physics is an input or a start (header geometry, published curves, official point-source images, metadata), never a constraint.
6. The expected signal is linear in the sky's fluxes. Everything non-linear belongs to the detector.

## 2. The sky: items read through one shared decoder

Version 2 wrote the sky as $\sum_n a_n\,\psi\big(\mathsf R_n^{\top}(\boldsymbol\theta-\boldsymbol\theta_n)/s_n,\ \lambda/\kappa_n;\ \boldsymbol z_n\big)$
with $\psi$ one shared network. Its two difficulties were rendering $\psi$ through a kernel and a first test it lost. The change
here: **the shared decoder does not output a function to be sampled; it outputs Gaussians.**

$$
\nu(\boldsymbol\theta,\ln\lambda)=\sum_n a_n\sum_{m=1}^{M}\pi_m(\boldsymbol z_n)\;
\mathcal N\big(\boldsymbol\theta;\ \boldsymbol x_n+L_n\boldsymbol o_m(\boldsymbol z_n),\ L_nC_m(\boldsymbol z_n)L_n^{\top}\big)\;
\sigma_m\big(\ln\lambda-\ln\kappa_n;\ \boldsymbol z_n\big),\qquad a_n\ge0,\ \ \pi_m\ge0,\ \ \textstyle\sum_m\pi_m=1 . \tag{1}
$$

$$
\sigma_m(u;\boldsymbol z)=\sum_{k=1}^{K}w_{mk}(\boldsymbol z)\,T_k(u),\qquad w_{mk}\ge0,\quad T_k\ge0 . \tag{2}
$$

| Symbol | Meaning |
|---|---|
| $\boldsymbol x_n$, $L_n=s_n\,\mathsf R(\vartheta_n)\,\mathrm{diag}(1,b_n)$ | the item's pose: position, scale, orientation, elongation. Continuous, fitted |
| $a_n$ | its flux |
| $\kappa_n$ | its stretch in wavelength; $1+z$ for a redshifted source; starts at 1 |
| $\boldsymbol z_n\in\mathbb R^{d}$ | its latents; $d$ of order 8 to 16 |
| $\pi_m,\boldsymbol o_m,C_m,w_{mk}$ | weights, offsets, shapes and spectral weights of the $M$ parts, in the item's own frame: outputs of **one decoder shared by the whole sky** |
| $T_k$ | $K$ spectral templates, continuous non-negative functions of log wavelength (small networks), shared by the whole sky |

- **Scale is factored out of the network** (version 2's point). The decoder sees an item in units of its own size, orientation
  and stretch. The same weights serve a 10-milliarcsecond core and a degree of cirrus, a source at any angle and at any redshift.
  All the range in scale sits in $\ln s_n$.
- **A plain Gaussian item is the special case** $M=1$, $\boldsymbol o=0$, $C=I$ with free spectral weights. Such free items stay
  in the table for whatever the learned family does not hold. So the learned family can cost rows, never accuracy, and the sky of
  version 3 is inside this one.
- **Shape depends on wavelength**, because each part has its own spectrum: a red compact part and a blue extended part make a
  colour gradient inside one item. The restriction "one shape per item at every wavelength" is gone.
- **The signal is linear in $a_n$** (and in the spectral weights of free items), so with everything else held the fit of the fluxes
  is convex.
- **Positive.** Nothing in (1) can be negative.
- **An item is still not a source.** It is whatever coherent piece of light one row describes well: a star, a clump, a galaxy.
  The model has no detection step and no catalogue.
- **Stored on a tree:** the key of an item is the HEALPix order given by its size and the cell given by its position. Tiles are
  cells of low order with a halo of one response reach.

**Amended on 26 November after Seb's comments (section 13).** Equation (1) is a restriction: each part is a product of a shape
and a spectrum. The general form is equation (8). Motion on the sky is part of the pose from the start, not "later"
(section 13.2). Rows are not independent: a row at a coarse scale also gives the expected population of finer rows
(section 13.4).

**Why not a network of position and wavelength as the sky.** It would have to be sampled at the finest pitch for every
instrument; its weights are shared by every tile; nothing in it is positive or compact. Equation (1) is a network too, with the
structure put where the sky has it: a set of posed pieces, a shared description of what a piece can look like.

## 3. The instrument: one response, read from one state

**One object.** The response of pixel $c$ of exposure $e$ to a unit of light at sky position $\boldsymbol\theta$ and wavelength
$\lambda$:

$$
P_e(c\mid\boldsymbol\theta,\lambda)=\sum_{j=1}^{J}w_j(\boldsymbol h)\;
\mathcal N\big(D_e(\boldsymbol\theta,\lambda)-\boldsymbol p_c-\boldsymbol\delta_j;\ S_j\big),
\qquad \boldsymbol h=H_i\big(\phi_c,\lambda,\boldsymbol\epsilon_e\big). \tag{3}
$$

| Symbol | Meaning |
|---|---|
| $D_e(\boldsymbol\theta,\lambda)$ | the map from the sky to the detector: the header solution with its distortion as the start, plus a learned displacement read from the state. **Not affine.** It may depend on wavelength (refraction, dispersion) |
| $\boldsymbol p_c$ | the pixel's position on the detector |
| $(\boldsymbol\delta_j,S_j)$ | a fixed pyramid of offsets and sizes in pixel units, per instrument: small stencils at each size, from a fraction of a pixel to the field |
| $w_j$ | weights of the pyramid, **signed**, read from the state. They are the response |
| $\phi_c$ | the pixel's environment: camera, detector, readout unit, position on the detector, time, and the exposure's metadata (airmass, parallactic angle, temperatures, Sun and Moon angles) |
| $\boldsymbol\epsilon_e$ | a learned vector per exposure, about 32 numbers: what this exposure is (seeing, focus, atmosphere) |
| $H_i$ | the state network of instrument $i$: small feature grids over the detector at several resolutions, plus a small network; each resolution has a learned amplitude that starts at zero |

**Throughput, geometry and kernel are the moments of this one object**, not three modelling choices:

$$
\underbrace{\textstyle\sum_j w_j}_{\text{total}}=\text{throughput}\times\text{gain}\ \Big(\times\frac{1}{\text{pixel solid angle}}\ \text{for surface-brightness data}\Big),\qquad
\underbrace{\text{centre}}_{\text{first moment}}=\text{geometry},\qquad
\underbrace{\text{the rest}}_{\text{normalised, centred}}=\text{kernel}.
$$

Any response has a unique total, centre and centred shape, so writing it in these three parts loses nothing. What was a
restriction in `onesky.md` was holding each part constant over the detector, across a band and in time. Here all three vary with
everything in $\phi_c$, $\lambda$ and $\boldsymbol\epsilon_e$. Pixel size that varies over the field needs no parameter: it is the
Jacobian of $D_e$, and for data in surface-brightness units it enters the total.

**Additive terms.** A foreground $f(\phi_c,\lambda,\boldsymbol\epsilon_e)\ge0$ (light not fixed on the sphere) passes through the
same total as the sky, which ties the flat field to the background. A detector term $B(\phi_c,\boldsymbol\epsilon_e)$ (offsets,
dark, read-ordered patterns) is added after. Both are heads of the same state.

**The detector: where non-linearity and the unknown live.**

$$
d_e(c)\sim q\big(\,\cdot\mid \mathcal D_i[\Lambda_e](c),\ \boldsymbol\psi(\phi_c)\big),\qquad
\mathcal D_i[\Lambda]=\Lambda+\tau_{\mathcal D}\,\rho_i\big(\Lambda\ \text{in a small neighbourhood},\ \phi_c\big). \tag{4}
$$

$\mathcal D_i$ is a learned local map of the *model's* signal (count-rate non-linearity, saturation, charge spreading with
signal, trails along the readout), with unit slope at low signal and an amplitude that starts at zero. $q$ has its variance from
the model's signal (blank level plus photon term; never from the datum), and a learned tail for what no term explains. Because
$\mathcal D$ and $q$ read the model and the detector coordinates, not the data, they cannot fit noise.

**Calibration frames are exposures of trivial scenes** (version 2): a dark is the scene zero, a flat a free smooth field. They
pass through the same response and detector and constrain the gain, $B$ and $\mathcal D$ with no sky. Inputs as raw as each
archive allows.

**One network family for all instruments,** with the instrument as an input, is the bold reading; ten separate networks of one
architecture is the safe one. Sharing is a test, not an assumption.

## 4. One datum, in closed form

Across one part the map $D_e$ is replaced by its tangent, with Jacobian $J$ at the part's centre $\boldsymbol\mu_{nm}$; nowhere
else is the geometry linearised. Then, with $\Sigma_{nm}=L_nC_mL_n^{\top}$ and $Q$ wavelengths $\lambda_q$ per band (their
quadrature weights are inside $w_j$):

$$
\Lambda_e(c)=\sum_{q}\sum_n a_n\sum_m\pi_{nm}\,\sigma_{nm}(\lambda_q)\sum_j w_j\big(\boldsymbol h_c(\lambda_q)\big)\;
\mathcal N\big(D_e(\boldsymbol\mu_{nm},\lambda_q)-\boldsymbol p_c-\boldsymbol\delta_j;\ J\Sigma_{nm}J^{\top}+S_j\big)
\;+\;F_e(c)+B_e(c). \tag{5}
$$

- **No grid stands anywhere.** A pixel and a part meet at their exact offset.
- **Size is a coordinate, exactly:** only $J\Sigma J^{\top}+S_j$ appears. The common-blur degeneracy is a translation along it,
  fixed by one declared floor on the sizes of the sky's parts.
- **Each instrument reads the sky at its own scale.** For a response component of size $S_j$, parts much smaller than $S_j$ in a
  tree cell act as one part with their summed flux, mean position and total covariance (error of third order). A pixel reads each
  pyramid level against the tree at the matching order. A 6-arcsecond pixel never touches a 30-milliarcsecond part.
- **The same line covers** a spectrograph (a response narrow in wavelength, a $D_e$ that depends on wavelength) and a photon list
  (the expected count of an item is closed-form).

## 5. Inference: trained on a sample, applied in a few passes

**For a fixed response and Gaussian $q$, the sky sees the data only through two sums over exposures**: the residual pushed back
through the response, and the information. Both are closed-form, both are computed where the exposures are. For a trial part
$\hat\omega$ (a position, a size, a wavelength):

$$
\eta(\hat\omega)=\sum_{e,c}P_e(c\mid\hat\omega)\,\frac{d_e(c)-\Lambda_e(c)}{V_e(c)},\qquad
\iota(\hat\omega)=\sum_{e,c}\frac{P_e(c\mid\hat\omega)^2}{V_e(c)} . \tag{6}
$$

$\eta$ is version 1's map: the sky is complete when it is below a threshold everywhere in position, size and wavelength.
$\iota$ says what the data constrain at each scale.

**One pass over a tile:**

1. Render (5); form the residual with the detector's weights.
2. Push it back: for each item, $\eta$ and $\iota$ on a small stamp in the item's own frame (its scale, orientation and
   stretch), per filter; for the empty tree, $\eta$ at each order.
3. **Update network** $U$, shared by the whole sky: from an item's latents, its stamp and a summary of its neighbours, a better
   pose and latents, and whether to split or drop it. Where $\eta$ exceeds the threshold on the empty tree, an item is born at the
   largest scale that explains it.
4. An exact step on the fluxes with everything else held (convex, positive).

Passes repeat until $\eta$ is below the threshold: a criterion, not a clock. A few likelihood-only gradient steps may follow;
the distance they move the sky is reported as the error of the network.

Why this form: $U$ never sees a pixel of any instrument. It sees residuals already pushed onto the sky through each
instrument's own response, in the item's own frame. So an eleventh instrument adds terms to two sums and changes nothing in $U$;
and the same weights serve every item at every scale.

**Training, on a sample of tiles.** Split the exposures of a tile in two sets. Infer the sky from the first by a few passes.
The loss is

$$
\mathcal L=-\sum_{e\,\in\,\text{held out}}\ \sum_c\ln q\big(d_e(c)\mid\mathcal D[\Lambda_e](c)\big), \tag{7}
$$

with gradients through the passes into the decoder, the templates, the update network, the response and the detector. The
vector $\boldsymbol\epsilon_e$ of an exposure is read from that exposure by a small network (its bright sources against the current
sky), then refined. Today's fit is the special case with no update network: items moved by an optimiser.

**Three products, kept apart** (version 2). The *measured sky*: items after the exact flux step and the likelihood-only steps,
with $\iota$ beside each, so that what the data do not constrain is visible. The *predicted continuation*: what the networks
propose below that. The *surprise map*: held-out pixels the model does not predict, which is also where a component of the
instrument should open.

## 6. How it gets better with more data

| More of | What changes, without a change of form |
|---|---|
| Exposures of one place | $\iota$ grows at fine scales: items are born smaller and fainter; pose and latents tighten |
| Area | more rows; the decoder, the templates and the update network see more kinds of light |
| Instruments, filters, spectra | more terms in (6); templates resolved more finely in wavelength; $K$ and $d$ raised while the held-out score improves |
| Dithers, rotations, epochs, seeing | amplitudes of the state's resolutions leave zero: finer structure of the response over detector, wavelength and time. The prior on each is weighted by the number of exposures that constrain it |
| Calibration frames, raw inputs | the gain, the additive terms and the non-linear map, with no sky in the way |
| Anything the model lacks | structure in held-out residuals stacked on detector coordinates, signal or time: the signal to open a component |

## 7. Conventions, for a field and not for a box

The rule of `onesky.md` section 4 stands: one declared convention per exact degeneracy, none more.

| Degeneracy | Convention |
|---|---|
| Flux scale, a function of wavelength | one reference system for the whole field; catalogue fluxes enter as measurements with a learned zero-point per survey (`onesky.md` 2.9) |
| Frame, rotation, scale, a common warp | Gaia positions as measurements |
| Common blur | a floor on the size of sky parts; responses untouched |
| Centre of the response against the displacement | the pyramid's centre is zero (pinning it cost held-out score once on SMACS; to re-test) |
| Sky against foreground | light fixed on the sphere is sky. The largest scale kept is the largest dither; stated as a limit, not hidden |
| Wavelength stretch against the templates | redshift rows as measurements; without them $\kappa=1$ |
| Latents | none needed for prediction; any invertible map of the latents is absorbed by the decoder |

## 8. Evidence for and against each element

| Element | For | Against |
|---|---|---|
| Positive Gaussians as the sky's calculus | *measured* on real JWST exposures (14 to 18 Nov): fluxes within 2% of the mosaic where a grid sky carried 2.3 to 3.4 times too much | — |
| A shared decoder for items | latent spectra gained 0.07 to 0.12 in held-out $\chi^2/N$ on JWST (two seeds) | *measured*, 13 Nov, one synthetic sky, no instrument: a learned profile lost to Gaussians by 2 to 10; trained on three skies it did not transfer at small size; its latents were not stable under magnification. The test had a renderer defect and few steps; here the family contains the plain Gaussian. Still: this is the element with the worst record |
| Response as signed Gaussians on a pyramid | *measured*, 13 Nov, stand-in kernels: $9.7\times10^{-4}$ and $2.6\times10^{-3}$ of the peak; the competing paper fits 873 million pixels in 8 GPU-hours this way | positive weights fail ($3\times10^{-3}$ to $10^{-2}$, half the spike signal lost). On the kernels learned on SMACS no route reached $10^{-3}$, and those kernels were themselves wrong at the time. Bright cores are where we lose today |
| Geometry as a learned map; total with the pixel's solid angle | 2.4% variation of pixel solid angle *measured* on SPHEREx files | a distortion field was pruned on 20-arcsecond boxes, which could not show it |
| A state with learned amplitudes | on the LMC the kernel field stayed open at 4 to 5 times the per-exposure scale | closed on the cluster in two seeds; no change of held-out score anywhere yet |
| Update network | published for radio imaging and as learned optimisers (read in part on 13 Nov, not verified) | never tried here; version 2 listed it as "not designed" |
| Held-out log-density as the training loss | it is already our score | the score is dominated by a few bright pixels (*measured* today: 2.7% of pixels carry 54 to 60% on HST); the loss needs the detector's tail to be right first |

## 9. First tests, each on a test bed that can show it

No test on a 20-arcsecond box. The smallest bed is one full detector footprint of each instrument in the fit.

| # | Question | Measure | If it fails |
|---|---|---|---|
| 1 | Does a signed pyramid hold a diffraction-limited response and a seeing-limited one, and how fast is (5)? | error against the official point-source images of NIRCam (both channels), WFC3/IR and one ground camera, at most $10^{-3}$ of the peak; microseconds per pixel visit on one GPU over a full detector | compact parts read from tables at exact offsets (built), the pyramid kept for everything wider |
| 2 | Does a shared decoder pay? | on real exposures, held-out score against the number of numbers in the sky table: learned items against free items | free items with learned templates (the sky of version 3); latents only as compression after the fit |
| 3 | Does the update network reach the optimiser's sky? | on tiles it never saw: held-out score after 1, 3 and 5 passes against a long direct fit; the same sky from two starts | a direct fit with the exact flux step; the network kept as a start only |
| 4 | Does the response learn its structure at detector scale? | held-out exposures at other detector positions, epochs and seeing; ground data included | — (this is the instrument; it has no fallback, only a slower route) |
| 5 | Deeper? More resolved? | the quarter-against-three-quarters test and the coherence of two half skies against spatial frequency (`onesky_review.md` 2.3) | the project's claim is withdrawn, not the model |

Tests 1 and 2 need no new data (SMACS and the LMC, at full detector). Tests 3 to 5 need area and a ground instrument: COSMOS
exposures, not downloaded.

## 10. Cost at the target (*estimates*)

| | Count | Basis |
|---|---|---|
| Overlaps per pixel visit | about 200 | version 1's count for a 13 × 13 stencil on 6 to 7 sizes with merged reading; never measured |
| Time per pixel visit | 3 to 10 microseconds | the competing paper's measured 3, for a given response |
| Applying to $10^{12}$ pixels | 5 passes × (render + push back) × 5 microseconds = $5\times10^{7}$ s, about 100 GPUs for a week | — |
| Training on 1% of the area | $10^{10}$ pixels × 100 passes × 10 microseconds = $10^{7}$ s, about 120 GPU-days | — |
| Sky table | $10^{8}$ rows × 20 numbers: 8 GB | 3 million sources × about 30 rows; fewer if learned items pay |

Today: 0.3 to 1 millisecond per pixel visit and 85 GPU-years for the same area (`onesky_review.md` section 1).

## 11. Approximations this formulation makes

| Approximation | Breaks when | Way out |
|---|---|---|
| The sky map is linear across one part | a part is as large as the distortion scale (arcminutes) | split the part |
| The response is a finite pyramid of Gaussians | structure finer than the smallest stencil; very long spikes | refine the pyramid; tables for the core |
| The pyramid's weights are signed, so the expected signal can dip below zero beside a sharp core | the variance needs a non-negative signal | the variance reads $\max(\Lambda,0)$; a penalty on negative response if it grows |
| Merging parts below a response size keeps moments to second order | strongly skewed groups | read one order finer |
| The detector map is local and reads the model's signal only | persistence across exposures | history of the model's signal as an input |
| Variance from the model, Gaussian core with a learned tail | few counts | Poisson; the ramp likelihood on raw inputs |
| Each part is a shape times a spectrum (equation 1) | a velocity field inside an item at resolving power above about 500; strong gradients that need many parts | equation (8): the decoder takes rest wavelength as an input |
| The pose is an affine map of the item's own frame | inclined discs, strongly lensed arcs | the rest stays in the latents; several rows along an arc |
| Rows are independent | clustering; light below the threshold of birth | the population head of section 13.4 |
| The sky's fluxes are constant in time (positions are not: section 13.2) | variable sources; SPHEREx takes a source's channels on different dates | a flux that depends on time per item; until then the surprise map |
| The update network is as good as its training sample | a kind of sky it never saw | the likelihood-only steps, and the surprise map says where |

## 12. What I need from you

1. Is this the reading of version 2 you meant: one row per coherent piece of light, its content decoded by weights shared over
   the sky, scale factored out? Or did you mean its other half (raw inputs, the predictor across scales) first?
2. The loss of section 5 is self-supervised learning on native pixels with the measurement model as the decoder. That is close to
   the ground of `torchsky_sky_ssl_research_plan.md`, which I have kept apart from this work as agreed. Should the two be linked?
   **Answered, 26 Nov:** that plan "is somewhat different"; the two could be linked in a single document one day. Kept apart.
3. The field and the ten instruments. COSMOS is the obvious one and none of it is downloaded.
4. Calibrated inputs first, or raw from the start as version 2 said?

## 13. Amendments after Seb's comments on the sky, 26 November

Five comments, five answers. All of it is *designed*; nothing is run. Numbers from memory are marked.

### 13.1 Shape and spectrum need not be factored

**It was an approximation, and section 11 did not list it.** In equation (1) one part is a shape times a spectrum. An item is a
sum of $M$ such products, so an item is not a product, and the sky as a whole is not factored. But the product per part is a
choice, and the calculus does not need it. What equation (5) needs is only this: *at each wavelength, the item is a sum of
Gaussians in position.* The wavelength integral is already a sum over nodes $\lambda_q$. So the general form costs no extra
overlap:

$$
\nu(\boldsymbol\theta,\ln\lambda,t)=\sum_n a_n\sum_{m=1}^{M}\pi_m(\boldsymbol z_n,u)\;
\mathcal N\big(\boldsymbol\theta;\ \boldsymbol x_n(t)+L_n\boldsymbol o_m(\boldsymbol z_n,u),\ L_nC_m(\boldsymbol z_n,u)L_n^{\top}\big),
\qquad u=\ln\lambda-\ln\kappa_n,\quad \sum_m\!\int\!\pi_m\,du=1 . \tag{8}
$$

The shared decoder takes the rest wavelength $u$ as an input and returns weights, offsets and shapes of the parts at that
wavelength. Equation (1) is the restriction "offsets and shapes do not depend on $u$, and $\pi_m(\boldsymbol z,u)=\pi_m\sigma_m(u)$".
The linear templates of equation (2) are a second restriction of the same kind (a spectrum as a sum of $K$ fixed curves); in
(8) they are the first layer of the decoder, or its start.

| | Equation (1) | Equation (8) |
|---|---|---|
| Decoder evaluations per pass | one per item | one per item and rest-wavelength node (tabulated once per item on about 200 nodes, then interpolated) |
| Overlaps | unchanged | unchanged |
| Linear in | fluxes, and spectral weights of free items | fluxes only |
| Holds without more parts | colour gradients as a few parts | a part that moves or changes size with wavelength: a velocity field, a gradient |

When the restriction shows: a velocity field moves a line by $v/c$ in $\ln\lambda$ across the item. At resolving power 40 to
130 (SPHEREx) one element is 2,500 to 7,300 km/s wide, so it cannot show. At 1,000 and above (NIRSpec, grisms, fibre spectra) it
does. Below that, (1) is not wrong, only wasteful in parts.

**What must never be factored is the latent.** One vector $\boldsymbol z_n$ drives shape and spectrum together. That is what lets
a spectrum predict a shape and a shape predict a spectrum, which is the whole use of SPHEREx next to sharp imaging (section 13.5).
The instrument side was never factored: the response depends on pixel and wavelength jointly.

### 13.2 The rest frame in position

Redshift takes the stretch out of wavelength. The pose already does the same in position: the decoder sees an item in units of
its own size, orientation and elongation. Four things are left, and they are not the same kind.

| What | Is it in the model | Proposal |
|---|---|---|
| Rest wavelength changes the shape seen in a band (a filter at redshift 2 sees what a bluer filter sees at redshift 0.5) | yes with (8); only through parts in (1) | (8) |
| Expansion dims surface brightness by $(1+z)^4$ and stretches the projected profile | **no, and it should be** (corrected after Seb's second comment; see below the table) | the row stores a rest-frame surface brightness $b_n$, with $a_n=b_n\,s_n^{2}\,\kappa_n^{-4}$: exact, no cosmological parameter |
| Apparent size against intrinsic size | no | $r_n=s_n\,d(\kappa_n)/\kappa_n$ with one function $d$ (the transverse distance) shared by the whole sky, given by a cosmology as an input. The pixels cannot tell it; it is a labelling, used by the population head (13.4) and to read the latents |
| Projection: an inclined disc is not a stretched face-on disc; a lensed arc is not a stretched source | partly: the affine pose takes out what is affine (weak shear sits in the pose) | the rest stays in the latents. A learned deflection shared by all items behind one lens is the exact counterpart of redshift in position; not planned |
| Position changes with time: proper motion, parallax | **no, and it must be** | $\boldsymbol x_n(t)=\boldsymbol x_n+\boldsymbol\mu_n\,(t-t_0)+\varpi_n\,\boldsymbol\Pi(t)$: three more pose numbers, zero at the start, Gaia rows as measurements. HST and JWST imaging of COSMOS are about 20 years apart (*from memory*): a star at 10 milliarcseconds per year moves 0.2 arcsec, seven short-wavelength NIRCam pixels |

Writing "static first" in section 2 was a one-epoch shortcut of the kind this document is meant to end.

*Corrected later the same day (outside review; `onesky.md` 2.14): the power is 4 for energy per unit $\ln\lambda$ but 3 for photons
and for MJy/sr, which is what the model's sky and our files are. Equation (10) below is the energy form.*

**The stretch $\kappa$ is one number that acts on four things** (second comment of 26 Nov; my first answer had this wrong: it
called both the flux and the size relation unknown functions that could only be labelled. One combination is exact). For a
source of luminosity $\ell$ per unit $\ln\lambda$ and size $r$, at transverse distance $d(\kappa)$:

$$
\lambda_{\rm obs}=\kappa\,\lambda_{\rm rest},\qquad
\Delta t_{\rm obs}=\kappa\,\Delta t_{\rm rest},\qquad
s=\frac{\kappa\,r}{d(\kappa)},\qquad
a=\frac{\ell}{4\pi\,\kappa^{2}\,d(\kappa)^{2}}
\quad\Longrightarrow\quad
\frac{a}{s^{2}}=\frac{\ell}{4\pi r^{2}}\;\kappa^{-4}. \tag{10}
$$

- **The distance cancels.** Surface brightness falls as $\kappa^{-4}$ whatever the cosmology (it needs only an expanding metric
  and conserved photons). The exponent is exactly 4 because the sky is a density per unit $\ln\lambda$; per unit wavelength it
  would be 5, per unit frequency 3.
- **The stretch of the profile is one factor,** the same in every direction: $\kappa/d(\kappa)$. The pose's scale $s_n$ takes it
  exactly, and the profile in the item's own units does not change. Only reading $s_n$ as a physical size needs $d$.
- **In the model** the row stores $(b_n,s_n,\kappa_n)$ with $b_n=a_n\kappa_n^{4}/s_n^{2}$. This is a one-to-one change of
  variables: every sky that could be rendered before still can, so it is not a constraint. It changes what the shared networks
  see: the decoder, the update network and the population head read a brightness that means the same thing at every redshift.
- **What it buys.** (i) Latents that do not have to encode distance. (ii) The birth threshold in rest-frame terms: a row of
  given brightness is 81 times fainter at redshift 2 and 2,401 times at redshift 6, so the unresolved part of equation (9) must
  carry the factor. (iii) Some information on the stretch from brightness and size alone, through the population head; it is
  degenerate with evolution, and held-out redshifts say how much is real.
- **What it does not undo.** Dimming puts the outer profile under the noise. The fit reads the profile through the likelihood,
  not through an isophote, so this is not a bias; but the outer parts are then prediction, and $\iota$ says so.
- **Time** is stretched by the same $\kappa$: a flux that varies is a function of $(t-t_0)/\kappa_n$ when variability enters.

### 13.3 Referentials

**The rule that separates sky from instrument:** the sky is a function of direction on the celestial sphere (and of time for
what moves or varies), and of nothing else. The instrument is a function of everything *except* direction on the celestial
sphere. If the response could read celestial coordinates it could absorb the sky. Foregrounds are the third class: each in the
frame of its cause.

**The chain from the sky to a pixel.** Known steps are exact; learned steps are displacements that start at zero.

| Step | Frame reached | Exact or learned | Numbers |
|---|---|---|---|
| 0 | celestial unit vector at a reference epoch; stored as a tree cell and an offset in that cell's own tangent frame | exact | no tangent plane for the field; no projection shared by tiles |
| 1 | apparent direction at the exposure's time: motion, parallax, aberration | exact (aberration changes the scale of a 1-degree field by up to 0.36 arcsec) | none |
| 2 | telescope frame: field angle from the optical axis | exact rotation on the sphere | 3 per exposure, from the header |
| 3 | focal plane | learned map of field angle, wavelength and the exposure's vector (focus, flexure, temperature); on the ground it includes refraction, which reads the horizon frame and wavelength (about 2 arcsec across 1 degree at 45 degrees from the zenith) | one map per instrument |
| 4 | detector: chip, column, row | placement of each chip (shift, rotation, tilt), slow in time; then pixel-level terms | a few per chip |

$D_e$ of equation (3) is the composition of steps 1 to 4. The six affine numbers per exposure of today's model stood in for
all of it on a 20-arcsecond box.

**Where the throughput lives: not in one frame.** It is a product of causes, each fixed in its own frame:

| Cause | Its frame |
|---|---|
| Pixel sensitivity, quantum efficiency against wavelength | detector (chip, column, row) |
| Filter: the bandpass moves with position and angle of incidence; for SPHEREx the filter *is* the detector position | focal plane, jointly with wavelength |
| Vignetting, mirrors, optics | field angle (telescope frame) |
| Atmosphere, clouds | horizon frame and time, per exposure |
| Zodiacal light | direction from the Sun and time (foreground, not throughput) |
| Extinction in the Galaxy | celestial: it is sky, not instrument |

So the state $H_i$ reads **every frame of the chain** as inputs: chip, pixel, focal-plane position, field angle, rotator angle,
altitude and parallactic angle, time, metadata. Each of its feature grids is attached to one frame (a per-pixel table on the
detector, a coarse grid on the focal plane times wavelength, a coarse grid on field angle), each with an amplitude that starts
at zero. Which frame an effect belongs to is decided by diversity: dithers separate detector from sky, rotations separate
detector from optics, airmass separates the atmosphere. Without that diversity two frames predict the same data and the choice
does not matter.

**One consequence worth having.** The response is indexed by the receiving pixel. Its sum over pixels for a star is what
photometry measures; its integral over the sky for one pixel is what a flat field measures. They differ by the pixel's solid
angle, which is the Jacobian of steps 3 and 4. With both read from one object, flat fields and stellar photometry agree by
construction (2.4% at stake on SPHEREx, *measured*).

### 13.4 From below a pixel to degrees

Three different questions.

**Below a pixel.** The form allows it: positions and sizes are continuous and equation (5) is exact at any offset. What the
data allow is in two parts, and they must be reported apart:

- *Up to the cutoff of the optics.* What undersampling folded back is recovered from dithers through an accurate response. This
  is measured resolution. SPHEREx (optics 3 to 5.5 arcsec, pixel 6.15), WFC3/IR and Euclid are undersampled, so the gain is real.
- *Beyond the cutoff.* The data hold nothing. What appears there comes from positivity, compactness and the decoder, or from a
  sharper instrument at another wavelength through the shared latent. It is the predicted continuation and is labelled so.

Our evidence so far is against us (compact sources 0.10 arcsec wide in every NIRCam filter; 4.9 against 1.65 from HST to JWST),
and the cause is the accuracy of the response at the core, not the form of the sky.

**Diffuse light at degree scale** (cirrus, light between galaxies). The form holds it at almost no cost: large items at low
order. From 10 milliarcseconds to the 1.8-degree cell of order 5 is 20 orders of the tree. The limit is identifiability: an
instrument measures scales only up to its dither pattern, unless its zero level is known. With ten instruments, the one with an
absolute level and a wide field (SPHEREx) carries the large scales for the others, extended in wavelength by the spectra of the
rows. That is a gain only a joint model has.

**The cosmic web. No, not as section 2 was written.** The web is not a pattern of brightness; it is the arrangement of items in
position and redshift. The table can store it (every row has $\boldsymbol x$ and $\kappa$) but nothing in section 2 models it:
rows are independent. The bold fix is to use **one kind of row at every scale**. A row at a coarse order, with its own stretch
and latents, is a piece of the sky in position, scale and redshift. The shared decoder gives it two outputs: its own light, as
in (8), and the expected population of finer rows inside it,

$$
\bar\mu(\boldsymbol\theta,\ln\kappa,\boldsymbol z)=\sum_{p}\mathcal N\big(\boldsymbol\theta;\boldsymbol x_p,\Sigma_p\big)\;
\chi\big(\ln\kappa-\ln\kappa_p,\ \boldsymbol z;\ \boldsymbol z_p\big)\ \ge0 , \tag{9}
$$

the expected number of rows per unit of position, stretch and latent. It does three jobs. It is the prior the update network
gives to a faint row (galaxies cluster). Its part below the threshold of birth is the unresolved light, rendered through (8):
the density along redshift of `onesky.md` equation (R1). And its coarse rows, over position and redshift, *are* the map of the
web. This is version 2's predictor across scales, moved inside the sky. Redshift rows of the catalogue are its direct
measurements. Not designed further than this; the signal in brightness is far below the zodiacal light and flat-field errors.

### 13.5 The whole sky from SPHEREx: rest-frame latents and redshift at any spot

Facts are those of `onesky.md` section 9.4 (release of 12 November: about 1.18 million detector images of 2040 × 2040 pixels of
6.15 arcsec, a bandpass per pixel, resolving power 35 to 41 below 3.8 micrometres and 112 to 128 above, zodiacal light in the
image, no catalogue).

**The form fits, better than it fits a camera.** A bandpass per pixel is a response that depends on pixel and wavelength
jointly, which equation (3) is. Each exposure is a cut through position and wavelength. No cube is built and nothing is
resampled. A row is then position, flux, stretch and latents, and fitting it is redshift by templates, with the templates
learned. Sources at different redshifts sample the rest-frame decoder finer than one channel.

**What "at any spot" needs, and what it can mean.**

| Need | Status |
|---|---|
| A value where there is no source | section 2 gives latents only where rows are. Equation (9) gives every direction a density over redshift and latents. Without it the answer is no |
| Positions at 6 arcsec | not from SPHEREx alone: blends are not separable at its pixel. Rows are seeded from sharper catalogues (Gaia, Legacy Survey, UNIONS, Euclid; the outer join of pensus) and SPHEREx's light is shared among them by the forward model |
| Shape latents | not constrained at 6 arcsec. The joint latent is trained where sharp imaging overlaps and is predicted continuation elsewhere |
| The zero of the stretch | stars and the gas of the Galaxy are at stretch 1; 76 million spectroscopic rows of zensus are measurements, a share held out as the score |
| The foreground | zodiacal light is 75% to 92% of the blank level (*measured*): it needs a model in the Sun's frame and time, not six numbers per exposure |
| Time | a source's 102 channels are taken on different dates: a variable source or an asteroid makes a false spectrum. Flux against time per row, or the surprise map |

**Kinematics: redshift, not velocities.** One resolution element is 2,500 to 7,300 km/s. A bright source's stretch can be
centred to a fraction of that; the mission states 0.003 in $\Delta z/(1+z)$ for its brightest galaxies, about 900 km/s
(*from memory*). So redshift of the Hubble flow, yes; rotation, velocities of stars or of gas in the Galaxy, no.

**What is honest to promise per spot.** At a detected source: a stretch and latents with an interval. In a coarse cell of
position and redshift: the density of equation (9), measured where lines and catalogue rows constrain it. In one empty
6-arcsecond pixel: nothing measured; a continuum summed over all redshifts along the line of sight does not split by redshift.
The map exists everywhere, and $\iota$ beside it says where it is data and where it is prediction.

**Cost** (*estimate*, same assumptions as section 10). $4.9\times10^{12}$ pixel values × 5 passes × render and push back × 5
microseconds = $2.5\times10^{8}$ s: about 400 GPUs for a week. A SPHEREx pixel reads few parts, so likely less. At today's
speed, 470 to 1,560 GPU-years. One tile is one order-5 cell (3.4 square degrees, the tiling of zensus): $4\times10^{8}$ pixel
values on average, about 6 GPU-hours. About $10^{9}$ rows: 80 GB.

**What this does to the plan.** An order-5 cell *is* the target size of section 1. The baseline is the published per-pixel fit
of six fixed spectral vectors (Saydjari et al., `onesky.md` section 1.5), which has no sources and takes the instrument as
given. The first test is one cell: all its SPHEREx exposures, the catalogue rows as seeds and measurements, one sharper survey;
scored on held-out SPHEREx exposures and held-out redshifts. **The cell is the Extended Groth Strip** (order 5, nested cell 2856,
RA 214.20, Dec +52.80), as chosen on 22 and 23 November and recorded in `onesky.md` sections 9.4 and 9.6; I had forgotten it when
I first wrote this paragraph. It has 426 SPHEREx images at the depth the whole sky has, 13,001 reliable redshifts below 0.6,
HST and JWST imaging, and it is one of zensus's two validation fields. Its files were looked at on 23 November
(`onesky_spherex_data_notes.md`): 18 cut-outs and one full frame, about 3 GB for the whole cell (*estimate*). The north ecliptic
pole (about 29,600 images) is the later cell where depth shows what the decoder can resolve.
