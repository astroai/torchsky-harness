# One sky at every scale, version 3: the photon mixture as amended by the tests

**Superseded the same day by `onesky.md`**, the standalone document, which absorbs this plan and its log.

22 Nov 2026 · Sébastien Fabbro, with Claude Code

Status: model of record. It replaces nothing in versions 1 and 2 (`onesky_v1.md`, `onesky_v2.md`); it states what stands after their tests, what
was never run, and the order in which the missing half is built. The code in `src/torchsky/map/exposure_fit/` (the "minimal model" of 18 Nov)
is the baseline to beat, no longer an oracle to match bit for bit.

## 1. Aim and priorities (Seb, 22 Nov)

1. One formulation for every instrument, in which the sky and the instruments are learned together and separated by the diversity of the data.
2. The best possible sky model **that scales**: larger areas and wider wavelength coverage come before anything else.
3. Higher resolution than any single input, from many views in position and wavelength, verified by an independent sharper instrument.
4. A representation that can be compressed deeply, in the rest frame. With large area and wavelength coverage, that compressed sky is where new
   regularities (and what breaks them) would be looked for.
5. Uncertainty matters, but it is a layer on top: calibrated after the fit (conformal prediction on held-out exposures and on half splits),
   not a constraint on the form of the model. The curvature solver of 22 Nov stays available for the baseline.

Competition: Vassilakis, Cranmer & Belokurov (arXiv:2611.21798) published the closed-form overlap of sky Gaussians with a given, signed
Gaussian-mixture PSF, with spectra from a shared dictionary, on SDSS over 84 arcmin. They learn no instrument, show no resolution gain and give
no uncertainty. GalaxyGS (arXiv:2611.24723) is 3-D and simulated; its ablations are used in section 4.

## 2. The model

Expected data in channel $c$ (a pixel, a spectral bin, later a photon event) of exposure $e$:

$$
\mu_e(c)=\int P_e(c\mid\boldsymbol\theta,\ln\lambda)\,\big[\nu+\nu^{\rm fg}_e\big](d\boldsymbol\theta,d\ln\lambda)+\beta_e(c),\qquad \nu\ge0 .
$$

**Sky: positive items in position, size and wavelength.**

$$
\nu=\sum_n G(\boldsymbol\theta-\boldsymbol x_n;\Sigma_n)\;a_n\,\sigma_n(\ln\lambda),\qquad
\sigma_n(\ln\lambda)=\sum_{k=1}^{K} w_{nk}\,T_k(\ln\lambda-\zeta_n),\quad a_n,w_{nk},T_k\ge0 .
$$

- Position, size and orientation are continuous (kept by the tests of 13 to 16 Nov). The profile is a Gaussian (the learned profile lost).
- The spectrum is a mixture of $K$ templates $T_k$ shared by the whole sky and learned, read at a shift $\zeta_n$ per item. With
  $\zeta_n=\ln(1+z_n)$ the dictionary lives in the rest frame: an item is then a position, a shape, a shift and a few weights. This is the
  compressible form. Today's code is the special case of 12 fixed bumps and no shift.
- A declared floor on the item size is the only statement about resolution on the sky side.

**Instrument: one learned rule, read at the item's own scale.** With kernel $k_e$, geometry $\Omega_e$, throughput $\gamma_e$:

$$
\mu_e(\boldsymbol\xi)=\sum_n a_n\,\bar\sigma_{n,e}\;K_e\big(\boldsymbol x_n-\Omega_e(\boldsymbol\xi);\,\Sigma_n\big)+B_e(\boldsymbol\xi),\qquad
K_e(\boldsymbol u;\Sigma)=\big(k_e * G_\Sigma\big)(\boldsymbol u),
$$

where $\bar\sigma_{n,e}$ is the item spectrum integrated through the throughput. $K_e(\boldsymbol u;\Sigma)$ is the kernel with size as a
coordinate. It is evaluated at the exact offset between a pixel and an item; no sky grid stands between them.

- Compact items (smaller than a threshold $s^\ast$): $K_e$ from the kernel's own tables, smoothed by the item's covariance, read at the exact
  offset. This is what the rendering test of 13 Nov asked for.
- Extended items and the far wings: items merged at the reading scale of that kernel level (today: rasterised on a grid whose pitch follows the
  level). The cost of an instrument then follows its own pixels.
- A spectrograph is the same rule with a kernel that is narrow in wavelength and an aperture or a trace in position.
- Kernel, throughput, registration, background and noise are learned, as in the baseline. Physics enters as starting values only.

**Conventions** (one declared condition per exact degeneracy): as in the gauge table of version 1. Changes still to make: the blur floor declared
on the sky, with kernels untouched (the dilation rule goes); the kernel centroid and the zero level stay as in the baseline until several tiles
and several orientations exist.

**Fit.** Alternate a flux step with the instrument held (convex in $a_n w_{nk}$) and an instrument step with the sky held; the GalaxyGS
ablation (joint 0.152 against staged 0.067) and our diffraction spikes painted into the sky both point there. Today's code moves everything at
once with Adam and stops on a clock.

## 3. What the tests decided, and what was never run

| Element | State on 22 Nov |
|---|---|
| Positive Gaussian items, continuous size | Kept (real data, 14 to 18 Nov) |
| Learned per-item profile; kernel as positive Gaussians; item relocation; smooth grid under items; masked zero rule; kernel-centroid pin | Dropped, each by a test |
| Kernel and throughput across the detector and with time; distortion fields | Pruned on 20-arcsecond boxes only; re-test at detector size |
| Count-rate input and a learned flat | Learns the flat (correlation 0.4 to 0.5); waits for LMC programme 1476 |
| Exact-offset rendering of compact light, no fine sky grid | **Step 1 below** |
| Each instrument reads the sky at its own scale | Never run |
| Wavelength as a coordinate; shared learned dictionary with a shift; spectra in the fit | Never run |
| Blur floor on the sky; convex flux step | Never run |
| Cross-instrument prediction with a frozen sky | Never run |
| Several tiles; SMACS 8-arcminute union; LMC; COSMOS | Not reached (LMC: one tile fitted on 18 Nov) |
| Ramps, calibration frames, predictor across scales, surprise map | Never run |

## 4. Order of work

Every step is scored on real exposures. Synthetic checks are limited to numerical accuracy of the operator.

| # | Build | Gate (real data unless said) |
|---|---|---|
| 1 | Compact items rendered at exact offsets through the kernel tables; fine sky grid no longer read by them | Operator: error against brute-force quadrature below 1e-3 of the peak for items from the floor to $s^\ast$. SMACS: worst F090W point-source residual from 0.26 to below 0.05; held-out score not worse in any brightness bin |
| 2 | Cross-instrument test: sky from HST alone predicts JWST with only JWST's response fitted, and the reverse; one filter held out | Measured against the baseline and against the 0.45 to 1.16 flux ratios of the competing paper's held-out band. Requires the diagnosis of the HST-plus-JWST loss on bright JWST pixels |
| 3 | Wavelength: shared learned dictionary with a shift per item; throughput integrated on it; NIRSpec shutters, then NIRISS slitless | Held-out spectra predicted; held-out filter predicted better than with 12 bumps |
| 4 | Reading scales and tiles: each kernel level reads merged items at its own pitch; several tiles with one response | Cost per instrument follows its pixels; one NIRCam footprint; LMC tiles beat the pipeline at equal budget |
| 5 | Flux step and blur floor on the sky | Fit converges by a criterion, not a clock; dilation rule removed without loss |
| 6 | Calibrated intervals after the fit (conformal, on held-out exposures and half splits) | Coverage per brightness bin on real data |
| 7 | COSMOS with ground instruments; compression of the item list in the rest frame | — |

Open, taken from GalaxyGS and to be tested once each: items local in wavelength or two populations with their own shapes (our items have one
shape at every wavelength: compact sources come out 0.40 of the mosaic's width at F444W); relocation that preserves the rendered image
(3DGS-MCMC), which differs from the relocation dropped on 17 Nov.

## 5. Status log

- 22 Nov: this document. Step 1 is coded in `src/torchsky/map/exposure_fit/` behind the internal setting `direct_compact` (off by default, so
  the baseline's numbers do not move). With it on: the kernel levels of pitch at most (item floor)/0.7 read compact items (larger width below
  `direct_width` = 2 sky pitches) as exact Gaussians on the level's own nodes (`ItemSky.window`); extended items are point-sampled on the sky
  grid and read by cubic B-spline (`ItemSky.sample_coeffs_cubic`); the box-averaged outer levels are unchanged.
  - Operator gate passed (one item through an analytic two-Gaussian kernel, exact answer known; error as a fraction of the brightest pixel;
    sky pitch 0.04, render pitch 0.005 arcsec):

    | Item width (sky pitches) | Baseline, kernel core 0.018 arcsec | Direct | Baseline, core 0.045 arcsec | Direct |
    |---|---|---|---|---|
    | 0.41 (the floor) | 0.38 (peak at 0.64 of the truth) | 1e-5 | 0.14 | 6e-5 |
    | 1.0 | 0.16 | 9e-5 | 0.093 | 8e-5 |
    | 1.9 | 0.058 | 4e-5 | 0.047 | 2e-5 |
    | 2.1 (extended path) | 0.049 | 5e-4 | 0.041 | 3e-4 |
    | 4.0 | 0.015 | 4e-5 | 0.014 | 6e-5 |
    | 8.0 | 0.004 | 1e-5 | 0.004 | 4e-5 |

    The baseline's error is the tent of the sky grid plus the cell average: an excess variance of (sky pitch)²/4 per axis on every item.
    In a fit the learned kernel absorbs part of it by becoming sharper than the telescope's, which is what the dilation rule then fights.
  - Gradients agree with central differences to 1e-5. Cost of one patch render on a CPU, forward plus backward: 0.43 s against 0.24 s (one
    in five items compact in that test; indicative only, no GPU timing yet).
  - Not done: no fit on real exposures with the setting on. `SkyFit.product` refuses a fit made with it (its unknowns are the sky grid).
    Scripts: `notes/onesky_v3_step1/`.
