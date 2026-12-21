# Frozen Engineering Specification — One Sky Version 7 (Tasks 2–4)

**Date:** 2026-11-27 (night) · Local only (`notes/` is git-ignored).
**Source of truth:** [`onesky.md`](../../onesky.md) section 2 (version 7 + v7b surgical fixes) and section 11.1.
**Target:** 2 square degrees, 10 instruments (UV to mid-IR, 0.03" to 6" pixels, $10^{11}$–$10^{12}$ pixel values), then radio interferometry and X-ray photon counting, with no change to the sky model.

---

## 1. Frozen Mathematical Contract (Must Hold in Code)

### Sky `(F1)–(F3)`
- Non-negative Hermitian $2\times 2$ measure of atoms with common rest-frame latents $s_k(\ln\lambda_0) \ge 0$ (Gaussian comb), common attenuation curve $a(\ln\lambda_0)\ge 0$ (min 0, mean 1 over observed rest wavelengths), common rotation curve $a_{\rm rot}(\ln\lambda_0)$ (fixed mean, fixed mean square, positive correlation with $\lambda_0^2$ start).
- Exact points ($C_n = 0$) allowed; motion `(F2)` included when epochs span years.
- Path depth and rotation separate observer layer $T_0(\mathbf r), \Phi_0(\mathbf r)$ (signed, zero area mean) from foreground-in-shift integral over $z' < z_n$ in measure $d\ln(1+z')$.
- Weights $W_{nk} \succeq 0$ are light **arriving** inside the observed union domain $D$. For unpolarised data, $W_{nk} = \frac{1}{2}w_{nk} I_2$ and nothing extra is stored.

### Instrument & Data Distribution `(G1)–(G2), (F4)–(F7)`
- Power detectors: $h_i = G_i(\lambda) A_e^{1/2}(\mathbf p,\lambda) K_e(\mathbf p_i - \mathbf p; \mathbf p, \lambda) A_e^{1/2}(\mathbf p,\lambda)$ with $\sum_i K_0 = 1$, $\sum_i K_q = 0$ ($q\ge 1$), zero unpolarised pre-pixel first moment.
- Interferometers: $h_i = G_{i1}\overline{G_{i2}} A_{i2}^{\mathsf H} A_{i1} e^{-2\pi i \mathbf B_i\cdot \mathbf r/\lambda}$; closed form `(F6)` keeps the $2\times 2$ complex Fresnel matrix $Q = I - 2\pi i b_\parallel C_n$.
- Expected curvature `(F7)`: $W_e = \mathrm{E}_{y\mid\mu_e}[-\partial^2\ln p_e / (\partial\mu_e \partial\mu_e^\top)]$ (never data-dependent observed Hessian).
- Light laws (Poisson, Gamma, Negative Binomial): exact score $(y-\mu)/V$, exact Fisher $1/V$; interferometer visibility has $2\times 2$ real/imag covariance $\frac{P_1 P_2 \pm \mathrm{Re}(\mu^2)}{2m}, \frac{\mathrm{Im}(\mu^2)}{2m}$.
- Rare-event tail: reweighting in the fit (keeping each weight solve convex); in the measurement, **only** on detectors whose $p_e$ carries a rare-event tail (never Poisson photon counting), upper-tail probability cut under $p_{\rm core}(\cdot\mid\mu_C)$ ($t\ge 5\sigma$ on Gaussian core, shift added back).

### Inference Stage One `(F10)–(F11)`
- **No L1 cost in any weight fit.** Weights are always fitted on the likelihood alone (`W_{nk} >= 0`).
- **Births (Step 1):** 1D likelihood-ratio gain $\Lambda^{\rm 1D}_{nk} = 2\max_{w\ge 0}[\ln p(\mu + w M_{nk}) - \ln p(\mu)] > \tilde k^2$ (equals $\max(g_{nk},0)^2/I_{nk}$ for fixed-variance Gaussian; prevents Poisson score-vs-gain infinite loops).
- **Removals (Step 3):** Drop weight with smallest leave-one-out gain $\Lambda_{nk} < \tilde k^2$, refitting after each.
- **Stop:** $\max(\sqrt{\Lambda^{\rm 1D}_{nk}} - \tilde k) < \text{tol}$ over trial atoms with $I_{nk} > 0$, and no surviving weight has $\Lambda_{nk} < \tilde k^2$.

### Measurement of Record `(F12)–(F14)` (Section 2.17)
- Additive record across exposures, tiles, and instruments: unmarginalized normal equations $(\mathbf g, \mathbf I)$ (strictly private nuisances/local tile atoms may be eliminated locally; shared nuisances stay until global Schur elimination).
- Section 2.10 conventions imposed as constraints on $\mathbf q_n$.
- Unit-free rank test: diagonally equilibrate by $D_s = \mathrm{diag}(\mathbf I_{ss})^{1/2}$ (dropping zero diagonals), whiten $\mathrm{range}(\mathbf C_{ss})$, cut eigenvalues of $(\mathbf C_{ss}^+)^{1/2}\mathbf C_{\rm marg}(\mathbf C_{ss}^+)^{1/2} \in [0,1]$.
- Default spatial report per order: the 3 zero-mean differences among each parent cell's 4 sub-cells; spectral report: determined combinations of each cell's $(Z,k)$ block.
- Every estimate carries its marginalized fine-to-coarse window $\mathbf a^\top R \mathbf I_{\rm marg}^- (\mathbf I_{sf} - \mathbf I_{sn}\mathbf I_{nn}^+ \mathbf I_{nf})$.

---

## 2. Mandatory Automated Math Regression Suite (Frozen)

All seven scripts must pass before any Task 3–4 build is considered compliant:
1. `notes/onesky_latent_sky/check_general_formulation.py`
2. `notes/onesky_latent_sky/check_polarisation_and_noise.py`
3. `notes/onesky_latent_sky/check_third_review.py`
4. `notes/onesky_latent_sky/check_fourth_review.py`
5. `notes/onesky_latent_sky/check_cold_reverify.py`
6. `notes/onesky_latent_sky/check_outside_review_27nov.py`
7. `notes/onesky_latent_sky/check_version7.py` and `notes/onesky_latent_sky/check_version7b.py`
8. `torchsky-harness/campaigns/continuous_sky/protocol_v2/test_protocol_v2.py`

---

## 3. Task 3 Spec — Test 1 of Section 11.1 (`(F6)` Calculus Benchmark)

**Goal:** Decide which calculus computes `(F6)` and its transpose to the accuracy gate, and measure whether the `3 us/pixel/round` budget of Section 2.13 is reachable.

- **Exact Reference Oracle (double precision):**
  - Where official PSF is optical-only (JWST STPSF `OVERSAMP`): zero-padded Fourier product of optical PSF × analytic Gaussian atom × analytic pixel-box sinc × exact sub-pixel phase shift, with local non-affine WCS pixel Jacobian.
  - Where official PSF already contains pixel response (SPHEREx 441 zones): directly evaluated oversampled effective PSF (never convolve with pixel box a second time!).
- **Test Beds (in order):**
  1. One full NIRCam detector (`2048×2048`) at undersampled `F090W` (0.031") and `F277W` (0.063"), real non-affine header WCS distortion, spatially varying STPSF basis (`Q` modes), sparse (cluster-like) and crowded (LMC-like) atom lists spanning exact points ($C=0$) to wide atoms + tile seams.
  2. Winner checked on WFC3/IR (0.13"), SPHEREx (`2040×2040`, 441 zones, pixel-varying bandpass, MJy/sr pixel-area check), and one ground camera PSF.
- **Candidates:**
  - *A (Signed Gaussian basis):* multi-scale signed Gaussian stencils + $2\times 2$/$3\times 3$ sub-pixel stencil.
  - *B (Free-form tabulated basis + oversampled placement + FFT):* tabulated pixel-integrated $K_q$ at $3\times$ oversampling, placing Gaussian $\sigma_g \in \{0.75, 0.95, 1.10\}$ grid steps; also test core/wing split and dropping $G_l\times K_q$ cross terms.
  - *Fallback:* exact-offset table for cores + B for wings.
- **Pass/Fail Gate (every metric reported by name):**
  1. `max_abs_err_over_peak <= 1e-3` across all atom sizes ($C=0$ to wide) and sub-pixel phases.
  2. Point flux constant across sub-pixel phase to floating-point rounding (`<= 1e-6` fp32 / `<= 1e-12` fp64).
  3. Centroid and fixed-aperture enclosed light match the **reference** at every sub-pixel phase (not constant!).
  4. Adjoint identity $|\langle M x, y\rangle - \langle x, M^\top y\rangle| / (\|Mx\|\|y\|) \le 10^{-6}$ (fp32) / $10^{-13}$ (fp64).
  5. Shortcut error sum per atom and exposure `== 0` (and coherent sum over $10^6$ faint atoms per cell verified $\approx 0$).
  6. Cost table: forward and transpose timed separately in **microseconds per pixel value per round**, peak GPU memory, and tile-seam max error.

---

## 4. Task 4 Spec — Test 2 of Section 11.1 (Stage-One Solver at Full Detector Scale)

**Prerequisite:** Task 2 header audit + Protocol v2 splits frozen; Task 3 `(F6)` calculus winner chosen.
**Code location:** Private `torchsky` branch `onesky` (pushed to `lab` only, never `origin`/`upstream`).

- **Build scope (Stage One):**
  - Winner of Test 1; single atom population tried across HEALPix orders (coarse-to-fine); exact points ($C=0$); proper motion `(F2)` enabled when epochs span years; scalar unpolarised weights (with $2\times 2$-ready interface); observed-frame latents (`z_n = 0`, since broad bands do not pin redshifts).
  - Step 1 births via $\Lambda^{\rm 1D}_{nk} > k_\sigma^2$ (comparing score-based vs gain-based births on blends); Step 2 unpenalized convex weight fit with frozen expected-Fisher variance + reweighted rare-event tail `(F7)`; Step 3 removal via $\Lambda_{nk} < k_\sigma^2$; Step 4 metric-damped slide; stopping certificate reported.
- **Execution Order (all on full detector footprints, $\ge 2$ seeds each):**
  1. **Pure noise on real detector footprint and masks:** false birth rate per area vs expectation at $k_\sigma$; summed residual light vs zero.
  2. **LMC full detector (crowded stars, mixed 2-read/5-read, multi-epoch):**
     - Arm 2a: kernel held at official start (per-exposure nuisances free) — isolates sky solver & verifies zero phantom diffuse halo on dense stars.
     - Arm 2b: kernel free (started from official) — tests exact-point + common-blur convention (Check 0b: optical width recovered without floor deconvolution!).
  3. **SMACS full detector (NIRCam + WFC3/IR overlap, motion `(F2)`):** tests continuous scale adaptability (points + galaxies + cluster diffuse light), full-detector distortion, and bright-end vs Survey Fusion under Protocol v2.
- **Required Measurements (one consolidated summary page with plots):**
  - Seed convergence as light per cell and per HEALPix order; rounds and GPU-time to stopping certificate.
  - Protocol v2 metrics (`mean_lpd`, `delta_lpd`, `reduced_chi2` vs model expectation, `pull_nmad`, `frac_resid_rms`, `rare_events` quarantined per readout mode).
  - Blank-sky bias (births on fold A, weights on fold B; confirmed birth fraction per order).
  - Diagnostic of which HEALPix order births stop being sky and start being unmodeled instrument.
