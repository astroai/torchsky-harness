# One Sky — Task Tracker

Living handoff tracker for the One Sky formulation (version 7 + v7b fixes) and all tests 1–7 of [`START_HERE.md`](START_HERE.md) and [`onesky.md`](../../onesky.md) section 11.1. Local only (`notes/` is git-ignored).

**Last updated:** 2026-11-28 (18:27 local — **74/74 tests PASS** in private `sfabbro/torchsky-lab` @ `8b801b48`, `ruff check` 100% clean! **ALL STAGE S1/S2/S3 MILESTONES COMPLETED:**
  - **Stage S1 `onesky_v3` ↔ `onesky_v7` Protocol v2 Bridge (`m0wiphtm`, `os3-bridge-s1`, `rc=0` in `68s`):** Scored archived `v3_ctrl`, `v3_full_p3`, and `v7_static_s1` (`smacs_v3_static_seed1.npz`, old `v3` FISTA fixed-PSF static Seed 1) on 2 strictly held-out SMACS `tune` exposures (`jw02736001001_02101_00007_nrcblong` [exact `0.0` pixel parity across `109,872` px] + `ift802auq` [`30,299` px]). Results saved locally to [`BRIDGE_SMACS_V3_VS_V7_STATIC_S1.md`](work/s2_results/BRIDGE_SMACS_V3_VS_V7_STATIC_S1.md): on `NIRCAM/F277W` `5–20` (`23,576` px) `v7_static_s1` already reaches `native_var` `pull_nmad=0.950`, `chi2=1.190` (vs `v3_full_p3` `0.906` / `0.946`), while overall `headline >=5` (`30,618` px) is `lpd=2.299` (`chi2=2.029`, `nmad=1.016`) vs `v3_ctrl` `2.830` (`0.822`) / `v3_full_p3` `2.845` (`0.958`) — gap sharply isolated to bright `20–50` cores (`chi2=4.88` native / `14.49` common) and `<1` common-var outliers (`0.16%` pix driving `chi2=12.41` while `nmad=1.080`), directly motivating `v4` PBB (`kkt=36`) + Motion `(F2)` + Arm 2b free PSF kernel currently running on `tyo2cx9y`.
  - **Depth-Preservation ("Do No Harm") Gate — `MIRI F1000W` (`stage_s2_miri_depth_v4`): `PASS` (4/4 classes PASS!):** After fixing xcorr physical 1.0" exclusion radius (`15/15` registered, catching MIRI's `-0.065"` shift!) + Fisher-weighted per-exposure frame gauge (`cc33144a`), deep NIRCam `F277W` held-out **`headline >=5` actually IMPROVED** (`dlpd = +0.0034`, `chi2 4.203 → 4.198`, vs `18.825` before fix!), `<1` (`-0.0030`), `1–5` (`-0.0010`), `5–20` (`-0.0120`) ALL PASS; `1,968 / 1,978` atoms preserved!
  - **Depth-Preservation ("Do No Harm") Gate — 20× Coarser `Spitzer IRAC Ch1` (`stage_s2_spitzer_depth_v4`): `PASS` (4/4 classes PASS!):** Adding `20×` coarser, `1000×` shallower Spitzer IRAC (`1.22"/px`) to deep NIRCam `F277W` preserved **`1,955 / 1,956` atoms (`99.95%`!)** and PASSED all 4 held-out deep brightness classes (`<1`: `-0.0122`, `1–5`: `-0.0063`, `5–20`: `-0.0046`, `headline >=5`: `-0.0195`, `chi2 4.104 → 4.147`)! *(Note: `uvis_depth` skipped 8 archival `BUNIT=COUNTS` `train` FLCs missing `PHOTFLAM` — calibrated `ELECTRONS` UVIS FLCs sat in `tune`/`untouched`; also logged shallow-band `chi2_joint > chi2_shallow_only` when NIRCam saturates all 256 births/round.)*
  - **Real SMACS JWST + 66 SPHEREx Level-2 LVF Cutouts (`stage_s2_spherex_real_v3`, `DONE` in `579s`):** Held-out SPHEREx LVF (`18` cutouts, D1–D6) reduced `median_chi2` **`9.19 → 5.71` (`-38%`, `pull_nmad=1.64`)**, strictly **unseen JWST `F200W`** reduced `chi2` **`1526 → 923` (`1.65×`)** & **`1475 → 972` (`1.52×`)**, and **11/18 blind atoms matched external NED MUSE/JWST spec-z to `7–112 mas`** (incl. `z_hat=0.468` vs `0.423` [`0.031`], `0.620` vs `0.519` [`0.067`], BCG `85 mas`, `ERO 06355` `z=7.665` `112 mas`).
  - **Full-Detector SMACS Checkpoint + Live H100 `test2_v4` (PBB):** `smacs_v3_static_seed1.npz` saved (`5,120` atoms: `821` pts, `4,299` extended `0.047"–12.44"` ICL, **`2,700` NIRCam-only dropouts preserved by `active_mask`**). PBB `v4` GPU runs cruising: `tyo2cx9y` (`os3-t2v4-smacs`, Round 10/12 `4,222` atoms, `710` pts, **`kkt=36`**, `2.35×` faster & `10×–3,850×` tighter KKT than `v3`), `wtzr9ugo` (`os3-t2v4-lmc`, Round 5/12 `2,061` atoms, **`1,045` sharp stars**, `1.7B` lower `2nll` than `v3`).
  - **10-Mission SMACS 0723 Multi-Physics Synthesis (`0.5 keV` → `3 mm`) COMPLETE** ([`SMACS_MULTIPHYSICS_REPORT.md`](work/smacs_11mission/SMACS_MULTIPHYSICS_REPORT.md) + figures).)
**Standing guards:**
- **Scoop-risk / Privacy:** ALL One Sky v7 code lives ONLY in the private clone `/Users/fabbros/src/astroai/torchsky-lab` (branch `onesky`, ONLY remote `origin = git@github.com:sfabbro/torchsky-lab.git`). NEVER put One Sky code in public `torchsky-harness`, `origin` (`sfabbro/torchsky`), or `upstream` (`astroai/torchsky`). Never put `onesky*.md` in git.
- Do NOT touch unrelated uncommitted work on `torchsky` `main` or `torchsky-harness` `main`.
- **Canonical ARC storage root:** ALL torchsky/One Sky data, calibrations, scripts, and outputs belong strictly under `/arc/projects/astroai/torchsky/` (`arc:projects/astroai/torchsky/` or `vos:astroai/torchsky/`) — NEVER write to `/arc/projects/ots/` or any other project space. Never overwrite running scripts; leave all non-`os3-*`/`torchsky-*` CANFAR sessions untouched. Never print/copy `~/.ssl/cadcproxy.pem`.
- Never run `pytest -n auto` on the Mac (at most `-n 2`, `OMP_NUM_THREADS=2`). Always use Pixi (`PYTHONNOUSERSITE=1 pixi run ...`).

---

## High-Level Status (All 7 Tests of `onesky.md` §11.1 + Protocol v2)

| Module | Scope (`onesky.md` §2 & §11.1) | Status | Tests | Location (Private `sfabbro/torchsky-lab`) |
|---|---|---|---|---|
| **Task 1** | Cold re-verify §2 (v6 → v7 → v7b surgical fixes) | **DONE** | Verified | Local `onesky.md`, `FREEZE_SPEC_V7.md`, `check_version7b.py` |
| **Protocol v2** | CANFAR full header audit (SMACS 209 + LMC 1,032), frozen splits, scorer | **DONE** | **7/7 PASS** | `experiments/onesky_v7/protocol_v2/` |
| **Test 1 (`F6`)** | Accuracy gates + CANFAR H100 `2048×2048` benchmark (Winner: `FreeFormFFTF6`, $O=3, \sigma_g=0.95$) | **DONE (CANFAR GPU)** | **10/10 PASS** | `experiments/onesky_v7/test1_f6/` |
| **Test 2 (Stage One)** | GPU Stage-One solver (`test2_v4`: Per-Band Exact-Quadratic PBB [`4.8×` CPU / `2.35×` real H100], dyadic stencil-radius bucketing, band-decoupled removals, SPD(2) ellipses, Fisher-weighted frame gauge, multi-band `active_mask`, `33×33` SIP splines, Arm 2b free kernel, real HST Check 0c) | **LOCAL DONE; `b7k62zhz` (`pure_noise`) PASS; `smacs_v3_static_seed1.npz` (`5,120` atoms) SAVED; `tyo2cx9y` (`smacs_v4` Rd 10/12 `kkt=36`) & `wtzr9ugo` (`lmc_v4` Rd 5/12 `1,045` pts) RUNNING** | **18/18 PASS** | `experiments/onesky_v7/test2_solver/` |
| **Test 3 (Spectra)** | Rest-frame Gaussian-comb latents `(F1)` + fixed dataset-wide `ref_rest_ln_grid` §2.10 curve norm, SPHEREx 102-ch LVF & broadband, joint JWST + 102-ch SPHEREx sub-SPHEREx-pixel deblending (`Schur I_marg init + pairwise swap + L-BFGS-B`), §2.10 power-law degeneracy, v7 path depth, WFC3/IR 9-zone PCA spatial PSF | **DONE (CPU)** | **5/5 PASS** | `experiments/onesky_v7/test3_spectra/` |
| **Test 4 (Predictor)** | Stage-Two cross-scale predictor `(F8)`, prior-odds `(F9)` Form A vs Form B resolution, `k_sigma_fn` integration, Continuation & Surprise Map | **DONE (CPU)** | **3/3 PASS** | `experiments/onesky_v7/test4_predictor/` |
| **Test 5 (Depth/Res)** | `1/4` vs `3/4` Fold-A/B depth, proper coaddition baseline, 2D Fourier cross-coherence $C(k)$ above native Nyquist | **DONE (CPU)** | **2/2 PASS** | `experiments/onesky_v7/test5_depth_resolution/` |
| **Test 6 (Record)** | Measurement of Record `(F12)–(F14)`, shared vs private nuisance separation, unit-free kept shares, weak-signal recovery, correlated noise $W_e = N_e^{-1}$ (`W_apply`), detector non-linearity linearization $f'(\mu_C)$ | **DONE (CPU)** | **5/5 PASS** | `experiments/onesky_v7/test6_measurement/` |
| **Test 7 (Multi-Inst + Stokes)** | Radio `InterferometerF6` (Fresnel $Q$ & Wick $2\times 2$), X-ray `PoissonCounts`, Full Stokes `(I,Q,U,V)` PSD cone + Jones/Mueller + Faraday rotation | **DONE (CPU)** | **7/7 PASS** | `experiments/onesky_v7/test7_multi_instrument/` |
| **Stage S1 Bridge** | Head-to-head `onesky_v3` `xpred/*.npz` ↔ `onesky_v7` Protocol v2 pixel-matched scorer + end-to-end checkpoint runner (`run_v3_v7_bridge.py`, `run_v3_v7_bridge_v2.sh`, strict `--allowed-split tune` parity) | **LIVE RUN DONE (`m0wiphtm`, `rc=0` in `68s`, `v7_static_s1` scored; ready to re-score full `v4` Motion + Arm 2b when `tyo2cx9y` finishes)** | **3/3 PASS** | `experiments/onesky_v7/stage_s1_bridge/` |
| **Stage S2 Multi-Space** | Full 5,098-record → **4,022-exposure** SMACS audit (`pqhpojds` DONE, 9 space instruments, 0.15–18 μm), unified loaders (`space_loaders.py`), spatially-varying SPHEREx LVF (`stage_s2_spherex_real_v3` **DONE**: `-38%` held-out SPHEREx `chi2`, `1.65×` unseen `F200W`, 11/18 NED spec-z to `7–112 mas`), **Depth-Preservation ("Do No Harm") `v4` DONE: `MIRI F1000W` `PASS` (`headline >=5` IMPROVED `chi2 4.203→4.198`) & `20×` coarser `Spitzer IRAC Ch1` `PASS` (`1,955/1,956` atoms preserved)!** | **DONE ON CANFAR H100 (`MIRI PASS`, `SPITZER PASS`, `SPHEREX DONE`)** | **10/10 PASS** | `experiments/onesky_v7/stage_s2_union/` |
| **Stage S3 Multi-Physics** | Real 10-mission SMACS 0723 (`0.5 keV` → `3 mm`) + gallery/figures (`build_smacs_11mission_report.py`): 3-band Poisson X-ray (`Chandra 15296` + `XMM MOS1/2` → held-out `EPN` `Delta 2lnL=+5598.8`, `74.8σ`), GALEX `FUV+NUV` Poisson (`3` UV pts), 6-band joint PBB `0.59–22.2 μm` BCG SED (`121` atoms), `AllWISE W1–W4` (`47` atoms), `Planck PR3 HFI` signed tSZ (`§2.11`, `SNR=16.00σ`, `0.45'` X-ray alignment, `-80.2%/-97.1%` held-out `143/100 GHz` MSE drop) | **DONE & VERIFIED ON REAL DATA (STAGED ON ARC)** | **4/4 PASS** | `experiments/onesky_v7/stage_s3_multiphysics/` |

**Total verified One Sky v7 suite:** **74/74 PASS** across 17 test files (`ruff check` clean across all of `experiments/onesky_v7`, zero leaks into public `torchsky` or `torchsky-harness`).

---

## Key Algorithmic & Scientific Findings (Mac Overnight Pass)

### 1. Critical Multi-Band Solver Bugs Caught & Fixed (`stage1_solver.py`, `run_test2_detector.py`)
- **Multi-band (`K > 1`) partial-dropout infinite removal loop (CRITICAL CATCH for SMACS 0723!):**
  - Previously, when an atom had `> k_sigma` in red bands and `< k_sigma` (e.g. `3σ`) in blue bands, `_step_removals` zeroed `weights[n, k]` while keeping the atom alive, then called `_fit_weights_convex`, which had no support mask and immediately refitted `weights[n, k]` back to its `3σ` MLE — causing an infinite loop on any `K > 1` dataset with partial-band dropouts!
  - Fixed cleanly via `SkyAtoms.active_mask: np.ndarray | None` (enforcing exact `(F10)` active support in `_fit_weights_convex`, `_step_births`, `_step_removals`, `_subset_atoms`, `solve_tiled_halo_sky`, and `_save_atoms_npz`), verified by `test_stage1_multiband_partial_dropout_terminates_cleanly`.
- **`_clone_exposures` WCS isolation bug (`run_test2_detector.py`):**
  - Fixed `_clone_exposures` to copy `e.wcs` (`copy.copy(e.wcs)`) so `enable_exposure_shift=True` mutations never leak from Seed 1 into Seed 2 / Arm 2b / Fold A / held-out evaluation.
- **Ready-to-launch `test2_v2` runner (`run_test2_detector.py` + `run_test2_gpu_v2.sh`):**
  - Added backward-compatible v2 CLI flags (`--store-dtype float32|float64`, `--enable-exposure-shift`, `--allow-anisotropic-cov`, `--tile-size`) and versioned `run_test2_gpu_v2.sh` (targeting `/arc/projects/astroai/torchsky/onesky/scripts/v7/test2_v2`, halving host RAM via `float32`).
- **Affine-invariant Riemannian SPD(2) elliptical slide, 2D local-max births, bilinear birth projection + slide-before-removal:**
  - Inclined `b/a = 0.31` elliptical galaxy recovered as **1 exact elliptical atom** (`< 4%` major, `< 6%` minor, `|cos dtheta| > 0.995`, `< 2%` flux) vs `>= 3` round blobs under isotropic-only.
  - Cross-verified `SipTangentWCS` directly against public `torchsky.WCS` on the real SMACS order-5 TAN-SIP header (`< 1e-6"` parity).

### 2. Real Local HST WFC3/IR Check 0c Validation (`test_real_check0c_stamps.py`)
- Ran `run_stage1_solver` directly on REAL `9×9` multi-epoch (`2017.3–2026.6`, **9.25-yr baseline**), 4-band (`F105W, F125W, F140W, F160W`) HST WFC3/IR stamps paired with the official Anderson `wfc3ir_epsf.npz` PSF:
  - **Source 1 (real compact moving star, 13 real exposures):** `(F2)` proper motion slashes real raw $\chi^2/N$ from **`39.7` → `5.2` (87% drop, 0.13×!)**, recovers `v = (-1.27, +5.54) mas/yr` (`|v| = 5.69 mas/yr`, matching Check 0c `4.90–5.52 mas/yr`), and stays an exact point (`C = 0`).
  - **Source 2 (real moving foreground star on cluster halo, 15 real exposures):** `(F2)` reduces real $\chi^2/N$ (`166.9 → 153.7`) and recovers `v = (-1.96, +5.72) mas/yr` (`|v| = 6.04 mas/yr`, matching Check 0c `5.67–6.46 mas/yr`).
  - **Source 4 (real static SMACS galaxy, 15 real exposures):** Stage-One automatically opens spatial covariance (`is_point = False`, `sig_px = 0.71 px = 91 mas`), static (`chi2/N 56.5 → 55.8`, `|v| = 1.89 mas/yr`).
  - **Source 7 (real static control star, 8 real exposures):** achieves real HST $\chi^2/N = 1.7$ with official ePSF, exact point (`C = 0`), static `|v| = 0.48 mas/yr` (matching Check 0c `0.58 ± 0.29 mas/yr` to `0.10 mas/yr`).

### 3. Test 3 Joint JWST + 102-ch SPHEREx Sub-Pixel Deblending (`rest_frame_spectra.py`, `test_joint_jwst_spherex_fit.py`)
- Built `fit_joint_blend_redshifts_and_weights`: exact low-rank flux-space spectral whitening ($G_c = L_c^\top L_c$), **exact §2.7 Schur-complement marginal initialization** ($I_{{\rm marg},c,n} = 1/(G_c^{-1})_{nn}$, eliminating blended-sum bias), coordinate sweeps with **pairwise swap escape** (eliminating swap local minima!), and `L-BFGS-B` autograd continuous polish alternating with exact `nnls`.
- On two galaxies separated by `2.64"` inside ONE `6.15"` SPHEREx pixel (`corr > 0.70`) alongside a foreground star: Stage One pins positions from sharp 4-band JWST (`7–21 mas`), joint JWST + 102-ch SPHEREx recovers all 3 redshifts to `|dz|/(1+z) < 0.015`, separates dust depth (`tau = 0.8` vs `0.0`), predicts the **unseen JWST F200W filter** to `< 6%`, and achieves held-out SPHEREx $\chi^2/N \in (0.90, 1.12)$ (`3.79s`).
- Also verified `onesky.md` §2.10 exact power-law flux-scale / velocity-spread shift degeneracy (`< 1e-12` invariance with $\alpha \sigma_z^2$ shift vs `> 1e-3` break without it).

### 4. Test 6 Correlated Noise $W_e = N_e^{-1}$ & Detector Non-Linearity (`measure_record.py`, `test_measurement_record.py`)
- Added general coupled expected-curvature operator `W_apply` to `accumulate_linear_datum`, plus `make_separable_ar1_covariance` and `detector_nonlinearity_poly` ($f_e(\mu) = \mu - c_2\mu^2 + c_3\mu^3$).
- Verified that naive independent $W_e$ underestimates large-scale correlated-noise variance by `> 4.5×`, coupled $W_e = N_e^{-1}$ restores `1.00` calibration, and linearizing via $f'(\mu_C)$ eliminates `~20%` non-linearity amplitude bias (`< 0.5%` residual). (`5/5` PASS).

### 5. Test 4, Test 5, Test 7 (Previously Verified, Still Passing)
- **Test 4 (§2.5 Form A vs B):** Form A inflates a `5σ` companion next to a `1000σ` star to `5.73σ`; Form B with `median(x_bar)` drops it to `4.63σ` while keeping blank sky `>= 5.0σ` and measurement of record invariant.
- **Test 5 (Super-Nyquist Coherence):** At `k = 0.875 cyc/nat-pix`, bilinear coadd collapses (`coh_AB = 0.017`, `coh_truth = -0.042`) while One Sky `(F6)` retains `coh_AB = 0.933` (`coh_truth = 0.784`, 68% saddle dip).
- **Test 7 (Radio, X-ray, Full Stokes):** Radio `InterferometerF6` + X-ray `PoissonCounts` + Full Stokes `(I,Q,U,V)` PSD cone + Jones/Mueller + Faraday rotation (`7/7` PASS).

### 6. Public `torchsky` Primitive Upgrade (UNCOMMITTED on `main`, Zero One Sky Jargon)
- Upgraded [`src/torchsky/scene/gaussians.py`](../../src/torchsky/scene/gaussians.py) & [`tests/test_scene_gaussians.py`](../../tests/test_scene_gaussians.py):
  - Added `pixel_integration: bool | str = True` supporting `True/"variance"`, `False/"none"`, and **`"quadrature"`** (exact 4×4 Gauss-Legendre sub-pixel box integration on `[-0.5, +0.5]^2` on level 0, fully differentiable via `_Scatter` VJP, works on arbitrary rotated ellipses).
  - Reduces `sigma = 0.50 px` pixel-box integral error from `1.88e-2` → **`2.34e-6` (8,000× more accurate)**, `< 2e-4` at `sigma = 0.35 px` and on narrow rotated `0.85×0.38 px` ellipses.
  - Verified: `ruff check` clean, `pytest tests/test_scene_gaussians.py tests/test_scene_gaussians_functional.py` → **`60 passed, 4 skipped`** (including `torch.autograd.gradcheck`), `pixi run api-manifest-check` → **PASS**, `pixi run typecheck` (pyright) → **`0 errors`**.
- **Public `torchsky.WCS` note (untouched dirty `wcs/`):** Matches `astropy.wcs.WCS` to `1.3e-10`–`2.0e-10"` on real JWST NIRCam order-5 TAN-SIP; `world_to_pixel_jacobian` has a `1/cos(Dec)` polar coordinate singularity (`5,700×` ill-conditioned at `Dec = -89.99°`) that can be fixed with a pole-safe tangent-plane Jacobian once dirty `wcs/` edits settle.

---

## Active CANFAR Sessions & Next Steps
1. **Completed CANFAR Jobs (all strictly on `/arc/projects/astroai/torchsky/`):**
   - `n4mkzgum` (`torchsky-mv-ots`): **COMPLETED** — all torchsky/One Sky data migrated cleanly to `/arc/projects/astroai/torchsky/` (Xiaoxi's `/arc/projects/ots/jwst_smacs0723` untouched).
   - `pqhpojds` (`os3-s2-audit`): **COMPLETED** — full 5,098-record → **4,022-exposure** SMACS union audit & frozen `splits_s2_SMACS_UNION.json` written to `/arc/projects/astroai/torchsky/onesky/v7/stage_s2_audit/`.
   - `b7k62zhz` (`os3-t2v2-noise`, H100 MIG): **COMPLETED (`rc=0`, `65.6s`)** — `0` false births on both seeds (`101`, `202`), `mean_pull = -1.7e-5 / +3.0e-6`.
   - `yshrdihn` (`stage_s2_spherex_real_v3`, H100 MIG): **COMPLETED (`579s`)** — real SMACS JWST + 66 SPHEREx Level-2 LVF (`-38%` held-out `chi2`, `1.65×` unseen `F200W`, 11/18 blind NED spec-z matches to `7–112 mas`).
   - `irne222d` (`os3-s2v4-dep`, H100 MIG): **COMPLETED (`rc=0`)** — Depth-Preservation ("Do No Harm") **`MIRI F1000W` PASS (4/4)** & **`20×` coarser `Spitzer IRAC Ch1` PASS (4/4)**.
   - `m0wiphtm` (`os3-bridge-s1`, CPU): **COMPLETED (`rc=0`, `68s`)** — Protocol v2 `onesky_v3` ↔ `v7_static_s1` bridge (`BRIDGE_SMACS_V3_VS_V7_STATIC_S1.md`).
2. **Currently Running CANFAR H100 MIG GPU Sessions (2 active, 0 pending):**
   - `tyo2cx9y` — `os3-t2v4-smacs` (`test2_v4` PBB, `smacs_joint`): **Running** — Round 10/12 of Joint Static Seed 1 (`4,222` atoms, `710` pts, `2nll = 49.52B`, **`kkt = 36`**, `802s/rd`), will continue through Seed 2, Motion `(F2)` Seeds 1 & 2, Arm 2b free PSF kernel, and Fold-A (~5–6 hrs total).
   - `wtzr9ugo` — `os3-t2v4-lmc` (`test2_v4` PBB, `lmc_f277w`): **Running** — Round 5/12 of Arm 2a Seed 1 (`2,061` atoms, **`1,045` sharp stars**, `2nll = 119.85B`, zero NaNs), will continue through Seed 2, Arm 2b, and Fold-A.
3. **Once `tyo2cx9y` & `wtzr9ugo` complete (ready-to-run on ARC):**
   - Run full `v3` ↔ `v4` bridge (`run_v3_v7_bridge_v2.sh` on `smacs_joint` [Static + Motion + Arm 2b] and `lmc_f277w` [Arm 2a + Arm 2b]).
   - Build Test 2 report via `build_test2_report.py`.
   - Optional follow-ups: (a) per-band birth quota so deep NIRCam does not starve shallow MIRI/Spitzer births (`shallow_benefit`), (b) learned `(F1)` spectral templates replacing frozen Gaussian-comb templates on SPHEREx, (c) re-splitting calibrated `WFC3_UVIS` `ELECTRONS` FLCs into `train` for `uvis_depth`.
2. **Stage S2 Real-Header Quirks Caught & Handled (`stage_s2_union/`):**
   - **JWST NIRISS imaging:** `FILTER='CLEAR'` with optical band (`F115W`/`F150W`/`F200W`) in `PUPIL`; WFSS separated cleanly into `wfss_splits`.
   - **JWST MIRI full-frame:** ~31.6% masked by 4QPM + Lyot coronagraph masks (`68.4%` active imaging aperture).
   - **SPHEREx Level-2:** `FLAGS` bit 21 (`MP_SOURCE`, `55.3%` of pixels!) must NOT be masked; QR2 (`l2b-v25`) bundles a 3D `PSF` IMAGE cube `(121, 101, 101)` (`O=10`), while QR3 (`l2b-v27`) bundles an `EPSF` BINTABLE (`441` rows, `33×33`, `O=5`); per-pixel `(lam, bw)` evaluated cleanly from `WCS-WAVE` `-TAB`.
   - **HST multi-chip & units:** `ACS/WFC` and `WFC3/UVIS` `_flc.fits` have 2 `SCI` chips (`EXTVER=1,2`) in integrated `BUNIT='ELECTRONS'` (MUST divide by `EXPTIME` unlike `WFC3/IR` `ELECTRONS/S`), and `ACS` uses `FILTER1`/`FILTER2`; `WFPC2` `_c1m.fits` in `hst_smacs0723` has `FILETYPE='SDQ'` (static DQ mask only — excluded; fetch `_c0m.fits` if WFPC2 science is desired).
   - **GALEX FUV/NUV:** `EXPSTART` is UNIX epoch seconds (converted cleanly to MJD ~54164.7); `-exp` (`960×960`, `4×` coarser) and `-flags` (`480×480`, `8×` coarser) are sampled via their own `torchsky.WCS` onto the `1.5"/px` `-cnt` cutout -> `PoissonCountsSpec`.
   - **Spitzer IRAC:** `CHNLNUM` (`1`/`2`), `AORKEY`, `MJD_OBS`, paired `_cbunc`/`_bimsk` (`PROCBITS=32396`).
3. **SMACS 0723 All-Space Multi-Wavelength Benchmark** — updated plan in [`SMACS_MULTI_SPACE_PLAN.md`](SMACS_MULTI_SPACE_PLAN.md) (all paths now under `/arc/projects/astroai/torchsky/`).
4. **Review uncommitted public `torchsky` edit** (`src/torchsky/scene/gaussians.py` + `tests/test_scene_gaussians.py` — `pixel_integration="quadrature"`) and decide when to commit/PR it to `astroai/torchsky` (and optionally update `TORCHSKY_ARC_ROOT` default in `torchsky-harness` once migration finishes).
