# SMACS 0723 All-Space Multi-Wavelength Benchmark Plan

**Target:** SMACS J0723.3−7327 (`PLCK G285.0-23.7` / `PSZ2 G284.97-23.69` / `PLCKESZ G284.99-23.70`)  
**Coordinates:** $\text{RA} = 110.8375^\circ$, $\text{Dec} = -73.4547^\circ$ | Galactic $(l, b) = (284.99^\circ, -23.70^\circ)$ | Ecliptic $(\lambda, \beta) = (233.54^\circ, -80.18^\circ)$  
**Cluster redshift:** $z \approx 0.39$ (strong-lensing cluster + $z = 1.4\text{--}8.5$ lensed arcs + foreground moving Milky Way stars)

Why SMACS 0723 is an ideal **space-only multi-wavelength stress test** for One Sky v7 (`onesky.md` §§2, 11.1) before scaling to 2 sq deg COSMOS:
1. It lies **$9.8^\circ$ from the South Ecliptic Pole** ($\beta = -80.18^\circ$) and inside the public German **eROSITA-DE** hemisphere ($l = 285^\circ$), giving deep multi-angle scanning coverage in **SPHEREx**, **WISE/NEOWISE**, **eROSITA**, and **TESS** in addition to pointed **JWST**, **HST**, **Spitzer**, **GALEX**, **Chandra**, **XMM-Newton**, **Swift**, and **Planck**.
2. It spans **$> 10$ orders of magnitude in photon energy** (`0.2–12 keV` X-rays → `0.15 μm` FUV → `0.4–22 μm` optical/NIR/MIR + 102-ch LVF & slitless WFSS → `350 μm–10 mm` Planck sub-mm/SZ), **4 orders of magnitude in PSF angular scale** (`0.031"` NIRCam SW → `5'` Planck), **20+ years of astrometric/time-domain baseline** (`WFPC2` → `JWST 2026`, `WISE 2010–2024`, `TESS`), and **multiple noise laws** (Gaussian calibrated pixels, low-count UV/X-ray Poisson events, 2-read cosmic-ray tails, correlated 1/f noise, and signed tSZ decrements).
3. **Zero new downloads are needed for Phase A:** 7 of the space instruments (JWST NIRCam multi-epoch, MIRI, NIRISS, HST ACS/WFC + WFC3/UVIS + WFC3/IR + WFPC2, SPHEREx QR2/QR3, Spitzer IRAC, and GALEX FUV/NUV) are **already staged on `/arc/projects/astroai/torchsky/data/`**.

---

## 1. Verified Space-Based Public Data Inventory

### Tier 1 — Already on `/arc/projects/astroai/torchsky/data/` (Audited 2026-11-28: 5,098 records → **4,022 valid overlapping science exposures** locked in `splits_s2_SMACS_UNION.json`)

| # | Mission / Instrument | Wavelength / Energy | Native Pixel / PSF FWHM | Verified On-ARC Inventory (`train / tune / untouched`) | Unique One Sky v7 Challenge |
|---|---|---|---|---|---|
| 1 | **JWST NIRCam** (SW + LW, 11 filters, multi-epoch) | `0.8–5.0 μm` (`F090W, F115W, F150W, F182M, F200W, F210M, F277W, F300M, F356W, F410M, F444W`) | `0.031"` / `0.063"` (`0.03–0.15"`) | **556** overlapping (`299 / 150 / 107`) across ERO `2736`, `4043`, `6882`, `12774` (frozen deep ERO `2736` split locked bit-for-bit!) | Sharp spatial anchor; 2022–2026 multi-epoch JWST proper motion & transients; 1/f correlated striping; diffraction spikes |
| 2 | **JWST MIRI** (Imager) | `7.7, 10, 15, 18 μm` (`F770W, F1000W, F1500W, F1800W`) | `0.111"` (`0.25–0.59"`) | **40** overlapping (`24 / 8 / 8`, 10 per filter) | `100×` higher thermal background; 31.6% coronagraph mask (`68.4%` active aperture); dusty PAH/AGN galaxies dark in optical/NIR |
| 3 | **JWST NIRISS** (Imaging) | `1.15–2.0 μm` (`F115W, F150W, F200W` via `PUPIL` wheel) | `0.066"` (`~0.06"`) | **24** overlapping (`10 / 6 / 8`) across `2736` & `4368` | `FILTER='CLEAR'` with band in `PUPIL`; orthogonal multi-epoch imaging bridge |
| 4 | **HST ACS/WFC + WFC3/UVIS + WFC3/IR** | `0.43–1.60 μm` (`ACS`: F435W[8], F606W[10], F814W[10]; `UVIS`: F606W[20]; `IR`: F105W[26], F110W[12], F125W[8], F140W[20], F153M[2], F160W[20]) | `0.040–0.128"` (`0.08–0.18"`) | **136** overlapping chip records (`ACS 28 [28/0/0]`, `UVIS 20 [8/6/6]`, `WFC3_IR 88 [53/21/14]`; WFPC2 `_c1m.fits` excluded as `FILETYPE=SDQ`) | Optical-to-NIR bridge (`0.43–0.81 μm` blueward of JWST); integrated `ELECTRONS`/`COUNTS` divided by `EXPTIME`; 15+ yr baseline (`MJD 55758–61254`) |
| 5 | **SPHEREx** (Level-2 LVF spectral images, D1–D6) | `0.75–5.0 μm` (**102 LVF channels**, $R \approx 41\text{--}135$) | `6.15"` (`~6–8"`) | **694** overlapping (`416 / 139 / 139` across D1[118], D2[101], D3[130], D4[117], D5[100], D6[128]; QR2 + QR3) | **Real Test 3 benchmark:** 200:1 scale ratio (`0.031"` JWST ↔ `6.15"` SPHEREx), spatially varying `WCS-WAVE` LVF gradient, bundled QR2 cube + QR3 BINTABLE ePSFs, `MP_SOURCE` bit 21 preserved |
| 6 | **Spitzer IRAC** (Ch1 + Ch2) | `3.6, 4.5 μm` (`IRAC_CH1, IRAC_CH2`) | `1.22"` (`1.7–2.0"`) | **2,548** overlapping (`1141 / 532 / 875`, 11 AORs, `MJD 56421–58619`) | Severe 20× coarser IRAC crowding & much shallower depth stress-testing Depth Preservation ("Do No Harm") vs deep JWST |
| 7 | **GALEX** (FUV + NUV) | `0.153, 0.227 μm` (`FUV, NUV`) | `1.50"` (`4.2–5.3"`) | **24** overlapping (`24 / 0 / 0`, `MJD 54164–54168`) | **True low-count Poisson UV photon imaging** (`PoissonCounts`, multi-resolution `-exp`/`-flags` resampled via `torchsky.WCS`); 19.5-yr baseline anchor |

### Tier 2 — Verified Public in External Space Archives (Not Yet on `/arc`; Ready to Fetch)

| # | Mission / Instrument | Wavelength / Energy | Native Pixel / PSF FWHM | Verified Archive & Exact Public IDs | Unique One Sky v7 Challenge |
|---|---|---|---|---|---|
| 8 | **Chandra `ACIS-I`** | `0.5–7.0 keV` (soft/med/hard X-ray) | `0.492"` (`0.5"` on-axis → `~3"` off-axis) | **NOW ON `/arc/projects/astroai/torchsky/data/smacs0723/union/chandra_15296/`:** `ObsID 15296` (`acisf15296N003_evt2.fits.gz`, `57,604` photons, `19.8 ks`, `cntr_img2`) — **LIVE TEST PASS!** | **Real Test 7 X-ray Poisson event list:** sparse photons (`<0.1` ct/px), hot diffuse ICM halo discovered jointly with XMM (`sigma=23.6"`, `Delta 2lnL=+6659` on held-out XMM EPN!) |
| 9 | **XMM-Newton `EPIC (pn/MOS1/MOS2)` + `OM`** | `0.2–12 keV` X-ray + `0.19–0.6 μm` UV/optical | `4"` (`~6–15"` X-ray) / `0.5–1"` OM | **NOW ON `/arc/projects/astroai/torchsky/data/smacs0723/union/xmm_0656201401/`:** `ObsID 0656201401` (`24` EPIC `pn/MOS1/MOS2` `IMAGE` + `EXPMAP` FITS across bands `2000/3000/4000/8000`) — **LIVE TEST PASS!** | Multi-camera vignetted X-ray exposure maps (`pn + MOS1 + MOS2`) + 15× broader PSF than Chandra; cross-camera Poisson out-of-sample benchmark |
| 10 | **SRG/eROSITA (`eRASS1`)** | `0.2–8.0 keV` | `4"` (`~26"` survey PSF) | **MPE eROSITA-DE DR1** (public Western Galactic sky, $l = 285^\circ$; deep SEP scan; analyzed with Chandra `15296` in Liu, Bulbul+ 2023 A&A 670, A96) | Wide-field cluster ICM outskirts beyond Chandra FOV; scanning-mode Poisson counts; 3-scale X-ray hierarchy (`0.5"` Chandra ↔ `15"` XMM ↔ `26"` eROSITA) |
| 11 | **Swift `XRT` + `UVOT`** | `0.3–10 keV` X-ray + `0.17–0.55 μm` UV/optical | `2.36"` (`18"` XRT) / `0.5–1"` (`2.5"` UVOT) | **XRT NOW ON `/arc/projects/astroai/torchsky/data/smacs0723/union/swift_xrt/`:** `ObsIDs 00038573001`, `00038573002`, `00046779001` (`xpcw3po_cl.evt.gz`) — **LIVE TEST PASS!** | Bridges GALEX (`4.5"`) and HST ACS (`0.05"`) in UVOT; 2009–2011 multi-epoch X-ray anchor |
| 12 | **WISE / AllWISE / NEOWISE-R** | `3.4, 4.6, 12, 22 μm` (`W1–W4`) | `2.75"` (`6.1–12.0"`) | **ALLWISE W1–W4 NOW ON `/arc/projects/astroai/torchsky/data/smacs0723/union/wise/`** (`int` + `unc` native cutouts — **LIVE TEST PASS: 47 mid-IR atoms across `3.4–22 μm`!**); IRSA also has `1,527` single-epoch NEOWISE-R frames | **14-year mid-IR time domain (2010–2024)** + `W4 (22 μm)` extending beyond MIRI `18 μm` |
| 13 | **Planck `HFI` + `LFI`** | `30–857 GHz` (`350 μm–10 mm`, 9 bands) | HEALPix `Nside=2048` (`4.7'–33'`) | **PLANCK PR3 HFI (`100–857 GHz`) NOW ON `/arc/projects/astroai/torchsky/data/smacs0723/union/planck/`** (`PSZ2 G284.97-23.69` — **LIVE TEST PASS: `SNR=16.00σ`, `0.45'` from X-ray ICM peak, `-80.2%/-97.1%` held-out `143/100 GHz` tSZ decrement MSE drop!**) | **Signed thermal SZ decrement (< 217 GHz) & increment (> 217 GHz)** + CMB/cirrus foregrounds (`§2.11`) co-spatial with Chandra/XMM hot ICM! |
| 14 | **JWST `NIRSpec` MSA + VLT `MUSE` Spec-z Truth** | `0.6–5.3 μm` ($R \approx 1000$) | `0.1"` microshutters | **273 NED SPEC-Z NOW ON `/arc/projects/astroai/torchsky/data/smacs0723/union/truth/smacs0723_specz_ned_truth.json`** (`48` inside `+-18"` core: BCG `z=0.3914`, cluster members, lensed arcs `z=1.38/1.45`, `ERO 06355` `z=7.6651`) | Independent spectroscopic redshift ground truth (held strictly outside the fit!) to blindly score Stage S2 SPHEREx + JWST recovered redshifts |
| 15 | **TESS** (Full-Frame Images, Southern CVZ) | `0.6–1.0 μm` (wide red) | `21"` (`~40"`) | **MAST** ($\beta = -80.18^\circ$ lies inside TESS Southern Continuous Viewing Zone → multi-year 10–30 min cadence) | Extreme `21"/px` crowding pinned by JWST/HST positions; high-cadence time-domain variability & stellar flares |
| 16 | **IRAS (`IRIS`/`ISSA`)** | `12, 25, 60, 100 μm` | `1.5'` (`~4'`) | **IRSA ObsCore (verified live):** `48` `iras_iris` + `12` `iras_issa` tiles | Coarse far-IR diffuse cirrus background anchor (`60–100 μm`) |

### Verified Absent / To Confirm Before Planning
- **Euclid DR1-Foundation (released Nov 12, 2026, ~1,900 sq deg):** Verified live against both ESA `eas.esac.esa.int` (`dr1.calibrated_frame` within $0.5^\circ$, `dr1.mer_catalogue_wide_survey` within $2.0^\circ$) and IRSA (`euclid.observation_euclid_dr1`): **0 rows** covering SMACS 0723 (or LMC), while **COSMOS already has `1,330` calibrated DR1 frames** (`464 VIS`, `288 Y`, `289 J`, `289 H` in `dr1.calibrated_frame`, plus `288` frames on EDF-South). Re-check SMACS at full DR1 (mid-2027), and include Euclid DR1 directly when scaling to COSMOS.
- **NuSTAR, Suzaku, ROSAT pointed:** Verified **0 rows** in HEASARC master catalogs.
- **Herschel PACS/SPIRE:** HSA/VizieR TAP timed out/errored in this quick check; verify via `astroquery.esa.herschel` on CANFAR before assuming pointed PACS/SPIRE maps exist (ALCS/Sun+22 analyzed SMACS with ALMA + archival IR, so confirm exact ObsIDs first).

---

## 1b. Wavelength Coverage Audit & Depth-Preservation ("Do No Harm") Gate

### Electromagnetic Coverage Across Space Missions on SMACS 0723

| Spectral Regime | Wavelength / Energy | Covered By (Space) | Coverage Quality & Gaps |
|---|---|---|---|
| **X-ray** | `0.2–12 keV` (`0.1–6 nm`) | Chandra `ACIS-I`, XMM `EPIC`, eROSITA `eRASS1`, Swift `XRT` | **Strong** (3 PSF scales: `0.5"` → `15"` → `26"`; true Poisson counts) |
| **FUV / NUV** | `0.13–0.30 μm` | GALEX `FUV/NUV`, Swift `UVOT`, XMM `OM` | **Good** (shallow `AB ~ 20–22`, Poisson UV; gap in deep `0.25–0.38 μm` — no HST WFC3/UVIS F275W/F336W on SMACS) |
| **Optical** | `0.40–0.95 μm` | HST `ACS/WFC` (`F435W/F606W/F814W`), `WFC3/UVIS` (`F606W`), `WFPC2`, TESS | **Good** (`AB ~ 26.5–27.5`, sharp `0.05"` PSF) |
| **Near-IR** | `0.75–5.0 μm` | JWST `NIRCam` (6 bands + WFSS), `NIRISS` (imaging + WFSS), HST `WFC3/IR` (6 bands), **SPHEREx** (102 LVF ch), Spitzer `IRAC` (3.6/4.5), WISE `W1/W2` | **Exceptional — continuous spectral + imaging coverage** from `AB 17` to `AB 29.5` across 6 orders of flux depth |
| **Mid-IR** | `5–25 μm` | JWST `MIRI` (`7.7, 10, 15, 18 μm`), WISE `W3/W4` (`12, 22 μm`), IRAS `12/25` | **Strong** (deep `7.7–18 μm` MIRI + shallow `22 μm` WISE; small gap `5.0–7.0 μm` where MIRI `F560W` was not taken) |
| **Far-IR** | `30–300 μm` | IRAS `60/100 μm` only *(pending Herschel check)* | **Weak / Gap** unless pointed Herschel PACS/SPIRE exists (`70–500 μm`) |
| **Sub-mm / Microwave** | `350 μm–10 mm` (`30–857 GHz`) | Planck `HFI + LFI` (`PSZ2 G284.97-23.69`, `SNR = 15.66`) | **Coarse-scale SZ + dust only** (`4.7'–33'`); high-res mm/radio (`< 30 GHz` / `1 mm`) requires ground interferometers (ALMA/ATCA/MeerKAT) |

### Depth-Preservation ("Do No Harm" When Adding Shallow Data) Gate

SMACS 0723 spans **`> 10 magnitudes` (`10⁴–10⁵×`) in depth** between `JWST NIRCam` (`AB ~ 29–30`), `HST` (`AB ~ 26–27.5`), `JWST MIRI` (`AB ~ 25–26`), `Spitzer IRAC` (`AB ~ 22–23`), `GALEX` (`AB ~ 20`), `SPHEREx` (`AB ~ 19`), and `WISE/TESS` (`AB ~ 17–19`). This directly tests a core failure mode of joint multi-instrument modelling: **shallow, noisy, or systematic-heavy exposures silently degrading the deep sky.**

Every multi-depth addition (S1 → S2 → S3) MUST pass the following **Depth-Preservation Gate** under Protocol v2:
1. **Frozen Deep Benchmark:** Hold the exact same deep `JWST NIRCam` (`tune` / `untouched`) exposures fixed while progressively adding shallower tiers (`Deep-Only` vs `Deep + HST` vs `Deep + HST + MIRI + Spitzer + SPHEREx + GALEX` vs `+ WISE + X-ray`).
2. **Faint-End `mean_lpd` & $\chi^2/N$ Non-Degradation:** On held-out deep JWST exposures, across the **faintest brightness classes (`<1`, `1–5`, `5–20`)**, adding shallower instruments must satisfy:
   - $\Delta\mathrm{LPD}(\text{Deep+Shallow} - \text{DeepOnly}) \ge -\text{seed\_spread}$ (no statistically significant loss of predictive density on faint sources or blank sky).
   - No loss in faint-atom completeness or independent Fold-A → Fold-B confirmation rate on deep JWST.
   - Zero increase in deep blank-sky residual bias or disjoint-unit residual cross-power $C(k)$ (catching any astrometric frame drag, background coupling, or variance misspecification from bright shallow stars).
3. **Asymmetric Benefit Check:** Simultaneously, on the **shallow instruments' own held-out exposures** (`SPHEREx`, `Spitzer`, `WISE`, `GALEX`, `TESS`), the joint fit must strictly beat shallow-only fits (via deep JWST sub-pixel pinning & deblending), and on **unseen intermediate filters** (e.g. held-out `F200W` or `F1000W`), cross-band predictions must strictly improve as wavelength leverage widens.
4. **Failure-Mode Guardrails Tested Directly:**
   - Partial-band dropouts (`AB 28` JWST galaxies invisible in shallow bands stay alive via `active_mask` / `(F1)` without getting pruned or biased to zero).
   - Proper variance & `model_err_frac` scaling prevents bright `AB 16` shallow stars from dominating the shared sky frame `(F2)` or shared rest-frame latents `(F1)`.

---

## 2. Staged Execution Plan (Integrating with `onesky.md` §11.1 & `test2_v2`)

Every stage uses **Protocol v2** (`score_v2.py`, native data-space `mean_lpd` + expected $\chi^2/N$ + rare-event quarantine + visit/dither bootstrap + `>= 2` seeds) and stores scripts/outputs strictly in private `sfabbro/torchsky-lab` + `/arc/projects/astroai/torchsky/onesky/v7/`.

### Stage S0 (`test2_v4`, Active on CANFAR): Full-Detector Baseline (Per-Band Exact-Quadratic PBB)
- `os3-t2v2-noise` (`b7k62zhz`): **COMPLETED PASS** (`65.6s`, `0` false births across both seeds).
- `smacs_v3_static_seed1.npz` (`bfpfx08l`, `test2_v3` FISTA): **COMPLETED & SAVED** (`5,120` atoms: `821` pts, `4,299` extended `0.047"–12.44"` ICL, `2,700` NIRCam-only dropouts preserved by `active_mask`; slow `v3` job then stopped to free GPU slot).
- `os3-t2v4-smacs` (`tyo2cx9y`) & `os3-t2v4-lmc` (`wtzr9ugo`): Upgraded with Per-Band Exact-Quadratic PBB (`test2_v4`, **`4.81×` CPU / `2.35×` real H100**, `10×–3,850×` tighter KKT) + Fisher-weighted frame gauge + dyadic stencil-radius bucketing + band-decoupled removals, **RUNNING cleanly on CANFAR H100 MIGs** (`tyo2cx9y` Rd 10/12 `4,222` atoms `kkt=36`; `wtzr9ugo` Rd 5/12 `2,061` atoms `1,045` sharp stars).
- **Gate:** Confirm zero-NaN convergence, Arm 2b kernel learning, `(F2)` proper motion on full detectors, and wall time / RAM budget.

### Stage S1 (`stage_s1_bridge/`, LIVE BASELINE DONE `m0wiphtm`; READY FOR `v4`): `onesky_v3` ↔ `onesky_v7` Protocol v2 Bridge
- Built & verified [`v3_v7_bridge.py`](file:///Users/fabbros/src/astroai/torchsky-lab/experiments/onesky_v7/stage_s1_bridge/v3_v7_bridge.py) + [`run_v3_v7_bridge.py`](file:///Users/fabbros/src/astroai/torchsky-lab/experiments/onesky_v7/stage_s1_bridge/run_v3_v7_bridge.py) + `run_v3_v7_bridge_v2.sh` (strictly out-of-sample `--allowed-split tune`, exact FITS vs `xpred` pixel parity in both `native_var` and `common_var` modes against archived `/arc/projects/astroai/torchsky/onesky/archive/onesky_v3/os4_*`).
- **Live SMACS Static Seed 1 Bridge (`m0wiphtm`, `DONE` in `68s`):** Scored `v3_ctrl`, `v3_full_p3`, and `v7_static_s1` (`smacs_v3_static_seed1.npz`) on 2 held-out `tune` exposures (`BRIDGE_SMACS_V3_VS_V7_STATIC_S1.md`): `NIRCAM/F277W` `5–20` already reaches `nmad=0.950, chi2=1.190` (vs `v3_full_p3` `0.906/0.946`), while bright `20–50` core gap (`chi2=4.88` native / `14.49` common) isolates the fixed-PSF + static-sky + unconverged FISTA deficit to be re-scored once `tyo2cx9y` (`v4` PBB + Motion `F2` + Arm 2b) completes.

### Stage S2 (`stage_s2_union/`, COMPLETED ON CANFAR H100): 9-Instrument Space Optical/UV/NIR/MIR + SPHEREx Test 3 + Depth Preservation
- **Audit & Splits DONE (`pqhpojds`):** 5,098 records audited → **4,022 valid overlapping exposures** locked in `/arc/projects/astroai/torchsky/onesky/v7/audit_s2_v1/splits_s2_SMACS_UNION.json`.
- **Stage S2 Real Multi-Space GPU Results (`stage_s2_*_v4` & `stage_s2_spherex_real_v3`, ALL DONE):**
  - **Depth-Preservation Gate — `NIRCam F277W + MIRI F1000W` (`stage_s2_miri_depth_v4`):** **`PASS` (4/4 deep classes PASS!)** — `15/15` exposures registered (`-0.065"` MIRI offset recovered), `1,968 / 1,978` atoms preserved, held-out deep `headline >=5` **improved** (`dlpd = +0.0034`, `chi2 4.203 → 4.198`), blank sky `<1` (`-0.0030`), `1–5` (`-0.0010`), `5–20` (`-0.0120`) all PASS! *(Caught & fixed a real frame-drag bug from unweighted shift gauge + 4-px xcorr exclusion in `v3`, slashing `chi2` from `18.83 → 4.198`!)*
  - **Depth-Preservation Gate — `NIRCam F277W + 20× Coarser Spitzer IRAC Ch1` (`stage_s2_spitzer_depth_v4`):** **`PASS` (4/4 deep classes PASS!)** — **`1,955 / 1,956` atoms (`99.95%`) preserved**, `<1` (`-0.0122`), `1–5` (`-0.0063`), `5–20` (`-0.0046`), `headline >=5` (`-0.0195`, `chi2 4.104 → 4.147`) all PASS!
  - **Real JWST + 66 SPHEREx Level-2 LVF Cutouts (`stage_s2_spherex_real_v3`, `579s`):** Held-out SPHEREx LVF (`18` cutouts, D1–D6) reduced `median_chi2` **`9.19 → 5.71` (`-38%`, `pull_nmad=1.64`)**, strictly **unseen JWST `F200W`** reduced `chi2` **`1526 → 923` (`1.65×`)** & **`1475 → 972` (`1.52×`)**, and **11/18 blind atoms matched external NED MUSE/JWST spec-z to `7–112 mas`** (e.g. `z_hat=0.468` vs `0.423` [`0.031`], `0.620` vs `0.519` [`0.067`], BCG `85 mas`, `ERO 06355` `z=7.665` `112 mas`).
  - *(Note: `uvis_depth` skipped 8 archival `BUNIT=COUNTS` `train` FLCs missing `PHOTFLAM`; calibrated `ELECTRONS` UVIS exposures reside in `tune`/`untouched`. Next upgrade for shallow-band benefit: per-band birth quota + learned `(F1)` spectral latents.)*

### Stage S3 (`stage_s3_multiphysics/`, REAL DATA VERIFIED & STAGED ON ARC): Full 10-Decade Space Sky (`0.5 keV` → `3 mm`)
- **DONE & VERIFIED LIVE (`test_stage_s3_multiphysics.py`, 4/4 PASS) + 10-Mission Synthesis Report & Figures (`work/smacs_11mission/SMACS_MULTIPHYSICS_REPORT.md`):**
  1. **3-Band Space X-Ray Poisson (`0.5–1.0 / 1.0–2.0 / 2.0–4.5 keV`):** Real `Chandra ACIS-I (15296)` + `XMM-Newton MOS1/MOS2 (0656201401)` + `Swift XRT` discover the $z=0.39$ diffuse hot ICM halo (`sigma=11.8"`, `3.8"` from true BCG, hardness `0.468`) and strictly predict ALL 3 held-out XMM `EPN` energy bands: Soft `+1476.6` (`38.4σ`), Med `+2765.4` (`52.6σ`), Hard `+1356.8` (`36.8σ`), total **`Delta(2lnL) = +5598.8` (`74.8σ`)**!
  2. **GALEX `FUV+NUV` Poisson + 5-Instrument Joint 6-Band PBB (`0.59–22.2 μm`, `300×` PSF span):** Real GALEX UV photons (`7,474` FUV + `26,335` NUV → `3` UV pts); joint optical/NIR/MIR PBB across HST + JWST + Spitzer + AllWISE recovers `121` atoms and the exact physical $z=0.3914$ BCG SED (`43.8 → 85.8 → 264.3 → 252.9 → 65.7 → 0.0 μJy`), with AllWISE `W1–W4` standalone discovering `47` mid-IR atoms extending beyond MIRI `18 μm`.
  3. **Planck PR3 HFI Signed tSZ (`100–857 GHz`, `§2.11`):** Detects `PSZ2 G284.97-23.69` at **`SNR = 16.00σ`** (`Y_10' = 2.49e-3 arcmin^2`), aligned **`0.45'`** from the independent Chandra+XMM X-ray ICM peak (`~10^8×` photon-energy span!), and predicts the **negative tSZ decrement out-of-sample** in leave-one-frequency-out validation at held-out `143 GHz` (`-31.0` obs vs `-38.5 μK` pred, **`80.2%` MSE drop**) and `100 GHz` (`-66.5` obs vs `-52.6 μK` pred, **`97.1%` MSE drop**)!
- **Optional Future Extensions:** `eROSITA-DE DR1` wide-field tile, `1,527`-frame `NEOWISE-R` 14-yr streaming time-domain, `TESS` Southern CVZ FFI (`21"/px`), and pointed `Herschel PACS/SPIRE` verification.

---

## 3. Summary of Challenges Covered by SMACS All-Space (Before COSMOS)

| Physical / Algorithmic Stress Test | Instruments Providing It on SMACS 0723 |
|---|---|
| **200:1 to 10,000:1 PSF scale range** | `0.031"` NIRCam SW → `0.11"` MIRI → `1.2"` Spitzer → `4.5"` GALEX → `6.15"` SPHEREx → `12"` WISE W4 → `21"` TESS → `26"` eROSITA → `5'` Planck |
| **True Poisson photon-counting likelihood (`F7`)** | Chandra `ACIS-I`, XMM `EPIC`, eROSITA, Swift `XRT`, GALEX `FUV/NUV` |
| **Continuous rest-frame spectral latents (`F1`) & sub-pixel deblending (Test 3)** | 102-ch SPHEREx LVF (`694` frames) + JWST NIRISS WFSS (`24` frames) + NIRCam WFSS (`188` frames) + 18+ broadband filters (`0.15–22 μm`), blindly checked vs NIRSpec MSA |
| **20+ year proper motion (`F2`) & multi-epoch variability** | HST `WFPC2` (2000s) → `ACS/WFC3` (2017–2026) → `JWST` (2022–2026) + `WISE/NEOWISE` (2010–2024) + `TESS` CVZ |
| **Diffuse multi-component emission vs compact sources** | Optical ICL + lensed arcs (`JWST/HST`) + hot thermal ICM (`Chandra/XMM/eROSITA`) + signed tSZ (`Planck`) + Galactic dust (`IRAS/Planck`) |
| **Instrument nuisances & rare events (`F5/F7`)** | 1/f stripes (`NIRCam`), cruciform (`MIRI`), CTE (`ACS/UVIS`), intrapixel PRF (`Spitzer`), off-axis X-ray PSF (`Chandra/XMM`), cosmic rays |
