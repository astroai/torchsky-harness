# SMACS 0723 — 10-Mission Multi-Physics Synthesis (`0.5 keV` → `3 mm`)

Generated in `385.9s` strictly via public `torchfits` + `torchsky.WCS` (zero `astropy.io.fits`).

## Multi-Regime Quantitative Scorecard
| Regime | Missions & Wavelength / Energy | Likelihood / Model | Headline Verified Result |
|---|---|---|---|
| **X-Ray (3-band)** | Chandra `ACIS-I` + XMM `MOS1/2` → held-out `EPN` (`0.5–4.5 keV`) | Exact v7b Poisson Counts | **`7` atoms**, ICM `σ=11.8"` (`3.8"` from BCG), held-out EPN **`Δ(2lnL)=+5598.8` (`74.8σ`)** (Soft `38.4σ`, Med `52.6σ`, Hard `36.8σ`) |
| **UV (2-band)** | GALEX `FUV + NUV` (`0.153, 0.227 μm`) | Exact v7b Poisson Counts | `7474` FUV + `26335` NUV photons → `3` UV point sources |
| **Opt / NIR / MIR (6-band)** | HST `UVIS F606W` + `ACS F814W` + JWST `NIRISS F115W` + `Spitzer CH1` + JWST `MIRI F1000W` + `AllWISE W4` (`0.59–22.2 μm`) | Joint Stage-One PBB (`v4`) | **`121` joint atoms** (`17` pts) across `300×` PSF scale span; BCG `z=0.3914` SED measured `0.59–22.2 μm` |
| **Sub-mm / Microwave** | Planck PR3 HFI (`100–857 GHz`) | Signed tSZ (`§2.11`) + CMB + Dust | **`SNR=16.00σ`**, `0.45'` from independent X-ray ICM peak; held-out decrements `-80.2%` (`143 GHz`) & `-97.1%` (`100 GHz`) MSE drop |

## Joint 6-Band BCG (`z_spec = 0.3914`) Flux Density (`0.59–22.2 μm`)
| Band | Wavelength (μm) | Joint Stage-One Flux (μJy) |
|---|---:|---:|
| `HST_UVIS_F606W` | 0.589 | 43.8 |
| `HST_ACS_F814W` | 0.805 | 85.8 |
| `JWST_NIRISS_F115W` | 1.154 | 264.3 |
| `SPITZER_IRAC_CH1` | 3.550 | 252.9 |
| `JWST_MIRI_F1000W` | 10.000 | 65.7 |
| `ALLWISE_W4` | 22.194 | 0.0 |

## Figures
- ![10-Mission Gallery](/Users/fabbros/src/astroai/torchsky/notes/onesky_latent_sky/work/smacs_11mission/smacs_10decade_gallery.png)
- ![Multi-Physics Summary](/Users/fabbros/src/astroai/torchsky/notes/onesky_latent_sky/work/smacs_11mission/smacs_multiphysics_summary.png)
