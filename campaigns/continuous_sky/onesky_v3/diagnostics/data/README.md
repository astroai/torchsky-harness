# Gaia DR3 stars in the SMACS box 0

`gaia_dr3_smacs_box0.csv`: Gaia DR3 sources around SMACS box 0 of the onesky_v3 splits
(centre RA 110.8268, Dec -73.4544; box side 20.48 arcsec, from the "SMACS box" line of
`x_joint_direct/fit.log`). Search radius 1.5 x the half side = 15.36 arcsec (0.0042667 deg).

Queried 2026-12-21 from the Gaia archive TAP (https://gea.esac.esa.int/tap-server/tap, sync, CSV):

```sql
SELECT source_id, ra, dec, pmra, pmdec, pmra_error, pmdec_error, parallax, phot_g_mean_mag, ref_epoch
FROM gaiadr3.gaia_source
WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', 110.8268, -73.4544, 0.004266666666666667))
```

Rows: 1 (G = 20.97, a two-parameter solution: no parallax or proper motion). The box is too small to
anchor proper motions on Gaia; a larger radius would be needed for that.

## Gaia DR4

Same centre, from `gaiadr4.gaia_source` (queried 2026-12-21, same TAP endpoint), with the DR3 columns plus
`parallax_error, pmra_pmdec_corr, astrometric_params, ruwe, astrometric_excess_noise, astrometric_n_good_obs_al,
astrometric_primary_flag`. `ref_epoch` is 2017.5 for every row. `astrometric_params` is a bit mask:
3 = position only, 31 = five-parameter, 95 = five-parameter plus pseudocolour.

```sql
SELECT source_id, ra, dec, pmra, pmdec, pmra_error, pmdec_error, parallax, parallax_error, pmra_pmdec_corr,
       phot_g_mean_mag, ref_epoch, astrometric_params, ruwe, astrometric_excess_noise, astrometric_n_good_obs_al,
       astrometric_primary_flag
FROM gaiadr4.gaia_source
WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', 110.8268, -73.4544, <radius_deg>))
```

| file | radius | rows | with proper motion | with PM and G < 21 |
|---|---|---|---|---|
| `gaia_dr4_smacs_box0.csv` | 15.36 arcsec (0.0042667 deg) | 1 | 1 | 1 |
| `gaia_dr4_smacs_r3arcmin.csv` | 3 arcmin (0.05 deg) | 108 | 105 | 104 |

The one box star (the DR3 source above, G = 21.00) has a DR4 proper motion of (1.86, 2.32) +/- (1.45, 0.75) mas/yr,
RUWE 1.14. In the 3 arcmin file the median pmra_error is 0.12 mas/yr, and G runs from 14.4 to 21.1.
