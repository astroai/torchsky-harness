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
