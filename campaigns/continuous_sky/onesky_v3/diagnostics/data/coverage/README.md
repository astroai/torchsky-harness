# Euclid and Roman coverage of SMACS J0723 (box 0)

Centre RA 110.8268, Dec -73.4544 (SMACS box 0). Queried 2026-12-21 from a Mac, read-only.

**Result: neither Euclid nor Roman has data on the field.** The nearest Euclid DR1 product is 14.4 deg away;
MAST has no Roman observation within 10 arcmin.

## Euclid, public (ESA archive TAP, https://eas.esac.esa.int/tap-server/tap)

Schemas visible without login: `q1`, `dr1` (plus `catalogue`, `public`, `ivoa`).

- `q1.mosaic_product`, `q1.calibrated_frame`: no row within 30 deg of the centre (Q1 is the three Deep Fields + LDN 1641).
- `dr1.mosaic_product`, `dr1.calibrated_frame`: nothing within 2 deg; the nearest are 14.4 deg away
  (MER tile 102009875 at RA 86.97, Dec -62.0, release DR1_R2, VIS + external DECam; calibrated frames of observation 348,
  2024-03-03, VIS + NISP Y/J/H, 15.0 deg away). Top 5 of each: `euclid_esa_dr1_nearest_mosaic.csv`, `euclid_esa_dr1_nearest_frame.csv`.
- `ivoa.obscore`: no product centre within 10 deg.

```sql
SELECT TOP 5 DISTANCE(POINT('ICRS',ra,dec),POINT('ICRS',110.8268,-73.4544)) AS dist_deg, ra, dec, instrument_name,
       filter_name, tile_index, release_name
FROM dr1.mosaic_product WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',110.8268,-73.4544,30)) ORDER BY dist_deg
-- same for q1.mosaic_product, and for {q1,dr1}.calibrated_frame with observation_id, observation_date_time_utc
```

## Euclid, public (IRSA TAP, https://irsa.ipac.caltech.edu/TAP)

- `euclid.plane_euclid_q1`, `euclid.plane_euclid_dr1`: no plane polygon contains the centre
  (`WHERE 1=CONTAINS(POINT('ICRS',110.8268,-73.4544), poly)`, count 0 for both).
- An `INTERSECTS(CIRCLE(... 10 arcmin), poly)` query is refused by IRSA (BAD_REQUEST: invalid or unsupported ADQL);
  instead the nearest plane centres (`pt`) within 20 deg: DR1 at 14.38 deg (bands I, J, R, G, Z, Y; datarelease 2026-11-12),
  Q1 none. `euclid_irsa_dr1_nearest_plane.csv`.

## Euclid, consortium

No Euclid / ESA archive login is configured on the Mac (no astroquery, no keychain item for eas/easidr.esac.esa.int,
no ~/.netrc, no astropy config), so the internal releases were not queried.

## Roman (MAST)

`Mast.Missions.List` lists the collection `ROMAN` (594 175 CAOM rows in total). Within 10 arcmin of the centre:

```json
{"service":"Mast.Caom.Filtered.Position","params":{"columns":"*","filters":[{"paramName":"obs_collection","values":["ROMAN"]}],
 "position":"110.8268, -73.4544, 0.16667"},"format":"json","pagesize":5000}
```

returns 0 rows (`roman_mast_10arcmin.csv`, header only). An unfiltered `Mast.Caom.Cone` (all collections) and the MAST
CAOM TAP (`/vo-tap/api/v0.1/caom/sync`) timed out (no answer in 5 min; 504) on 2026-12-21, so the all-mission list was not saved.

Survey footprints: the High-Latitude Wide-Area Survey (medium tier 2283 deg2, wide tier 2199 deg2; arXiv:2612.17930) and its
deep tier (COSMOS, XMM-LSS) were not checked against a published polygon. No machine-readable footprint was found, so
"not covered" is from MAST only.
