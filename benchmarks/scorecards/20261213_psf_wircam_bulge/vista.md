# Independent infrared fields from ESO

The 13 December 2026 [ESO archive](https://archive.eso.org/cms/application_support/calselectorInfo.html)
query returned science frame metadata for [VISTA public surveys](https://www.eso.org/sci/observing/PublicSurveys/sciencePublicSurveys.html).
No ESO pixels have been scored. The image comparison so far uses [CFHT WIRCam](README.md).

## Next tests in order

1. **Crowding and variability across nights.** Start with the
   [VVV and VVVX B278 exposure roster](../../../campaigns/continuous_sky/protocol/in/psf_vircam_b278_20261213.csv).
   There are 1,140 unique VIRCAM frame IDs on 80 UTC dates from April
   2010 to April 2019. Every one of the 95 observing templates has all
   12 exposure numbers. Ks has 87 templates and Z, Y, J and H each have two.
   Keep the entire template together. Resolve associated calibrations
   with ESO CalSelector, verify checksums, derive detector footprints
   from the images, and check overlap with the CFHT field. Telescope
   pointing alone cannot identify chip gaps or the same stars.
2. **Measure transfer.** Use all detectors in each VIRCAM pawprint.
   First withhold complete nights and then the VVVX programme. Compare a
   fixed WIRCam recipe, a refit with VVV training data and a fit with
   exposure and detector labels removed. Use overlapping sky coordinates
   and actual detector offsets. The WIRCam five-position repeat assumption
   cannot be carried over to VISTA. Record missing detector coverage and
   fail the full-focal-plane comparison on incomplete data. Keep any
   processed images that already have sky removed as comparators.
3. **Measure scientific loss.** Inject static, transient and variable
   point sources into individual calibrated frames before sky fitting.
   Vary seeing, intrapixel position and photon noise. Measure detection
   completeness, false detections, flux and centroid error, variability
   attenuation and negative residuals around bright stars. Compare
   native pipelines and matched repeat controls separately. Test
   crowdsource, DoPHOT, DAOPHOT/ALLFRAME and DOLPHOT where appropriate
   with the same detected and forced source partitions. Keep sky
   repeatability and absolute photometric accuracy separate.
4. **Test diffuse-light preservation on a different sky.** The
   [UltraVISTA counts](../../../campaigns/continuous_sky/protocol/in/psf_ultravista_central_counts_20261213.csv) cover selected
   programmes and a 0.60 by 0.60 degree box of pointing centres
   in COSMOS. The 100,438 rows counted include 36,077 H, 33,403 Ks,
   16,469 J, 8,931 Y and 5,558 NB118 frames. These are candidate raw
   frames, with different footprints and exposure times. Reserve a
   complete season and inject extended sources with broad wings before
   sky subtraction. Score radial profiles, surface brightness,
   correlated residuals and aperture losses. Treat
   [VST/OmegaCAM](https://www.eso.org/sci/facilities/paranal/instruments/omegacam/inst.html)
   as a separate optical comparison.

## Reproduce the metadata queries

Submit the following ADQL to ESO TAP at
[the observation service](https://archive.eso.org/tap_obs/)
with CSV output. The B278 IDs include reobservations with the same
`ob_id`. Group by `tpl_start` and filter, then check `tpl_expno` against
`tpl_nexp`. The [snapshot tests](../../../tests/test_psf_wircam_bulge.py) check
that grouping, exposure counts and distinct file IDs.

```sql
SELECT dp_id,prog_id,ob_id,filter_path,ra,dec,date_obs,det_dit,det_ndit,
       tpl_start,tpl_expno,tpl_nexp,target,release_date,access_estsize
FROM dbo.raw
WHERE instrument='VIRCAM' AND dp_cat='SCIENCE'
  AND (prog_id LIKE '179.B-2002%' OR prog_id LIKE '198.B-2004%')
  AND target='B278'
ORDER BY dp_id
```

```sql
SELECT prog_id,filter_path,count(*) AS n
FROM dbo.raw
WHERE instrument='VIRCAM' AND dp_cat='SCIENCE'
  AND (prog_id LIKE '179.A-2005%' OR prog_id LIKE '198.A-2003%')
  AND ra BETWEEN 149.82 AND 150.42 AND dec BETWEEN 1.90 AND 2.50
GROUP BY prog_id,filter_path ORDER BY prog_id,filter_path
```
