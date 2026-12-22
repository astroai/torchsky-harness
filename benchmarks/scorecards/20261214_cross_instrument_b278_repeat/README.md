# Repeat native support for the B278 H-band development pilot

The same WIRCam detector 54 footprint has usable native support from two September 2015 VIRCAM pawprints on detector `DET1.CHIP8`. The pawprints have disjoint raw exposures. Their pixel centers give the following counts when mapped through the archive WCS to the nearest live native pixel in the other exposure and in WIRCam. [First-anchor audit](../20261214_cross_instrument_b278/README.md) · [Repeat footprint score](repeat_support.json)

| VIRCAM source grid | Live in source cutout | Also live in WIRCam | Also live in both WIRCam and the other pawprint |
| --- | ---: | ---: | ---: |
| `.791` | 898,704 | 885,718 | 602,412 |
| `.794` | 614,643 | 605,596 | 604,956 |

The generated `.795` confidence cutout failed its FITS checksums. The original 27,478,080-byte compressed `.795` archive map passed its primary and detector FITS checksums. The `.794` science cutout also passed both checksums. Its native box in the parent has zero-based origin `(1460, 442)` and shape `(950, 647)` in y, x order. The matched raw provenance and detector size support reading the same box from the original weight map by index. This avoids resampling weights through the science and weight products' separate WCS headers. The live mask requires finite science and finite positive confidence. [ESO science and confidence records](https://archive.eso.org/datalink/links?ID=ivo://eso.org/ID?ADP.2024-06-03T14:34:35.794) · [Original confidence header metadata](vircam_795_confidence_header.json)

The overlap counts establish three-exposure development support under the supplied WCS. Phase leverage, motion and color standards, flux calibration, detector covariance and a shared-sky fit remain separate measurements. The 2010 template remains sealed.

## Reproduction

Use the staged science cutouts and original confidence file whose hashes are in the repeat score. A fresh ESO-generated science cutout can carry a new creation timestamp. Verify the recorded native box and FITS checksums before comparing the counts. The original `.795` archive product is also available directly from the archive. [Original compressed confidence image](https://dataportal.eso.org/dataPortal/file/ADP.2024-06-03T14:34:35.795)

```sh
prior=benchmarks/scorecards/20261214_cross_instrument_b278
vircam=data/vircam/20261214-B278-H

pixi run -e test -- python -m benchmarks.audit_b278_repeat_support \
  --wircam data/wircam/15AD91-OGLE-2008-BLG-270-H/1801935s.fits.fz \
  --first-science "$vircam/vircam_791_science_cutout.fits" \
  --first-confidence "$vircam/vircam_792_confidence_cutout.fits" \
  --first-receipt "$prior/native_anchor_support.json" \
  --second-science "$vircam/vircam_794_science_cutout.fits" \
  --second-confidence "$vircam/vircam_795_full_confidence.fits.fz" \
  --second-science-parent-bundle "$prior/vircam_reduced_headers.json" \
  --json-out /tmp/b278-repeat-support.json
```
