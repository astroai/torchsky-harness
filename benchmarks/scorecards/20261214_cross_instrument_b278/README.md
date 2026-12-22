# WIRCam–VIRCAM B278 pilot readiness

Public calibrated H-band pawprints from VIRCAM B278 overlap the local CFHT WIRCam pointings. This audit measures detector geometry and checks real pixel and catalog support on one development cutout. The shared-sky fit is a separate experiment.

## Geometric and archive support

The raw archive roster has two complete 12-exposure H-band templates, on 23 April 2010 and 8 September 2015. The reduced archive supplies six calibrated pawprints per template. Each pawprint has two distinct raw jitter exposures, and the six pairs cover the 12 raw IDs exactly. Every calibrated pawprint has 16 image headers, and ESO DataLink supplies an associated confidence map for each. The 20 local WIRCam sky-retaining frames have four WCS image detectors each. [Raw roster](../../../campaigns/continuous_sky/protocol/in/psf_vircam_b278_20261213.csv) · [WIRCam manifest](../../../campaigns/continuous_sky/protocol/in/psf_wircam_bulge_20261213.json) · [Pilot product and role manifest](pilot_manifest.json) · [ESO programmatic access](https://archive.eso.org/cms/eso-data/programmatic-access.html)

We projected sampled actual detector perimeters onto an ICRS Lambert equal-area plane and intersected detector interiors on two grid spacings. The exposure union uses detector-specific WCS, excludes chip gaps and counts each covered grid cell once. Across all 240 calibrated exposure pairs the overlap was positive.

| VIRCAM template | WIRCam × VIRCAM exposure pairs | Overlap min / median / max (arcmin²) | Largest coarse-to-fine change (arcmin²) |
| --- | ---: | ---: | ---: |
| 2010-04-23 | 120 | 127.08 / 161.83 / 227.50 | 0.97 |
| 2015-09-08 | 120 | 121.41 / 161.32 / 234.88 | 1.52 |

Geometry at chip edges remains resolution-limited. The audit retains zero samples with intersecting bounds as unresolved. The 2010 raw headers yield zero overlap for six of the 12 exposures checked against WIRCam 1801935s. Their calibrated pair-stack headers yield positive overlap for all six pawprints. Use the calibrated detector WCS for the reduced-image pilot and verify raw astrometry separately for any raw reprocessing. [Calibrated geometry](reduced_detector_overlap.json) · [Raw header audit](raw_detector_overlap.json) · [ESO FITS header service](https://archive.eso.org/eso/eso_archive_help.html)

## Usable pixels and provisional registration anchors

On WIRCam 1801935s detector 54 and VIRCAM pawprint ADP.2024-06-03T14:34:35.791 detector 8, the detector intersection is 101.08 arcmin². The 948 × 948 science and confidence cutouts share the original detector crop origin (487, 448), as verified against each parent's header and their shared raw provenance. Both cutout FITS checksums pass. Of 898,704 finite VIRCAM pixels with positive confidence, 885,718 (98.6%) also project onto live WIRCam pixels. Confidence here determines support. A likelihood still needs a variance and correlation model. [Native support score](native_anchor_support.json) · [Science and weights DataLink](https://archive.eso.org/datalink/links?ID=ivo://eso.org/ID?ADP.2024-06-03T14:34:35.791)

The header-only match produced 61 reciprocal pairs within 1.2 arcsec on the full cutout, below the 74–94 pairs from four deliberately shifted controls. On development pixels we fitted a coarse translation from brightness peaks on alternating 120-arcsec tiles, guarding boundaries by 17 arcsec. Held tiles produced **186 provisional reciprocal pairs** across 12 tiles, versus 28 header-only pairs in the same held tiles and 40–57 in the shifted controls when pooled by shift direction. The two fitted target-minus-reference shifts were (+1.62, −1.36) and (+1.72, −1.33) arcsec. Conditional 90th-percentile separations were 0.81 and 0.55 arcsec. The cross-tile result establishes enough co-located peaks for a larger development registration exercise. Individual anchor identities and proper motions remain unverified, and the separations condition on the match radius. [Anchor counts and controls](native_anchor_support.json)

The calibrated 2015 .791 pawprint covers the entire sampled candidate crop. Pawprints .777 and .794 cover roughly 48% and 69% of it geometrically. Their pixel masks have not been used in the readiness score. They provide a concrete subset on which to measure dither support before choosing common science pixels. The 2015 template is about 125.44 days after the WIRCam night. Reserve the entire 2010 template for potential temporal evaluation and keep its science pixels sealed pending independent motion and photometric support. The known WIRCam night and the 2015 VIRCAM template are development inputs. [Candidate cutout dither support and frozen roles](pilot_manifest.json)

## Reproduction

Use the harness Pixi test environment and the staged WIRCam inputs. The ESO raw and reduced header bundles include the fetched header-page SHA-256 values. The footprint audit works directly from those bundles and native WIRCam FITS headers. Raw and reduced frames can be fetched by their literal ESO dataset IDs through the Header Display service and converted with `benchmarks.stage_eso_footprint_headers`. The cutouts are cached in the ignored `data/vircam/20261214-B278-H` directory. Both were retrieved through the ESO SODA endpoint using `CIRCLE=271.4200 -30.6700 0.045` and the respective science and confidence publisher dataset IDs in the score.

```sh
card=benchmarks/scorecards/20261214_cross_instrument_b278
wircam=data/wircam/15AD91-OGLE-2008-BLG-270-H
vircam=data/vircam/20261214-B278-H
set --
for native_fits in "$wircam"/*s.fits.fz; do set -- "$@" --left "$native_fits"; done

pixi run -e test -- python -m benchmarks.audit_cross_instrument_footprints \
  "$@" --right "$card/vircam_reduced_headers.json" --resolution 160 \
  --edge-samples 48 --omit-disjoint --output /tmp/b278-reduced-overlap.json
pixi run -e test -- python -m benchmarks.audit_cross_instrument_footprints \
  --left "$wircam/1801935s.fits.fz" --right "$card/vircam_raw_headers.json" \
  --resolution 192 --edge-samples 48 --omit-disjoint --output /tmp/b278-raw-overlap.json
pixi run -e test -- python -m benchmarks.audit_b278_anchor_support \
  --wircam "$wircam/1801935s.fits.fz" \
  --vircam-cutout "$vircam/vircam_791_science_cutout.fits" \
  --confidence-cutout "$vircam/vircam_792_confidence_cutout.fits" \
  --parent-bundle "$card/vircam_reduced_headers.json" \
  --parent-bundle "$card/vircam_candidate_confidence_header.json" \
  --output /tmp/b278-native-support.json
```

`benchmarks.build_b278_pilot_manifest` rebuilds the role manifest from the two existing archive rosters, the scorecard inputs and twelve ESO DataLink XML replies. The manifest records each DataLink query, response hash, source URL, archive size and raw progenitors. [Source and evidence hashes](frozen.sha256)
