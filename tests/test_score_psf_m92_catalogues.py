import json

import pytest

from benchmarks.score_psf_m92_catalogues import compare


def test_compare_uses_first_dither_pixel_centres_and_calibrated_ab_flux(tmp_path):
    native = tmp_path / "native.json"
    native.write_text(
        json.dumps(
            {
                "patches": [
                    {
                        "patch_index": 0,
                        "regions_by_dither": [
                            {"native_center_xy_zero_based": [224, 992]}
                        ],
                        "sources": [
                            {
                                "source_index": 0,
                                "native_xy_zero_based_by_dither": [[224.2, 992.1]],
                                "flux_ujy": 10.0,
                            }
                        ],
                    }
                ]
            }
        )
    )
    columns = tmp_path / "dolphot.columns"
    columns.write_text(
        "1. Object type (1=bright star)\n"
        "2. Photometry quality flag, NIRCAM_F277W\n"
        "3. Object X position on reference image\n"
        "4. Extension (zero for base image)\n"
        "5. Instrumental ABMAG magnitude, NIRCAM_F277W\n"
        "6. Object Y position on reference image\n"
    )
    catalog = tmp_path / "dolphot"
    catalog.write_text(
        "1 0 224.7 1 21.4 992.6\n"  # matches, 10 µJy
        "1 0 231.0 1 21.4 992.6\n"  # outside the search box
        "1 4 224.7 1 21.4 992.6\n"  # flagged
    )
    result = compare(native, catalog, columns)
    assert result["dolphot_regional_detections"] == 3
    assert result["dolphot_stars_in_common_search_boxes"] == 1
    matched = result["matches_by_radius_px"]["0.5"]
    assert matched["match_count"] == 1
    assert matched["median_separation_px"] == 0
    assert matched["median_torchsky_over_dolphot_flux"] == pytest.approx(1)
