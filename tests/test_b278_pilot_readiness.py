"""Regression checks for the B278 header and provisional-anchor audits."""

import numpy as np
import pytest

from benchmarks.audit_b278_anchor_support import cutout_origin, describe_pairs
from benchmarks.stage_eso_footprint_headers import read_archive_view


def test_archive_header_extracts_image_extensions_and_provenance(tmp_path):
    header = tmp_path / "ADP.example.html"
    header.write_text(
        "<html><pre>SIMPLE  = T\n"
        "ARCFILE = &#x27;ADP.example.fits.fz&#x27;\n"
        "PROV1 = &#x27;VCAM.example.fits&#x27;\nEND\n"
        "XTENSION= &#x27;IMAGE&#x27;\nNAXIS1=2048\nNAXIS2=2048\n"
        "EXTNAME = &#x27;DET1.CHIP8&#x27;\nCRPIX1 = 1.2D+03\n"
        "HIERARCH ESO DET CHIP LIVE = T\nEND\n</pre></html>"
    )
    result = read_archive_view(header)
    assert result["primary"]["PROV1"] == "VCAM.example.fits"
    assert result["detectors"][0]["hdu"] == 1
    assert result["detectors"][0]["header"]["CRPIX1"] == 1200
    assert result["detectors"][0]["header"]["HIERARCH ESO DET CHIP LIVE"] is True
    assert "DET1.CHIP8" not in result["missing_vircam_image_extensions"]
    header.write_text("<pre>Invalid format for dp_id</pre>")
    with pytest.raises(ValueError, match="missing ESO FITS header"):
        read_archive_view(header)


def test_parent_cutout_offset_uses_pixel_origin_not_absolute_wcs():
    science_parent = {
        "CRPIX1": -3302.493,
        "CRPIX2": 2953.095,
        "NAXIS1": 2108,
        "NAXIS2": 2107,
    }
    confidence_parent = {
        **science_parent,
        "CRPIX1": -3302.539906,
        "CRPIX2": 2953.108386,
    }
    for parent in (science_parent, confidence_parent):
        cutout = {
            **parent,
            "CRPIX1": parent["CRPIX1"] - 487,
            "CRPIX2": parent["CRPIX2"] - 448,
        }
        np.testing.assert_array_equal(
            cutout_origin(cutout, parent, (948, 948)), [487, 448]
        )
    with pytest.raises(ValueError, match="integer crop"):
        cutout_origin({**science_parent, "CRPIX1": -3302.5}, science_parent, (948, 948))


def test_guarded_spatial_folds_find_header_offset_without_using_held_tiles():
    rng = np.random.default_rng(538)
    offsets = rng.uniform(25, 95, size=(16, 30, 2))
    reference = (
        offsets
        + 120
        * np.stack(np.meshgrid(np.arange(4), np.arange(4)), axis=-1).reshape(16, 1, 2)
    ).reshape(-1, 2)
    truth = np.array([1.7, -1.3])
    target = np.vstack(
        [
            reference + truth + rng.normal(0, 0.06, reference.shape),
            rng.uniform(0, 480, (120, 2)),
        ]
    )
    result = describe_pairs(reference, target, radius=1.2)
    assert result["translated_reciprocal_pairs_across_held_tiles"] > 460
    assert result["header_only_reciprocal_pairs_full_patch"] < 45
    for fold in result["checkerboard_translation_test"]:
        np.testing.assert_allclose(
            fold["fitted_target_minus_reference_arcsec"], truth, atol=0.03
        )
        assert fold["translated_reciprocal_pairs"] > 225
        assert max(fold["translated_shifted_control_counts"]) < 35
