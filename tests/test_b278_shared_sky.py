"""Regression controls for the spatial roles in the real B278 harness."""

import pytest

from benchmarks.bench_b278_shared_sky import verify_tile_roles


def test_calibration_and_held_sky_boxes_require_disjoint_support():
    protocol = {
        "background_half_side_arcsec": 2.0,
        "scene_half_side_arcsec": 1.5,
        "covariance_fit_centers": [[0.0, 0.0]],
        "covariance_evaluation_centers": [[10.0, 0.0]],
        "scene_centers": [[0.0, 4.0]],
    }
    verify_tile_roles(protocol)
    protocol["scene_centers"] = [[0.0, 3.5]]
    with pytest.raises(ValueError, match="touch or overlap"):
        verify_tile_roles(protocol)
