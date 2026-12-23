"""Controls for camera-specific injection truth and held-placement roles."""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from benchmarks.bench_b278_injection_stress import (
    check_placements,
    component_response,
    with_color,
)


def test_v_epoch_response_keeps_one_reference_flux_and_stationary_diffuse():
    stress = {
        "vircam_component_gain": [1.25, 0.72, 1.18],
        "vircam_epoch_displacement_arcsec": [[0.09, -0.05], [-0.08, 0.10], [0.0, 0.0]],
    }
    for exposure in (0, 1):
        gain, shift = component_response(exposure, stress, True, True)
        assert_array_equal(gain, np.ones(3))
        assert_array_equal(shift, np.zeros((3, 2)))
    for exposure in (2, 3):
        gain, shift = component_response(exposure, stress, True, True)
        assert_array_equal(gain, stress["vircam_component_gain"])
        assert_array_equal(shift, stress["vircam_epoch_displacement_arcsec"])
        assert_array_equal(shift[-1], [0, 0])
    input_columns = np.arange(12.0).reshape(4, 3)
    with_factors = with_color(
        input_columns, SimpleNamespace(camera=np.array([0, 0, 1, 1])), stress
    )
    assert_array_equal(with_factors[:2], input_columns[:2])
    assert_array_equal(
        with_factors[2:], input_columns[2:] * stress["vircam_component_gain"]
    )
    assert_array_equal(input_columns, np.arange(12.0).reshape(4, 3))


def test_held_not_touch_covariance_tiles():
    old = {
        "scene_half_side_arcsec": 2.65,
        "background_half_side_arcsec": 2.7,
        "scene_centers": [[0, -14], [0, 14]],
        "covariance_fit_centers": [[15, 15]],
        "covariance_evaluation_centers": [[0, 0]],
    }
    check_placements([[-7, -7], [-7, 7], [7, -7], [7, 7]], old)
    with pytest.raises(ValueError, match="covariance_fit_centers"):
        check_placements([[-7, -7], [-7, 7], [7, -7], [10, 10]], old)
