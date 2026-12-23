"""Analytic checks for native-pixel phase and the B278 rank probe."""

from math import erf, sqrt

import numpy as np
from numpy.testing import assert_allclose

from benchmarks._b278_patch_information import integrate_gaussian, wing_halo_exchange
from benchmarks.audit_b278_native_information import phase_modes, phase_summary


def test_phase_invariant_to_integer_crop_and_recovers_half_pixel():
    native = np.array([[7.0, -3.0], [3.0, 4.0], [2.0, -5.0]])
    integer = phase_summary(native)
    assert_allclose(integer["circular_center_xy_pixel"], (0.0, 0.0), atol=1e-15)
    shift = phase_summary(native + [0.5, -0.25])
    assert_allclose(shift["circular_center_xy_pixel"], (-0.5, -0.25), atol=1e-15)
    assert_allclose(shift["resultant_length_xy"], (1.0, 1.0), atol=1e-15)


def test_phase_modes_separate_repeated_from_uniform_phases():
    phases = np.arange(8) / 8
    uniform = np.column_stack((phases, phases))
    repeated = np.column_stack((phases * 0 + 0.25, phases))
    assert_allclose(phase_modes(uniform), np.full((2, 2), 1 / np.sqrt(2)), atol=1e-15)
    assert_allclose(phase_modes(repeated)[0], (0.0, 0.0), atol=1e-15)


def test_native_pixel_integral_for_centered_and_shifted_sources():
    weights = integrate_gaussian(
        np.array([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0]]),
        np.array([[0.0, 0.0], [0.2, 0.0]]),
        np.array([0.5, 0.5]),
    )
    assert_allclose(weights[0, 0], erf(1 / sqrt(2)) ** 2, atol=1e-15)
    assert_allclose(weights[1, 0], weights[2, 0], atol=1e-15)
    assert weights[1, 1] > weights[2, 1]
    assert np.all(weights.sum(axis=0) < 1)


def test_finite_wing_halo_exchange_keeps_unit_flux_prediction():
    result = wing_halo_exchange()
    assert result["optical_and_sky_fractions"] != result["swapped"]
    assert result["maximum_unit_flux_pixel_difference"] < 1e-15
