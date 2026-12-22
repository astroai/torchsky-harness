"""Sanity checks for the native flux decomposition and new response renderer."""

from math import erf, sqrt

import numpy as np
from numpy.testing import assert_allclose

from benchmarks.bench_b278_flux_recovery import pixel_integral, signed_projection


def test_elliptical_point_response_keeps_zero_based_native_area():
    native = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    sigma = np.array([[0.5, 0.8]])
    response = pixel_integral(native, np.zeros((1, 2)), sigma)[:, 0]
    mass = erf(0.5 / (0.5 * sqrt(2))) * erf(0.5 / (0.8 * sqrt(2)))
    assert_allclose(response[0], mass, atol=1e-15, rtol=0)
    assert response[1] < response[2] < response[0]
    assert 0 < response.sum() < 1


def test_signed_aligned_flux_is_a_projection_and_preserves_closure():
    desired = np.array([1.0, 2.0])
    shift = np.array([2.0, -1.0])
    terms = {
        "forced": 0.4 * desired + shift,
        "other_atoms": 0.7 * desired - shift,
        "residual": -0.1 * desired,
    }
    result = signed_projection(desired, terms)
    assert_allclose(
        list(result["aligned_fraction"].values()), [0.4, 0.7, -0.1], atol=1e-15
    )
    assert result["relative_l2_sum_vs_truth"] < 1e-15
