"""Independent controls for B278 response composition and guide truth."""

from math import erf, sqrt

import numpy as np
from numpy.testing import assert_allclose

from benchmarks.bench_b278_flexible_operator import (
    compose_registration,
    independent_stamp,
)


def test_composed_tangent_corrector_preserves_order():
    coordinates = np.array([[0.0, 0.0], [11.0, -6.0], [-9.0, 4.0]])
    old = np.array([[0.06, -0.09], [0.002, -0.005], [0.001, 0.003]])
    new = np.array([[0.04, 0.05], [-0.004, 0.003], [0.006, -0.008]])
    first = coordinates + np.column_stack((np.ones(3), coordinates)) @ new
    expected = first + np.column_stack((np.ones(3), first)) @ old
    composed = coordinates + np.column_stack(
        (np.ones(3), coordinates)
    ) @ compose_registration(old, new)
    assert_allclose(composed, expected, atol=3e-15, rtol=0)


def test_legendre_pixel_integral_matches_centered_gaussian_box_probability():
    core = np.array([0.6, 0.9])
    wing = np.array([2.1, 1.7])
    fraction = 0.12
    values = independent_stamp(
        np.array([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0]]),
        np.zeros(2),
        core,
        wing,
        fraction,
    )

    def central_probability(sigmas):
        return np.prod([erf(0.5 / (scale * sqrt(2))) for scale in sigmas])

    expected = (1 - fraction) * central_probability(
        core
    ) + fraction * central_probability(wing)
    assert_allclose(values[0], expected, atol=1e-15)
    assert_allclose(values[1], values[2], atol=1e-15)
    assert 0 < values.sum() < 1
