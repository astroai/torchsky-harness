import numpy as np

from benchmarks.bench_psf_burst_blends import (
    fit_rates,
    native_design,
    N_FRAMES,
    reference_profile,
)


def test_native_burst_response_matches_independent_axis_integrals():
    shifts = np.tile([0.15, -0.23], (N_FRAMES, 1))
    widths = np.tile([0.71, 1.3], (N_FRAMES, 1))
    positions = np.array([[8.14, 7.83], [9.27, 7.9]])
    response = native_design(positions, shifts, widths)
    expected = reference_profile(positions[:, None] + shifts, widths)
    np.testing.assert_allclose(response[..., 0], expected[0], atol=3e-16, rtol=3e-13)
    np.testing.assert_allclose(
        response[..., 1:].sum(-1), expected[1], atol=3e-16, rtol=3e-13
    )


def test_profiled_native_poisson_fit_recovers_rates_and_uses_zero_pixels():
    design = np.array([[2, 0], [0, 2], [1, 1], [0, 5]], dtype=float)
    actual = np.array([2.0, 3.0])
    observed = 1 + design @ actual
    fit, _ = fit_rates(observed, design, 1.0)
    np.testing.assert_allclose(fit, actual, atol=1e-6)
    observed[-1] = 0
    penalized, _ = fit_rates(observed, design, 1.0)
    assert penalized[1] < 1.0
