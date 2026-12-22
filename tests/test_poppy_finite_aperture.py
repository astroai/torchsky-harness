import numpy as np
from scipy.integrate import quad

from benchmarks.bench_poppy_finite_aperture import K, _rayleigh_sommerfeld_kernel


def test_rayleigh_sommerfeld_kernel_matches_analytic_on_axis_circular_aperture():
    radius, distance = 7.3, 2.1

    def radial_integrand(r):
        return 2 * np.pi * r * _rayleigh_sommerfeld_kernel(r * r, distance)

    actual = quad(radial_integrand, 0, radius, complex_func=True, epsabs=1e-12)[0]
    rim = np.hypot(radius, distance)
    expected = 1 - distance / rim * np.exp(1j * K * (rim - distance))
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
