import numpy as np

from benchmarks.bench_p3_ao import _pair_reference, _torch_psf


def test_white_residual_phase_adds_incoherent_halo():
    n = 8
    wavelength = 1.60e-6
    pupil = np.zeros((n, n))
    pupil[1:4, 2:6] = 1
    pupil[2, 4] = 0.7
    sigma_nm = 200
    variance = (2 * np.pi * sigma_nm * 1e-9 / wavelength) ** 2
    spectrum = np.full_like(pupil, sigma_nm**2 / n**2)
    clear, _ = _torch_psf(pupil, np.zeros_like(pupil), wavelength, 0.15)
    measured, _ = _torch_psf(pupil, spectrum, wavelength, 0.15)
    # The pupil-pair terms at different sites acquire exp(-variance), while
    # the same-site terms carry fixed total power and produce a flat pedestal.
    expected = np.exp(-variance) * clear + (1 - np.exp(-variance)) / n**2
    np.testing.assert_allclose(measured, expected, rtol=0, atol=2e-15)
    np.testing.assert_allclose(
        _pair_reference(pupil, spectrum, wavelength), expected, rtol=0, atol=2e-15
    )


def test_piston_only_covariance_has_no_effect_on_psf():
    n = 8
    wavelength = 2.20e-6
    pupil = np.zeros((n, n))
    pupil[2:7, 1:6] = 1
    piston = np.zeros_like(pupil)
    piston[n // 2, n // 2] = 1000**2
    expected, axis = _torch_psf(pupil, np.zeros_like(pupil), wavelength, 0.2)
    measured, _ = _torch_psf(pupil, piston, wavelength, 0.2)
    np.testing.assert_allclose(measured, expected, rtol=0, atol=2e-15)
    np.testing.assert_allclose(
        _pair_reference(pupil, piston, wavelength), expected, rtol=0, atol=2e-15
    )
    np.testing.assert_allclose(np.diff(axis), wavelength / (n * 0.2))
