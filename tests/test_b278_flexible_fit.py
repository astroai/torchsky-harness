import numpy as np
import pytest
from scipy.special import ndtr

from benchmarks._b278_flexible_fit import (
    PSF,
    Stamp,
    fit_flexible_psf,
    fit_star_offset,
    profile_stamp,
)


def _render(xy, center, psf):
    displacement = xy - center
    components = []
    for sigma in (psf.core_sigma_xy_pixel, psf.wing_sigma_xy_pixel):
        components.append(
            np.prod(
                ndtr((displacement + 0.5) / sigma) - ndtr((displacement - 0.5) / sigma),
                axis=1,
            )
        )
    return (1 - psf.wing_fraction) * components[0] + psf.wing_fraction * components[1]


def _stamp(exposure, star, field, offset, registration, psf, rng):
    axis = np.arange(-7, 8, dtype=float)
    pixel_xy = np.column_stack(
        [coordinates.ravel() for coordinates in np.meshgrid(axis, axis)]
    )
    pixel_xy -= rng.uniform(-0.5, 0.5, size=2)
    keep = rng.random(len(pixel_xy)) > 0.1
    pixel_xy = pixel_xy[keep]
    jacobian = np.array(
        [[-2.8, 0.07 * exposure], [0.12 * exposure, 2.7 + 0.3 * exposure]]
    )
    center = jacobian @ (offset + np.r_[1.0, field] @ registration)
    noise = rng.uniform(0.8, 1.2, size=len(pixel_xy))
    amplitude = rng.uniform(3500, 7500)
    background = np.array([35.3, -0.1, 0.23])
    counts = (
        amplitude * _render(pixel_xy, center, psf)
        + np.column_stack((np.ones(len(pixel_xy)), pixel_xy)) @ background
    )
    counts += rng.normal(scale=0.15 * noise)
    return Stamp(exposure, pixel_xy, counts, jacobian, field, star, 1 / noise)


def test_joint_fitter_recovers_flexible_shape_and_field_registration():
    rng = np.random.default_rng(310)
    truth = {
        0: PSF((1.1, 0.91), (2.5, 3.2), 0.17),
        1: PSF((1.24, 0.99), (3.1, 2.65), 0.12),
        2: PSF((0.95, 1.19), (2.8, 3.4), 0.21),
    }
    registration = {
        0: np.zeros((3, 2)),
        1: np.array([[0.19, -0.14], [0.0003, -0.0012], [0.0018, 0.0010]]),
        2: np.array([[-0.09, 0.10], [0.0008, -0.0005], [-0.0012, -0.0006]]),
    }
    fields = rng.uniform(-65, 65, size=(12, 2))
    offsets = rng.uniform(-0.12, 0.12, size=fields.shape)
    stamps = [
        _stamp(e, star, field, offset, registration[e], truth[e], rng)
        for star, (field, offset) in enumerate(zip(fields, offsets, strict=True))
        for e in truth
        if (e, star) not in {(0, 4), (1, 7)}
    ]
    initial = {e: PSF((1.15, 1.05), (2.7, 2.7), 0.09) for e in truth}
    fit = fit_flexible_psf(stamps, initial, reference_exposure=0)
    assert fit.success, fit.message
    assert fit.data_physics_rank == len(fit.data_physics_singular_values) == 27
    assert np.all(np.diff(fit.data_physics_singular_values) <= 0)
    assert fit.psf_active_bounds == dict.fromkeys(truth, [0] * 5)
    np.testing.assert_array_equal(fit.registration_coefficients[0], 0)
    for e, psf in truth.items():
        recovered = fit.psfs[e]
        np.testing.assert_allclose(
            recovered.core_sigma_xy_pixel, psf.core_sigma_xy_pixel, atol=0.004
        )
        np.testing.assert_allclose(
            recovered.wing_sigma_xy_pixel, psf.wing_sigma_xy_pixel, atol=0.04
        )
        assert recovered.wing_fraction == pytest.approx(psf.wing_fraction, abs=0.004)
        np.testing.assert_allclose(
            fit.registration_coefficients[e][0], registration[e][0], atol=0.001
        )
        np.testing.assert_allclose(
            fit.registration_coefficients[e][1:], registration[e][1:], atol=2e-5
        )
    np.testing.assert_allclose(list(fit.star_offsets.values()), offsets, atol=0.001)

    offset = np.array([0.05, -0.11])
    held = [
        _stamp(e, 99, np.array([20.0, -32.0]), offset, registration[e], psf, rng)
        for e, psf in truth.items()
    ]
    held_offset = fit_star_offset(held[:1], fit.psfs, fit.registration_coefficients)
    np.testing.assert_allclose(held_offset, offset, atol=0.001)
    for stamp in held:
        profile = profile_stamp(
            stamp,
            fit.psfs[stamp.exposure],
            star_offset=held_offset,
            registration_coefficients=fit.registration_coefficients[stamp.exposure],
        )
        assert np.sqrt(np.mean(profile.residual**2)) < 0.3
        assert 3500 < profile.amplitude < 7500
        np.testing.assert_allclose(profile.background, [35.3, -0.1, 0.23], atol=0.035)


def test_joint_fitter_rejects_disconnected_exposure():
    rng = np.random.default_rng(122)
    psf = PSF((1.1, 0.9), (2.5, 3.2), 0.12)
    stamps = [
        _stamp(e, e, np.zeros(2), np.zeros(2), np.zeros((3, 2)), psf, rng)
        for e in (0, 1)
    ]
    with pytest.raises(ValueError, match="shared guides must connect"):
        fit_flexible_psf(stamps, {0: psf, 1: psf})


def test_affine_prior_does_not_enter_data_physics_rank():
    rng = np.random.default_rng(719)
    psf = PSF((1.1, 0.9), (2.5, 3.2), 0.12)
    # All guides lie at the tangent origin, giving data no affine sensitivity.
    truth = np.array([[0.11, -0.07], [0.0, 0.0], [0.0, 0.0]])
    stamps = [
        _stamp(e, s, np.zeros(2), np.zeros(2), e * truth, psf, rng)
        for s in range(4)
        for e in (0, 1)
    ]
    fit = fit_flexible_psf(stamps, {0: psf, 1: psf})
    assert fit.success
    assert fit.data_physics_rank == 12
    assert len(fit.data_physics_singular_values) == 16
    np.testing.assert_allclose(fit.registration_coefficients[1], truth, atol=0.001)

    translation = fit_flexible_psf(stamps, {0: psf, 1: psf}, fit_affine=False)
    assert translation.success
    assert translation.data_physics_rank == len(translation.data_physics_singular_values) == 12
    np.testing.assert_allclose(translation.registration_coefficients[1], truth, atol=0.001)
