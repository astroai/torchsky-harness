import numpy as np

from benchmarks import bench_psf_direct_imaging_flux as flux_replay
from benchmarks.bench_psf_direct_imaging import (
    match,
    nominal_psf,
    optics,
    reference_indices,
)
from benchmarks.bench_psf_direct_imaging_flux import flux_attribution, svd_residual


def test_flux_attribution_separates_signal_template_scaling_and_stellar_leakage():
    rng = np.random.default_rng(56)
    blank = rng.normal(size=(9, 31))
    planet = rng.normal(size=blank.shape)
    refs = reference_indices(np.deg2rad(np.linspace(-60, 60, len(blank))))
    contrast = 1e-5
    injected = blank + contrast * planet

    # Controlled template errors yield reciprocal matched-amplitude changes.
    # A model with twice the flux divides its fitted amplitude by two.
    nominal, grid = 2 * planet, 4 * planet
    result = flux_attribution(
        blank, injected, contrast, np.stack([nominal, planet, grid]), refs
    )
    np.testing.assert_allclose(
        result["exact_position_paired_realized_error"], 0, atol=3e-5
    )
    np.testing.assert_allclose(
        result["exact_position_optical_mismatch_contribution"], -0.5, atol=3e-5
    )
    np.testing.assert_allclose(result["grid_position_contribution"], -0.25, atol=3e-5)
    assert result["realized_tangent_relative_l2_error"] < 3e-5

    # Predict the blank projection independently via a central SVD difference.
    step = 1e-6
    tangent = (
        svd_residual(injected + step * grid, refs)
        - svd_residual(injected - step * grid, refs)
    ) / (2 * step)
    expected = np.vdot(svd_residual(blank, refs), tangent) / (
        contrast * np.vdot(tangent, tangent)
    )
    np.testing.assert_allclose(
        result["stellar_residual_contribution"], expected, rtol=1e-7
    )
    np.testing.assert_allclose(
        result["blind_fractional_flux_error"],
        result["stellar_residual_contribution"]
        + result["grid_position_contribution"]
        + result["exact_position_optical_mismatch_contribution"]
        + result["exact_position_paired_realized_error"],
        atol=1e-10,
    )


def test_local_profile_recovers_subpixel_position_and_incident_flux(monkeypatch):
    # An identity reduction leaves a single isolated source with a known optimum.
    monkeypatch.setattr(
        flux_replay, "nominal_scores", lambda science, models, _: match(science, models)
    )
    start = np.array([7.0, 3.0])
    truth = np.array([7.35, 2.54])
    contrast = 0.003
    optical = optics()
    rotation = np.deg2rad(np.linspace(-60, 60, 9))
    mask = np.ones(optical.pupil.shape, dtype=bool)
    science = contrast * nominal_psf(optical, truth[None], rotation)[0][:, mask]

    _, initial_flux, fitted, refined_flux = flux_replay.refine_detection(
        science, start, optical, rotation, mask, None
    )
    np.testing.assert_allclose(fitted, truth, atol=5e-5, rtol=0)
    np.testing.assert_allclose(refined_flux, contrast, rtol=5e-6)
    assert abs(initial_flux / contrast - 1) > 0.01
