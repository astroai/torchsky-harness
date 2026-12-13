"""Contracts for noise-aware empirical galaxy calibration and scoring."""

import numpy as np
import pytest
import torch
from torchsky.map.operators.empirical_psf import EmpiricalNeuralPSF

from benchmarks.bench_psf_galaxies import GRID, NOISE, SIDE
from benchmarks.bench_psf_galaxy_flux import (
    _flux_comparison,
    _rectangular_pixels,
    wing_reference,
)


def test_equal_budget_replay_preserves_reference_controls():
    from benchmarks.bench_psf_galaxy_flux_ablation import _initial_mass

    observed = torch.zeros((4, 27, 27), dtype=torch.float64)
    observed[:, 13, 13] = torch.arange(1, 5) * 1000
    flux = observed.sum((-2, -1))
    ordinary = _initial_mass(observed, pooled=False)
    assert ordinary.shape == (41, 41)
    assert ordinary[20, 20].item() == pytest.approx(1.0)
    assert ordinary[0, 0].item() == pytest.approx(NOISE / flux.norm().item())
    torch.testing.assert_close(
        _initial_mass(observed, pooled=True), wing_reference(observed.numpy(), NOISE)
    )


def test_wing_reference_reduces_floor_and_preserves_core_asymmetry():
    stars = np.zeros((16, 27, 27))
    stars[:, 13, 13] = 1_000
    stars[:, 13, 14] = 500
    masses = wing_reference(stars, NOISE)
    centre = len(masses) // 2
    single_pixel_sigma = NOISE / np.linalg.norm(stars.sum((1, 2)))
    assert masses.shape == (41, 41)
    assert torch.isfinite(masses).all()
    assert (masses > 0).all()
    assert masses[0, 0] < single_pixel_sigma / 4
    assert masses[centre, centre + 2] > 100 * masses[centre, centre - 2]
    with pytest.raises(ValueError, match="positive aperture flux"):
        wing_reference(np.zeros_like(stars), NOISE)


def test_rectangular_integral_matches_public_render_and_gradients():
    centers = torch.tensor(
        [[100.17, 120.32], [200.28, 210.59]], requires_grad=True, dtype=torch.float64
    )
    pixels = centers.detach().round()[:, None, None, :] + torch.from_numpy(GRID)
    model = EmpiricalNeuralPSF(
        knot_shape=(7, 9),
        oversampling=2,
        detector_bounds_xy=centers.new_tensor([[0, 0], [SIDE, SIDE]]),
        initial_core_sigma=1.4,
    )
    rectangular = _rectangular_pixels(model, pixels, centers)
    public = model.pixel_fractions(pixels, centers[:, None, None, :])
    torch.testing.assert_close(rectangular, public, rtol=1e-13, atol=1e-14)
    torch.testing.assert_close(
        rectangular.sum((-2, -1)), torch.ones(2, dtype=torch.float64)
    )
    cotangent = pixels[..., 0].sin() * pixels[..., 1].cos()
    variables = (centers, model.output_layer.bias, model.output_layer.weight)
    torch.testing.assert_close(
        torch.autograd.grad(rectangular, variables, cotangent),
        torch.autograd.grad(public, variables, cotangent),
        rtol=1e-12,
        atol=1e-13,
    )


def test_flux_interval_is_paired_by_field():
    stats = _flux_comparison(np.zeros((4, 81)), np.full((4, 81), 0.001))
    assert stats["flux_rms_difference_percentage_points"] == pytest.approx(-0.1)
    assert stats["paired_field_jackknife_95_percentage_points"] == pytest.approx(
        [-0.1, -0.1]
    )
    assert stats["fields_with_lower_flux_rms"] == 4
    with pytest.raises(ValueError, match="at least four fields"):
        _flux_comparison(np.zeros((3, 81)), np.zeros((3, 81)))
