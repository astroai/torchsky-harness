import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torchsky_harness.subject import sha256

from benchmarks import bench_psf_crowded as crowded
from benchmarks._psf_blind_rotated import (
    PARENT_CALIBRATION,
    ROTATED_CALIBRATION_PATH,
    _exact_response,
    _rotated_pixel_mass,
    _shape,
    rotated_profile,
)


def _independent_core_integral(offsets, sigma, rho):
    """Integrate the full bivariate density by tensor-product quadrature."""
    nodes, weights = np.polynomial.legendre.leggauss(24)
    xy = np.stack(np.meshgrid(nodes / 2, nodes / 2), axis=-1)
    samples = offsets[..., None, None, :] + xy
    covariance = np.asarray([[1.0, rho], [rho, 1.0]]) * np.outer(sigma, sigma)
    precision = np.linalg.inv(covariance)
    dist2 = np.einsum("...i,ij,...j->...", samples, precision, samples)
    density = np.exp(-dist2 / 2) / (2 * np.pi * np.linalg.det(covariance) ** 0.5)
    return density @ (weights / 2) @ (weights / 2)


@pytest.mark.parametrize("rho", [-0.5, 0.0, 0.21])
def test_correlated_mass_agrees_with_independent_density_integral(rho):
    rng = np.random.default_rng(71093)
    points = rng.uniform(-4, 4, size=(4, 6, 2))
    sigma = [0.52, 1.20]
    halo, fraction = 2.1, 0.35
    shape = torch.tensor([*sigma, halo, fraction, rho], dtype=torch.float64)
    actual = _rotated_pixel_mass(torch.from_numpy(points), shape).numpy()
    expected = (1 - fraction) * _independent_core_integral(points, sigma, rho)
    expected += fraction * crowded._gaussian(points, halo)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-13)


def test_zero_correlation_uses_exact_axis_aligned_torchsky_and_can_fit_rotation():
    points = np.array([[0.4, -0.8], [-1.0, -1.4], [0.0, 0.0]])
    shape = np.array([0.82, 0.97, 2.0, 0.2, 0.0])
    axis_response = crowded._torchsky_response(shape[:-1])
    np.testing.assert_array_equal(_exact_response(shape)(points), axis_response(points))
    shape_tensor = torch.tensor(shape, requires_grad=True)
    offsets = torch.from_numpy(points)
    assert torch.autograd.gradcheck(_rotated_pixel_mass, (offsets, shape_tensor))
    gradient = torch.autograd.grad(
        _rotated_pixel_mass(offsets, shape_tensor)[0], shape_tensor
    )[0]
    assert gradient[-1] < 0


def test_frozen_calibration_uses_original_training_pixels_and_flux_convention():
    artifact = json.loads(ROTATED_CALIBRATION_PATH.read_text())
    assert artifact["calibration_code_sha256"] == sha256(
        Path(__file__).resolve().parents[1] / "benchmarks/_psf_blind_rotated.py"
    )
    assert artifact["training"]["parent_input_sha256"] == sha256(
        PARENT_CALIBRATION / "input.json"
    )
    assert artifact["training"]["dither_indices"] == [0, 1, 2, 3]
    assert artifact["training"]["training_pixel_stack"]["shape"] == [12, 4, 21, 21]
    assert set(artifact["training"]["training_pixel_arrays"]) == {
        f"calibration-{index:02}" for index in range(12)
    }
    assert artifact["fit"]["status"] > 0
    profile = rotated_profile()
    stored = artifact["psf"]
    shape = _shape(stored)
    assert np.linalg.det(stored["core_covariance_xy_px2"]) > 0
    axis = np.arange(-24, 25)
    offsets = np.stack(np.meshgrid(axis - 0.17, axis + 0.39), axis=-1)
    values = profile(offsets)
    assert values.min() >= -1e-14
    assert values.sum() == pytest.approx(1, abs=2e-9)
    rng = np.random.default_rng(57031)
    core_points = rng.uniform(-3, 3, size=(500, 2))
    np.testing.assert_allclose(
        profile(core_points), _exact_response(shape)(core_points), atol=5e-9, rtol=0
    )
    # At 21 px the detector model keeps the physical halo without significant
    # truncation from the interpolation domain.
    wing = np.array([21.1, -2.0])
    assert profile(wing) == pytest.approx(_exact_response(shape)(wing), rel=1e-6, abs=0)
