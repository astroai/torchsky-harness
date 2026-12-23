"""Numerical and fit checks for the shared-sky comparison."""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from scipy.special import ndtr

from benchmarks.bench_shared_sky_representations import (
    BACKGROUND_STD,
    CAMERAS,
    CENTER_LIMIT,
    NOISE_STD,
    AtomBank,
    NeuralSky,
    Observation,
    ProfiledPixels,
    Visit,
    fit_atoms,
    fit_neural,
    grid,
    native_matrix,
    oracle_native,
    tensor,
    unit_atoms,
)


@pytest.mark.parametrize("camera", ["A", "B"])
def test_native_response_matches_continuous_circular_gaussian(camera):
    visit = Visit(camera, 31.0, (0.23, -0.41), False, 17)
    xy, area = grid(44)
    center = tensor([[0.38, -0.91]])
    width = 0.29
    flux = 132.0
    density = flux * unit_atoms(xy, center, tensor([[width, width]])).squeeze(1)
    measured = native_matrix(visit, xy, area) @ density
    independent = oracle_native(visit, xy.numpy(), (area * density).numpy())

    # Rotation leaves the source covariance isotropic. Gaussian convolution
    # adds variances in detector coordinates, then detector boxes integrate.
    scale, throughput, core, wing, wing_fraction, side = CAMERAS[camera]
    theta = math.radians(31.0)
    u = (0.38 * math.cos(theta) + 0.91 * math.sin(theta)) / scale + 0.23
    v = (0.38 * math.sin(theta) - 0.91 * math.cos(theta)) / scale - 0.41
    axis = np.arange(side) - (side - 1) / 2
    x = np.repeat(axis, side) - u
    y = np.tile(axis, side) - v

    def cdf_difference(offset, sigma):
        total_sigma = math.hypot(sigma, width / scale)
        return ndtr((offset + 0.5) / total_sigma) - ndtr((offset - 0.5) / total_sigma)

    expected = np.zeros_like(x)
    for fraction, (sx, sy) in ((1 - wing_fraction, core), (wing_fraction, wing)):
        expected += fraction * cdf_difference(x, sx) * cdf_difference(y, sy)
    expected *= throughput * flux
    mask = np.random.default_rng(17).random(side**2) >= 0.07
    torch.testing.assert_close(measured, tensor(expected[mask]), rtol=0.0, atol=1e-10)
    torch.testing.assert_close(measured, independent, rtol=0.0, atol=1e-12)


def test_background_uses_only_training_and_matches_augmented_least_squares():
    visit = Visit("A", 0, (0.0, 0.0), False, 1)
    operator = tensor([[0.2, 0.4], [0.5, 0.0], [0.1, 0.9]])
    density = tensor([6.0, 1.4])
    prediction = operator @ density
    first = Observation(visit, operator, prediction, tensor([4.0, 3.2, 9.5]), 1.0)
    second = replace(first, counts=tensor([1.0, 2.0, 3.0]), blank=3.0)
    held = replace(
        first,
        visit=replace(first.visit, held=True),
        operator=torch.full_like(operator, torch.nan),
        counts=torch.full_like(prediction, torch.nan),
    )
    pixels = ProfiledPixels([first, held, second])

    b = np.concatenate(
        [(o.counts - o.blank - prediction).numpy() / NOISE_STD for o in (first, second)]
        + [np.zeros(2)]
    )
    design = np.vstack(
        (np.kron(np.eye(2), np.ones((3, 1))) / NOISE_STD, np.eye(2) / BACKGROUND_STD)
    )
    expected, *_ = np.linalg.lstsq(design, b, rcond=None)
    _, pedestal = pixels.residual(density)
    torch.testing.assert_close(pedestal, tensor(expected))
    assert float(pixels.objective(density)) == pytest.approx(
        np.linalg.norm(b - design @ expected) ** 2
    )


def test_birth_gain_matches_one_amplitude_profile_and_refines_off_grid():
    xy, area = grid(33)
    truth_center = tensor([[-0.71, 0.36]])
    widths = tensor([[0.24, 0.27]])
    density = 167 * unit_atoms(xy, truth_center, widths).squeeze(1)
    visits = [
        Visit("A", 5.0, (0.11, 0.0), False, 4),
        Visit("B", -20.0, (0.0, 0.19), False, 5),
    ]
    observations = []
    for visit in visits:
        operator = native_matrix(visit, xy, area)
        sky = oracle_native(visit, xy.numpy(), (area * density).numpy())
        observations.append(Observation(visit, operator, sky, sky + 4.5, 4.5))
    pixels = ProfiledPixels(observations)
    bank = AtomBank.build(xy, pixels, side=9)
    empty = torch.zeros_like(density)
    index, amplitude, gain = bank.propose(pixels.residual(empty)[0])
    atom = unit_atoms(
        xy, bank.centers[index : index + 1], bank.widths[index : index + 1]
    ).squeeze(1)
    actual_gain = pixels.objective(empty) - pixels.objective(amplitude * atom)
    torch.testing.assert_close(gain, actual_gain)

    fit = fit_atoms(xy, pixels, bank, cap=1, steps=90)
    assert len(fit.details["births"]) == 1
    assert fit.train_chi2 < 0.002
    optimized_center = CENTER_LIMIT * fit.field.raw[0, :2].detach().tanh()
    torch.testing.assert_close(optimized_center, truth_center[0], rtol=0, atol=0.002)


def test_neural_fit_lowers_same_likelihood_with_positive_incident_density():
    xy, area = grid(17)
    visit = Visit("A", 5.0, (0.11, 0.0), False, 4)
    operator = native_matrix(visit, xy, area)
    truth_density = 14 * torch.exp(-0.5 * xy.square().sum(dim=1))
    sky_counts = operator @ truth_density
    pixels = ProfiledPixels(
        [Observation(visit, operator, sky_counts, sky_counts + 4.5, 4.5)]
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(32)
        initial = NeuralSky(width=12)
    starting_chi2 = pixels.objective(initial(xy)).item()
    fit = fit_neural(xy, pixels, seed=32, width=12, adam_steps=30, refine_steps=25)
    assert 0 < fit.train_chi2 < 0.04 * starting_chi2
    assert (fit.evaluate(xy) > 0).all()
