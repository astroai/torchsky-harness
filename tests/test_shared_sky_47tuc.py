"""Check the native real-data comparison without requiring the archive inputs."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from astropy.wcs import WCS
from torchsky.map.operators.epsf import SplinePixelResponse

from benchmarks.bench_shared_sky_47tuc import (
    Calibration,
    WeightedPixels,
    exact_matrix,
    patch_pixels,
    pixel_scores,
    project,
    summarize,
)
from benchmarks.bench_shared_sky_representations import tensor


def test_bounded_matrix_matches_direct_exact_response_and_preserves_flux():
    mass = tensor([[0.01, 0.03, 0.05], [0.09, 0.45, 0.25], [0.01, 0.01, 0.1]])
    psf = SplinePixelResponse(mass, oversampling=2, center_on_mass=True)
    axis = torch.arange(-5, 6, dtype=mass.dtype)
    pixels = torch.cartesian_prod(axis, axis)
    sources = tensor([[0.71, -0.25], [-0.19, 0.44], [1.13, 0.93]])
    response = exact_matrix(psf, pixels, sources, 0.32)
    unpruned = 0.32 * psf(pixels[:, None, :] - sources)
    torch.testing.assert_close(response, unpruned, atol=2e-16, rtol=0)
    torch.testing.assert_close(response.sum(0), 0.32 * torch.ones_like(sources[:, 0]))
    assert (response[pixels[:, 0] >= 2].sum(0) < response.sum(0)).all()


def test_native_patch_keeps_original_pixels_with_registration_and_mask():
    ref = WCS(naxis=2)
    ref.wcs.crpix = [20, 17]
    ref.wcs.crval = [6.0, -71.0]
    ref.wcs.cdelt = [-0.00002, 0.00002]
    ref.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    other = ref.deepcopy()
    other.wcs.crpix += [2, -1]
    y, x = np.indices((40, 40))
    image = 10 * y + x
    weight = np.ones_like(image, dtype=float) / 4
    weight[18, 22] = 0.0
    frame = SimpleNamespace(wcs=other, image=image, weight=weight)
    center = np.array([20.2, 19.2])
    calibration = Calibration(np.array([0.25, 0.3]), 1.0, 0.0)
    patch = patch_pixels(
        SimpleNamespace(wcs=ref), frame, calibration, center, half_side=1.2
    )

    np.testing.assert_allclose(
        project(ref, other, center[None, :]), [[22.2, 18.2]], atol=1e-7
    )
    assert patch.attempted == 4
    assert patch.live == 3
    np.testing.assert_array_equal(patch.xy, [[22, 19], [23, 18], [23, 19]])
    torch.testing.assert_close(patch.counts, tensor([212, 203, 213]))
    torch.testing.assert_close(patch.sigma, tensor([2.0, 2.0, 2.0]))
    identity = patch_pixels(
        frame,
        frame,
        Calibration(np.zeros(2), 1.0, 0.0),
        np.array([20, 20]),
        half_side=8,
    )
    assert identity.attempted == 17**2
    assert identity.live == 17**2 - 1


def test_heteroskedastic_profile_agrees_with_full_augmented_solution():
    operators = [tensor([[0.3, 0.6], [0.8, 0.9]]), tensor([[0.5, 0.7]])]
    observations = [tensor([1.1, 1.4]), tensor([0.5])]
    noise = [tensor([2.0, 0.2]), tensor([0.5])]
    blanks = [0.1, 0.2]
    prior = tensor([0.2, 0.6])
    density = tensor([0.4, 0.7])
    pixels = WeightedPixels(operators, observations, noise, blanks, prior)

    residual = np.hstack(
        [
            ((image - blank - matrix @ density) / err).numpy()
            for image, blank, matrix, err in zip(
                observations, blanks, operators, noise, strict=True
            )
        ]
        + [np.zeros(2)]
    )
    design = np.array(
        [[1 / 2, 0], [1 / 0.2, 0], [0, 1 / 0.5], [1 / 0.2, 0], [0, 1 / 0.6]]
    )
    coeff, *_ = np.linalg.lstsq(design, residual, rcond=None)
    torch.testing.assert_close(pixels.residual(density)[1], tensor(coeff))
    assert float(pixels.objective(density)) == pytest.approx(
        np.sum((residual - design @ coeff) ** 2)
    )


def test_summary_pools_pixels_and_bootstraps_paired_patches():
    def patch(n, gaussian_rmse, neural_rmse):
        observed = tensor(np.ones(n))
        sigma = tensor(np.ones(n))
        return {
            "status": "scored",
            "arms": {
                arm: {"held": {"2": pixel_scores(observed, 1 - rms, sigma)}}
                for arm, rms in (
                    ("background_proxy", 1.0),
                    ("gaussian", gaussian_rmse),
                    ("neural", neural_rmse),
                )
            },
        }

    scored = summarize(
        [
            patch(2, 2.0, 1.0),
            patch(6, 1.0, 1.0),
            {"status": "insufficient_live_pixels"},
        ],
        [2],
        seed=332,
        replications=200,
    )
    paired = scored["joint"]
    assert scored["patches_scored"] == 2
    assert paired["pixels_per_arm"] == 8
    assert paired["rms_over_err"]["gaussian"] == pytest.approx(np.sqrt(14 / 8))
    assert paired["rms_over_err"]["neural"] == pytest.approx(1.0)
    assert paired["neural_vs_gaussian_patch_bootstrap_95_percent"] == pytest.approx(
        [-50, 0]
    )
