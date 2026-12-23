"""Independent Gaussian-integral and pixel-split checks for wide training."""

import numpy as np
import torch
from scipy.special import ndtr
from torchsky.map.operators.epsf import GaussianPixelResponse

from benchmarks import bench_psf_crowded_wide_aperture as wide


def test_wide_training_recovers_an_off_stamp_neighbour_and_keeps_held_core_blind():
    grid, plane = wide.grid_and_plane(15)
    positions = grid.new_tensor([[0.13, -0.26], [1.66, 0.33], [8.5, 0.11]])
    dither = grid.new_tensor([[0.44, -0.18], [-0.31, 0.23], [0.27, 0.22]])
    flux = grid.new_tensor([1000.0, 270.0, 7400.0])
    sigma = grid.new_tensor([1.3, 0.9])
    response = GaussianPixelResponse(sigma)

    def image(pixel_grid, xyz, sky):
        delta = -np.abs((pixel_grid[None] - xyz[:, None, None]).numpy())
        width = sigma.numpy()
        native = (ndtr((delta + 0.5) / width) - ndtr((delta - 0.5) / width)).prod(-1)
        return (
            torch.from_numpy(np.einsum("s,shw->hw", flux.numpy(), native)).flatten()
            + sky
        )

    sources = positions[None] + dither[:, None]
    training = torch.stack([wide.design(response, grid, xy) for xy in sources[:2]])
    images = torch.stack(
        [
            image(grid, xy, plane @ coeff)
            for xy, coeff in zip(
                sources[:2],
                grid.new_tensor([[15.0, 0.51, 0.88], [23.0, -0.1, 0.22]]),
                strict=True,
            )
        ]
    )
    weight = torch.ones_like(images)
    weight[:, 480] = 0
    held_grid = wide.narrow.wir.GRID
    held = image(
        held_grid, sources[2], wide.narrow.PLANE @ grid.new_tensor([8.0, -0.27, 0.13])
    )
    held_weight = torch.ones_like(held)
    target = wide.design(response, held_grid, sources[2])
    result = wide.fit_wide(training, images, weight, plane, target, held, held_weight)
    incomplete = wide.fit_wide(
        training[:, :, :2], images, weight, plane, target[:, :2], held, held_weight
    )
    assert result["rms_sigma"] < 1e-10
    assert abs(result["primary_flux"] - flux[0].item()) < 1e-9
    assert result["nonpositive_flux"] == 0
    assert incomplete["rms_sigma"] > 2
    changed = held.clone()
    changed[wide.narrow.CORE] += 13
    independent = wide.fit_wide(
        training, images, weight, plane, target, changed, held_weight
    )
    assert independent["primary_flux"] == result["primary_flux"]
    assert abs(independent["rms_sigma"] - 13) < 1e-10
