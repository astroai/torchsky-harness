"""Independent rendering and stellar-fit checks for the M92 crossover."""

import numpy as np
import torch
from scipy.special import erf
from torch.nn.functional import grid_sample
from torchsky.map.operators.epsf import GaussianPixelResponse

from benchmarks import bench_psf_renderer_cross as crossed

DTYPE = torch.float64
SETTINGS = {"steps": 12, "shift_limit": 1, "position_tolerance": 0.0001}


def test_bicubic_crossover_matches_grid_sample_including_guard_pixels():
    rng = torch.Generator().manual_seed(52)
    shift = torch.tensor([[0, 0], [0.24, -0.31], [-0.93, 0.73]], dtype=DTYPE)
    for size in (15, 19):
        kernel = torch.rand((size, size), generator=rng, dtype=DTYPE)
        grid = (crossed.wir.GRID[None] - shift[:, None, None]) / (size // 2)
        expected = grid_sample(
            kernel[None, None].expand(len(shift), 1, -1, -1),
            grid,
            mode="bicubic",
            align_corners=True,
        )[:, 0]
        actual = crossed.bicubic_lattice(kernel, shift)
        torch.testing.assert_close(actual, expected, atol=1e-13, rtol=1e-13)

        direction = torch.tensor([[0.2, -0.4]] * len(shift), dtype=DTYPE)

        def sample(position, kernel=kernel):
            return crossed.bicubic_lattice(kernel, position)

        _, derivative = torch.func.jvp(sample, (shift,), (direction,))
        step = 1e-6
        finite = (
            sample(shift + step * direction) - sample(shift - step * direction)
        ) / (2 * step)
        torch.testing.assert_close(derivative, finite, atol=1e-6, rtol=1e-6)


def test_iterative_masked_star_recovery_with_independent_integral():
    grid = crossed.wir.GRID
    sigma = torch.tensor([0.65, 0.87], dtype=DTYPE)
    gaussian = GaussianPixelResponse(sigma)
    truth = torch.tensor([[0.67, -0.39], [-0.57, 0.12], [0.31, 0.52]], dtype=DTYPE)
    flux = torch.tensor([180.0, 200.0, -120.0], dtype=DTYPE)
    residual_plane = 0.91 + grid[..., 0] * 0.06 - grid[..., 1] * 0.03

    def response(pos):
        return gaussian(grid[None] - pos[:, None, None]).flatten(1)

    offset = (grid[None] - truth[:, None, None]).numpy()
    scale = np.sqrt(2) * sigma.numpy()
    fractions = 0.5 * (erf((offset + 0.5) / scale) - erf((offset - 0.5) / scale))
    images = (
        flux[:, None, None] * torch.from_numpy(fractions.prod(axis=-1)) + residual_plane
    )
    mask = torch.ones_like(images)
    mask[:, 7, 7] = 0
    mask[0, 7, 8] = 0
    images[mask == 0] = 1e9
    start = torch.zeros_like(truth)
    result, status = crossed.iterate(
        response, images.flatten(1), mask.flatten(1), start, SETTINGS
    )
    assert status.tolist() == [0, 0, 2]
    torch.testing.assert_close(result[:2, 0], flux[:2], atol=0.01, rtol=0)
    torch.testing.assert_close(result[:2, 1:3], truth[:2], atol=0.0001, rtol=0)
    assert result[2, 0] < 0


def test_compared_renderers_agree_on_lattice_where_the_template_is_fixed():
    sigma = torch.tensor([0.81, 0.73], dtype=DTYPE)
    gaussian = GaussianPixelResponse(sigma)
    axis = torch.arange(-9, 10, dtype=DTYPE)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    sampled = gaussian(torch.stack((x, y), dim=-1))
    model = crossed.Renderers(gaussian, sampled, sampled[2:-2, 2:-2])
    centered = torch.zeros((2, 2), dtype=DTYPE)
    for theta in (torch.zeros(5, dtype=DTYPE), torch.arange(5, dtype=DTYPE) * 0.04):
        actual = model.response("sampled", centered, theta)
        expected = model.response("integrated", centered, theta)
        torch.testing.assert_close(actual, expected)
        phase = torch.tensor([[0.17, -0.36], [-0.21, 0.34]], dtype=DTYPE)
        plain = model.pixels("integrated", phase).flatten(1)
        delta = model.response("integrated", phase, theta) - plain
        torch.testing.assert_close(
            delta @ crossed.cross.PLANE,
            phase.new_zeros((len(phase), 3)),
            atol=1e-14,
            rtol=0,
        )
