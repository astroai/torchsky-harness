"""The judgement of ``bench_measured_psf`` on stars whose blur is known."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import erf

from benchmarks import bench_measured_psf as bench

pytest.importorskip("galsim")
SIDE, LEVEL = 400, 50.0


def gaussian(at: np.ndarray, corner: np.ndarray, side: int, sigma: float) -> np.ndarray:
    """Gaussians integrated over the pixels, ``(N, side, side)``."""
    edges = corner[:, None] + np.arange(side + 1)[None, :, None] - 0.5
    parts = np.diff(erf((edges - at[:, None]) / (sigma * 2**0.5)), axis=1) / 2
    return np.einsum("ny,nx->nyx", parts[..., 1], parts[..., 0])


def drawer(xy: np.ndarray, sigma: float) -> bench.Draw:
    corner, side = np.rint(xy).astype(int) - bench.JUDGED, 2 * bench.JUDGED + 1
    return lambda at: gaussian(at, corner, side, sigma)


@pytest.fixture
def stars() -> tuple[bench.Detector, np.ndarray]:
    rng = np.random.default_rng(3)
    grid = np.arange(30, SIDE - 30, 40)
    xy = np.stack(np.meshgrid(grid, grid), -1).reshape(-1, 2)
    xy = xy + rng.uniform(-0.5, 0.5, xy.shape)
    light = np.full((SIDE, SIDE), LEVEL)
    for at in xy:
        light += 2e5 * gaussian(at[None], np.zeros((1, 2)), SIDE, 2.0)[0]
    data = rng.poisson(light) - LEVEL
    good = np.ones_like(data, dtype=bool)
    return bench.Detector("test", data, np.full_like(data, LEVEL), good), xy


def test_true_blur_has_no_error(stars) -> None:
    d, xy = stars
    out = bench.judge(d, xy + 0.3, drawer(xy + 0.3, 2.0))
    assert abs(out["error"].mean()) < 2e-5  # four times what the noise allows
    assert abs(out["x"] - xy[:, 0]).max() < 0.05
    assert abs(out["size"].mean()) < 0.002


def test_error_is_that_of_the_blur(stars) -> None:
    d, xy = stars
    out = bench.judge(d, xy, drawer(xy, 2.1))
    # what a free flux and a free level leave
    true, wrong = (drawer(xy, sigma)(xy).reshape(len(xy), -1) for sigma in (2.0, 2.1))
    expected = []
    for t, w in zip(true, wrong, strict=True):
        found, left, *_ = np.linalg.lstsq(np.stack([w, np.ones_like(w)], 1), t)
        expected.append(left[0] / (found[0] ** 2 * (w**2).sum()))
    assert np.mean(out["error"]) == pytest.approx(np.mean(expected), rel=0.05)
    assert out["size"].mean() == pytest.approx(2.0 / 2.1 - 1, abs=0.01)


def test_stars_with_common_pixels_share_a_fold() -> None:
    xy = np.random.default_rng(0).uniform(0, 900, (150, 2))
    fold = bench.split(xy, 5)
    near = abs(xy[:, None] - xy).max(-1) < bench.SIZE
    assert (fold[:, None] == fold)[near].all()
    assert len(set(fold)) == 5
