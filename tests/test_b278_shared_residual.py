"""Native tangent-coordinate covariance contracts for the B278 repeats."""

import json
from math import exp, log, pi

import numpy as np
import pytest

from benchmarks._b278_shared_residual import fit_shared_covariance, shared_covariance


_MODEL = {
    "common_variance": 1.4,
    "common_length_arcsec": 3.0,
    "camera_scale": [1.0, 0.8],
    "camera_variance": [0.22, 0.4],
    "camera_length_arcsec": [1.5, 1.0],
    "exposure_variance": [0.05, 0.1, 0.2, 0.15],
}


def test_covariance_matches_scalar_kernel_and_native_observation_identity():
    xy = np.array([[2, 0], [2, 0], [0, 0], [2, 0], [2, 2]], dtype=float)
    camera = np.array([0, 0, 0, 1, 1])
    exposure = np.array([0, 1, 0, 2, 3])
    expected = np.zeros((len(xy), len(xy)))
    for i, (a, c, e) in enumerate(zip(xy, camera, exposure, strict=True)):
        for j, (b, d, f) in enumerate(zip(xy, camera, exposure, strict=True)):
            lag_sq = (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2
            expected[i, j] = (
                _MODEL["common_variance"]
                * _MODEL["camera_scale"][c]
                * _MODEL["camera_scale"][d]
                * exp(-0.5 * lag_sq / _MODEL["common_length_arcsec"] ** 2)
            )
            if c == d:
                expected[i, j] += _MODEL["camera_variance"][c] * exp(
                    -0.5 * lag_sq / _MODEL["camera_length_arcsec"][c] ** 2
                )
            if c == d and e == f and np.array_equal(a, b):
                expected[i, j] += _MODEL["exposure_variance"][e]

    covariance = shared_covariance(
        xy, camera, exposure, xy, camera, exposure, _MODEL, diagonal_noise=True
    )
    np.testing.assert_allclose(covariance, expected)
    np.linalg.cholesky(covariance)
    cross = shared_covariance(
        xy[[0, 2, 4]],
        camera[[0, 2, 4]],
        exposure[[0, 2, 4]],
        xy[[2, 1, 0, 3]],
        camera[[2, 1, 0, 3]],
        exposure[[2, 1, 0, 3]],
        _MODEL,
        diagonal_noise=True,
    )
    np.testing.assert_allclose(cross, expected[np.ix_([0, 2, 4], [2, 1, 0, 3])])
    latent = shared_covariance(xy, camera, exposure, xy, camera, exposure, _MODEL)
    np.testing.assert_allclose(
        covariance - latent, np.diag(np.asarray(_MODEL["exposure_variance"])[exposure])
    )
    assert np.linalg.eigvalsh(latent).min() >= -1e-12


def test_fit_beats_diagonal_and_refitted_camera_only_on_simulated_repeats():
    grid = np.stack(np.meshgrid(np.arange(7), np.arange(5)), axis=-1).reshape(-1, 2)
    xy = np.concatenate([grid + [step * 0.17, step * 0.11] for step in range(4)])
    exposure = np.repeat(np.arange(4), len(grid))
    camera = exposure // 2
    truth = shared_covariance(
        xy, camera, exposure, xy, camera, exposure, _MODEL, diagonal_noise=True
    )
    draw = np.linalg.cholesky(truth) @ np.random.default_rng(278).standard_normal(
        len(xy)
    )
    fit = fit_shared_covariance(xy, camera, exposure, draw)
    control = fit_shared_covariance(xy, camera, exposure, draw, include_common=False)
    assert json.loads(json.dumps(fit, allow_nan=False)) == fit

    covariance = shared_covariance(
        xy, camera, exposure, xy, camera, exposure, fit, diagonal_noise=True
    )
    sign, logdet = np.linalg.slogdet(covariance)
    assert sign == 1
    direct_nll = (
        draw @ np.linalg.solve(covariance, draw) + logdet + len(draw) * log(2 * pi)
    ) / 2
    metrics = fit["fit_metrics"]
    assert metrics["negative_log_likelihood"] == pytest.approx(direct_nll)
    assert direct_nll < metrics["independent_exposure_negative_log_likelihood"] - 20
    assert direct_nll < control["fit_metrics"]["negative_log_likelihood"] - 3
    assert metrics["rows_by_exposure"] == [len(grid)] * 4
    assert control["common_variance"] == 0.0
    assert fit["camera_scale"][0] == 1.0


def test_fit_rejects_missing_or_duplicated_native_support():
    xy = [[0, 0], [1, 0], [0, 0], [0, 1]]
    with pytest.raises(ValueError, match="two exposures"):
        fit_shared_covariance(xy, [0, 0, 0, 1], [0, 1, 2, 3], [1, 0, 1, 0])
    with pytest.raises(ValueError, match="distinct native observations"):
        fit_shared_covariance(
            [*xy, xy[0]], [0, 0, 1, 1, 0], [0, 1, 2, 3, 0], [1, 0, 1, 0, 1]
        )
    with pytest.raises(ValueError, match="second moment"):
        fit_shared_covariance(xy, [0, 0, 1, 1], [0, 1, 2, 3], [0, 0, 0, 0])
