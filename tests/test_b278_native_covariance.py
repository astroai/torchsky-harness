"""Native-pixel covariance contracts for the B278 experiment."""

import json

import numpy as np
import pytest

from benchmarks._b278_native_covariance import covariance_matrix, estimate_background


def test_lag_grid_matches_direct_products_with_missing_pixels():
    rng = np.random.default_rng(120)
    y, x = np.indices((21, 29))
    image = 40 + 0.2 * x - 0.3 * y + rng.normal(size=x.shape)
    live = (x + 2 * y) % 9 != 0
    blank = (x + y) % 7 != 0
    image[live & ~blank] = 1e4
    image[3, 7] = np.nan
    report, residual = estimate_background(image, live, blank, max_lag=3)
    finite_live = live & np.isfinite(image)
    support = finite_live & blank
    np.testing.assert_array_equal(np.isfinite(residual), finite_live)
    assert report["blank_pixels"] == int(support.sum())
    assert report["live_pixels"] == int(finite_live.sum())
    assert np.min(residual[finite_live & ~blank]) > 9000
    assert report["variance"] == pytest.approx(np.mean(residual[support] ** 2))
    assert json.loads(json.dumps(report, allow_nan=False)) == report

    for dy in range(-3, 4):
        for dx in range(-3, 4):
            products = [
                residual[row, col] * residual[row + dy, col + dx]
                for row, col in zip(*np.nonzero(support), strict=True)
                if 0 <= row + dy < image.shape[0]
                and 0 <= col + dx < image.shape[1]
                and support[row + dy, col + dx]
            ]
            assert report["pair_counts"][3 + dy][3 + dx] == len(products)
            assert report["covariance"][3 + dy][3 + dx] == pytest.approx(
                np.mean(products)
            )


def test_robust_plane_limits_influence_of_unmasked_outlier():
    y, x = np.indices((19, 23))
    image = 70 + 0.33 * x - 0.76 * y
    image[0, 0] += 1e5
    mask = np.ones_like(image, dtype=bool)

    report, residual = estimate_background(image, mask, mask)
    plane = report["plane"]
    origin_x, origin_y = plane["origin_xy"]
    assert plane["intercept"] == pytest.approx(70 + 0.33 * origin_x - 0.76 * origin_y)
    assert plane["x_slope"] == pytest.approx(0.33)
    assert plane["y_slope"] == pytest.approx(-0.76)
    assert residual[0, 0] == pytest.approx(1e5)
    assert report["residual_mad_sigma"] < 1e-8


def test_local_covariance_applies_separable_taper_with_native_xy_order():
    report = {
        "max_lag": 1,
        "variance": 5.0,
        "covariance": [[1.2, 0.6, -0.4], [1.8, 5.0, 1.8], [-0.4, 0.6, 1.2]],
    }
    xy = [[20, 20], [21, 20], [20, 21], [21, 21], [22, 22], [24, 20]]
    matrix, diagnostics = covariance_matrix(xy, report)
    np.testing.assert_allclose(matrix[0], [5.0, 0.9, 0.3, 0.3, 0.0, 0.0])
    assert matrix[1, 2] == pytest.approx(-0.1)
    assert diagnostics["shrinkage_to_diagonal"] == 0.0
    np.linalg.cholesky(matrix)


def test_local_covariance_records_minimal_shrink_and_preserves_variance():
    report = {
        "max_lag": 1,
        "variance": 2.0,
        "covariance": [[0.0, 0.0, 0.0], [3.0, 2.0, 3.0], [0.0, 0.0, 0.0]],
    }
    matrix, diagnostics = covariance_matrix([[0, 0], [1, 0], [2, 0]], report)
    np.testing.assert_array_equal(np.diag(matrix), 2.0)
    np.testing.assert_array_equal(matrix, matrix.T)
    np.linalg.cholesky(matrix)
    eigenvalues = np.linalg.eigvalsh(matrix / 2.0)
    assert diagnostics["min_correlation_eigenvalue_before_shrink"] < 0
    assert 0 < diagnostics["shrinkage_to_diagonal"] < 1
    assert diagnostics["min_correlation_eigenvalue_after_shrink"] == pytest.approx(
        eigenvalues[0]
    )
    assert eigenvalues[0] / eigenvalues[-1] == pytest.approx(
        diagnostics["minimum_reciprocal_condition"], rel=1e-6
    )
    assert matrix[0, 2] == 0.0


def test_unusable_background_support_fails_closed():
    image = np.arange(64.0).reshape(8, 8) ** 2
    live = np.ones_like(image, dtype=bool)
    with pytest.raises(ValueError, match="positive"):
        estimate_background(np.ones_like(image), live, live)
    with pytest.raises(ValueError, match="constrain"):
        estimate_background(image, live, np.eye(8, dtype=bool))
    blank = live.copy()
    blank[1::2] = False
    with pytest.raises(ValueError, match="insufficient blank-pixel pairs"):
        estimate_background(image, live, blank)


def test_zero_lag_is_diagonal_and_duplicate_pixels_are_rejected():
    image = np.arange(49.0).reshape(7, 7) ** 2
    mask = np.ones_like(image, dtype=bool)
    report, _ = estimate_background(image, mask, mask, max_lag=0)
    matrix, _ = covariance_matrix([[0, 0], [1, 0]], report)
    np.testing.assert_array_equal(matrix, np.eye(2) * report["variance"])
    with pytest.raises(ValueError, match="distinct pixels"):
        covariance_matrix([[0, 0], [0, 0]], report)
