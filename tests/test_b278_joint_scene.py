"""Analytic contracts for the bounded B278 shared-sky GLS kernel."""

import numpy as np
import pytest

from benchmarks._b278_joint_scene import conditional_prediction, fit_shared_scene


def test_identity_scene_enforces_nonnegative_sky():
    fit = fit_shared_scene(np.eye(3), None, [3, -2, 1], np.eye(3))

    np.testing.assert_array_equal(fit.sky, [3, 0, 1])
    np.testing.assert_array_equal(fit.mean, [3, 0, 1])
    np.testing.assert_array_equal(fit.residual, [0, -2, 0])
    assert fit.nuisance.size == 0
    assert fit.objective == 4.0
    assert fit.status == "optimal"


def test_two_exposures_share_sky_and_fit_independent_backgrounds():
    # Two different responses with the second exposure's gain included.
    scene = np.array([[0], [1], [2], [4], [0], [2]], dtype=float)
    nuisance = np.repeat(np.eye(2), 3, axis=0)
    design = np.column_stack((scene, nuisance))
    covariance = np.diag([1, 4, 1, 9, 4, 1]) + 0.25
    # Choose noise orthogonal to all design columns in the GLS metric.
    precision_weighted_noise = np.array([1, -2, 1, -2, -2, 4], dtype=float)
    noise = covariance @ precision_weighted_noise
    mean = design @ [5, -1, 3]

    fit = fit_shared_scene(scene, nuisance, mean + noise, covariance)

    np.testing.assert_allclose(fit.sky, [5])
    np.testing.assert_allclose(fit.nuisance, [-1, 3])
    np.testing.assert_allclose(fit.mean, mean)
    np.testing.assert_allclose(fit.residual, noise)
    assert fit.objective == pytest.approx(noise @ precision_weighted_noise)


def test_conditional_prediction_with_correlated_training_and_held_out_pixels():
    cov_tt = [[2, 1], [1, 2]]
    cov_ht = [[1, 0], [0, 1]]
    cov_hh = [[2, 0.5], [0.5, 2]]

    correction, covariance = conditional_prediction([2, 1], cov_tt, cov_ht, cov_hh)

    np.testing.assert_allclose(correction, [1, 0], atol=1e-14)
    np.testing.assert_allclose(covariance, [[4 / 3, 5 / 6], [5 / 6, 4 / 3]])


@pytest.mark.parametrize("train_size", [0, 2])
def test_conditional_prediction_with_no_cross_covariance(train_size):
    correction, covariance = conditional_prediction(
        np.zeros(train_size), np.eye(train_size), np.zeros((2, train_size)), np.eye(2)
    )

    np.testing.assert_array_equal(correction, [0, 0])
    np.testing.assert_array_equal(covariance, np.eye(2))


def test_invalid_covariance_and_nuisance_fail_closed():
    with pytest.raises(ValueError, match="symmetric"):
        fit_shared_scene(np.eye(2), None, [0, 0], [[1, 2], [0, 1]])
    with pytest.raises(ValueError, match="positive definite"):
        fit_shared_scene(np.eye(2), None, [0, 0], [[1, 2], [2, 1]])
    with pytest.raises(ValueError, match="linearly independent"):
        fit_shared_scene(np.eye(2), [[1, 1], [1, 1]], [0, 0], np.eye(2))
    with pytest.raises(ValueError, match="finite"):
        fit_shared_scene(np.eye(2), None, [0, np.nan], np.eye(2))
    with pytest.raises(ValueError, match="conditional covariance.*positive definite"):
        conditional_prediction([0], [[1]], [[2]], [[1]])
