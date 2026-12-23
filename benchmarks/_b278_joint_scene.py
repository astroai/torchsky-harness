"""Dense shared-sky GLS for bounded B278 native-pixel patches."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.linalg import cholesky, lstsq, solve_triangular
from scipy.optimize import lsq_linear


@dataclass(frozen=True)
class SharedSceneFit:
    sky: np.ndarray
    nuisance: np.ndarray
    mean: np.ndarray
    residual: np.ndarray
    status: str
    elapsed_seconds: float
    objective: float


def _finite_array(array, name, ndim):
    array = np.asarray(array)
    if np.iscomplexobj(array):
        raise ValueError(f"{name} must be real")
    array = np.asarray(array, dtype=np.float64)
    if array.ndim != ndim or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite {ndim}-dimensional array")
    return array


def _symmetric_covariance(array, name, size):
    array = _finite_array(array, name, 2)
    if array.shape != (size, size) or not np.array_equal(array, array.T):
        raise ValueError(f"{name} must be symmetric with shape ({size}, {size})")
    return array


def _cholesky(array, name):
    try:
        return cholesky(array, lower=True)
    except np.linalg.LinAlgError as error:
        raise ValueError(f"{name} must be positive definite") from error


def fit_shared_scene(scene, nuisance, values, covariance):
    """Fit a nonnegative shared sky with unconstrained linear nuisance terms.

    Each row is a live native pixel. ``scene`` is the common sky basis rendered
    into each exposure with its known gain. ``nuisance`` may be ``None`` or a
    matrix of detector-space columns, such as one pedestal per exposure.
    ``objective`` is the squared covariance-whitened residual norm, and
    ``residual`` is in the original data units, with sign ``values - mean``.
    """
    start = perf_counter()
    values = _finite_array(values, "values", 1)
    scene = _finite_array(scene, "scene", 2)
    if scene.shape[0] != values.size or not all(scene.shape):
        raise ValueError(
            "scene must have one row per value and at least one sky column"
        )
    if nuisance is None:
        nuisance = np.empty((values.size, 0))
    nuisance = _finite_array(nuisance, "nuisance", 2)
    if nuisance.shape[0] != values.size:
        raise ValueError("nuisance must have one row per value")
    covariance = _symmetric_covariance(covariance, "covariance", values.size)
    factor = _cholesky(covariance, "covariance")

    sky_size = scene.shape[1]
    whitened = solve_triangular(
        factor, np.column_stack((scene, values, nuisance)), lower=True
    )
    sky_and_values = whitened[:, : sky_size + 1]
    whitened_nuisance = whitened[:, sky_size + 1 :]
    nuisance_projection = np.empty((0, sky_size + 1))
    if whitened_nuisance.shape[1]:
        nuisance_projection, _, rank, _ = lstsq(whitened_nuisance, sky_and_values)
        if rank != whitened_nuisance.shape[1]:
            raise ValueError("nuisance columns must be linearly independent")
        sky_and_values = sky_and_values - whitened_nuisance @ nuisance_projection

    solution = lsq_linear(
        sky_and_values[:, :-1],
        sky_and_values[:, -1],
        bounds=(0, np.inf),
        method="bvls",
    )
    if not solution.success:
        raise RuntimeError(f"shared-sky fit failed: {solution.message}")

    sky = solution.x
    fitted_nuisance = nuisance_projection[:, -1] - nuisance_projection[:, :-1] @ sky
    mean = scene @ sky + nuisance @ fitted_nuisance
    residual = values - mean
    whitened_residual = solve_triangular(factor, residual, lower=True)
    objective = float(whitened_residual @ whitened_residual)
    if not np.isfinite(objective):
        raise RuntimeError("shared-sky fit produced a nonfinite objective")
    return SharedSceneFit(
        sky=sky,
        nuisance=fitted_nuisance,
        mean=mean,
        residual=residual,
        status="optimal",
        elapsed_seconds=perf_counter() - start,
        objective=objective,
    )


def conditional_prediction(residual, cov_tt, cov_ht, cov_hh):
    """Return held-out noise correction and covariance conditional on training.

    ``cov_ht`` has held-out rows and training columns. Add the returned
    correction to the held-out forward model. The training mean and covariance
    parameters are treated as fixed, so the returned covariance describes
    conditional noise and does not propagate uncertainty in the fitted mean.
    """
    residual = _finite_array(residual, "residual", 1)
    cov_ht = _finite_array(cov_ht, "cov_ht", 2)
    holdout_size, train_size = cov_ht.shape
    if train_size != residual.size:
        raise ValueError("cov_ht must have one column per training residual")
    cov_tt = _symmetric_covariance(cov_tt, "cov_tt", train_size)
    cov_hh = _symmetric_covariance(cov_hh, "cov_hh", holdout_size)

    correction = np.zeros(holdout_size)
    conditional_covariance = cov_hh.copy()
    if train_size:
        factor = _cholesky(cov_tt, "cov_tt")
        whitened = solve_triangular(
            factor, np.column_stack((residual, cov_ht.T)), lower=True
        )
        whitened_cross = whitened[:, 1:]
        correction = whitened_cross.T @ whitened[:, 0]
        conditional_covariance -= whitened_cross.T @ whitened_cross

    if not np.isfinite(correction).all():
        raise ValueError("conditional correction must be finite")
    if holdout_size:
        _cholesky(conditional_covariance, "conditional covariance")
    return correction, conditional_covariance
