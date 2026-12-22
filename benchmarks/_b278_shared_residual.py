"""Native-sample shared residual covariance for the four B278 repeats."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist


_PARAMETER_NAMES = (
    "common_variance_camera_0",
    "common_variance_camera_1",
    "common_length_arcsec",
    "camera_0_variance",
    "camera_1_variance",
    "camera_0_length_arcsec",
    "camera_1_length_arcsec",
    "exposure_0_variance",
    "exposure_1_variance",
    "exposure_2_variance",
    "exposure_3_variance",
)
_LENGTH_INDICES = [2, 5, 6]


def _observations(xy, camera, exposure):
    xy = np.asarray(xy, dtype=np.float64)
    camera, exposure = np.asarray(camera), np.asarray(exposure)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError("xy must contain finite tangent coordinates in an N x 2 array")
    for name, labels, count in (("camera", camera, 2), ("exposure", exposure, 4)):
        if (
            labels.shape != (len(xy),)
            or labels.dtype.kind not in "iu"
            or np.any((labels < 0) | (labels >= count))
        ):
            raise ValueError(f"{name} must contain N integer labels in [0, {count})")
    return xy, camera.astype(np.intp, copy=False), exposure.astype(np.intp, copy=False)


def _latent_terms(lag_sq, camera_a, camera_b, common_sd, common_length, var, length):
    common = np.outer(common_sd[camera_a], common_sd[camera_b]) * np.exp(
        -0.5 * lag_sq / common_length**2
    )
    same_camera = camera_a[:, None] == camera_b[None, :]
    private = (same_camera * var[camera_a, None]) * np.exp(
        -0.5 * lag_sq / length[camera_a, None] ** 2
    )
    return common, private


def shared_covariance(
    xy_a, camera_a, exposure_a, xy_b, camera_b, exposure_b, fit, *, diagonal_noise=False
):
    """Evaluate a native covariance block in squared normalized-residual units.

    Lengths are in tangent-plane arcseconds. With ``diagonal_noise=True`` the
    white term applies only to exact coordinate matches in the same observation
    exposure and camera, including matches between independently sliced blocks.
    """
    xy_a, camera_a, exposure_a = _observations(xy_a, camera_a, exposure_a)
    xy_b, camera_b, exposure_b = _observations(xy_b, camera_b, exposure_b)
    common_var = float(fit["common_variance"])
    common_length = float(fit["common_length_arcsec"])
    scale = np.asarray(fit["camera_scale"], dtype=np.float64)
    var = np.asarray(fit["camera_variance"], dtype=np.float64)
    length = np.asarray(fit["camera_length_arcsec"], dtype=np.float64)
    noise = np.asarray(fit["exposure_variance"], dtype=np.float64)
    for values, size, strictly_positive in (
        ([common_var], 1, False),
        ([common_length], 1, True),
        (scale, 2, False),
        (var, 2, False),
        (length, 2, True),
        (noise, 4, False),
    ):
        values = np.asarray(values)
        if (
            values.shape != (size,)
            or not np.isfinite(values).all()
            or np.any(values < 0)
            or (strictly_positive and np.any(values == 0))
        ):
            raise ValueError(
                "covariance requires finite nonnegative variances and scales and positive lengths"
            )

    lag_sq = cdist(xy_a, xy_b, metric="sqeuclidean")
    common, private = _latent_terms(
        lag_sq,
        camera_a,
        camera_b,
        np.sqrt(common_var) * scale,
        common_length,
        var,
        length,
    )
    covariance = common + private
    if diagonal_noise:
        same_observation = (camera_a[:, None] == camera_b[None, :]) & (
            exposure_a[:, None] == exposure_b[None, :]
        )
        for axis in range(2):
            same_observation &= xy_a[:, axis, None] == xy_b[None, :, axis]
        covariance += same_observation * noise[exposure_a, None]
    return covariance


def fit_shared_covariance(xy, camera, exposure, y, *, include_common=True):
    """Fit the additive Gaussian covariance by exact, bounded marginal likelihood.

    Use already detrended and normalized residuals and native tangent coordinates
    in arcseconds. Both cameras must contribute two distinct repeats. Camera 0
    sets the reference scale. ``include_common=False`` refits the camera-only
    control. Only bounded calibration subsets are intended for this dense fit.
    """
    xy, camera, exposure = _observations(xy, camera, exposure)
    y = np.asarray(y, dtype=np.float64)
    if y.shape != (len(xy),) or not np.isfinite(y).all():
        raise ValueError("y must contain N finite normalized residuals")
    camera_by_exposure = [np.unique(camera[exposure == e]) for e in range(4)]
    if any(len(labels) != 1 for labels in camera_by_exposure) or not np.array_equal(
        np.sort(np.concatenate(camera_by_exposure)), [0, 0, 1, 1]
    ):
        raise ValueError("each camera must contribute two exposures")
    if len(np.unique(np.column_stack((exposure, xy)), axis=0)) != len(xy):
        raise ValueError("the calibration must contain distinct native observations")
    variance = float(np.mean(y**2))
    if not np.isfinite(variance) or variance < np.finfo(np.float64).tiny:
        raise ValueError("residual second moment must be positive and representable")
    residual = y / np.sqrt(variance)

    lag_sq = cdist(xy, xy, metric="sqeuclidean")
    max_lag_sq = float(lag_sq.max())
    if not np.isfinite(max_lag_sq) or max_lag_sq <= 0:
        raise ValueError("coordinates must span finite nonzero angular lags")
    nearest_sq = np.min(np.where(lag_sq > 0, lag_sq, np.inf), axis=1)
    # Bracket the sample-supported range, allowing kernels narrower than a typical
    # nearest angular separation and as broad as the calibration footprint.
    min_length = 0.25 * np.sqrt(np.median(nearest_sq))
    max_length = np.sqrt(max_lag_sq)
    variance_floor = 1e-6
    lower = np.full(len(_PARAMETER_NAMES), np.log(variance_floor))
    upper = np.full(len(_PARAMETER_NAMES), np.log(100.0))
    lower[_LENGTH_INDICES], upper[_LENGTH_INDICES] = np.log([min_length, max_length])
    active = slice(None) if include_common else slice(3, None)
    bounds = list(zip(lower[active], upper[active], strict=True))

    diagonal = np.diag_indices(len(xy))
    identity = np.eye(len(xy))
    camera_0_endpoints = (camera[:, None] == 0) + (camera[None, :] == 0).astype(float)
    camera_1_endpoints = 2.0 - camera_0_endpoints
    camera_rows = [camera == c for c in range(2)]
    exposure_rows = [exposure == e for e in range(4)]
    exposure_moments = np.array(
        [np.mean(residual[rows] ** 2) for rows in exposure_rows]
    )
    constant = 0.5 * len(y) * np.log(2.0 * np.pi * variance)

    def objective(theta):
        parameters = np.exp(theta)
        if not include_common:
            parameters = np.r_[0.0, 0.0, min_length, parameters]
        common_length = parameters[2]
        camera_length = parameters[5:7]
        white = parameters[7:]
        common, private = _latent_terms(
            lag_sq,
            camera,
            camera,
            np.sqrt(parameters[:2]),
            common_length,
            parameters[3:5],
            camera_length,
        )
        covariance = common + private
        covariance[diagonal] += white[exposure]
        factor = cho_factor(covariance, lower=True, check_finite=False)
        alpha = cho_solve(factor, residual, check_finite=False)
        loss = 0.5 * residual @ alpha + np.log(np.diag(factor[0])).sum() + constant

        score = 0.5 * (
            cho_solve(factor, identity, check_finite=False) - np.outer(alpha, alpha)
        )
        common_score = score * common
        private_score = score * private
        gradient = np.zeros(len(_PARAMETER_NAMES))
        if include_common:
            gradient[:3] = (
                0.5 * np.sum(common_score * camera_0_endpoints),
                0.5 * np.sum(common_score * camera_1_endpoints),
                np.sum(common_score * lag_sq) / common_length**2,
            )
        private_length_score = private_score * lag_sq
        for c, rows in enumerate(camera_rows):
            gradient[3 + c] = np.sum(private_score[rows])
            gradient[5 + c] = np.sum(private_length_score[rows]) / camera_length[c] ** 2
        gradient[7:] = white * np.bincount(
            exposure, weights=np.diag(score), minlength=4
        )
        return loss, gradient[active]

    log_scales = np.linspace(np.log(min_length), np.log(max_length), 5)[1:-1]
    # Opposite range orderings cover both common structure broader than and
    # narrower than the within-camera field, plus overlapping scale support.
    results = []
    for common_start, camera_start in zip(log_scales, log_scales[::-1], strict=True):
        initial = np.log(
            np.r_[[0.25] * 7, np.maximum(exposure_moments, variance_floor) / 2]
        )
        initial[_LENGTH_INDICES] = [common_start, camera_start, camera_start]
        results.append(
            minimize(
                objective,
                np.clip(initial[active], lower[active], upper[active]),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": 350},
            )
        )
    finite_results = [candidate for candidate in results if np.isfinite(candidate.fun)]
    if not finite_results:
        raise ValueError("no finite shared covariance fit was found")
    fit = min(finite_results, key=lambda candidate: candidate.fun)
    parameters = np.exp(fit.x)
    if not include_common:
        parameters = np.r_[0.0, 0.0, min_length, parameters]
    limits_hit = np.isclose(fit.x, lower[active]) | np.isclose(fit.x, upper[active])
    exposure_sizes = np.bincount(exposure, minlength=4)
    diagonal_variance = np.maximum(exposure_moments, variance_floor)
    diagonal_nll = (
        0.5
        * np.sum(
            exposure_sizes
            * (np.log(diagonal_variance) + exposure_moments / diagonal_variance)
        )
        + constant
    )
    warnings = [
        "These effective covariance components do not identify photon noise or establish a physical separation of the shared and camera-specific sky fields."
    ]
    if not fit.success:
        warnings.append("The lowest-likelihood-loss start did not report convergence.")
    if np.any(limits_hit):
        warnings.append(
            "Some fitted parameters reached their bounds; their values may be weakly identified."
        )

    return {
        "common_variance": float(parameters[0] * variance),
        "common_length_arcsec": float(parameters[2]),
        "camera_scale": [
            1.0,
            float(np.sqrt(parameters[1] / parameters[0])) if include_common else 1.0,
        ],
        "camera_variance": (parameters[3:5] * variance).tolist(),
        "camera_length_arcsec": parameters[5:7].tolist(),
        "exposure_variance": (parameters[7:] * variance).tolist(),
        "fit_metrics": {
            "method": "exact Gaussian marginal likelihood",
            "converged": bool(fit.success),
            "message": str(fit.message),
            "negative_log_likelihood": float(fit.fun),
            "independent_exposure_negative_log_likelihood": float(diagonal_nll),
            "start_negative_log_likelihoods": [
                float(candidate.fun) if np.isfinite(candidate.fun) else None
                for candidate in results
            ],
            "active_bound_parameters": [
                name
                for name, at_limit in zip(
                    _PARAMETER_NAMES[active], limits_hit, strict=True
                )
                if at_limit
            ],
            "rows_by_exposure": exposure_sizes.tolist(),
            "length_bounds_arcsec": [float(min_length), float(max_length)],
            "variance_bounds": [variance * variance_floor, variance * 100.0],
            "warnings": warnings,
        },
    }
