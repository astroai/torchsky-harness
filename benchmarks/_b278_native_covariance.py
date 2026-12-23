"""Stationary short-lag background covariance on one native detector crop."""

from __future__ import annotations

from numbers import Integral

import numpy as np


_MAD_TO_SIGMA = 1.482602218505602
_HUBER_CUTOFF = 1.345


def _fit_plane(design, values):
    """Fit a Huber plane by weighted least squares using the blank MAD scale."""
    plane, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
    if rank < design.shape[1]:
        raise ValueError("blank pixels do not constrain a background plane")
    numerical_scale = max(
        np.finfo(np.float64).tiny, np.finfo(np.float64).eps * np.max(np.abs(values))
    )
    for iteration in range(1, 101):
        residual = values - design @ plane
        mad = np.median(np.abs(residual - np.median(residual)))
        scale = max(numerical_scale, _MAD_TO_SIGMA * mad)
        cutoff = _HUBER_CUTOFF * scale
        weight_root = np.sqrt(cutoff / np.maximum(cutoff, np.abs(residual)))
        updated = np.linalg.lstsq(
            design * weight_root[:, None], values * weight_root, rcond=None
        )[0]
        if np.max(np.abs(updated - plane)) <= 1e-8 * max(
            scale, np.max(np.abs(updated))
        ):
            return updated, iteration
        plane = updated
    raise ValueError("robust background plane did not converge")


def estimate_background(image, live, blank, max_lag=4):
    """Return JSON-ready background statistics and a native-pixel residual image.

    The MAD-scaled Huber plane is fitted on the finite intersection of the live
    and blank masks. The residual image retains every finite live pixel, with
    NaN elsewhere. Covariance is the unweighted mean residual product about that
    plane over pairs with both endpoints supported by the fitting mask. The
    zero-lag entry is the variance used by both the diagonal and covariance
    arms. The residual MAD is a separate robust scale diagnostic.

    Grid entry [max_lag + dy, max_lag + dx] describes displacement (dx, dy)
    in native detector pixels. The pair count is directional and counts each
    overlapping pair once. At least two pairs are required at every requested
    lag, and the blank pixels must constrain a plane with residual degrees of
    freedom.
    """
    pixels = np.asarray(image, dtype=np.float64)
    live = np.asarray(live, dtype=bool)
    blank = np.asarray(blank, dtype=bool)
    if pixels.ndim != 2 or live.shape != pixels.shape or blank.shape != pixels.shape:
        raise ValueError("image and masks must have the same two-dimensional shape")
    if not isinstance(max_lag, Integral) or isinstance(max_lag, bool) or max_lag < 0:
        raise ValueError("max_lag must be a nonnegative integer")
    max_lag = int(max_lag)
    height, width = pixels.shape
    if max_lag >= min(height, width):
        raise ValueError("image is too small for the requested lags")

    live = live & np.isfinite(pixels)
    support = live & blank
    y, x = np.nonzero(support)
    if len(x) < 4:
        raise ValueError("at least four finite live blank pixels are required")

    origin_x, origin_y = (width - 1) / 2, (height - 1) / 2
    scale_x, scale_y = max(1.0, origin_x), max(1.0, origin_y)
    design = np.column_stack(
        (np.ones(len(x)), (x - origin_x) / scale_x, (y - origin_y) / scale_y)
    )
    values = pixels[support]
    value_origin = float(np.median(values))
    coefficients, fit_iterations = _fit_plane(design, values - value_origin)
    offset, x_slope, y_slope = coefficients / [1.0, scale_x, scale_y]
    live_y, live_x = np.nonzero(live)
    residual = np.full(pixels.shape, np.nan)
    residual[live] = (pixels[live] - value_origin) - (
        offset + x_slope * (live_x - origin_x) + y_slope * (live_y - origin_y)
    )

    side = 2 * max_lag + 1
    covariance = np.empty((side, side), dtype=np.float64)
    pair_counts = np.empty((side, side), dtype=np.int64)
    for dy in range(max_lag + 1):
        for dx in range(-max_lag if dy else 0, max_lag + 1):
            first = (slice(0, height - dy), slice(max(0, -dx), width - max(0, dx)))
            second = (slice(dy, height), slice(max(0, dx), width - max(0, -dx)))
            pairs = support[first] & support[second]
            count = int(pairs.sum())
            if count < 2:
                raise ValueError(
                    f"insufficient blank-pixel pairs at lag ({dx}, {dy}): {count}"
                )
            with np.errstate(over="ignore", invalid="ignore"):
                moment = np.mean(residual[first][pairs] * residual[second][pairs])
            if not np.isfinite(moment):
                raise ValueError(f"nonfinite blank-pixel product at lag ({dx}, {dy})")
            covariance[max_lag + dy, max_lag + dx] = covariance[
                max_lag - dy, max_lag - dx
            ] = moment
            pair_counts[max_lag + dy, max_lag + dx] = pair_counts[
                max_lag - dy, max_lag - dx
            ] = count

    variance = float(covariance[max_lag, max_lag])
    if variance < np.finfo(np.float64).tiny:
        raise ValueError("blank-pixel variance must be positive and representable")
    blank_residual = residual[support]
    median = float(np.median(blank_residual))
    return {
        "max_lag": max_lag,
        "covariance": covariance.tolist(),
        "pair_counts": pair_counts.tolist(),
        "variance": variance,
        "plane": {
            "intercept": float(offset + value_origin),
            "x_slope": float(x_slope),
            "y_slope": float(y_slope),
            "origin_xy": [origin_x, origin_y],
            "fit_iterations": fit_iterations,
        },
        "live_pixels": int(live.sum()),
        "blank_pixels": len(x),
        "min_pair_count": int(pair_counts.min()),
        "residual_median": median,
        "residual_mad_sigma": float(
            _MAD_TO_SIGMA * np.median(np.abs(blank_residual - median))
        ),
    }, residual


def covariance_matrix(xy_int, report):
    """Return a dense SPD covariance for distinct integer pixels in (x, y) order.

    The separable Bartlett taper equals the normalized overlap of two square
    windows of side max_lag + 1. This reduces the weight of distant pairs and
    sets longer lags to zero. Pair normalization and finite-sample noise can
    make the tapered estimate indefinite. In correlation units, shrink toward
    the identity by the smallest fraction that gives this local matrix a
    reciprocal spectral condition number of at least sqrt(float64 epsilon).
    This keeps the variance fixed and records the shrink and eigenvalues.
    """
    xy = np.asarray(xy_int)
    if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or xy.dtype.kind not in "iu":
        raise ValueError(
            "xy_int must be a nonempty N x 2 array of integer (x, y) coordinates"
        )
    if len(np.unique(xy, axis=0)) != len(xy):
        raise ValueError("xy_int must contain distinct pixels")
    max_int = np.iinfo(np.int64).max
    if int(xy.max()) > max_int or any(
        int(axis.max()) - int(axis.min()) > max_int for axis in xy.T
    ):
        raise ValueError("pixel differences must fit in int64")
    xy = xy.astype(np.int64, copy=False)

    max_lag = report["max_lag"]
    lag_covariance = np.asarray(report["covariance"], dtype=np.float64)
    variance = float(report["variance"])
    if (
        max_lag < 0
        or lag_covariance.shape != (2 * max_lag + 1, 2 * max_lag + 1)
        or not np.isfinite(lag_covariance).all()
        or not np.array_equal(lag_covariance, lag_covariance[::-1, ::-1])
        or variance < np.finfo(np.float64).tiny
        or variance != lag_covariance[max_lag, max_lag]
    ):
        raise ValueError(
            "report must contain a finite symmetric lag grid with a positive variance"
        )

    dx = np.subtract.outer(xy[:, 0], xy[:, 0])
    dy = np.subtract.outer(xy[:, 1], xy[:, 1])
    in_range = (np.abs(dx) <= max_lag) & (np.abs(dy) <= max_lag)
    local_dx, local_dy = dx[in_range], dy[in_range]
    taper = (1 - np.abs(local_dx) / (max_lag + 1)) * (
        1 - np.abs(local_dy) / (max_lag + 1)
    )
    correlation = np.zeros(dx.shape, dtype=np.float64)
    correlation[in_range] = (
        taper * lag_covariance[max_lag + local_dy, max_lag + local_dx]
    ) / variance
    if not np.isfinite(correlation).all():
        raise ValueError("lag grid does not give a finite local correlation matrix")

    eigenvalues = np.linalg.eigvalsh(correlation)
    smallest, largest = float(eigenvalues[0]), float(eigenvalues[-1])
    min_rcond = float(np.sqrt(np.finfo(np.float64).eps))
    gap = max(0.0, min_rcond * largest - smallest)
    shrink = gap / (1 - min_rcond + gap)
    correlation *= 1 - shrink
    np.fill_diagonal(correlation, 1.0)
    return variance * correlation, {
        "taper": "separable_bartlett",
        "shrinkage_to_diagonal": shrink,
        "minimum_reciprocal_condition": min_rcond,
        "min_correlation_eigenvalue_before_shrink": smallest,
        "max_correlation_eigenvalue_before_shrink": largest,
        "min_correlation_eigenvalue_after_shrink": (1 - shrink) * smallest + shrink,
        "max_correlation_eigenvalue_after_shrink": (1 - shrink) * largest + shrink,
    }
