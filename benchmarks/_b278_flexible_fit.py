"""Joint native B278 guide likelihood for optical shape and relative registration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix
from scipy.special import expit, logit, ndtr


@dataclass(frozen=True)
class Stamp:
    """One guide observation, with east/north tangent coordinates in arcsec.

    Pixel centers are sampled in x/y relative to the nominal guide position.
    The Jacobian maps tangent offsets to pixel offsets. Weights are inverse
    count standard deviations and can be scalar or one per retained pixel.
    """

    exposure: int
    pixel_xy: np.ndarray
    counts: np.ndarray
    jacobian: np.ndarray
    field_xy: np.ndarray
    star_id: int
    weight: np.ndarray | float | None = None


@dataclass(frozen=True)
class PSF:
    core_sigma_xy_pixel: tuple[float, float]
    wing_sigma_xy_pixel: tuple[float, float]
    wing_fraction: float


@dataclass(frozen=True)
class StampProfile:
    residual: np.ndarray
    amplitude: float
    background: np.ndarray


@dataclass(frozen=True)
class FitResult:
    """Calibration and data-only curvature after profiling the guide positions.

    Singular values use the optimizer's log core, log quadrature wing excess,
    logit wing mass, and field-scaled registration coordinates. Active bound
    signs are ordered core x/y, wing excess x/y, mass: -1 lower, 0 free, 1 upper.
    """

    psfs: dict[int, PSF]
    registration_coefficients: dict[int, np.ndarray]
    star_offsets: dict[int, np.ndarray]
    cost: float
    success: bool
    message: str
    nfev: int
    data_physics_singular_values: np.ndarray
    data_physics_rank: int
    psf_active_bounds: dict[int, list[int]]


@dataclass(frozen=True)
class _ProfileData:
    pixel_xy: np.ndarray
    counts: np.ndarray
    weight: np.ndarray
    planes: np.ndarray
    plane_factor: np.ndarray
    observed: np.ndarray


def _prepare(stamp: Stamp) -> _ProfileData:
    xy = np.asarray(stamp.pixel_xy, dtype=float)
    counts = np.asarray(stamp.counts, dtype=float)
    if xy.ndim != 2 or xy.shape != (counts.size, 2) or counts.ndim != 1:
        raise ValueError(
            "stamp coordinates and counts must have shapes (N, 2) and (N,)"
        )
    weight = np.broadcast_to(
        1.0 if stamp.weight is None else stamp.weight, counts.shape
    )
    if (
        not np.all(np.isfinite(xy))
        or not np.all(np.isfinite(counts))
        or not np.all(np.isfinite(weight) & (weight > 0))
    ):
        raise ValueError("stamp pixels, counts, and positive weights must be finite")
    plane = np.column_stack((np.ones(len(xy)), xy)) * weight[:, None]
    if len(xy) < 5 or np.linalg.matrix_rank(plane) != 3:
        raise ValueError("stamp needs at least five pixels and a full-rank sky plane")
    q, r = np.linalg.qr(plane, mode="reduced")
    weighted_counts = weight * counts
    return _ProfileData(
        xy, weighted_counts, weight, q, r, weighted_counts - q @ (q.T @ weighted_counts)
    )


def _gaussian(displacement, sigma):
    """Return pixel integrals and derivatives in center and axis width."""
    low = (displacement - 0.5) / sigma
    high = (displacement + 0.5) / sigma
    axis = ndtr(high) - ndtr(low)
    normal = 1.0 / np.sqrt(2.0 * np.pi)
    low_pdf = normal * np.exp(-0.5 * low**2)
    high_pdf = normal * np.exp(-0.5 * high**2)
    other_axis = axis[:, ::-1]
    center_derivative = (low_pdf - high_pdf) * other_axis / sigma
    width_derivative = (low * low_pdf - high * high_pdf) * other_axis / sigma
    return axis.prod(axis=1), center_derivative, width_derivative


def _encode(psf: PSF) -> np.ndarray:
    core = np.asarray(psf.core_sigma_xy_pixel, dtype=float)
    wing = np.asarray(psf.wing_sigma_xy_pixel, dtype=float)
    fraction = psf.wing_fraction
    if (
        core.shape != (2,)
        or wing.shape != (2,)
        or not np.all(
            np.isfinite(core) & np.isfinite(wing) & (core > 0) & (wing > core)
        )
        or not 0 < fraction < 1
    ):
        raise ValueError(
            "PSF requires positive core widths, broader wings, and 0 < mass < 1"
        )
    return np.r_[
        np.log(core), 0.5 * np.log((wing - core) * (wing + core)), logit(fraction)
    ]


def _decode(shape) -> PSF:
    core = np.exp(shape[:2])
    return PSF(
        tuple(core), tuple(np.hypot(core, np.exp(shape[2:4]))), float(expit(shape[4]))
    )


def _response(xy, center, shape):
    core = np.exp(shape[:2])
    extra = np.exp(shape[2:4])
    wing = np.hypot(core, extra)
    fraction = expit(shape[4])
    displacement = xy - center
    a, a_center, a_width = _gaussian(displacement, core)
    b, b_center, b_width = _gaussian(displacement, wing)
    response = (1 - fraction) * a + fraction * b
    wing_width = fraction * b_width / wing
    shape_derivative = np.column_stack(
        (
            (1 - fraction) * a_width * core + wing_width * core**2,
            wing_width * extra**2,
            fraction * (1 - fraction) * (b - a),
        )
    )
    return response, shape_derivative, (1 - fraction) * a_center + fraction * b_center


def _profile(data, response, derivative=None):
    # Eliminate the count plane by QR, then eliminate the total stellar flux.
    q = data.planes
    weighted = response * data.weight
    template = weighted - q @ (q.T @ weighted)
    norm = template @ template
    if norm < np.finfo(float).tiny:
        return (
            -data.observed,
            0.0,
            None if derivative is None else np.zeros_like(derivative),
        )
    amplitude = (template @ data.observed) / norm
    residual = amplitude * template - data.observed
    if derivative is None:
        return residual, amplitude, None
    derivative = derivative * data.weight[:, None]
    derivative = derivative - q @ (q.T @ derivative)
    amplitude_derivative = (
        (data.observed - 2 * amplitude * template) @ derivative
    ) / norm
    return (
        residual,
        amplitude,
        amplitude * derivative + template[:, None] * amplitude_derivative,
    )


def _stamp_center(stamp, star_offset, registration_coefficients):
    tangent = (
        np.zeros(2) if star_offset is None else np.asarray(star_offset, dtype=float)
    )
    if registration_coefficients is not None:
        tangent = tangent + np.r_[1.0, stamp.field_xy] @ registration_coefficients
    return np.asarray(stamp.jacobian, dtype=float) @ tangent


def profile_stamp(
    stamp: Stamp,
    psf: PSF,
    *,
    star_offset: np.ndarray | None = None,
    registration_coefficients: np.ndarray | None = None,
) -> StampProfile:
    """Evaluate a stamp with fixed nonlinear calibration and a free flux and plane."""
    data = _prepare(stamp)
    center = _stamp_center(stamp, star_offset, registration_coefficients)
    response, _, _ = _response(data.pixel_xy, center, _encode(psf))
    residual, amplitude, _ = _profile(data, response)
    background = np.linalg.solve(
        data.plane_factor,
        data.planes.T @ (data.counts - amplitude * data.weight * response),
    )
    return StampProfile(residual, amplitude, background)


def fit_star_offset(
    stamps: Sequence[Stamp],
    psfs: Mapping[int, PSF],
    registration_coefficients: Mapping[int, np.ndarray],
) -> np.ndarray:
    """Estimate one guide offset with fixed PSFs and relative registration."""
    if len({stamp.star_id for stamp in stamps}) != 1:
        raise ValueError("offset fitting requires observations of exactly one star")
    inputs = [
        (_prepare(stamp), stamp, _encode(psfs[stamp.exposure])) for stamp in stamps
    ]

    def residual(offset):
        return np.concatenate(
            [
                _profile(
                    data,
                    _response(
                        data.pixel_xy,
                        _stamp_center(
                            stamp, offset, registration_coefficients[stamp.exposure]
                        ),
                        shape,
                    )[0],
                )[0]
                for data, stamp, shape in inputs
            ]
        )

    fit = least_squares(residual, np.zeros(2), x_scale="jac")
    if not fit.success:
        raise RuntimeError(f"guide centroid fit failed: {fit.message}")
    return fit.x


@dataclass(frozen=True)
class _JointStamp:
    data: _ProfileData
    jacobian: np.ndarray
    field: np.ndarray
    psf: slice
    registration: slice
    star: slice
    columns: np.ndarray


def _data_physics_spectrum(jacobian, stamps, star_slices, physics_size):
    sizes = [len(stamp.data.pixel_xy) for stamp in stamps]
    row_edges = np.r_[0, np.cumsum(sizes)]
    rows_by_star = {indices.start: [] for indices in star_slices.values()}
    for stamp, start, stop in zip(stamps, row_edges[:-1], row_edges[1:], strict=True):
        rows_by_star[stamp.star.start].append(np.arange(start, stop))

    physics = jacobian[: row_edges[-1], :physics_size].toarray()
    for star_start, stamp_rows in rows_by_star.items():
        rows = np.concatenate(stamp_rows)
        nuisance = jacobian[rows, star_start : star_start + 2].toarray()
        # The nuisance blocks have disjoint rows because each guide owns its shift.
        coefficients = np.linalg.lstsq(nuisance, physics[rows], rcond=None)[0]
        physics[rows] -= nuisance @ coefficients
    singular_values = np.linalg.svd(physics, compute_uv=False)
    tolerance = max(physics.shape) * np.finfo(float).eps * singular_values[0]
    rank = np.count_nonzero(singular_values > tolerance)
    return singular_values, int(rank)


def fit_flexible_psf(
    stamps: Sequence[Stamp],
    initial_psfs: Mapping[int, PSF],
    *,
    reference_exposure: int = 0,
    fit_affine: bool = True,
    max_nfev: int = 150,
    psf_prior_strength: float = 1.0,
    affine_prior_arcsec: float = 0.15,
    initial_registration: Mapping[int, np.ndarray] | None = None,
) -> FitResult:
    """Fit weighted native pixels with one shared tangent shift per guide.

    WCS updates add [1, east_arcsec, north_arcsec] @ coefficients before
    comparison to the detector. The reference coefficients are exactly zero.
    The affine ridge is the slope's displacement at the exterior field's RMS
    coordinate per axis. A unit PSF prior uses relative log-width scales of
    0.35 (core) and 0.7 (wing excess), and a logit-mass scale of 1.5.
    """
    exposures = sorted({stamp.exposure for stamp in stamps})
    stars = sorted({stamp.star_id for stamp in stamps})
    if reference_exposure not in exposures or set(exposures) - initial_psfs.keys():
        raise ValueError(
            "each observed exposure needs an initial PSF and a reference stamp"
        )
    if not np.isfinite(psf_prior_strength) or psf_prior_strength < 0:
        raise ValueError("PSF prior strength must be finite and nonnegative")
    if fit_affine and (
        not np.isfinite(affine_prior_arcsec) or affine_prior_arcsec <= 0
    ):
        raise ValueError("affine ridge scale must be finite and positive")
    by_star = {star: set() for star in stars}
    for stamp in stamps:
        if stamp.exposure in by_star[stamp.star_id]:
            raise ValueError("each star can have at most one stamp per exposure")
        by_star[stamp.star_id].add(stamp.exposure)
    connected = {reference_exposure}
    while True:
        expanded = connected.union(
            *(group for group in by_star.values() if group & connected)
        )
        if expanded == connected:
            break
        connected = expanded
    if connected != set(exposures):
        raise ValueError("shared guides must connect all exposures to the reference")

    field_xy = np.asarray([stamp.field_xy for stamp in stamps], dtype=float)
    if field_xy.shape != (len(stamps), 2) or not np.all(np.isfinite(field_xy)):
        raise ValueError("stamp field coordinates must have shape (2,) and be finite")
    field_scale = np.maximum(1.0, np.sqrt(np.mean(field_xy**2, axis=0)))
    basis = np.column_stack((np.ones(len(stamps)), field_xy / field_scale))
    registration_size = 6 if fit_affine else 2
    moving = [exposure for exposure in exposures if exposure != reference_exposure]
    initial_shapes = np.concatenate([_encode(initial_psfs[e]) for e in exposures])
    shape_slices = {e: slice(5 * i, 5 * (i + 1)) for i, e in enumerate(exposures)}
    reg_start = len(initial_shapes)
    reg_slices = {
        e: slice(
            reg_start + registration_size * i, reg_start + registration_size * (i + 1)
        )
        for i, e in enumerate(moving)
    }
    star_start = reg_start + len(moving) * registration_size
    star_slices = {
        s: slice(star_start + 2 * i, star_start + 2 * (i + 1))
        for i, s in enumerate(stars)
    }
    initial = np.r_[initial_shapes, np.zeros(star_start - reg_start + len(stars) * 2)]
    if initial_registration is not None:
        for exposure, indices in reg_slices.items():
            if exposure in initial_registration:
                initial[indices] = (
                    np.asarray(initial_registration[exposure], dtype=float)
                    * np.r_[1.0, field_scale][:, None]
                ).ravel()[:registration_size]
    joint_stamps = []
    all_columns = np.arange(len(initial))
    for stamp, field in zip(stamps, basis, strict=True):
        jacobian = np.asarray(stamp.jacobian, dtype=float)
        if jacobian.shape != (2, 2) or not np.all(np.isfinite(jacobian)):
            raise ValueError("stamp Jacobian must have shape (2, 2) and be finite")
        if np.linalg.matrix_rank(jacobian) != 2:
            raise ValueError("stamp Jacobian must have rank two")
        psf = shape_slices[stamp.exposure]
        reg = reg_slices.get(stamp.exposure, slice(0, 0))
        star = star_slices[stamp.star_id]
        columns = np.r_[all_columns[psf], all_columns[reg], all_columns[star]]
        joint_stamps.append(
            _JointStamp(
                _prepare(stamp),
                jacobian,
                field[: registration_size // 2],
                psf,
                reg,
                star,
                columns,
            )
        )

    prior_scales = np.tile(np.array([0.35, 0.35, 0.7, 0.7, 1.5]), len(exposures))
    prior_weights = np.full(len(initial), 0.0)
    prior_weights[:reg_start] = np.sqrt(psf_prior_strength) / prior_scales
    prior_centers = np.r_[initial_shapes, np.zeros(len(initial) - reg_start)]
    if fit_affine:
        for indices in reg_slices.values():
            prior_weights[indices.start + 2 : indices.stop] = 1.0 / affine_prior_arcsec
    prior_columns = np.flatnonzero(prior_weights)
    columns = np.concatenate(
        [
            *(
                np.tile(stamp.columns, len(stamp.data.pixel_xy))
                for stamp in joint_stamps
            ),
            prior_columns,
        ]
    )
    indptr = np.r_[
        0,
        np.cumsum(
            np.concatenate(
                [
                    *(
                        np.full(len(stamp.data.pixel_xy), len(stamp.columns))
                        for stamp in joint_stamps
                    ),
                    np.ones(len(prior_columns), dtype=int),
                ]
            )
        ),
    ]

    def evaluate(parameters, derivatives):
        pieces = []
        for stamp in joint_stamps:
            tangent = parameters[stamp.star]
            reg = parameters[stamp.registration]
            if reg.size:
                tangent = tangent + stamp.field @ reg.reshape(-1, 2)
            center = stamp.jacobian @ tangent
            response, shape_diff, center_diff = _response(
                stamp.data.pixel_xy, center, parameters[stamp.psf]
            )
            if derivatives:
                star_diff = center_diff @ stamp.jacobian
                reg_diff = (
                    (stamp.field[None, :, None] * star_diff[:, None, :]).reshape(
                        len(response), -1
                    )
                    if reg.size
                    else star_diff[:, :0]
                )
                derivative = np.column_stack((shape_diff, reg_diff, star_diff))
                pieces.append(_profile(stamp.data, response, derivative)[2].ravel())
            else:
                pieces.append(_profile(stamp.data, response)[0])
        if derivatives:
            pieces.append(prior_weights[prior_columns])
            return csr_matrix(
                (np.concatenate(pieces), columns, indptr),
                shape=(len(indptr) - 1, len(initial)),
            )
        pieces.append((prior_weights * (parameters - prior_centers))[prior_columns])
        return np.concatenate(pieces)

    # Keep the optical model within a broad scale range around the measured PSF.
    delta = np.tile(np.log([3.0, 3.0, 12.0, 12.0, 500.0]), len(exposures))
    lower = np.r_[initial_shapes - delta, np.full(len(initial) - reg_start, -np.inf)]
    upper = np.r_[initial_shapes + delta, np.full(len(initial) - reg_start, np.inf)]
    fit = least_squares(
        lambda parameters: evaluate(parameters, False),
        initial,
        jac=lambda parameters: evaluate(parameters, True),
        bounds=(lower, upper),
        x_scale="jac",
        max_nfev=max_nfev,
    )
    singular_values, rank = _data_physics_spectrum(
        fit.jac, joint_stamps, star_slices, star_start
    )
    registration = {exposure: np.zeros((3, 2)) for exposure in exposures}
    for exposure, indices in reg_slices.items():
        coefficients = fit.x[indices].reshape(-1, 2)
        registration[exposure][: len(coefficients)] = (
            coefficients / np.r_[1.0, field_scale][: len(coefficients), None]
        )
    return FitResult(
        {
            exposure: _decode(fit.x[indices])
            for exposure, indices in shape_slices.items()
        },
        registration,
        {star: fit.x[indices].copy() for star, indices in star_slices.items()},
        float(fit.cost),
        bool(fit.success),
        str(fit.message),
        int(fit.nfev),
        singular_values,
        rank,
        {exposure: fit.active_mask[indices].tolist() for exposure, indices in shape_slices.items()},
    )
