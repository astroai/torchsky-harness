"""Calibrate one native observation operator per NIRCam exposure."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial import cKDTree
from torchsky.map.operators.epsf import SplinePixelResponse

from benchmarks import bench_psf_47tuc_holdout as tuc
from benchmarks import bench_psf_renderer_cross as crossed
from benchmarks import bench_shared_sky_47tuc as pilot
from benchmarks.bench_shared_sky_representations import tensor

MODES = (
    ("shared_translation", False, False),
    ("shared_affine", False, True),
    ("visit_translation", True, False),
    ("visit_affine", True, True),
)
ORIGIN = 1024.0


@dataclass(frozen=True)
class NativeExposure:
    """Reference pixel coordinates to native counts, in the centered-PSF gauge."""

    reference: object
    frame: object
    psf: SplinePixelResponse
    shift: np.ndarray
    linear: np.ndarray
    throughput: float
    blank: float

    def forward_xy(self, xy):
        wcs = pilot.project(self.reference.wcs, self.frame.wcs, xy)
        return wcs + self.shift + (wcs - ORIGIN) @ self.linear.T

    def inverse_xy(self, xy):
        nominal = (
            np.linalg.solve(np.eye(2) + self.linear, (xy - ORIGIN - self.shift).T).T
            + ORIGIN
        )
        return pilot.project(self.frame.wcs, self.reference.wcs, nominal)

    def point_stamps(self, stamp_centers, reference_xy):
        """Unit-reference-flux native pixel fractions for matched stellar stamps."""
        src = tensor(self.forward_xy(reference_xy) - stamp_centers)
        return self.throughput * self.psf(
            tuc.wir.GRID[None] - src[:, None, None, :]
        ).flatten(1)

    def quadrature_matrix(self, detector_xy, reference_xy, area):
        return (area * self.throughput) * pixel_fractions(
            self.psf, detector_xy, tensor(self.forward_xy(reference_xy))
        )


def _tent_cdf(x):
    # Integral of a unit triangular density of support [-1,1].
    d = 1 - x.abs().clamp(max=1)
    tail = 0.5 * d.square()
    return torch.where(x < 0, tail, 1 - tail)


def pixel_fractions(psf, pixels, sources):
    """Exact separable spline integral, factoring repeated native x and y."""
    axes = [np.unique(pixels[:, i], return_inverse=True) for i in range(2)]
    detector_axes = [tensor(x) for x, _ in axes]
    output_x, output_y = (torch.from_numpy(indices) for _, indices in axes)
    mass = psf.mass_yx
    scaling = psf.oversampling
    knots = [
        (torch.arange(n, dtype=mass.dtype) - (n - 1) / 2) for n in reversed(mass.shape)
    ]
    if psf.center_on_mass:
        moments = [mass.sum(0), mass.sum(1)]
        knots = [k - (m @ k) / mass.sum() for k, m in zip(knots, moments, strict=True)]

    def native_integrals(axis, source, knot):
        center = scaling * (axis[None, :, None] - source[:, None, None]) - knot
        return _tent_cdf(center + 0.5 * scaling) - _tent_cdf(center - 0.5 * scaling)

    out = sources.new_empty((len(pixels), len(sources)))
    for start in range(0, len(sources), 384):
        nodes = sources[start : start + 384]
        gx, gy = (
            native_integrals(a, x, k)
            for a, x, k in zip(detector_axes, nodes.T, knots, strict=True)
        )
        values = (gy @ mass) @ gx.transpose(1, 2)
        out[:, start : start + len(nodes)] = values[:, output_y, output_x].T
    return out


def fit_geometry(nominal, measured, affine):
    """Robust target-plane correction, with a fixed scale for affine columns."""
    delta = measured - nominal
    if not affine:
        return np.median(delta, axis=0), np.zeros((2, 2))
    x = np.column_stack((np.ones(len(nominal)), (nominal - ORIGIN) / ORIGIN))
    coef = np.vstack((np.median(delta, axis=0), np.zeros((2, 2))))
    for _ in range(12):
        norm = np.linalg.norm(delta - x @ coef, axis=1)
        radius = max(2.5 * np.median(norm) / np.sqrt(2 * np.log(2)), 1e-8)
        w = np.sqrt(np.minimum(1, radius / np.maximum(norm, 1e-12)))
        coef, _, rank, _ = np.linalg.lstsq(
            w[:, None] * x, w[:, None] * delta, rcond=None
        )
        if rank != 3:
            raise ValueError("affine correction is rank deficient")
    return coef[0], coef[1:].T / ORIGIN


def _partition(peaks, tile):
    xy = peaks % tile
    interior = ((xy > 10) & (xy < tile - 10)).all(1)
    index = (peaks // tile).astype(int)
    role = (index[:, 0] + 2 * index[:, 1]) % 5
    # Guard the interiors by more than two native half-stamp radii across roles.
    return interior, role


def _fit_stars(frame, xy, psf, settings):
    batch = pilot.star_batch(frame, xy)
    y, root, phase = crossed.prior.rows(batch, slice(None))

    def forward(position):
        return psf(tuc.wir.GRID[None] - position[:, None, None, :]).flatten(1)

    result, status = crossed.iterate(forward, y, root, phase, settings)
    offsets = result[:, 1:3]
    _, shape_loss, rank = crossed.stellar_result(forward(phase + offsets), y, root)
    valid = (status == 0) & rank & torch.isfinite(shape_loss)
    return xy + offsets.numpy(), result[:, 0].numpy(), valid.numpy(), shape_loss.numpy()


def _predict_point_loss(operator, native, reference, flux, frame):
    batch = pilot.star_batch(frame, native)
    y, root, _ = crossed.prior.rows(batch, slice(None))
    shape = operator.point_stamps(np.rint(native), reference)
    residual = y - tensor(flux)[:, None] * shape
    design = crossed.cross.PLANE.expand(len(y), -1, -1)
    # The wing/core pixels receive only the star predictions. The outer
    # annulus absorbs the local additive plane independently of this score.
    outer = tuc.wir.OUTER.ravel()
    coeff, valid = crossed.weighted_fit(
        design[:, outer], residual[:, outer], root[:, outer]
    )
    if not bool(valid.all()):
        raise ValueError("singular audit annulus")
    annulus_fit = (design @ coeff[..., None]).squeeze(-1)
    core = (tuc.wir.R2 <= 16).ravel()
    return ((residual - annulus_fit)[:, core] * root[:, core]).square().sum(1).numpy()


def _metrics(position, shape_loss, predictive_loss):
    return {
        "stars": len(position),
        "position_median_pixels": float(np.median(position)),
        "position_p90_pixels": float(np.quantile(position, 0.9)),
        "shape_median_relative_rms": float(np.median(np.sqrt(shape_loss))),
        "predictive_core_median_relative_rms": float(
            np.median(np.sqrt(predictive_loss))
        ),
        "predictive_core_p90_relative_rms": float(
            np.quantile(np.sqrt(predictive_loss), 0.9)
        ),
    }


def _pairwise_support(frames, centers, peaks, config):
    """Require usable stamps for each reference/exposure pair independently."""
    positions, available = [], []
    for frame in frames:
        xy = pilot.project(frames[0].wcs, frame.wcs, peaks)
        patch_xy = pilot.project(frames[0].wcs, frame.wcs, centers)
        in_view = tuc.footprint(xy) & pilot.far_from_patches(
            xy, patch_xy, config["calibration_guard_pixels"]
        )
        pixels = tuc.wir.extract(frame.weight, xy[in_view]) > 0
        support = np.zeros(len(peaks), dtype=bool)
        support[in_view] = (
            pixels[:, tuc.wir.R, tuc.wir.R]
            & (pixels[:, tuc.wir.R2 <= 4].mean(1) >= 0.77)
            & (pixels[:, tuc.wir.OUTER].mean(1) >= 0.90)
        )
        positions.append(xy)
        available.append(support)
    return np.stack(positions, 1), np.stack(available, 1)


def calibrate(frames, centers, config):
    peaks, snr = tuc.wir.detect(frames[0].image, frames[0].weight > 0)
    if config.get("pairwise_calibration_support"):
        native, live = _pairwise_support(frames, centers, peaks, config)
        offpatch = live.any(1)
    else:
        native, offpatch = pilot.offpatch_stars(frames, centers, peaks, config)
        live = np.zeros(native.shape[:2], dtype=bool)
        for i, frame in enumerate(frames):
            live[offpatch, i] = pilot.usable_stamps(frame, native[offpatch, i])
    nearest = cKDTree(peaks).query(peaks, k=2)[0][:, 1]
    interior, tile_role = _partition(peaks, config["calibration_tile"])
    eligible = (
        offpatch
        & interior
        & (snr >= config["psf_snr_min"])
        & (nearest >= config["psf_neighbor_min_pixels"])
    )
    ids = np.random.default_rng(config["seed"] + 1).permutation(
        np.flatnonzero(eligible)
    )
    native, role, live = native[ids], tile_role[ids], live[ids]
    template_min = config["minimum_calibration_stars"]
    psfs, histories = [], []
    for i, frame in enumerate(frames):
        selected = np.flatnonzero((role < 2) & live[:, i])[
            : config["psf_template_limit"]
        ]
        if len(selected) < template_min:
            raise ValueError(
                f"exposure {i} has only {len(selected)} usable PSF templates"
            )
        psf, history = crossed.prior.spline(
            pilot.star_batch(frame, native[selected, i]), config["spline"]
        )
        histories.append({"templates": len(selected), **history})
        psfs.append(psf)
        print(f"PSF exposure {i}: {len(selected)} off-patch stars", flush=True)

    blanks, blank_count = pilot.offpatch_blank(frames, centers, peaks, config)
    by_mode = {
        name: [
            NativeExposure(
                frames[0],
                frames[0],
                psfs[0],
                np.zeros(2),
                np.zeros((2, 2)),
                1.0,
                blanks[0],
            )
        ]
        for name, _, _ in MODES
    }
    validation = {name: {} for name, _, _ in MODES}
    for i, frame in enumerate(frames[1:], 1):
        chosen = [
            np.flatnonzero((role == group) & live[:, 0] & live[:, i])[
                : config["calibration_role_limit"]
            ]
            for group in (2, 3, 4)
        ]
        selected = np.concatenate(chosen)
        is_group = role[selected]
        if min(map(len, chosen)) < template_min:
            raise ValueError(
                f"insufficient stellar roles on exposure {i}: {list(map(len, chosen))}"
            )
        reference_xy, reference_flux, clean_ref, _ = _fit_stars(
            frames[0], native[selected, 0], psfs[0], config["calibration_fit"]
        )
        measured = [
            _fit_stars(frame, native[selected, i], psf, config["calibration_fit"])
            for psf in (psfs[0], psfs[i])
        ]
        good = clean_ref & measured[0][2] & measured[1][2]
        reference_xy = reference_xy[good]
        reference_flux = reference_flux[good]
        target_stamps = native[selected[good], i]
        registration, tune, audit = (is_group[good] == group for group in (2, 3, 4))
        if min(registration.sum(), tune.sum(), audit.sum()) < template_min:
            raise ValueError(
                f"exposure {i} has too few common converged stars in a calibration role"
            )
        nominal = pilot.project(frames[0].wcs, frame.wcs, reference_xy)
        for name, local, affine in MODES:
            positions, flux, _, shape_loss = measured[local]
            positions, flux, shape_loss = positions[good], flux[good], shape_loss[good]
            delta, linear = fit_geometry(
                nominal[registration], positions[registration], affine
            )
            gain = float(
                np.exp(
                    np.median(np.log(flux[registration] / reference_flux[registration]))
                )
            )
            operator = NativeExposure(
                frames[0],
                frame,
                psfs[i if local else 0],
                delta,
                linear,
                gain,
                blanks[i],
            )
            by_mode[name].append(operator)
            position = np.linalg.norm(
                operator.forward_xy(reference_xy) - positions, axis=1
            )
            prediction_loss = _predict_point_loss(
                operator, target_stamps, reference_xy, reference_flux, frame
            )
            validation[name][str(i)] = {
                "registered_stars": int(registration.sum()),
                "shift_xy": delta.tolist(),
                "affine_delta": linear.tolist(),
                "throughput": gain,
                "tune": _metrics(
                    position[tune], shape_loss[tune], prediction_loss[tune]
                ),
                "audit": _metrics(
                    position[audit], shape_loss[audit], prediction_loss[audit]
                ),
            }
        print(
            f"operator exposure {i}: {int(registration.sum())} registration, {int(tune.sum())} tune, {int(audit.sum())} audit",
            flush=True,
        )
    tune_risk = {
        name: float(
            np.mean(
                [
                    v["tune"]["predictive_core_median_relative_rms"]
                    for v in visits.values()
                ]
            )
        )
        for name, visits in validation.items()
    }
    best = min(tune_risk, key=tune_risk.get)
    return by_mode[best], {
        "chosen_mode": best,
        "tune_risk": tune_risk,
        "variants": validation,
        "blank_proxies_microjy_per_pixel": blanks,
        "matched_blank_samples": blank_count,
        "psf_history": histories,
        "psf_oversampling": psfs[0].oversampling,
        "psf_mass_yx": [p.mass_yx.tolist() for p in psfs],
    }
