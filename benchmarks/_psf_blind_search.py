"""Find an unknown number of stars from native images with a fixed shared PSF.

The first three dithers generate and fit proposals. The fourth ranks those fits
by Gaussian pixel likelihood and a per-source penalty. A fifth dither can be
passed separately to ``predict_scene`` for an independent prediction score.

This is a bounded search, with at most five sources and one growing fit per
count. A full-field half-pixel matched-filter bank proposes additions. A local
split scan tests eight orientations per fitted source, accounting for the
nuisance tangent space of the existing fit. Both scans use a permissive
2.8-sigma training screen (a one-sided Gaussian tail of about 0.26% before
searching over positions). The most
training-supported addition and split at each step get separate joint fits.
Removing the least supported source and merging the closest pair within 3 px
supply alternate lower-count fits. Every retained fit is scored on the fourth
dither. Grid spacing, screening, and the source cap bound work and can miss
faint or hard-to-resolve components.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

TRAIN_DITHERS = 3
MAX_SOURCES = 5
TRAIN_SCREEN_SIGMA = 2.8
GRID_STEP_PX = 0.5
MERGE_RADIUS_PX = 3.0
SPLIT_SEPARATION_PX = 1.8
SPLIT_DIRECTIONS = 8
SPLIT_FRACTION = 0.25
MAX_FIT_EVALUATIONS = 45

_TEMPLATE_BATCH = 32
_SIMILAR_SEED_RADIUS_PX = 0.45
_DERIVATIVE_STEP_PX = 1e-4

Profile = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class TemplateBank:
    shape: tuple[int, int]
    dithers: np.ndarray
    pixel_xy: np.ndarray
    positions: np.ndarray
    unit_templates: np.ndarray
    norms: np.ndarray


@dataclass
class _Fit:
    stars: np.ndarray
    background: float
    residual: np.ndarray
    jacobian: np.ndarray
    active_bounds: np.ndarray
    proposal: str
    status: str
    evaluations: int

    @property
    def train_chi2(self):
        return float(self.residual @ self.residual)


def _pixel_centers(dithers, shape):
    y, x = np.indices(shape, dtype=float)
    xy = np.stack((x, y), axis=-1).reshape(-1, 2)
    return (xy[None] - dithers[:, None]).reshape(-1, 2)


def _profiles(profile, positions, pixel_xy):
    return profile(pixel_xy[None] - positions[:, None])


def build_bank(profile: Profile, dithers, shape) -> TemplateBank:
    """Cache full-field training templates for a fixed response and footprint."""
    shape = tuple(shape)
    dithers = np.asarray(dithers, dtype=float)
    if len(shape) != 2 or min(shape) < 2:
        raise ValueError("shape must give a native height and width of at least two")
    if dithers.shape not in ((TRAIN_DITHERS, 2), (TRAIN_DITHERS + 1, 2)):
        raise ValueError(
            "provide three training offsets and at most one selection offset"
        )
    training = dithers[:TRAIN_DITHERS].copy()
    if not np.isfinite(training).all():
        raise ValueError("training offsets must be finite")
    height, width = shape
    x = np.arange(0, width - 1 + GRID_STEP_PX, GRID_STEP_PX)
    y = np.arange(0, height - 1 + GRID_STEP_PX, GRID_STEP_PX)
    positions = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    pixel_xy = _pixel_centers(training, shape)
    templates = np.empty((len(positions), len(pixel_xy)))
    for begin in range(0, len(positions), _TEMPLATE_BATCH):
        end = begin + _TEMPLATE_BATCH
        templates[begin:end] = _profiles(profile, positions[begin:end], pixel_xy)
    if not np.isfinite(templates).all():
        raise ValueError("the PSF must give finite native pixel fractions")
    # Project out the fitted constant sky before computing matched-filter S/N.
    templates -= templates.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(templates, axis=1)
    np.divide(templates, norms[:, None], out=templates, where=norms[:, None] > 0)
    return TemplateBank(shape, training, pixel_xy, positions, templates, norms)


def predict_scene(scene, dithers, profile: Profile, shape) -> np.ndarray:
    """Predict native pixels from the fitted sky and full-response stellar fluxes."""
    dithers = np.asarray(dithers, dtype=float)
    pixel_xy = _pixel_centers(dithers, shape)
    prediction = np.full(len(pixel_xy), scene["background"], dtype=float)
    if scene["sources"]:
        stars = np.array([[s["x_px"], s["y_px"], s["flux"]] for s in scene["sources"]])
        prediction += stars[:, 2] @ _profiles(profile, stars[:, :2], pixel_xy)
    return prediction.reshape((len(dithers), *shape))


def _blank(target, noise):
    background = float(target.mean())
    return _Fit(
        np.empty((0, 3)),
        background,
        (target - background) / noise,
        np.full((len(target), 1), 1 / noise),
        np.zeros(1, dtype=int),
        "blank",
        "analytic",
        0,
    )


def _fit(target, profile, bank, noise, initial, background, proposal):
    n = len(initial)
    max_x, max_y = bank.shape[1] - 1, bank.shape[0] - 1
    lower = [0, 0, 0] * n + [-np.inf]
    upper = [max_x, max_y, np.inf] * n + [np.inf]

    def residual(parameters):
        stars = parameters[:-1].reshape(-1, 3)
        values = _profiles(profile, stars[:, :2], bank.pixel_xy)
        return (stars[:, 2] @ values + parameters[-1] - target) / noise

    def jacobian(parameters):
        stars = parameters[:-1].reshape(-1, 3)
        positions = stars[:, :2]
        shifts = _DERIVATIVE_STEP_PX * np.array(
            [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]]
        )
        shifted = (positions[None] + shifts[:, None]).reshape(-1, 2)
        mass, xp, xm, yp, ym = _profiles(profile, shifted, bank.pixel_xy).reshape(
            len(shifts), n, len(target)
        )
        scale = stars[:, 2, None] / (2 * _DERIVATIVE_STEP_PX * noise)
        jac = np.full((len(target), 3 * n + 1), 1 / noise)
        jac[:, 0:-1:3] = ((xp - xm) * scale).T
        jac[:, 1:-1:3] = ((yp - ym) * scale).T
        jac[:, 2:-1:3] = mass.T / noise
        return jac

    solution = least_squares(
        residual,
        np.r_[initial.ravel(), background],
        jac=jacobian,
        bounds=(lower, upper),
        x_scale="jac",
        max_nfev=MAX_FIT_EVALUATIONS,
        ftol=1e-7,
    )
    if solution.status < 0 or not (
        np.isfinite(solution.x).all()
        and np.isfinite(solution.fun).all()
        and np.isfinite(solution.jac).all()
    ):
        raise RuntimeError(f"{proposal} fit failed: {solution.message}")
    return _Fit(
        solution.x[:-1].reshape(-1, 3),
        float(solution.x[-1]),
        -solution.fun,
        solution.jac,
        solution.active_mask,
        proposal,
        "converged" if solution.success else "iteration_limit",
        solution.nfev,
    )


def _add(fit, bank, noise):
    scores = bank.unit_templates @ fit.residual
    eligible = bank.norms > 0
    if len(fit.stars):
        offsets = bank.positions[:, None] - fit.stars[None, :, :2]
        eligible &= (
            np.square(offsets).sum(axis=-1).min(axis=1) >= _SIMILAR_SEED_RADIUS_PX**2
        )
    scores[~eligible] = -np.inf
    best = int(np.argmax(scores))
    if scores[best] < TRAIN_SCREEN_SIGMA:
        return None
    flux = noise * scores[best] / bank.norms[best]
    return np.vstack((fit.stars, [*bank.positions[best], flux]))


def _standardized_svd(jacobian):
    column_norms = np.linalg.norm(jacobian, axis=0)
    scales = np.where(column_norms > 0, column_norms, 1.0)
    u, s, vt = np.linalg.svd(jacobian / scales, full_matrices=False)
    keep = s > s[0] * np.sqrt(np.finfo(float).eps)
    return u, s, vt, scales, keep


def _split(fit, profile, bank, noise):
    angles = 2 * np.pi * np.arange(SPLIT_DIRECTIONS) / SPLIT_DIRECTIONS
    delta = SPLIT_SEPARATION_PX * np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    centers = fit.stars[:, None, :2]
    limit = np.array(bank.shape[::-1]) - 1
    near = np.clip(centers - SPLIT_FRACTION * delta, 0, limit)
    far = np.clip(centers + (1 - SPLIT_FRACTION) * delta, 0, limit)
    n = len(fit.stars)
    samples = np.concatenate((near.reshape(-1, 2), far.reshape(-1, 2)))
    near_psf, far_psf = _profiles(profile, samples, bank.pixel_xy).reshape(
        2, n, SPLIT_DIRECTIONS, -1
    )
    parent_psf = (fit.jacobian[:, 2:-1:3].T * noise)[:, None]
    replacements = (1 - SPLIT_FRACTION) * near_psf + SPLIT_FRACTION * far_psf
    perturbations = (replacements - parent_psf).reshape(n * SPLIT_DIRECTIONS, -1)

    # Fit linearized changes in the existing sky, positions and fluxes before
    # measuring the incremental direction. A bright close neighbor is hard to
    # see against the original template but can be distinct in this residual.
    u, _, _, _, keep = _standardized_svd(fit.jacobian)
    nuisance = u[:, keep]
    projected = perturbations - (perturbations @ nuisance) @ nuisance.T
    norms = np.linalg.norm(projected, axis=1)
    correlation = projected @ fit.residual
    separated = np.linalg.norm(near - far, axis=-1).ravel() >= _SIMILAR_SEED_RADIUS_PX
    eligible = separated & (norms > np.finfo(float).eps)
    amplitudes = np.zeros_like(norms)
    np.divide(noise * correlation, norms**2, out=amplitudes, where=eligible)
    amplitudes = np.clip(amplitudes, 0, np.repeat(fit.stars[:, 2], SPLIT_DIRECTIONS))
    change = np.maximum(
        2 * correlation * amplitudes / noise - (norms * amplitudes / noise) ** 2, 0
    )
    best = int(np.argmax(change))
    if change[best] < TRAIN_SCREEN_SIGMA**2:
        return None
    parent, direction = divmod(best, SPLIT_DIRECTIONS)
    child_flux = SPLIT_FRACTION * amplitudes[best]
    initial = fit.stars.copy()
    center, parent_flux = initial[parent, :2], initial[parent, 2]
    child_center = far[parent, direction]
    center[:] = np.clip(
        center + (child_flux / (parent_flux - child_flux)) * (center - child_center),
        0,
        limit,
    )
    initial[parent, 2] -= child_flux
    return np.vstack((initial, [*child_center, child_flux]))


def _flux_uncertainties(fit):
    _, s, vt, scales, keep = _standardized_svd(fit.jacobian)
    if len(s) != fit.jacobian.shape[1] or not np.all(keep):
        return [None] * len(fit.stars)
    sigma = np.linalg.norm(vt / s[:, None], axis=0) / scales
    return [
        None if np.any(bounds) or not np.isfinite(value) else float(value)
        for value, bounds in zip(
            sigma[2:-1:3], fit.active_bounds[:-1].reshape(-1, 3), strict=True
        )
    ]


def _pruned(fit):
    # Rank removals by their change in pixel chi-square before a joint refit.
    components = fit.jacobian[:, 2:-1:3].T * fit.stars[:, 2, None]
    components -= components.mean(axis=1, keepdims=True)
    change = np.square(components).sum(axis=1) + 2 * components @ fit.residual
    weakest = int(np.argmin(change))
    yield "remove", np.delete(fit.stars, weakest, axis=0)

    first, second = np.triu_indices(len(fit.stars), k=1)
    separation2 = np.square(fit.stars[first, :2] - fit.stars[second, :2]).sum(axis=1)
    best = int(np.argmin(separation2))
    if separation2[best] <= MERGE_RADIUS_PX**2:
        left, right = first[best], second[best]
        pair = fit.stars[[left, right]]
        flux = pair[:, 2].sum()
        centroid = pair[:, 2] @ pair[:, :2] / flux
        merged = np.delete(fit.stars, right, axis=0)
        merged[left] = [*centroid, flux]
        yield "merge", merged


def search_path(pixels, dithers, profile: Profile, bank: TemplateBank, noise):
    """Return training-only candidate fits, ordered by source count, with selection scores."""
    pixels = np.asarray(pixels, dtype=float)
    dithers = np.asarray(dithers, dtype=float)
    if pixels.shape != (TRAIN_DITHERS + 1, *bank.shape) or dithers.shape != (
        TRAIN_DITHERS + 1,
        2,
    ):
        raise ValueError(
            "search requires three train dithers followed by one selection dither"
        )
    if not np.isfinite(pixels).all() or not np.isfinite(dithers).all():
        raise ValueError("pixels and dither offsets must be finite")
    if not np.isfinite(noise) or noise <= 0:
        raise ValueError(
            "noise must be a positive finite Gaussian pixel standard deviation"
        )
    if not np.array_equal(dithers[:TRAIN_DITHERS], bank.dithers):
        raise ValueError("template bank offsets must match the training dithers")

    target = pixels[:TRAIN_DITHERS].ravel()
    parent = _blank(target, noise)
    fits = [parent]
    for count in range(1, MAX_SOURCES + 1):
        seeds = [("add", _add(parent, bank, noise))]
        if count > 1:
            seeds.append(("split", _split(parent, profile, bank, noise)))
        improved = [
            _fit(target, profile, bank, noise, initial, parent.background, proposal)
            for proposal, initial in seeds
            if initial is not None
        ]
        improved = [f for f in improved if f.train_chi2 < parent.train_chi2]
        if not improved:
            break
        fits.extend(improved)
        parent = min(improved, key=lambda fit: fit.train_chi2)
        if count > 1:
            fits.extend(
                _fit(target, profile, bank, noise, initial, parent.background, proposal)
                for proposal, initial in _pruned(parent)
            )

    path = []
    for fit in sorted(fits, key=lambda f: len(f.stars)):
        sources = [
            {
                "x_px": float(x),
                "y_px": float(y),
                "flux": float(flux),
                "flux_sigma": sigma,
            }
            for (x, y, flux), sigma in zip(
                fit.stars, _flux_uncertainties(fit), strict=True
            )
        ]
        scene = {
            "sources": sorted(
                sources, key=lambda s: (-s["flux"], s["x_px"], s["y_px"])
            ),
            "background": fit.background,
            "train_chi2": fit.train_chi2,
            "proposal": fit.proposal,
            "fit_status": fit.status,
            "fit_evaluations": fit.evaluations,
        }
        prediction = predict_scene(scene, dithers[TRAIN_DITHERS:], profile, bank.shape)
        residual = (pixels[TRAIN_DITHERS:] - prediction) / noise
        scene["selection_chi2"] = float(np.square(residual).sum())
        path.append(scene)
    return path


def select_scene(path, penalty):
    """Use selection chi-square plus a count penalty, breaking ties by count then path order."""
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError("the per-source penalty must be finite and nonnegative")
    return min(
        path,
        key=lambda scene: (
            scene["selection_chi2"] + penalty * len(scene["sources"]),
            len(scene["sources"]),
        ),
    )
