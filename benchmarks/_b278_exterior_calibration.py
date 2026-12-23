"""Calibrate B278 native stellar profiles and relative maps outside the scene."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull, QhullError, cKDTree
from scipy.special import ndtr

from benchmarks.audit_b278_anchor_support import reciprocal_pairs
from benchmarks.audit_b278_native_information import sky_in_frame, tangent_positions

FWHM_PER_SIGMA = np.sqrt(8 * np.log(2))


def stellar_response(xy, center, core, wing, wing_fraction):
    """Integrate centered detector-axis Gaussians over zero-based pixel squares."""
    displacement = xy - center

    def integrated(sigma):
        return (
            ndtr((displacement + 0.5) / sigma) - ndtr((displacement - 0.5) / sigma)
        ).prod(axis=1)

    return (1 - wing_fraction) * integrated(core) + wing_fraction * integrated(wing)


def _profile_star(xy, counts, seed, core, wing_extra, fraction, *, free_core=False):
    """Profile positive total amplitude and a local background plane."""
    plane = np.column_stack((np.ones(len(xy)), xy - seed))
    orthogonal = np.linalg.qr(plane, mode="reduced")[0]
    observed = counts - orthogonal @ (orthogonal.T @ counts)

    def profiled(parameters):
        sigma = parameters[2:] if free_core else core
        wing = np.hypot(sigma, wing_extra)
        template = stellar_response(xy, seed + parameters[:2], sigma, wing, fraction)
        source = template - orthogonal @ (orthogonal.T @ template)
        flux = max(0.0, np.dot(source, observed) / np.dot(source, source))
        return flux * source - observed, flux

    initial = np.r_[np.zeros(2), core] if free_core else np.zeros(2)
    lower = np.r_[[-1.5, -1.5], core * 0.5] if free_core else [-1.5, -1.5]
    upper = np.r_[[1.5, 1.5], core * 2.0] if free_core else [1.5, 1.5]
    fit = least_squares(
        lambda parameters: profiled(parameters)[0],
        initial,
        bounds=(lower, upper),
        x_scale="jac",
        max_nfev=32,
    )
    error, flux = profiled(fit.x)
    return fit, seed + fit.x[:2], flux, error


def _scale(frame, tangent):
    steps = 0.01 * np.vstack((np.eye(2), -np.eye(2)))
    native = sky_in_frame(frame, steps, tangent)
    return np.sqrt(abs(np.linalg.det((native[:2] - native[2:]) / 0.02)))


def _exterior(positions, inner, outer):
    distance = np.max(abs(positions), axis=1)
    return (distance > inner) & (distance < outer)


def _tile_keys(positions, side):
    return np.floor(positions / side).astype(int)


@dataclass
class _Guide:
    sky: np.ndarray
    peak: np.ndarray
    xy: np.ndarray
    counts: np.ndarray
    sky_noise: float
    snr: float


def _guides(frame, tangent, settings, core, scale):
    peaks = np.asarray(frame.peaks)
    positions = tangent_positions(frame, peaks, tangent)
    if len(peaks) < 2:
        raise ValueError(f"{frame.name}: too few provisional peaks")
    near = cKDTree(peaks)
    distances, _ = near.query(peaks, k=2)
    half = int(np.ceil(settings["stamp_radius_arcsec"] * scale))
    axis = np.arange(-half, half + 1)
    dx, dy = np.meshgrid(axis, axis)
    delta = np.column_stack((dx.ravel(), dy.ravel()))
    rim = np.linalg.norm(delta, axis=1) > 0.68 * half
    guides = []
    for i in np.flatnonzero(
        _exterior(positions, settings["exterior_arcsec"], settings["outer_arcsec"])
        & (distances[:, 1] > settings["isolation_fwhm"] * FWHM_PER_SIGMA * core[0])
    ):
        center = np.rint(peaks[i]).astype(int)
        if np.any(center - half < 0) or np.any(
            center + half >= np.array(frame.image.shape[::-1])
        ):
            continue
        xy = center + delta
        index = tuple(xy[:, ::-1].T)
        counts = frame.image[index].astype(float)
        live = frame.live[index] & np.isfinite(counts)
        # Exclude pixels assigned to a different provisional source.
        live &= near.query(xy)[1] == i
        central = np.linalg.norm(delta, axis=1) <= 1
        if (live & rim).sum() < 12 or not np.all(live[central]):
            continue
        background = counts[live & rim]
        level = np.median(background)
        noise = 1.4826 * np.median(abs(background - level))
        if noise <= 0:
            continue
        snr = (np.max(counts[central]) - level) / noise
        if snr >= settings["min_peak_snr"]:
            guides.append(
                _Guide(positions[i], peaks[i], xy[live], counts[live], noise, snr)
            )
    tiles = {}
    for guide in sorted(guides, key=lambda item: -item.snr):
        tile = tuple(_tile_keys(guide.sky, settings["tile_arcsec"]))
        members = tiles.setdefault(tile, [])
        if len(members) < settings["max_guides_per_tile"]:
            members.append(guide)
    return [guide for members in tiles.values() for guide in members]


def _quantiles(data):
    return {
        "median": float(np.median(data)),
        "p90": float(np.quantile(data, 0.9)),
    }


def _stars(frame, tangent, settings, fwhm, fraction):
    scale = _scale(frame, tangent)
    prior = np.full(2, fwhm * scale / FWHM_PER_SIGMA)
    extra = settings["wing_extra_sigma_arcsec"] * scale
    guides = _guides(frame, tangent, settings, prior, scale)
    usable, fits = [], []
    for guide in guides:
        fit, _, flux, _ = _profile_star(
            guide.xy, guide.counts, guide.peak, prior, extra, fraction, free_core=True
        )
        if fit.success and not np.any(fit.active_mask) and flux > 0:
            usable.append(guide)
            fits.append(fit.x[2:])
    positions = np.array([guide.sky for guide in usable]).reshape(-1, 2)
    tiles = _tile_keys(positions, settings["tile_arcsec"])
    held = tiles.sum(axis=1) % 2 == 1
    if min(held.sum(), (~held).sum()) < settings["min_guides"]:
        raise ValueError(
            f"{frame.name}: insufficient exterior stellar stamps "
            f"({(~held).sum()} training, {held.sum()} held)"
        )
    widths = np.asarray(fits)
    calibrated = np.median(widths[~held], axis=0)
    centers, results = [], []
    for sigma in (prior, calibrated):
        fit_centers, core_errors, sample_flux = [], [], []
        for guide in usable:
            _, position, flux, error = _profile_star(
                guide.xy, guide.counts, guide.peak, sigma, extra, fraction
            )
            fit_centers.append(position)
            core_zone = (
                np.linalg.norm(guide.xy - guide.peak, axis=1)
                <= FWHM_PER_SIGMA * prior[0]
            )
            core_errors.append(
                np.sqrt(np.mean(error[core_zone] ** 2)) / guide.sky_noise
            )
            sample_flux.append(flux)
        centers.append(tangent_positions(frame, np.array(fit_centers), tangent))
        results.append((np.array(core_errors), np.array(sample_flux)))
    return (
        {
            "core_sigma_xy_pixel": calibrated.tolist(),
            "prior_core_sigma_xy_pixel": prior.tolist(),
            "core_fwhm_xy_arcsec": (calibrated * FWHM_PER_SIGMA / scale).tolist(),
            "wing_sigma_xy_pixel": np.hypot(calibrated, extra).tolist(),
            "wing_fraction": fraction,
            "stellar_profiles": {
                "eligible": len(guides),
                "training": int((~held).sum()),
                "held": int(held.sum()),
                "training_tiles": len(np.unique(tiles[~held], axis=0)),
                "held_tiles": len(np.unique(tiles[held], axis=0)),
                "training_free_sigma_p16_p84_xy_pixel": np.quantile(
                    widths[~held], [0.16, 0.84], axis=0
                ).tolist(),
                "held_prior_core_rms_over_background": _quantiles(results[0][0][held]),
                "held_calibrated_core_rms_over_background": _quantiles(
                    results[1][0][held]
                ),
                "held_calibrated_to_prior_flux": _quantiles(
                    results[1][1][held] / results[0][1][held]
                ),
            },
        },
        positions,
        centers,
    )


def _design(positions):
    return np.column_stack((np.ones(len(positions)), positions))


def _coefficients(sky, delta, *, affine=False):
    translation = np.median(delta, axis=0)
    output = np.vstack((translation, np.zeros((2, 2))))
    if affine:
        x = _design(sky)
        seed_residual = delta - translation
        # Common radial noise scale for both axes suppresses ambiguous matches.
        noise = max(
            0.01,
            np.median(np.linalg.norm(seed_residual, axis=1)) / np.sqrt(2 * np.log(2)),
        )
        for _ in range(12):
            distance = np.linalg.norm(x @ output - delta, axis=1)
            weight = (1 + (distance / (2 * noise)) ** 2) ** -0.25
            output = np.linalg.lstsq(
                x * weight[:, None], delta * weight[:, None], rcond=None
            )[0]
    return output


def _contains_field(sky, field_half_side):
    if len(sky) < 3:
        return False
    corners = field_half_side * np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    try:
        equations = ConvexHull(sky).equations
    except QhullError:
        return False
    return bool(np.max(corners @ equations[:, :2].T + equations[:, 2]) <= 0)


def _select_registration(sky, delta, tiles, training, settings):
    choices = {"translation": _coefficients(sky[training], delta[training])}
    available = np.unique(tiles[training], axis=0)
    footprint = settings["exterior_arcsec"] / 2
    if len(available) < 5 or not _contains_field(sky[training], footprint):
        return "translation", choices["translation"], None
    affine_errors, translation_errors = [], []
    for tile in available:
        valid = training & (tiles == tile).all(axis=1)
        train = training & ~valid
        if not _contains_field(sky[train], footprint):
            continue
        for affine, group in ((False, translation_errors), (True, affine_errors)):
            model = _coefficients(sky[train], delta[train], affine=affine)
            group.append(
                np.linalg.norm(delta[valid] - _design(sky[valid]) @ model, axis=1)
            )
    if len(affine_errors) < 4:
        return "translation", choices["translation"], None
    scores = {
        "tiles": len(affine_errors),
        "translation": _quantiles(np.concatenate(translation_errors)),
        "affine": _quantiles(np.concatenate(affine_errors)),
    }
    preferred = all(
        scores["affine"][metric] < scores["translation"][metric]
        for metric in ("median", "p90")
    )
    if preferred:
        return (
            "affine",
            _coefficients(sky[training], delta[training], affine=True),
            scores,
        )
    return "translation", choices["translation"], scores


def _register(reference, target, settings):
    prior_ref, (fixed_ref, new_ref) = reference
    prior_target, (fixed_target, new_target) = target
    radius = settings["match_radius_arcsec"]
    pairs = reciprocal_pairs(prior_ref, prior_target, radius)
    ref, tar = pairs.T
    tiles = _tile_keys(prior_ref[ref], settings["tile_arcsec"])
    peer_tiles = _tile_keys(prior_target[tar], settings["tile_arcsec"])
    compatible = (tiles == peer_tiles).all(axis=1)
    ref, tar, tiles = ref[compatible], tar[compatible], tiles[compatible]
    held = tiles.sum(axis=1) % 2 == 1
    if min(held.sum(), (~held).sum()) < settings["min_guides"]:
        raise ValueError(
            f"insufficient reciprocal exterior guides "
            f"({(~held).sum()} training, {held.sum()} held)"
        )
    sky = new_ref[ref]
    delta = new_target[tar] - sky
    mode, coefficients, selection = _select_registration(
        sky, delta, tiles, ~held, settings
    )
    corrected = delta[held] - _design(sky[held]) @ coefficients
    old_fit = fixed_target[tar[held]] - fixed_ref[ref[held]]
    return {
        "registration_mode": mode,
        "registration_coefficients": coefficients.tolist(),
        "registration": {
            "training_pairs": int((~held).sum()),
            "held_pairs": int(held.sum()),
            "training_tiles": len(np.unique(tiles[~held], axis=0)),
            "held_tiles": len(np.unique(tiles[held], axis=0)),
            "training_model_selection": selection,
            "held_frozen_provisional_radius_arcsec": _quantiles(
                np.linalg.norm(prior_target[tar[held]] - prior_ref[ref[held]], axis=1)
            ),
            "held_frozen_fixed_psf_radius_arcsec": _quantiles(
                np.linalg.norm(old_fit, axis=1)
            ),
            "held_frozen_calibrated_psf_radius_arcsec": _quantiles(
                np.linalg.norm(delta[held], axis=1)
            ),
            "held_calibrated_psf_and_map_radius_arcsec": _quantiles(
                np.linalg.norm(corrected, axis=1)
            ),
            "held_mean_residual_xy_arcsec": corrected.mean(axis=0).tolist(),
            "held_controls_reciprocal": [
                len(
                    reciprocal_pairs(prior_ref[ref[held]], prior_target + shift, radius)
                )
                for shift in ((8, 0), (-8, 0), (0, 8), (0, -8))
            ],
        },
    }


def calibrate_exterior(frames, tangent, protocol):
    """Fit on alternating exterior sky cells and score the other cells.

    With east/north coordinates in arcsec, add `[1, east, north] @ coefficients`
    to the sky passed to the frozen tangent-to-native map. The W1 gauge is zero.
    """
    by_name = {}
    positions = {}
    settings = {
        "exterior_arcsec": 37.0,
        "outer_arcsec": 125.0,
        "stamp_radius_arcsec": 2.8,
        "tile_arcsec": 30.0,
        "isolation_fwhm": 1.8,
        "min_peak_snr": 12.0,
        "max_guides_per_tile": 22,
        "min_guides": 7,
        "match_radius_arcsec": 0.8,
        "wing_extra_sigma_arcsec": 1.25,
        **protocol.get("exterior_calibration", {}),
    }
    scene = protocol["scene"]
    for frame in frames:
        camera = ("w", "v").index(frame.camera)
        report, provisional, centers = _stars(
            frame,
            tangent,
            settings,
            scene["fit_fwhm_arcsec"][camera],
            scene["fit_wing_fraction"],
        )
        by_name[frame.name] = report
        positions[frame.name] = (provisional, centers)
    by_name["w1"].update(
        registration_mode="reference",
        registration_coefficients=np.zeros((3, 2)).tolist(),
    )
    for name, position in positions.items():
        if name != "w1":
            try:
                by_name[name].update(_register(positions["w1"], position, settings))
            except ValueError as error:
                raise ValueError(f"{name}: {error}") from error
    return {
        "settings": settings,
        "reference_frame": "w1",
        "registration_sign": "add [1, east_arcsec, north_arcsec] @ coefficients to frozen forward sky",
        "frames": by_name,
    }
