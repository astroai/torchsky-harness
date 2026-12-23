"""Assemble shared, tile-held native guide stamps outside the B278 science field."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from benchmarks._b278_exterior_calibration import (
    _contains_field,
    _exterior,
    _guides,
    _scale,
    _tile_keys,
)
from benchmarks._b278_flexible_fit import Stamp
from benchmarks.audit_b278_anchor_support import reciprocal_pairs
from benchmarks.audit_b278_native_information import tangent_positions
from benchmarks.bench_b278_injection_stress import corrected_map

STAMP_RADIUS_PIXEL = 7.5
MIN_STAMP_PIXELS = 80


@dataclass(frozen=True)
class GuideData:
    train: tuple[Stamp, ...]
    held: tuple[Stamp, ...]
    diagnostics: dict


@dataclass(frozen=True)
class _NativeGuide:
    sky: np.ndarray
    xy: np.ndarray
    counts: np.ndarray
    snr: float
    noise: float


def _raw_to_common(raw, coefficients):
    """Invert the frozen affine offset on the tangent plane."""
    linear = np.eye(2) + coefficients[1:]
    return np.linalg.solve(linear.T, (raw - coefficients[0]).T).T


def _native_guides(frame, tangent, settings, response):
    coefficients = np.asarray(response["registration_coefficients"])
    candidates = _guides(
        frame,
        tangent,
        settings,
        np.asarray(response["prior_core_sigma_xy_pixel"]),
        _scale(frame, tangent),
    )
    # Limit the fitted footprint and use the outer pixels for its local noise scale.
    radii = [np.linalg.norm(guide.xy - guide.peak, axis=1) for guide in candidates]
    sky_anchors = _raw_to_common(
        np.asarray([guide.sky for guide in candidates]).reshape(-1, 2), coefficients
    )
    if not candidates:
        raise ValueError(f"{frame.name}: no exterior flexible guide candidates")
    pixels = np.concatenate([guide.xy for guide in candidates])
    boundaries = np.cumsum([len(guide.xy) for guide in candidates])[:-1]
    pixel_positions = np.split(
        _raw_to_common(tangent_positions(frame, pixels, tangent), coefficients),
        boundaries,
    )
    outer = settings["outer_arcsec"]
    inner = settings["exterior_arcsec"]
    side = settings["tile_arcsec"]
    kept = []
    for guide, sky, radius, pixel_sky in zip(
        candidates, sky_anchors, radii, pixel_positions, strict=True
    ):
        tile = _tile_keys(sky, side)
        if not np.array_equal(tile, _tile_keys(guide.sky, side)):
            continue
        if not _exterior(sky[None], inner, outer)[0]:
            continue
        support = _exterior(pixel_sky, inner, outer) & np.all(
            _tile_keys(pixel_sky, side) == tile, axis=1
        )
        live = support & (radius <= STAMP_RADIUS_PIXEL)
        rim = support & (radius >= 0.68 * STAMP_RADIUS_PIXEL)
        if live.sum() < MIN_STAMP_PIXELS or rim.sum() < 12:
            continue
        background = guide.counts[rim]
        level = np.median(background)
        noise = float(1.4826 * np.median(np.abs(background - level)))
        if noise <= 0:
            continue
        counts = (guide.counts[live] - level) / noise
        snr = (np.max(guide.counts[radius <= 1.5]) - level) / noise
        if snr >= settings["min_peak_snr"]:
            kept.append(_NativeGuide(sky, guide.xy[live], counts, float(snr), noise))
    return kept


def _select_groups(sky, tiles, quality, eligible, limit):
    """Prioritize unused tiles, then maximize spacing from the selected anchors."""
    remaining = list(np.flatnonzero(eligible))
    chosen = []
    coverage = {}
    while remaining and len(chosen) < limit:

        def rank(i):
            tile_count = coverage.get(tuple(tiles[i]), 0)
            separation = (
                np.min(np.sum((sky[chosen] - sky[i]) ** 2, axis=1)) if chosen else 0.0
            )
            return -tile_count, separation, quality[i]

        i = max(remaining, key=rank)
        chosen.append(i)
        remaining.remove(i)
        tile = tuple(tiles[i])
        coverage[tile] = coverage.get(tile, 0) + 1
    return np.array(chosen, dtype=int)


def _stamp_geometry(frame, tangent, response, anchors):
    step = 0.01
    displacement = np.vstack((np.zeros((1, 2)), step * np.eye(2), -step * np.eye(2)))
    native = corrected_map(
        frame, (anchors[:, None] + displacement).reshape(-1, 2), tangent, response
    ).reshape(-1, 5, 2)
    jacobian = ((native[:, 1:3] - native[:, 3:]) / (2 * step)).transpose(0, 2, 1)
    return native[:, 0], jacobian


def build_guide_stamps(frames, tangent, calibration, *, stars_per_fold=12):
    """Build reciprocal W1-anchored groups from every frozen native exposure.

    Set `frame.correction` to the frozen coarse alignment before calling this
    function. The frozen per-exposure affine is applied for all nominal centers
    and Jacobians. The split uses the historical 30-arcsec checkerboard so that
    shifted detector detections of one source cannot enter both folds.
    """
    settings = calibration["settings"]
    names = [frame.name for frame in frames]
    reference = names.index(calibration["reference_frame"])
    guides = [
        _native_guides(frame, tangent, settings, calibration["frames"][frame.name])
        for frame in frames
    ]
    positions = [np.asarray([g.sky for g in gs]).reshape(-1, 2) for gs in guides]
    anchors = positions[reference]
    tile_side = settings["tile_arcsec"]
    tiles = _tile_keys(anchors, tile_side)
    n = len(anchors)
    matches = np.full((n, len(frames)), -1, dtype=int)
    matches[:, reference] = np.arange(n)
    for e, coordinates in enumerate(positions):
        if e == reference:
            continue
        ref, target = reciprocal_pairs(
            anchors, coordinates, settings["match_radius_arcsec"]
        ).T
        same_tile = (tiles[ref] == _tile_keys(coordinates[target], tile_side)).all(
            axis=1
        )
        matches[ref[same_tile], e] = target[same_tile]
    complete = np.all(matches >= 0, axis=1)
    quality = np.zeros(n)
    quality[complete] = [
        min(guides[e][i].snr for e, i in enumerate(group))
        for group in matches[complete]
    ]
    held = tiles.sum(axis=1) % 2 == 1
    selected = {
        "train": _select_groups(
            anchors, tiles, quality, complete & ~held, stars_per_fold
        ),
        "held": _select_groups(
            anchors, tiles, quality, complete & held, stars_per_fold
        ),
    }
    available = {
        "train": int((complete & ~held).sum()),
        "held": int((complete & held).sum()),
    }
    if any(len(ids) != stars_per_fold for ids in selected.values()):
        raise ValueError(
            f"B278 needs {stars_per_fold} complete guides per fold; found {available}"
        )
    stamps = {}
    split = {}
    for label, group in selected.items():
        sky = anchors[group]
        data = []
        by_frame = {}
        for e, frame in enumerate(frames):
            response = calibration["frames"][frame.name]
            center, jacobian = _stamp_geometry(frame, tangent, response, sky)
            native = [guides[e][i] for i in matches[group, e]]
            for i, guide in enumerate(native):
                data.append(
                    Stamp(
                        e,
                        guide.xy - center[i],
                        guide.counts,
                        jacobian[i],
                        sky[i],
                        int(group[i]),
                    )
                )
            separation = np.linalg.norm(positions[e][matches[group, e]] - sky, axis=1)
            by_frame[frame.name] = {
                "stamp_count": len(native),
                "total_live_pixels": sum(len(guide.xy) for guide in native),
                "stamp_live_pixels_min_max": [
                    min(len(g.xy) for g in native),
                    max(len(g.xy) for g in native),
                ],
                "median_rim_noise_detector_counts": float(
                    np.median([g.noise for g in native])
                ),
                "median_peak_snr": float(np.median([g.snr for g in native])),
                "nominal_match_p90_arcsec": float(np.quantile(separation, 0.9)),
            }
        stamps[label] = tuple(data)
        split[label] = {
            "star_ids": group.tolist(),
            "sky_east_north_arcsec": sky.tolist(),
            "tiles_east_north": np.unique(tiles[group], axis=0).tolist(),
            "hull_contains_central_22arcsec_half_side": _contains_field(sky, 22.0),
            "frames": by_frame,
        }
    return GuideData(
        stamps["train"],
        stamps["held"],
        {
            "reference_frame": names[reference],
            "normalization": "subtract each exterior rim median and divide by its MAD noise",
            "exterior_arcsec": settings["exterior_arcsec"],
            "tile_arcsec": tile_side,
            "matching_tolerance_arcsec": settings["match_radius_arcsec"],
            "max_stamp_radius_pixel": STAMP_RADIUS_PIXEL,
            "isolated_candidate_counts": dict(
                zip(names, map(len, guides), strict=True)
            ),
            "complete_candidate_group_counts": available,
            "folds": split,
        },
    )
