"""Measure forced pair recovery on reserved native-pixel backgrounds."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace

import numpy as np
import torch

from benchmarks.bench_psf_m92_wings import LibraryResponse
from benchmarks.bench_psf_native_transfer import (
    APERTURE,
    _design,
    _optical_columns,
    fit_flux,
)
from torchsky.map.operators.epsf import NativePixelStamp


MASK_RADII = (0.0, 1.5, 2.5, 3.5)
MIN_SCENE_SEPARATION = 0.25
PLACEMENT = (
    "First feasible slot on a fixed 7x7 lattice of off-grid offsets in the "
    "shared patch frame, visited in cyclic order from 11 times the patch "
    "index. Accept only pairs with complete native aperture-10 geometry, "
    "subpixel centers, and at least 0.25 native pixel from the frozen scene. "
    "Selection uses coordinates only, without the reserved pixel values, "
    "variance, masks, or model fits."
)


def jittered_reference(optics, axis):
    """Average equal, opposite one-sample pointing offsets on the optical grid."""
    model, sampling = optics
    oriented = np.moveaxis(model, axis, 0)
    shifted = np.zeros(tuple(size + 2 for size in oriented.shape), dtype=oriented.dtype)
    shifted[:-2, 1:-1] = 0.5 * oriented
    shifted[2:, 1:-1] += 0.5 * oriented
    return np.moveaxis(shifted, 0, axis), sampling


def _pair_parameters(injection_index):
    stratum, replicate = injection_index % 9, injection_index // 9
    contrast_index, separation_index = divmod(stratum, 3)
    separation = (1.2, 1.8, 2.6)[separation_index]
    contrast = (0.08, 0.18, 0.35)[contrast_index]
    primary_flux = (20.0, 35.0, 60.0)[
        (contrast_index + separation_index + replicate) % 3
    ]
    return separation, contrast, primary_flux


def _pair_locations(stamp, transform, scene, patch_index, separation):
    axis = torch.arange(-3, 4, dtype=scene.dtype, device=scene.device) * 1.25
    slots = torch.cartesian_prod(axis + 0.19, axis - 0.31)
    slots = torch.roll(slots, shifts=-(11 * patch_index % len(slots)), dims=0)
    direction = scene.new_tensor(((1, 0), (0, 1), (-1, 0), (0, -1))[patch_index % 4])
    candidates = torch.stack((slots, slots + separation * direction), dim=1)
    native = transform(candidates.reshape(-1, 2)).reshape_as(candidates)
    anchors = (native + 0.5).floor()
    low, high = stamp.pixel_xy[0, 0], stamp.pixel_xy[-1, -1]
    fits_stamp = ((anchors - APERTURE >= low) & (anchors + APERTURE <= high)).all(
        dim=(1, 2)
    )
    off_grid = ((native - anchors).abs().amax(dim=-1) > 1e-6).all(dim=1)
    distance = torch.linalg.vector_norm(native[:, :, None] - transform(scene), dim=-1)
    distinct = (distance >= MIN_SCENE_SEPARATION).all(dim=(1, 2))
    feasible = torch.nonzero(fits_stamp & off_grid & distinct).flatten()
    if not len(feasible):
        raise ValueError(f"patch {patch_index} has no feasible fixed injection slot")
    slot = feasible[0]
    return candidates[slot], native[slot]


def score_injections(
    stamp: NativePixelStamp,
    transform: Callable[[torch.Tensor], torch.Tensor],
    scene_positions: torch.Tensor,
    response: LibraryResponse,
    optics: tuple[np.ndarray, int],
    coeffs: Mapping[str, np.ndarray],
    patch_index: int,
    *,
    injection_index: int,
) -> dict:
    """Force the same real and added positions in both arms of each mask case."""
    separation, contrast, primary_flux = _pair_parameters(injection_index)
    pair, pair_native = _pair_locations(
        stamp, transform, scene_positions, patch_index, separation
    )
    locations = torch.cat((pair, scene_positions))
    expected_delta = np.zeros(len(locations))
    expected_delta[:2] = (primary_flux, primary_flux * contrast)

    # Build templates from the empirical library only. Generate the common
    # treatment separately from the oversampled optical reference, normalized
    # on the full radius-10 aperture before any native pixel mask is applied.
    observed = _design(stamp, transform, locations, response)
    sources_native = transform(locations).numpy()
    signal = (
        _optical_columns(*optics, observed.xy, pair_native.numpy()) @ expected_delta[:2]
    )
    distance2 = np.square(observed.xy - sources_native[0]).sum(axis=1)
    rows = []
    for radius in MASK_RADII:
        keep = (
            np.ones(len(observed.xy), dtype=bool)
            if radius == 0
            else distance2 > radius**2
        )
        retained = int(keep.sum())
        if retained <= len(locations):
            raise ValueError(
                f"patch {patch_index} has too few pixels at radius {radius}"
            )
        control = replace(
            observed,
            baseline=observed.baseline[keep],
            relative=observed.relative[keep],
            pixel_var=observed.pixel_var[keep],
            target=observed.target[keep],
            xy=observed.xy[keep],
        )
        treated = replace(control, target=control.target + signal[keep])
        for model_id, coeff in coeffs.items():
            control_flux, control_chi2 = fit_flux([control], coeff)
            treated_flux, treated_chi2 = fit_flux([treated], coeff)
            paired_flux = treated_flux - control_flux
            for index, role in enumerate(
                ("primary", "companion", *(("unchanged_scene",) * len(scene_positions)))
            ):
                error = float(paired_flux[index] - expected_delta[index])
                rows.append(
                    {
                        "patch_index": patch_index,
                        "model": model_id,
                        "source_index": index,
                        "source_role": role,
                        "was_injected": index < 2,
                        "local_xy": locations[index].tolist(),
                        "native_xy_zero_based": sources_native[index].tolist(),
                        "primary_core_mask_radius_pixel": radius,
                        "retained_pixels": retained,
                        "newly_masked_pixels": len(observed.xy) - retained,
                        "expected_delta_flux_ujy": float(expected_delta[index]),
                        "control_flux_ujy": float(control_flux[index]),
                        "injected_fit_flux_ujy": float(treated_flux[index]),
                        "paired_flux_ujy": float(paired_flux[index]),
                        "paired_flux_error_ujy": error,
                        "paired_fractional_error": float(error / expected_delta[index])
                        if index < 2
                        else None,
                        "positive_control_fit": bool(control_flux[index] > 0),
                        "positive_injected_fit": bool(treated_flux[index] > 0),
                        "control_chi2": control_chi2,
                        "injected_chi2": treated_chi2,
                    }
                )
    return {
        "protocol": {
            "injection_index": injection_index,
            "placement": PLACEMENT,
            "primary_core_mask_radii_pixel": list(MASK_RADII),
            "pair_native_separation_pixel": float(
                torch.linalg.vector_norm(pair_native[1] - pair_native[0])
            ),
            "companion_to_primary_flux_ratio": contrast,
            "flux_unit": "microJy in a 10-native-pixel radius aperture",
            "signal": "Area-overlap integrated oversampled STScI optical reference",
            "noise": (
                "Deterministic calibrated image-level additive signal. Both arms "
                "retain the same original background noise realization and variance."
            ),
            "control": (
                "Radius zero uses the unchanged background. At each radius both "
                "arms fit the same retained pixels, one free background level, and "
                "the same forced pair and frozen real-scene positions."
            ),
        },
        "rows": rows,
    }
