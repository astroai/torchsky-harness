"""Paired native-pixel observations with a controlled camera-roll intervention."""

from __future__ import annotations

import numpy as np

from . import _psf_blind_fixture as blind
from .bench_psf_crowded import DITHERS, NOISE, SIZE, XY, true_response

SEED = {"development": 4209639856936399475, "evaluation": 2848132203557011638}
STRATA = blind.STRATA
PLACEMENTS = {
    "development": ("edge", "edge", "corner", "corner", "interior", "interior"),
    "evaluation": (
        "edge",
        "edge",
        "corner",
        "corner",
        "interior",
        "interior",
        "interior",
        "interior",
    ),
}
N_FIELDS = {
    partition: len(STRATA) * len(places) for partition, places in PLACEMENTS.items()
}
ROLLS_DEG = {"fixed": (0, 0, 0, 0, 0), "roll90": (0, 0, 0, 90, 90)}
_FIELD_CENTER = (SIZE - 1) / 2
_COMMON_FRAMES = 3


def _quarter_turns(angle_deg):
    if angle_deg % 90 != 0:
        raise ValueError("square native pixels require roll in multiples of 90 degrees")
    return int(angle_deg // 90) % 4


def _rotate_xy(offsets, turns):
    turns %= 4
    if turns == 0:
        return offsets
    if turns == 2:
        return -offsets
    x, y = offsets[..., 0], offsets[..., 1]
    return np.stack((-y, x) if turns == 1 else (y, -x), axis=-1)


def rotated_response(profile, angle_deg):
    """Evaluate a native detector PSF on offsets expressed in common sky pixels.

    Positive roll maps the detector x-axis toward the sky y-axis in the stored
    numeric coordinates. At +90 degrees a sky offset (x, y) maps to (y, -x)
    on the detector. Quarter turns exchange unit-square pixel axes exactly.
    """
    turns = _quarter_turns(angle_deg)
    if not turns:
        return profile

    def evaluate(offsets):
        return profile(_rotate_xy(np.asarray(offsets), -turns))

    return evaluate


def _native_exposure(centers, fluxes, dither, sky, sky_noise, profile, turns):
    """Render source and noise in detector (y, x) pixel order."""
    sky_dithered = centers + dither
    detector_centers = _FIELD_CENTER + _rotate_xy(sky_dithered - _FIELD_CENTER, -turns)
    response = profile(XY[None] - detector_centers[:, None, None])
    captured = response.sum(axis=(-2, -1))
    signal = (response * fluxes[:, None, None]).sum(axis=0)
    native_noise = np.rot90(sky_noise, k=turns)
    return signal + sky + native_noise, captured


def _rng(seed, *address):
    return np.random.default_rng(np.random.SeedSequence([seed, *address]))


def _field_design(partition, index):
    seed = SEED[partition]
    if not 0 <= index < N_FIELDS[partition]:
        raise IndexError(f"field index {index} is outside {partition}")
    placement_index, stratum_index = divmod(
        int(_rng(seed, 0).permutation(N_FIELDS[partition])[index]), len(STRATA)
    )
    stratum = STRATA[stratum_index]
    placement = PLACEMENTS[partition][placement_index]
    if stratum == "blank":
        return stratum, "blank", "none", 0
    if stratum in ("single", "asymmetric_single"):
        flip = _rng(seed, 3, placement_index, 1).integers(2)
        asymmetric = (stratum == "asymmetric_single") ^ bool(flip)
        stratum = "asymmetric_single" if asymmetric else "single"
    else:
        flip = _rng(seed, 3, placement_index // 2, stratum_index).integers(2)
        asymmetric = bool(placement_index % 2) ^ bool(flip)
    state = "asymmetric" if asymmetric else "ordinary"
    layout = 0
    if stratum == "three_or_more":
        # The reused geometry helper adds a fourth star for layout index 2.
        # Balance multiplicity separately from PSF state and source placement.
        order = _rng(seed, 4).permutation(len(PLACEMENTS[partition]))
        layout = 2 * int(order[placement_index] < len(order) // 2)
    return stratum, placement, state, layout


def simulate(partition, index):
    """Return paired experiments in common sky pixel order and separate truth."""
    stratum, placement, psf_state, layout = _field_design(partition, index)
    seed = SEED[partition]
    rng = _rng(seed, 1, index)
    background = rng.uniform(*blind.BACKGROUND_RANGE)
    noise = _rng(seed, 2, index).normal(0, NOISE, (len(DITHERS), SIZE, SIZE))
    separation, ratio = None, None
    centers = np.empty((0, 2))
    fluxes = np.empty(0)
    if stratum != "blank":
        offsets, fluxes = blind._source_cloud(
            rng, stratum, layout, rng.uniform(*blind.FLUX_RANGE)
        )
        centers = offsets + blind._placement(rng, offsets, placement)
        if len(centers) == 2:
            separation = float(np.linalg.norm(centers[1] - centers[0]))
            ratio = float(fluxes[1] / fluxes[0])
    profile = blind._asymmetric_response if psf_state == "asymmetric" else true_response

    def exposure(frame_index, angle):
        turns = _quarter_turns(angle)
        native, captured = _native_exposure(
            centers,
            fluxes,
            DITHERS[frame_index],
            background,
            noise[frame_index],
            profile,
            turns,
        )
        return np.rot90(native, k=-turns), captured

    common = [exposure(frame_index, 0) for frame_index in range(_COMMON_FRAMES)]
    frames, capture, crop_loss = {}, {}, {}
    for arm, angles in ROLLS_DEG.items():
        tail = [exposure(i, angles[i]) for i in range(_COMMON_FRAMES, len(angles))]
        images, fractions = zip(*common, *tail, strict=True)
        frames[arm] = np.stack(images)
        capture[arm] = np.stack(fractions).tolist()
        crop_loss[arm] = [
            max(0.0, float((1 - captured) @ fluxes)) for captured in fractions
        ]
    return frames, {
        "block": f"roll-{partition}-{index:02}",
        "stratum": stratum,
        "placement": placement,
        "psf_state": psf_state,
        "sources": [
            {"x_px": float(x), "y_px": float(y), "flux": float(flux)}
            for (x, y), flux in zip(centers, fluxes, strict=True)
        ],
        "background": background,
        "separation_px": separation,
        "flux_ratio": ratio,
        "captured_flux_fractions_by_arm": capture,
        "crop_loss_electrons_by_arm": crop_loss,
    }


def fixture_protocol():
    """Record the paired exposures, assigned detector PSF and crop convention."""
    parent = blind.fixture_protocol()
    parent["generator"] = {
        "bit_generator": "NumPy PCG64",
        "seed_by_partition_decimal": {key: str(seed) for key, seed in SEED.items()},
        "schedule": "Permute placement-major stratum indices with SeedSequence([seed, 0]).",
        "scene_rng": "SeedSequence([seed, 1, field index]) with a zero-based field index.",
        "noise_rng": "SeedSequence([seed, 2, field index]).",
        "state_rng": (
            "SeedSequence([seed, 3, placement index, 1]) permutes the two singleton strata at each placement. "
            "SeedSequence([seed, 3, placement pair index, stratum index]) permutes one ordinary and one asymmetric "
            "profile within each placement pair for binaries and crowded fields."
        ),
        "crowded_multiplicity_rng": "SeedSequence([seed, 4]) assigns three and four sources equally within the crowded stratum.",
    }
    parent["fields_per_partition"] = dict(N_FIELDS)
    parent["placements_by_partition"] = {
        key: list(value) for key, value in PLACEMENTS.items()
    }
    parent["block"] = (
        "One sky scene with five Gaussian noise draws, paired across both arms."
    )
    parent["exposures"] = {
        "roll_deg_by_arm": {key: list(value) for key, value in ROLLS_DEG.items()},
        "common_training_frames": list(range(_COMMON_FRAMES)),
        "selection_frame": 3,
        "held_out_frame": 4,
        "exposure_time": "Each of the five frames in each arm has the same unit exposure.",
        "roll_center_xy_px": [_FIELD_CENTER, _FIELD_CENTER],
        "dither_frame": "Common sky (x, y). Apply sky dither to the source center before mapping into detector coordinates.",
        "roll_convention": "At +90 degrees the detector x-axis maps to the sky y-axis. The (x, y) coordinate order uses y increasing with array row.",
        "registration": "Render each native square on its detector grid, then permute its pixels exactly into common sky (y, x) order.",
        "crop": "The rotated square covers the same sky footprint. Orientation-dependent flux beyond its edges is recorded per field and frame without renormalization.",
    }
    parent["sky"]["paired_noise"] = (
        "Draw one independent sky-coordinate noise array per frame. Both arms receive the identical array after exact derotation."
    )
    parent["sources"]["three_or_more_count"] = (
        "Equal numbers of three and four sources drawn separately within each split."
    )
    parent["psf"]["asymmetric"] = parent["psf"].pop("asymmetric_single")
    parent["psf"]["asymmetric"]["description"] = (
        "One displaced circular detector PSF lobe per source. Within each nonblank source-count/placement design, "
        "half of the fields receive this profile. All stars and exposures of a field share its detector PSF state."
    )
    return parent
