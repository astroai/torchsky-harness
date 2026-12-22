"""Independent, unknown-count science fields for the frozen crowded-field PSFs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .bench_psf_crowded import DITHERS, NOISE, SIZE, XY, _gaussian, true_response

CALIBRATION_DIR = Path(__file__).parent / "scorecards" / "20261128_crowded"
SEED = {
    "development": 18087666377118690870,
    "evaluation": 14268515918460051961,
}
STRATA = (
    "blank",
    "single",
    "asymmetric_single",
    "close_bright",
    "close_faint",
    "wide_bright",
    "wide_faint",
    "three_or_more",
)
PLACEMENTS = {
    "development": ("edge", "interior", "corner", "interior"),
    "evaluation": ("edge", "interior", "corner", "interior", "interior"),
}
N_FIELDS = {split: len(STRATA) * len(places) for split, places in PLACEMENTS.items()}
SEPARATIONS = {"close": (1.25, 2.30), "wide": (2.65, 4.25)}
RATIOS = {"bright": (0.60, 0.92), "faint": (0.12, 0.30)}
FLUX_RANGE = (1000.0, 2900.0)
BACKGROUND_RANGE = (23.0, 37.0)
TRIPLE_PAIR_SEPARATION = (1.45, 2.35)
OUTER_RADIUS_RANGE = (3.30, 4.50)
OUTER_ANGLE_RANGE_DEG = (75.0, 140.0)
OUTER_RATIO_RANGE = (0.20, 0.80)
CENTER_MARGIN = 0.2
EDGE_INSET_RANGE = (0.0, 0.7)
INTERIOR_INSET = 2.0
LOBE_FRACTION = 0.09
LOBE_DELTA_XY = np.array([2.1, -1.05])
LOBE_SIGMA = 0.65


def _direction(angle):
    return np.array([np.cos(angle), np.sin(angle)])


def _placement(rng, offsets, placement):
    # Keep every centroid inside the pixel footprint on every dither and
    # leave the PSF tails to be cropped by the native detector footprint.
    lo = -0.5 - DITHERS.min(axis=0) - offsets.min(axis=0) + CENTER_MARGIN
    hi = SIZE - 0.5 - DITHERS.max(axis=0) - offsets.max(axis=0) - CENTER_MARGIN
    if placement == "interior":
        return rng.uniform(lo + INTERIOR_INSET, hi - INTERIOR_INSET)
    mid = rng.uniform(lo, hi)
    axes = (int(rng.integers(2)),) if placement == "edge" else (0, 1)
    for axis in axes:
        inset = rng.uniform(*EDGE_INSET_RANGE)
        mid[axis] = (lo[axis] + inset, hi[axis] - inset)[rng.integers(2)]
    return mid


def _asymmetric_response(offsets):
    # The lobe belongs to one PSF. Center the combined optical profile at the
    # supplied photocenter while preserving its integrated flux.
    base = true_response(offsets + LOBE_FRACTION * LOBE_DELTA_XY)
    lobe = _gaussian(offsets - (1 - LOBE_FRACTION) * LOBE_DELTA_XY, LOBE_SIGMA)
    return (1 - LOBE_FRACTION) * base + LOBE_FRACTION * lobe


def simulate(partition, index):
    """Return full native pixel measurements and their separate latent truth."""
    seed = SEED[partition]
    if not 0 <= index < N_FIELDS[partition]:
        raise IndexError(f"field index {index} is outside {partition}")
    schedule_rng = np.random.default_rng(np.random.SeedSequence([seed, 0]))
    placement_index, stratum_index = divmod(
        int(schedule_rng.permutation(N_FIELDS[partition])[index]), len(STRATA)
    )
    stratum = STRATA[stratum_index]
    placement = PLACEMENTS[partition][placement_index]
    rng = np.random.default_rng(np.random.SeedSequence([seed, index, 1]))
    background = rng.uniform(*BACKGROUND_RANGE)
    pixels = background + rng.normal(0, NOISE, (len(DITHERS), SIZE, SIZE))
    separation, ratio = None, None
    sources = []
    if stratum != "blank":
        flux = rng.uniform(*FLUX_RANGE)
        offsets, fluxes = _source_cloud(rng, stratum, placement_index, flux)
        if len(offsets) == 2:
            separation = float(np.linalg.norm(offsets[1] - offsets[0]))
            ratio = float(fluxes[1] / fluxes[0])
        centers = offsets + _placement(rng, offsets, placement)
        response = (
            _asymmetric_response if stratum == "asymmetric_single" else true_response
        )
        dithered = centers[None, :] + DITHERS[:, None]
        pixel_offsets = XY[None, None] - dithered[:, :, None, None]
        pixels += (response(pixel_offsets) * fluxes[None, :, None, None]).sum(axis=1)
        sources = [
            {"x_px": float(x), "y_px": float(y), "flux": float(f)}
            for (x, y), f in zip(centers, fluxes, strict=True)
        ]
    return pixels, {
        "stratum": stratum,
        "block": f"blind-{partition}-{index:02}",
        "sources": sources,
        "background": background,
        "separation_px": separation,
        "flux_ratio": ratio,
        "placement": "blank" if stratum == "blank" else placement,
    }


def _source_cloud(rng, stratum, placement_index, flux):
    if stratum in ("single", "asymmetric_single"):
        return np.zeros((1, 2)), np.array([flux])
    angle = rng.uniform(0, 2 * np.pi)
    if stratum == "three_or_more":
        inner = 0.5 * rng.uniform(*TRIPLE_PAIR_SEPARATION) * _direction(angle)
        turn = np.deg2rad(rng.uniform(*OUTER_ANGLE_RANGE_DEG))
        radius = rng.uniform(*OUTER_RADIUS_RANGE)
        outer = radius * _direction(angle + rng.choice([-1, 1]) * turn)
        offsets = [-inner, inner, outer]
        if placement_index in (2, 3):
            offsets.append(-outer)
        ratios = rng.uniform(*OUTER_RATIO_RANGE, len(offsets) - 1)
        return np.array(offsets), flux * np.r_[1.0, ratios]
    separation_bin, contrast_bin = stratum.split("_")
    delta = 0.5 * rng.uniform(*SEPARATIONS[separation_bin]) * _direction(angle)
    ratio = rng.uniform(*RATIOS[contrast_bin])
    return np.stack((-delta, delta)), flux * np.array([1.0, ratio])


def fixture_protocol():
    """Describe the simulation and its strata independently of fitted catalogs."""
    return {
        "generator": {
            "bit_generator": "NumPy PCG64",
            "seed_by_partition_decimal": {key: str(seed) for key, seed in SEED.items()},
            "schedule": "Permute placement-major stratum indices with SeedSequence([seed, 0]).",
            "field_rng": "SeedSequence([seed, index, 1]) with a zero-based field index.",
        },
        "fields_per_partition": dict(N_FIELDS),
        "strata": list(STRATA),
        "placements_by_partition": {
            key: list(value) for key, value in PLACEMENTS.items()
        },
        "block": "An independent noise draw and field constitute one block.",
        "detector": {
            "shape_dither_yx": [len(DITHERS), SIZE, SIZE],
            "dithers_xy_px": DITHERS.tolist(),
            "pixel_centers": "Integer x,y on [0, 20], dither added to source centers.",
            "native_footprint_xy_px": [-0.5, SIZE - 0.5],
            "mask": "All pixels are valid. The native footprints truncate any PSF tails beyond their edges.",
            "centroid_margin_px": CENTER_MARGIN,
            "center_placement": (
                "Translate the source configuration uniformly within the all-dither "
                "centroid footprint, applying the stated margin. Apply the interior "
                "inset on both axes, edge inset on a random axis and side, or "
                "corner inset on both axes with independent sides."
            ),
            "edge_and_corner_inset_range_px": list(EDGE_INSET_RANGE),
            "interior_inset_px": INTERIOR_INSET,
        },
        "sky": {
            "constant_across_pixels_and_dithers": True,
            "background_range_electrons": list(BACKGROUND_RANGE),
            "noise": "Independent, additive zero-mean Gaussian detector noise.",
            "noise_sigma_electrons": NOISE,
        },
        "sources": {
            "blank_count": 0,
            "singleton_count": 1,
            "pair_count": 2,
            "three_or_more_count": "Four on placement indices 2 and 3, else three.",
            "anchor_flux_range_electrons": list(FLUX_RANGE),
            "pair_separation_bins_px": {
                key: list(value) for key, value in SEPARATIONS.items()
            },
            "pair_secondary_to_primary_flux_ratio_bins": {
                key: list(value) for key, value in RATIOS.items()
            },
            "crowded_cloud": {
                "inner_pair_separation_range_px": list(TRIPLE_PAIR_SEPARATION),
                "outer_radius_from_inner_midpoint_range_px": list(OUTER_RADIUS_RANGE),
                "outer_angle_from_inner_pair_axis_range_deg": list(
                    OUTER_ANGLE_RANGE_DEG
                ),
                "orientation": "Uniform inner-pair angle and random sign for the outer angle. The fourth source is opposite the third.",
                "other_to_anchor_flux_ratio_range": list(OUTER_RATIO_RANGE),
            },
        },
        "psf": {
            "ordinary": {
                "core_fraction": 0.81,
                "core_sigma_along_axes_px": [0.78, 1.03],
                "core_rotation_deg": 32.0,
                "halo_sigma_px": 2.02,
                "pixel_integral": "8x8 Gauss-Legendre core quadrature and analytic circular halo integral.",
            },
            "asymmetric_single": {
                "description": "One source with a displaced circular PSF lobe exclusive to this stratum.",
                "lobe_fraction": LOBE_FRACTION,
                "lobe_displacement_from_core_xy_px": LOBE_DELTA_XY.tolist(),
                "lobe_sigma_px": LOBE_SIGMA,
                "photocenter_preserved": True,
            },
            "flux_units": "Electrons over the full PSF before detector truncation.",
        },
    }


def profiles(calibration_dir=CALIBRATION_DIR):
    """Restore the actual calibrated PSFs with their original flux convention."""
    from photutils.psf import ImagePSF

    from .bench_psf_crowded import (
        _photutils_response,
        _response_summary,
        _torchsky_response,
    )

    directory = Path(calibration_dir)
    saved = {
        method: json.loads((directory / f"{method}.json").read_text())["psf"]
        for method in ("torchsky", "photutils_epsf")
    }
    core, epsf = saved["torchsky"], saved["photutils_epsf"]
    samples = np.asarray(epsf["epsf_samples_per_unit_flux"], dtype=float)
    if list(samples.shape) != epsf["epsf_grid_shape_yx"]:
        raise ValueError("Photutils ePSF grid does not match the archived shape")
    responses = {
        "torchsky": _torchsky_response(
            [*core["core_sigma_xy_px"], core["halo_sigma_px"], core["halo_fraction"]]
        ),
        "photutils_epsf": _photutils_response(
            ImagePSF(
                samples,
                oversampling=epsf["oversampling_yx"],
                origin=epsf["origin_xy_oversampled_px"],
                fill_value=epsf["fill_value"],
            )
        ),
    }
    # Use the historical unit-flux convention, including finite support and
    # signed interpolated wings. Check the full archived aperture curve.
    for method, response in responses.items():
        restored = _response_summary(response)
        archived = saved[method]
        keys = ("response_integral", "negative_response_integral")
        actual = [restored[key] for key in keys]
        expected = [archived[key] for key in keys]
        for radius, value in archived["encircled_energy"].items():
            actual.append(restored["encircled_energy"][radius])
            expected.append(value)
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-9,
            atol=1e-11,
            err_msg=f"archived {method} response",
        )
    return responses
