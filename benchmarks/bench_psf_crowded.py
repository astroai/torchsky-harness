"""Compare crowded-field PSF learning with the installed torchsky and Photutils.

Run offline with `pixi run --offline --frozen -e phase0-astrometry-portable
-- python -m benchmarks.bench_psf_crowded --out PATH`. Every calibration and
science star is blended. Both methods know the two-source field design, noise
and dither offsets. They receive pixels without any position or flux catalogue.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from dataclasses import dataclass
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.special import ndtr
from torchsky.map.operators.epsf import GaussianPixelResponse

from torchsky_harness.subject import identify_subject, sha256

from .score_psf_science import score_files

CASE = "crowded_field"
TRACK = "zero_isolation"
PEER = "photutils_epsf"
SOURCE_COUNT_PRIOR = "two_sources_per_field"
SEED = 20261128
N_FIELDS = {"calibration": 12, "evaluation": 8}
SPLIT_TAGS = {"calibration": 0, "evaluation": 2}
SIZE = 21
DITHERS = np.array([[0, 0], [0.59, 0.19], [-0.28, 0.61], [0.13, -0.61], [-0.61, -0.24]])
HELD_OUT_DITHER = 4
NOISE = 7.0
FIT_BOUNDS = (5.0, 15.0)
SEED_WIDTH = 0.95
STAMP_RADIUS = 5
OVERSAMPLING = 3
OUTER_ITERATIONS = 3
BUILDER_ITERATIONS = 4
BUILDER_REFINEMENT = 2
CONTAMINATION_RADIUS = 2.5
MIN_NEIGHBOR_FRACTION = 0.04
MATCH_RADIUS = 0.75
ENERGY_RADII = (1, 2, 3, 5)
SEPARATION_BINS = {"tight": (1.85, 2.30), "moderate": (2.65, 3.20)}
PRIMARY_FLUX_RANGE = {"calibration": (3500, 6500), "evaluation": (1000, 2900)}
RATIO_RANGE = (0.68, 0.92)
SKY_RANGE = (23, 37)
MIDPOINT_RANGE = (9.25, 10.75)
SHAPE_INITIAL = [1.0, 1.0, 2.4, 0.25]
SHAPE_BOUNDS = ([0.52, 0.52, 1.25, 0.005], [1.20, 1.20, 3.40, 0.60])
Y, X = np.indices((SIZE, SIZE), dtype=float)
XY = np.stack((X, Y), axis=-1)
NODES, WEIGHTS = np.polynomial.legendre.leggauss(8)
QUAD_X, QUAD_Y = np.meshgrid(NODES / 2, NODES / 2)
QUAD_XY = np.stack((QUAD_X.ravel(), QUAD_Y.ravel()), axis=-1)
QUAD_WEIGHTS = (np.outer(WEIGHTS, WEIGHTS) / 4).ravel()


def true_response(offsets):
    """Integrate an off-axis elliptical core and a circular halo independently."""
    angle = np.deg2rad(32.0)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    scale = np.array([0.78, 1.03])
    samples = (offsets[..., None, :] + QUAD_XY) @ rotation / scale
    core = (np.exp(-0.5 * np.square(samples).sum(axis=-1)) @ QUAD_WEIGHTS) / (
        2 * np.pi * scale.prod()
    )
    return 0.81 * core + 0.19 * _gaussian(offsets, 2.02)


def _gaussian(offsets, width):
    return (ndtr((offsets + 0.5) / width) - ndtr((offsets - 0.5) / width)).prod(axis=-1)


def _offsets(centers, dithers):
    return XY[None, None] - (centers[None, :] + dithers[:, None])[:, :, None, None, :]


def simulate_field(split, index):
    """Return full-footprint native measurements and separate evaluation truth."""
    rng = np.random.default_rng(
        np.random.SeedSequence([SEED, SPLIT_TAGS[split], index])
    )
    midpoint = rng.uniform(*MIDPOINT_RANGE, 2)
    angle = rng.uniform(0, 2 * np.pi)
    stratum = ("tight", "moderate")[index % 2]
    separation = rng.uniform(*SEPARATION_BINS[stratum])
    delta = 0.5 * separation * np.array([np.cos(angle), np.sin(angle)])
    centers = np.stack((midpoint - delta, midpoint + delta))
    primary = rng.uniform(*PRIMARY_FLUX_RANGE[split])
    ratio = rng.uniform(*RATIO_RANGE)
    flux = primary * np.array([1, ratio])
    background = rng.uniform(*SKY_RANGE)
    offsets = _offsets(centers, DITHERS)
    sources = flux[None, :, None, None] * true_response(offsets)
    pixels = (
        sources.sum(axis=1)
        + background
        + rng.normal(0, NOISE, (len(DITHERS), SIZE, SIZE))
    )
    inside = np.square(offsets).sum(axis=-1) <= CONTAMINATION_RADIUS**2
    self_e = (sources * inside).sum(axis=(2, 3))
    other_e = (sources[:, ::-1] * inside).sum(axis=(2, 3))
    contaminated = other_e / (self_e + other_e)
    return pixels, {
        "block": f"{split}-{index:02}",
        "stratum": stratum,
        "x_px": float(centers[0, 0]),
        "y_px": float(centers[0, 1]),
        "separation_px": separation,
        "flux_ratio": ratio,
        "centers_xy_px": centers.tolist(),
        "flux_electrons": flux.tolist(),
        "background_electrons": background,
        "isolated_calibrators": int(
            np.sum(np.min(contaminated, axis=0) < MIN_NEIGHBOR_FRACTION)
        ),
        "minimum_neighbor_aperture_fraction": float(contaminated.min()),
        "contamination_fractions_by_dither": contaminated.tolist(),
    }


def _torchsky_response(shape):
    shape = torch.as_tensor(shape, dtype=torch.float64)
    core = GaussianPixelResponse(shape[:2])
    halo = GaussianPixelResponse(shape[2])
    fraction = shape[3]

    def evaluate(offsets):
        xy = torch.from_numpy(offsets)
        return ((1 - fraction) * core(xy) + fraction * halo(xy)).numpy()

    return evaluate


def _photutils_response(epsf):
    def evaluate(offsets):
        return epsf.evaluate(offsets[..., 0], offsets[..., 1], 1.0, 0.0, 0.0)

    return evaluate


def _seed_response(offsets):
    return _gaussian(offsets, SEED_WIDTH)


def _components(parameters, profile, dithers):
    stars = parameters[:-1].reshape(-1, 3)
    return stars[None, :, 2, None, None] * profile(_offsets(stars[:, :2], dithers))


def _prediction(parameters, profile, dithers):
    return _components(parameters, profile, dithers).sum(axis=1) + parameters[-1]


def _bounds(n_stars):
    lo, hi = FIT_BOUNDS
    return [lo, lo, 0.0] * n_stars + [-np.inf], [hi, hi, np.inf] * n_stars + [np.inf]


@dataclass
class FieldFit:
    parameters: np.ndarray
    jacobian: np.ndarray
    training_rms: float
    iterations: int


def _fit_field(pixels, dithers, profile, initial):
    def residual(parameters):
        return ((_prediction(parameters, profile, dithers) - pixels) / NOISE).ravel()

    fit = least_squares(
        residual,
        initial,
        bounds=_bounds((len(initial) - 1) // 3),
        x_scale="jac",
        max_nfev=100,
    )
    if not fit.success:
        raise RuntimeError(f"field fit failed: {fit.message}")
    return FieldFit(
        fit.x, fit.jac, float(NOISE * np.sqrt(np.mean(fit.fun**2))), fit.nfev
    )


@lru_cache(maxsize=1)
def _seed_grid():
    axis = np.arange(FIT_BOUNDS[0], FIT_BOUNDS[1] + 0.25, 0.5)
    grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    profiles = _seed_response(_offsets(grid, DITHERS[:HELD_OUT_DITHER]))
    design = np.moveaxis(profiles, 1, 0).reshape(len(grid), -1).copy()
    return grid, design, np.square(design).sum(axis=1)


def pixel_initialize(pixels):
    """Seed a known two-source field by matched pursuit on its training dithers."""
    dithers = DITHERS[:HELD_OUT_DITHER]
    positions, design, norm2 = _seed_grid()
    border = np.ones((SIZE, SIZE), dtype=bool)
    border[3:-3, 3:-3] = False
    sky = np.median(pixels[:, border])
    first = (design @ (pixels - sky).ravel()) / norm2
    index = np.argmax(first * np.sqrt(norm2))
    one = _fit_field(
        pixels, dithers, _seed_response, [*positions[index], max(first[index], 1), sky]
    )
    residual = pixels - _prediction(one.parameters, _seed_response, dithers)
    second = (design @ residual.ravel()) / norm2
    eligible = np.linalg.norm(positions - one.parameters[:2], axis=1) >= 1.0
    index = np.argmax(np.where(eligible, second * np.sqrt(norm2), -np.inf))
    return np.r_[
        one.parameters[:3], positions[index], max(second[index], 1), one.parameters[-1]
    ]


def _field_seeds(fields):
    dithers = DITHERS[:HELD_OUT_DITHER]
    return [
        _fit_field(pixels, dithers, _seed_response, pixel_initialize(pixels)).parameters
        for pixels in fields
    ]


def _calibrate_torchsky(fields, initials):
    """Jointly infer two source vectors and sky per field, with one core+halo PSF."""
    dithers = DITHERS[:HELD_OUT_DITHER]
    count = len(fields)
    n_pixels = fields[0].size
    field_width = len(initials[0])
    shape_width = len(SHAPE_INITIAL)
    sparsity = lil_matrix(
        (count * n_pixels, shape_width + count * field_width), dtype=bool
    )
    sparsity[:, :shape_width] = True
    for i in range(count):
        begin = shape_width + i * field_width
        sparsity[i * n_pixels : (i + 1) * n_pixels, begin : begin + field_width] = True

    def residual(parameters):
        profile = _torchsky_response(parameters[:shape_width])
        nuisance = parameters[shape_width:].reshape(count, field_width)
        models = np.stack(
            [_prediction(source, profile, dithers) for source in nuisance]
        )
        return ((models - fields) / NOISE).ravel()

    field_lo, field_hi = _bounds(2)
    fit = least_squares(
        residual,
        np.r_[SHAPE_INITIAL, np.concatenate(initials)],
        bounds=(SHAPE_BOUNDS[0] + field_lo * count, SHAPE_BOUNDS[1] + field_hi * count),
        jac_sparsity=sparsity.tocsr(),
        x_scale="jac",
        ftol=1e-7,
        max_nfev=140,
    )
    if not fit.success:
        raise RuntimeError(f"torchsky joint field fit failed: {fit.message}")
    shape = fit.x[:shape_width]
    return _torchsky_response(shape), {
        "core_sigma_xy_px": shape[:2].tolist(),
        "halo_sigma_px": float(shape[2]),
        "halo_fraction": float(shape[3]),
        "calibration_pixel_rms_electrons": float(NOISE * np.sqrt(np.mean(fit.fun**2))),
        "joint_fit_evaluations": fit.nfev,
    }


def _neighbor_subtracted_stamps(fields, fitted, profile):
    from photutils.psf import EPSFStar, EPSFStars

    dithers = DITHERS[:HELD_OUT_DITHER]
    stamps = []
    for pixels, parameters in zip(fields, fitted, strict=True):
        centers = parameters[:-1].reshape(2, 3)[:, :2]
        fluxes = parameters[:-1].reshape(2, 3)[:, 2]
        components = _components(parameters, profile, dithers)
        for frame_idx, shift in enumerate(dithers):
            for i, center in enumerate(centers + shift):
                x, y = np.rint(center).astype(int) - STAMP_RADIUS
                side = 2 * STAMP_RADIUS + 1
                crop = np.s_[y : y + side, x : x + side]
                if (
                    x < 0
                    or y < 0
                    or x + side > SIZE
                    or y + side > SIZE
                    or fluxes[i] <= 0
                ):
                    raise RuntimeError("a calibration star has no full deblended stamp")
                cleaned = (
                    pixels[frame_idx] - parameters[-1] - components[frame_idx, 1 - i]
                )
                stamps.append(
                    EPSFStar(
                        cleaned[crop], cutout_center=center - [x, y], flux=fluxes[i]
                    )
                )
    return EPSFStars(stamps)


def _calibrate_photutils(fields, initials):
    """Alternate joint field fits and Photutils EPSFBuilder on neighbour-subtracted pixels."""
    from photutils.psf import EPSFBuilder

    dithers = DITHERS[:HELD_OUT_DITHER]
    builder = EPSFBuilder(
        oversampling=OVERSAMPLING,
        maxiters=BUILDER_ITERATIONS,
        refinement_iters=BUILDER_REFINEMENT,
        progress_bar=False,
    )
    profile, epsf, fitted = _seed_response, None, initials
    rounds = []
    for _ in range(OUTER_ITERATIONS):
        stamps = _neighbor_subtracted_stamps(fields, fitted, profile)
        with warnings.catch_warnings(record=True) as caught:
            result = builder.build_epsf(stamps, epsf=epsf)
        epsf = result.epsf
        profile = _photutils_response(epsf)
        fits = [
            _fit_field(pixels, dithers, profile, initial)
            for pixels, initial in zip(fields, fitted, strict=True)
        ]
        fitted = [f.parameters for f in fits]
        rounds.append(
            {
                "stamps": stamps.n_all_stars,
                "builder_iterations": result.iterations,
                "builder_converged": bool(result.converged),
                "excluded_stars": result.n_excluded_stars,
                "warnings": sorted({str(w.message) for w in caught}),
                "calibration_pixel_rms_electrons": float(
                    np.sqrt(np.mean([f.training_rms**2 for f in fits]))
                ),
            }
        )
    return profile, {
        "builder_rounds": rounds,
        "epsf_grid_shape_yx": list(epsf.data.shape),
        "oversampling_yx": epsf.oversampling.tolist(),
        "origin_xy_oversampled_px": epsf.origin.tolist(),
        "fill_value": epsf.fill_value,
        "epsf_samples_per_unit_flux": epsf.data.tolist(),
    }


def _response_summary(profile):
    step = 1 / 8
    axis = np.arange(-12, 12 + step, step)
    xy = np.stack(np.meshgrid(axis, axis), axis=-1)
    response = profile(xy) * step**2
    radius = np.linalg.norm(xy, axis=-1)
    return {
        "encircled_energy": {
            str(r): float(response[radius <= r].sum()) for r in ENERGY_RADII
        },
        "response_integral": float(response.sum()),
        "negative_response_integral": float(-response[response < 0].sum()),
    }


def _field_output(fit, withheld, profile, initial):
    stars = fit.parameters[:-1].reshape(2, 3)
    order = np.argsort(-stars[:, 2])
    ranked = stars[order]
    predicted = _prediction(fit.parameters, profile, DITHERS[HELD_OUT_DITHER:])[0]
    residual = predicted - withheld
    _, singular, right = np.linalg.svd(fit.jacobian, full_matrices=False)
    full_rank = (
        singular[-1] > np.finfo(float).eps * max(fit.jacobian.shape) * singular[0]
    )
    marginal_std = np.linalg.norm(right.T / singular, axis=1) if full_rank else None
    return {
        "x_px": float(ranked[0, 0]),
        "y_px": float(ranked[0, 1]),
        "flux_ratio": float(ranked[1, 2] / ranked[0, 2]) if ranked[0, 2] > 0 else None,
        "separation_px": float(np.linalg.norm(ranked[0, :2] - ranked[1, :2])),
        "centers_xy_px": ranked[:, :2].tolist(),
        "flux_electrons": ranked[:, 2].tolist(),
        "conditional_center_flux_std": (
            marginal_std[:-1].reshape(2, 3)[order].tolist() if full_rank else None
        ),
        "pixel_seed_xy_px": initial[:-1].reshape(2, 3)[:, :2].tolist(),
        "background_electrons": float(fit.parameters[-1]),
        "conditional_background_std_electrons": float(marginal_std[-1])
        if full_rank
        else None,
        "training_pixel_rms_electrons": fit.training_rms,
        "held_out_pixel_rms_electrons": float(np.sqrt(np.mean(residual**2))),
        "held_out_pixel_chi2": float(np.square(residual / NOISE).sum()),
        "field_fit_evaluations": fit.iterations,
    }


def _match_field(truth, row):
    """Cross-identify two fitted sources for audit, keeping the original measurements."""
    xy = np.asarray(row["centers_xy_px"])
    target_xy = np.asarray(truth["centers_xy_px"])
    distances = np.linalg.norm(xy[:, None] - target_xy, axis=-1)
    bright_first = distances.diagonal()
    switched = distances[[0, 1], [1, 0]]
    positive = np.asarray(row["flux_electrons"]) > 0
    ordered_hits = np.count_nonzero(positive & (bright_first <= MATCH_RADIUS))
    reverse_hits = np.count_nonzero(positive & (switched <= MATCH_RADIUS))
    return {
        "matched_sources": int(max(ordered_hits, reverse_hits)),
        "brightness_rank_swap": bool(reverse_hits == 2 and ordered_hits < 2),
        "ordered_distances_px": bright_first.tolist(),
        "reversed_distances_px": switched.tolist(),
    }


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return sha256(path)


def _array_record(array):
    return {
        "shape": list(array.shape),
        "sha256": hashlib.sha256(array.astype("<f8").tobytes()).hexdigest(),
    }


def _protocol():
    return {
        "case": CASE,
        "track": TRACK,
        "source_count_prior": SOURCE_COUNT_PRIOR,
        "seed": SEED,
        "generator": "NumPy PCG64 SeedSequence([seed, split tag, field index]); simulate_field in bench_psf_crowded.py",
        "split_seed_tags": SPLIT_TAGS,
        "development_history": (
            "Split tag 1 was retired after a development rehearsal. A 2-px "
            "isolation aperture left one rehearsal field below 4%; the 2.5-px "
            "aperture was frozen before generating the evaluation fields with tag 2."
        ),
        "fields_per_split": N_FIELDS,
        "native_dithers_xy_px": DITHERS.tolist(),
        "held_out_dither_index": HELD_OUT_DITHER,
        "detector_shape_yx": [SIZE, SIZE],
        "noise": {
            "family": "independent sky-limited Gaussian",
            "sigma_electrons": NOISE,
        },
        "simulated_psf": "unit-volume continuous Gaussian mixture integrated once over uniform square pixels: 81% elliptical (0.78,1.03) px at 32 degrees, 19% circular 2.02 px",
        "truth_source_layout": {
            "separation_strata_px": SEPARATION_BINS,
            "orientation_rad_uniform_range": [0, 2 * np.pi],
            "cardinality": 2,
            "primary_flux_electrons_uniform_range": PRIMARY_FLUX_RANGE,
            "secondary_to_primary_flux_uniform_range": RATIO_RANGE,
            "midpoint_axis_px_uniform_range": MIDPOINT_RANGE,
            "field_sky_electrons_uniform_range": SKY_RANGE,
        },
        "isolation_rule": {
            "expression": "neighbor expected electrons / (source + neighbor expected electrons) in the target's native pixel-center aperture, separately for every dither",
            "aperture_radius_px": CONTAMINATION_RADIUS,
            "minimum_fraction": MIN_NEIGHBOR_FRACTION,
        },
        "shared_fit": {
            "source_initialization": "known two-source postage stamp, interface receives pixels only; fixed Gaussian matched pursuit and joint two-Gaussian fit on the four available dither frames",
            "pixel_seed_sigma_px": SEED_WIDTH,
            "centre_search_bounds_px": FIT_BOUNDS,
            "fit": "bounded joint Gaussian least squares for two positions, nonnegative per-source fluxes and additive constant sky; all field parameters tied across dithers",
            "position_and_flux_export": "sort by fitted flux; validate both positions against ordered references only after fitting",
            "match_radius_px": MATCH_RADIUS,
            "withheld_prediction": "reuse the fitted fluxes, sky and subpixel positions, applying the known fifth translation; zero withheld pixels are fit",
            "uncertainty": "local inverse Fisher matrix including fitted centers, fluxes and sky, conditional on a frozen PSF; excludes PSF estimation and model discrepancy",
            "encircled_energy": "sum the already pixel-integrated effective response on a 1/8-pixel grid to each fixed aperture; no post hoc renormalization",
            "energy_radii_px": ENERGY_RADII,
        },
        "methods": {
            "torchsky": {
                "calibration": "one sparse joint least-squares optimization of native blended pixels with installed GaussianPixelResponse core and halo",
                "initial_core_sigmas_xy_halo_sigma_halo_fraction": SHAPE_INITIAL,
                "shape_box_bounds": SHAPE_BOUNDS,
            },
            PEER: {
                "calibration": "Photutils EPSFBuilder alternated with the same downstream native multiplestar SciPy least-squares fit; supply the builder only sky- and neighbour-subtracted calibration pixels and pixel-fitted centers and fluxes",
                "outer_iterations": OUTER_ITERATIONS,
                "builder_iterations_max": BUILDER_ITERATIONS,
                "builder_refinement_iterations": BUILDER_REFINEMENT,
                "builder_oversampling": OVERSAMPLING,
                "native_stamp_size_px": 2 * STAMP_RADIUS + 1,
            },
        },
        "limitations": [
            "A known two-source postage stamp is a cardinality prior. This benchmark measures restricted pixel-seeded deblending and PSF calibration.",
            "Common, spatially constant PSF and additive sky across dithers; deterministic astrometric translations and Gaussian sky noise.",
            "Photutils EPSFBuilder is given estimated neighbour-subtracted stamps; both methods use the same downstream SciPy least-squares backend.",
            "The fitted PSF is shared across all evaluation blocks. The scorer's paired field jackknife is conditional on this calibration split.",
        ],
    }


def run(out):
    import photutils

    torch.set_num_threads(1)
    subject = identify_subject()
    if (subject["direct_url"] or {}).get("dir_info", {}).get("editable"):
        raise RuntimeError("install torchsky non-editably before running")
    versions = {
        name: metadata.version(name)
        for name in ("torchsky", "photutils", "numpy", "scipy", "torch", "astropy")
    }
    out.mkdir(parents=True, exist_ok=False)
    fields, truths = {}, {}
    for split, count in N_FIELDS.items():
        fields[split], truths[split] = {}, {}
        for i in range(count):
            key = f"{split}-{i:02}"
            fields[split][key], truths[split][key] = simulate_field(split, i)
    if any(
        row["isolated_calibrators"]
        for group in truths.values()
        for row in group.values()
    ):
        raise ValueError("simulated field did not meet the isolation rule")
    shared = {
        "case": CASE,
        "track": TRACK,
        "source_count_prior": SOURCE_COUNT_PRIOR,
        "input_sha256": _json(
            out / "input.json",
            {
                "array_encoding": "little-endian float64 electrons, C order (dither, y, x)",
                "native_dithers_xy_px": DITHERS.tolist(),
                "noise_sigma_electrons": NOISE,
                "pixel_arrays": {
                    key: _array_record(value)
                    for group in fields.values()
                    for key, value in group.items()
                },
            },
        ),
        "split_sha256": _json(
            out / "split.json", {tag: list(group) for tag, group in fields.items()}
        ),
        "protocol_sha256": _json(out / "protocol.json", _protocol()),
    }
    calibration = np.stack(list(fields["calibration"].values()))[:, :HELD_OUT_DITHER]
    evaluation = np.stack(list(fields["evaluation"].values()))
    start = perf_counter()
    seed_calibration = _field_seeds(calibration)
    seed_evaluation = _field_seeds(evaluation[:, :HELD_OUT_DITHER])
    initialization_time = perf_counter() - start
    dithers = DITHERS[:HELD_OUT_DITHER]
    product_hashes, times, products = {}, {}, {}
    setups = (
        (
            "torchsky",
            _calibrate_torchsky,
            subject["import_path"],
            "joint_field",
            "pixel-integrated positive core+halo Gaussian mixture with free axis-aligned core widths, free circular halo width and free mixture weight",
            "torchsky",
        ),
        (
            PEER,
            _calibrate_photutils,
            str(Path(photutils.__file__).resolve()),
            "alternating_joint_field_neighbor_subtraction_and_EPSFBuilder",
            "Photutils oversampled ImagePSF with automatic smoothing, recentering, and finite support",
            "photutils",
        ),
    )
    for tool, calibrate, source, psf_fit, prior, version_key in setups:
        start = perf_counter()
        profile, diagnostics = calibrate(calibration, seed_calibration)
        calibration_time = perf_counter() - start
        rows = {}
        start = perf_counter()
        for key, pixels, initial in zip(
            fields["evaluation"], evaluation, seed_evaluation, strict=True
        ):
            try:
                fit = _fit_field(pixels[:HELD_OUT_DITHER], dithers, profile, initial)
                rows[key] = _field_output(
                    fit, pixels[HELD_OUT_DITHER], profile, initial
                )
            except (RuntimeError, np.linalg.LinAlgError) as exc:
                rows[key] = {"fit_failure": str(exc)}
        times[tool] = {
            "calibration_seconds": calibration_time,
            "evaluation_seconds": perf_counter() - start,
        }
        products[tool] = rows
        product_hashes[tool] = _json(
            out / f"{tool}.json",
            {
                **shared,
                "tool": tool,
                "version": versions[version_key],
                "source": source,
                "source_initialization": "pixels",
                "psf_fit": psf_fit,
                "psf_prior": prior,
                "psf": {**diagnostics, **_response_summary(profile)},
                "rows": rows,
            },
        )
    reference = {
        **shared,
        "rows": truths["evaluation"],
        "calibration_isolation_audit": {
            key: row["contamination_fractions_by_dither"]
            for key, row in truths["calibration"].items()
        },
        "psf": _response_summary(true_response),
    }
    reference_hash = _json(out / "reference.json", reference)
    recovery = {}
    for tool, rows in products.items():
        matches = {
            key: _match_field(truths["evaluation"][key], row)
            for key, row in rows.items()
            if "fit_failure" not in row
        }
        recovery[tool] = {
            "fit_failures": {
                key: row["fit_failure"]
                for key, row in rows.items()
                if "fit_failure" in row
            },
            "missed_fields": [
                key for key, audit in matches.items() if audit["matched_sources"] < 2
            ],
            "brightness_rank_swap_fields": [
                key for key, audit in matches.items() if audit["brightness_rank_swap"]
            ],
            "matches_by_field": matches,
        }
    _json(
        out / "execution.json",
        {
            **shared,
            "subject": subject,
            "software": versions,
            "benchmark_code_sha256": sha256(Path(__file__)),
            "reference_sha256": reference_hash,
            "product_sha256": product_hashes,
            "shared_pixel_initialization_seconds": initialization_time,
            "algorithm_seconds_excluding_shared_initialization": times,
            "torch_cpu_threads": torch.get_num_threads(),
            "recovery_audit": recovery,
        },
    )
    _json(
        out / "runs.json",
        {
            "batches": [
                {
                    "case": CASE,
                    "track": TRACK,
                    "reference": "reference.json",
                    "subject": "torchsky.json",
                    "comparators": {PEER: f"{PEER}.json"},
                }
            ]
        },
    )
    report = score_files(
        out / "reference.json", out / "torchsky.json", out / f"{PEER}.json", PEER
    )
    for label in ("reference", "subject", "comparator"):
        report[label]["path"] = Path(report[label]["path"]).name
    _json(out / "scores.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    run(args.out)
    print(f"Ran {CASE}/{TRACK}/{PEER}; paired results at {args.out / 'scores.json'}")


if __name__ == "__main__":
    main()
