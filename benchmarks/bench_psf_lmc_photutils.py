"""Compare empirical PSF models on native NIRCam training and reserved pixels."""

from __future__ import annotations

import argparse
from importlib.metadata import distribution, version
import json
from math import isfinite
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import least_squares, nnls
import torch

from benchmarks.bench_psf_lmc_spatial import (
    HOLDOUTS,
    PRODUCTS,
    _check_patches,
    _check_products,
    _detector_bounds,
    _fit_bilinear,
    _support_counts,
)
from benchmarks.smoke_psf_lmc_dithers import prepare_lmc_fields
from torchsky.catalogs import fit_crowded_epsf
from torchsky.map.operators.epsf import BilinearSplinePixelResponse, SplinePixelResponse
from torchsky_harness.subject import identify_subject, sha256

PATCH_COUNT = 12
VISIT_CALIBRATION_PATCHES = 12
VISIT_MAX_SHIFT_PX = 1.0
VISIT_SHAPE_REGULARIZATION = 10_000.0
VISIT_MAX_STEPS = 60
VISIT_SHAPE_METHOD = "torchsky_visit_shape_shift_gain"
DISCOVERY_THRESHOLD = 36
SOURCE_CAP = 5
OVERSAMPLING = 2
STAMP_RADIUS = 3
OUTER_STEPS = 3


def _torch_response(response):
    if isinstance(response, BilinearSplinePixelResponse):

        def evaluate(pixels, center):
            return response.pixel_fractions(
                torch.from_numpy(pixels), torch.from_numpy(center)
            ).numpy()

    else:

        def evaluate(pixels, center):
            return response(torch.from_numpy(pixels - center)).numpy()

    return evaluate


def _components(profile, pixels, center, flux):
    return profile(pixels[..., None, :], center) * flux


def _fit_field(exposures, profile, start):
    """Use a common bounded Gaussian field fit for fixed source topology."""
    return _fit_native_scene(
        (
            (exposure.stamp, exposure.reference_to_detector, profile)
            for exposure in exposures
        ),
        start,
    )


def _native_scene_rows(measurements):
    for stamp, transform, profile in measurements:
        keep = stamp.valid_mask
        yield (
            transform,
            profile,
            stamp.pixel_xy[keep].numpy(),
            stamp.data[keep].numpy(),
            1.0 / stamp.variance[keep].numpy(),
        )


def _fit_native_scene(measurements, start):
    rows = list(_native_scene_rows(measurements))

    def residuals(values, *, backgrounds=False):
        stars = values.reshape(-1, 3)
        residual, offset = [], []
        for transform, profile, xy, target, precision in rows:
            center = transform(torch.from_numpy(stars[:, :2])).numpy()
            model = _components(profile, xy, center, stars[:, 2]).sum(axis=-1)
            diff = target - model
            level = np.average(diff, weights=precision)
            offset.append(level)
            residual.append((diff - level) * np.sqrt(precision))
        return np.asarray(offset) if backgrounds else np.concatenate(residual)

    if start.size == 0:
        res = residuals(start.ravel())
        return start, residuals(start.ravel(), backgrounds=True), float(res @ res), True

    low = np.tile([-6.0, -6.0, 0.0], len(start))
    high = np.tile([6.0, 6.0, np.inf], len(start))
    fit = least_squares(
        residuals, start.ravel(), bounds=(low, high), x_scale="jac", max_nfev=100
    )
    if not np.isfinite(fit.fun).all() or not np.isfinite(fit.x).all():
        raise RuntimeError("native field fit produced a nonfinite result")
    return (
        fit.x.reshape(-1, 3),
        residuals(fit.x, backgrounds=True),
        float(fit.fun @ fit.fun),
        bool(fit.success),
    )


def _cleaned_stars(exposures_by_field, fits, profile):
    from photutils.psf import EPSFStar, EPSFStars

    stars = []
    skipped = 0
    for exposures, (fit, backgrounds, _, _) in zip(
        exposures_by_field, fits, strict=True
    ):
        for exposure, bkg in zip(exposures, backgrounds, strict=True):
            stamp = exposure.stamp
            pixels = stamp.pixel_xy.numpy()
            data = stamp.data.numpy()
            good = stamp.valid_mask.numpy()
            centers = exposure.reference_to_detector(
                torch.from_numpy(fit[:, :2])
            ).numpy()
            models = _components(profile, pixels, centers, fit[:, 2])
            all_model = models.sum(axis=-1)
            for index, (center, flux) in enumerate(
                zip(centers, fit[:, 2], strict=True)
            ):
                origin = np.rint(center - pixels[0, 0]).astype(int) - STAMP_RADIUS
                x0, y0 = origin
                x1, y1 = origin + 2 * STAMP_RADIUS + 1
                if (
                    x0 < 0
                    or y0 < 0
                    or x1 > data.shape[1]
                    or y1 > data.shape[0]
                    or flux <= 0
                ):
                    skipped += 1
                    continue
                crop = np.s_[y0:y1, x0:x1]
                keep = good[crop]
                if not np.any(keep):
                    skipped += 1
                    continue
                signal = data[crop] - bkg - all_model[crop] + models[crop][..., index]
                weights = np.zeros_like(signal)
                weights[keep] = stamp.variance.numpy()[crop][keep] ** -0.5
                stars.append(
                    EPSFStar(
                        np.where(keep, signal, 0.0),
                        weights=weights,
                        cutout_center=center - pixels[0, 0] - origin,
                        flux=flux,
                    )
                )
    return EPSFStars(stars), skipped


def _fit_photutils(exposures, initial_response, starts):
    import photutils
    from photutils.psf import EPSFBuilder

    profile = initial_response
    fits = [
        _fit_field(rows, profile, start)
        for rows, start in zip(exposures, starts, strict=True)
    ]
    builder = EPSFBuilder(
        oversampling=OVERSAMPLING,
        maxiters=5,
        refinement_iters=2,
        progress_bar=False,
    )
    epsf = None
    trace = []
    for _ in range(OUTER_STEPS):
        stamps, skipped = _cleaned_stars(exposures, fits, profile)
        with warnings.catch_warnings(record=True) as caught:
            result = builder.build_epsf(stamps, epsf=epsf)
        epsf = result.epsf

        def profile(pixels, center, model=epsf):
            offset = pixels - center
            return model.evaluate(offset[..., 0], offset[..., 1], 1.0, 0.0, 0.0)

        fits = [
            _fit_field(rows, profile, fit[0])
            for rows, fit in zip(exposures, fits, strict=True)
        ]
        trace.append(
            {
                "stamps": stamps.n_all_stars,
                "crop_or_invalid_skips": skipped,
                "iterations": result.iterations,
                "builder_converged": bool(result.converged),
                "excluded_stars": result.n_excluded_stars,
                "warnings": sorted({str(warning.message) for warning in caught}),
                "training_chi2": sum(fit[2] for fit in fits),
            }
        )
    return profile, {
        "version": version("photutils"),
        "import_path": photutils.__file__,
        "rounds": trace,
        "epsf_shape": list(epsf.data.shape),
        "epsf_origin": epsf.origin.tolist(),
        "epsf_samples": epsf.data.tolist(),
        "fits_converged": [fit[3] for fit in fits],
    }


def _held_metrics(stamp, transform, scene, profile, *, shift_xy=None, gain=1.0):
    pixels = stamp.pixel_xy.numpy()
    centre = transform(torch.from_numpy(scene[:, :2])).numpy()
    if shift_xy is not None:
        centre = centre + shift_xy
    radius = np.linalg.norm(
        pixels - transform(torch.zeros(2, dtype=torch.float64)).numpy(), axis=-1
    )
    valid = stamp.valid_mask.numpy()
    outer = valid & (radius > 7.5)
    core = valid & (radius <= 7.5)
    if not (outer.any() and core.any()):
        raise ValueError("reserved patch has no score pixels or background pixels")
    signal = _components(profile, pixels, centre, scene[:, 2]).sum(-1)
    residual = stamp.data.numpy() - gain * signal
    var = stamp.variance.numpy()
    level = np.average(residual[outer], weights=1.0 / var[outer])
    squared = (residual[core] - level) ** 2
    return {
        "pixels": int(core.sum()),
        "ss_ujy2": float(squared.sum()),
        "chi2": float((squared / var[core]).sum()),
    }


def _fit_visit_adaptation(
    centers, tests, scenes, response, *, target_index=-1, shape_only=False
):
    from torchsky.catalogs import CrowdedVisitField, fit_visit_epsf

    calibration, patches = [], []
    for index, (center, (reserved, _), (scene, _, _, _)) in enumerate(
        zip(centers, tests, scenes, strict=True)
    ):
        if index < PATCH_COUNT:
            continue
        stamp, transform = reserved[target_index]
        calibration.append(
            CrowdedVisitField(
                stamp,
                transform(torch.from_numpy(scene[:, :2])),
                torch.from_numpy(scene[:, 2]),
            )
        )
        patches.append(
            {
                "patch_index": index,
                "first_dither_cutout_xy": center.tolist(),
                "target_pixel_bounds_xyxy_inclusive": torch.cat(
                    (stamp.pixel_xy[0, 0], stamp.pixel_xy[-1, -1])
                ).tolist(),
                "target_valid_pixels": int(stamp.valid_mask.sum()),
                "source_count": len(scene),
            }
        )
    if len(calibration) != VISIT_CALIBRATION_PATCHES:
        raise ValueError(
            "visit adaptation requires all disjoint target calibration patches"
        )
    models, fits = {}, {}
    arms = {VISIT_SHAPE_METHOD: True}
    if not shape_only:
        arms = {"torchsky_visit_shift_gain": False, **arms}
    for name, fit_shape in arms.items():
        weight = VISIT_SHAPE_REGULARIZATION if fit_shape else 0.0
        fit = fit_visit_epsf(
            calibration,
            response,
            max_shift_px=VISIT_MAX_SHIFT_PX,
            fit_shape=fit_shape,
            shape_regularization=weight,
            max_steps=VISIT_MAX_STEPS,
        )
        shift, gain = fit.shift_xy.numpy(), float(fit.gain)
        models[name] = (_torch_response(fit.response), shift, gain)
        fits[name] = {
            "fit_shape": fit_shape,
            "shape_regularization": weight,
            "shift_xy_px": shift.tolist(),
            "gain": gain,
            "initial_chi2": float(fit.initial_chi2),
            "calibration_chi2": float(fit.chi2),
            "calibration_background": fit.background.tolist(),
            "spline_masses": fit.response.mass_yx.tolist(),
        }
    return models, {
        "scope": "Calibration-conditioned diagnostic on one registered development exposure",
        ("scene_update_patch_indices" if shape_only else "score_patch_indices"): list(
            range(PATCH_COUNT)
        ),
        "calibration_patches": patches,
        "target_patch_overlap_checked": True,
        "max_shift_px": VISIT_MAX_SHIFT_PX,
        "max_steps": VISIT_MAX_STEPS,
        "fits": fits,
    }


def _fit_native_flux(measurements, start):
    """Fit nonnegative fluxes with a profiled background per measurement."""
    positions = torch.from_numpy(start[:, :2])
    design, data = [], []
    for transform, profile, xy, target, precision in _native_scene_rows(measurements):
        scale = np.sqrt(precision)
        data.append((target - np.average(target, weights=precision)) * scale)
        if len(start):
            columns = profile(xy[:, None, :], transform(positions).numpy())
            means = np.average(columns, weights=precision, axis=0)
            design.append((columns - means) * scale[:, None])
    weighted_target = np.concatenate(data)
    if not len(start):
        return start, float(weighted_target @ weighted_target)
    flux, residual = nnls(np.concatenate(design), weighted_target)
    scene = start.copy()
    scene[:, 2] = flux
    return scene, float(residual**2)


def _fit_scene_transfer(
    measurements, reference, start_scenes, model, reference_profile
):
    """Update the scene using the source dither with or without reference pixels."""
    base_profile, shift, gain = model

    def profile(pixels, centers):
        return gain * base_profile(pixels, centers)

    updates = {}
    diagnostics = {"source_scene_fits": [], "reference_source_scene_fits": []}
    for i, ((stamp, transform), exposures, (start, _, _, _)) in enumerate(
        zip(measurements, reference, start_scenes, strict=True)
    ):

        def shifted(points, transform=transform):
            return transform(points) + points.new_tensor(shift)

        source = (stamp, shifted, profile)
        joint = tuple(
            (exposure.stamp, exposure.reference_to_detector, reference_profile)
            for exposure in exposures
        )
        for method, label, rows in (
            ("torchsky_scene_transfer", "source_scene_fits", (source,)),
            (
                "torchsky_scene_transfer_reference_source",
                "reference_source_scene_fits",
                (*joint, source),
            ),
        ):
            flux_scene, flux_chi2 = _fit_native_flux(rows, start)
            scene, _, scene_chi2, converged = _fit_native_scene(rows, flux_scene)
            updates.setdefault(f"{method}_flux", []).append(flux_scene)
            updates.setdefault(f"{method}_flux_centroid", []).append(scene)
            diagnostics[label].append(
                {
                    "patch_index": i,
                    "source_valid_pixels": int(stamp.valid_mask.sum()),
                    "fit_valid_pixels_by_exposure": [
                        int(row[0].valid_mask.sum()) for row in rows
                    ],
                    "flux_only_chi2": flux_chi2,
                    "flux_centroid_chi2": scene_chi2,
                    "flux_centroid_converged": converged,
                    "reference_scene_xy_flux": start.tolist(),
                    "flux_only_scene_xy_flux": flux_scene.tolist(),
                    "flux_centroid_scene_xy_flux": scene.tolist(),
                }
            )
    return updates, diagnostics


def _fit_spatial(
    fields, tests, records, seed, fitted, settings, roles, products, weights
):
    lower, upper = _detector_bounds(records, products=products)
    _check_patches(fields, tests, seed, lower, upper)
    spatial, warmed, hull, support = _fit_bilinear(
        fields, seed, fitted, lower, upper, settings, warm_starts=weights
    )
    coverage = {role: {"inside": 0, "outside": 0} for role in roles}
    for (reserved, _), scene in zip(tests, fitted.discoveries, strict=True):
        for role, (_, transform) in zip(roles, reserved, strict=True):
            positions = transform(scene.positions_xy)
            patch_counts = _support_counts(positions, hull, lower, upper)
            for key, count in patch_counts.items():
                coverage[role][key] += count
    fits = {"torchsky_bilinear": spatial}
    for weight, fit in warmed.items():
        name = "torchsky_bilinear_stationary_start"
        if weight:
            name += f"_regularized_{weight}"
        fits[name] = fit
    details = {
        name: {
            "spline_masses": fit.response.mass_yx.tolist(),
            "initial_chi2": float(fit.initial_chi2),
            "calibration_chi2": float(fit.chi2),
            "training_support": support,
            "training_hull_coverage": coverage,
            "detector_lower_xy": lower.tolist(),
            "detector_upper_xy": upper.tolist(),
        }
        for name, fit in fits.items()
    }
    for name, weight in zip(tuple(fits)[1:], weights, strict=True):
        details[name]["spatial_regularization"] = weight
    return {name: _torch_response(fit.response) for name, fit in fits.items()}, details


def _reserved_products(report_path, product, phase, *, scene_transfer_product=None):
    from benchmarks.stage_psf_lmc_native import PILOT

    pilot = json.loads(PILOT.read_bytes())
    if product not in pilot["products"][phase]["F277W"]:
        raise ValueError(f"expected a frozen F277W {phase} product basename")
    products = (*PRODUCTS[:3], product)
    if scene_transfer_product is not None:
        source = scene_transfer_product
        visit = product.split("_", 1)[0].removeprefix("jw")
        if (
            phase != "development"
            or source not in pilot["products"][phase]["F277W"]
            or source == product
            or source.split("_", 1)[0].removeprefix("jw") != visit
            or visit not in pilot["development_visit_keys"]
        ):
            raise ValueError(
                "scene transfer requires two distinct frozen F277W products from the same development visit"
            )
        products = (*PRODUCTS[:3], source, product)
    ingestion = json.loads(report_path.read_bytes())
    if ingestion["manifest_sha256"] != sha256(PILOT):
        raise ValueError("ingestion does not match the frozen LMC pilot")
    _check_products(ingestion["records"], products)
    return products


def measure(
    report_path,
    wheel_sha256,
    *,
    compare_spatial=False,
    compare_stationary_start=False,
    spatial_regularization=(),
    compare_visit_adaptation=False,
    development_product=None,
    evaluation_product=None,
    scene_transfer_product=None,
):
    if development_product is not None and evaluation_product is not None:
        raise ValueError("choose one development or evaluation product")
    if compare_visit_adaptation and (compare_spatial or compare_stationary_start):
        raise ValueError("visit adaptation compares stationary PSFs")
    if compare_visit_adaptation and development_product is None:
        raise ValueError("visit adaptation requires a registered development product")
    if scene_transfer_product is not None and not compare_visit_adaptation:
        raise ValueError("scene transfer requires --compare-visit-adaptation")
    if spatial_regularization and not compare_stationary_start:
        raise ValueError("spatial regularization requires --compare-stationary-start")
    if any(not isfinite(weight) or weight <= 0 for weight in spatial_regularization):
        raise ValueError("spatial regularization weights must be positive and finite")
    if len(set(spatial_regularization)) != len(spatial_regularization):
        raise ValueError("spatial regularization weights must be distinct")
    weights = (0.0, *spatial_regularization) if compare_stationary_start else ()
    compare_spatial = compare_spatial or compare_stationary_start
    products = PRODUCTS
    roles = HOLDOUTS
    phase = "evaluation"
    if development_product is not None:
        roles = ("same_visit", "development_visit")
        phase = "development"
    product = development_product if phase == "development" else evaluation_product
    if product is not None:
        products = _reserved_products(
            report_path, product, phase, scene_transfer_product=scene_transfer_product
        )
    registration = json.loads(report_path.read_bytes()).get("registration")
    if registration is not None and phase != "development":
        raise ValueError("the archived registration is for development diagnostics")
    if compare_visit_adaptation and registration is None:
        raise ValueError("visit adaptation requires a registered development product")

    installed = distribution("photutils").read_text("direct_url.json")
    recorded = (
        json.loads(installed or "{}")
        .get("archive_info", {})
        .get("hashes", {})
        .get("sha256")
    )
    if recorded != wheel_sha256:
        raise ValueError("install Photutils from the wheel whose checksum is supplied")
    records, centers, fields, tests = prepare_lmc_fields(
        report_path,
        phases=("fit", "fit", "fit", phase, phase)
        if scene_transfer_product is not None
        else ("fit", "fit", "fit", phase),
        patch_count=PATCH_COUNT + VISIT_CALIBRATION_PATCHES
        if compare_visit_adaptation
        else PATCH_COUNT,
        detector_coordinates=compare_spatial or compare_visit_adaptation,
    )
    knots = torch.arange(-6, 7, dtype=torch.float64) / OVERSAMPLING
    density = torch.exp(-0.5 * (knots / 0.8) ** 2)
    mass = density[:, None] * density[None, :]
    seed = SplinePixelResponse(mass / mass.sum(), OVERSAMPLING, center_on_mass=True)
    settings = {
        "min_delta_chi2": DISCOVERY_THRESHOLD,
        "max_sources": SOURCE_CAP,
        "max_calibration_steps": 60,
    }
    if compare_visit_adaptation:
        lower, upper = _detector_bounds(records, products=products)
        _check_patches(fields, tests, seed, lower, upper)
    fitted = fit_crowded_epsf(fields, seed, **settings)
    exposures = [field.exposures(seed) for field in fields]
    starts = [
        torch.cat((row.positions_xy, row.flux[:, None]), dim=1).numpy()
        for row in fitted.discoveries
    ]
    peer, peer_details = _fit_photutils(exposures, _torch_response(seed), starts)
    profiles = {"torchsky": _torch_response(fitted.response), "photutils": peer}
    spatial_details = {}
    if compare_spatial:
        spatial_profiles, spatial_details = _fit_spatial(
            fields, tests, records, seed, fitted, settings, roles, products, weights
        )
        profiles.update(spatial_profiles)
    final = {
        name: [
            _fit_field(rows, profile, start)
            for rows, start in zip(exposures, starts, strict=True)
        ]
        for name, profile in profiles.items()
    }
    visit_models = {}
    if compare_visit_adaptation:
        visit_models, visit_details = _fit_visit_adaptation(
            centers, tests, final["torchsky"], fitted.response
        )
    transfer_scenes = {}
    if scene_transfer_product is not None:
        source_models, source_details = _fit_visit_adaptation(
            centers,
            tests,
            final["torchsky"],
            fitted.response,
            target_index=-2,
            shape_only=True,
        )
        transfer_scenes, transfer_diagnostics = _fit_scene_transfer(
            [reserved[-2] for reserved, _ in tests[:PATCH_COUNT]],
            exposures[:PATCH_COUNT],
            final["torchsky"][:PATCH_COUNT],
            source_models[VISIT_SHAPE_METHOD],
            profiles["torchsky"],
        )
    rows = []
    for i, (center, (reserved, wcs_errors)) in enumerate(
        zip(centers[:PATCH_COUNT], tests[:PATCH_COUNT], strict=True)
    ):
        per_role = {}
        for role, (stamp, transform) in zip(
            roles, (reserved[0], reserved[-1]), strict=True
        ):
            per_role[role] = {
                method: _held_metrics(stamp, transform, final[method][i][0], profile)
                for method, profile in profiles.items()
            }
            if role == "development_visit":
                per_role[role].update(
                    {
                        name: _held_metrics(
                            stamp,
                            transform,
                            final["torchsky"][i][0],
                            profile,
                            shift_xy=shift,
                            gain=gain,
                        )
                        for name, (profile, shift, gain) in visit_models.items()
                    }
                )
                if transfer_scenes:
                    profile, shift, gain = visit_models[VISIT_SHAPE_METHOD]
                    per_role[role].update(
                        {
                            name: _held_metrics(
                                stamp,
                                transform,
                                scenes[i],
                                profile,
                                shift_xy=shift,
                                gain=gain,
                            )
                            for name, scenes in transfer_scenes.items()
                        }
                    )
        rows.append(
            {
                "first_dither_cutout_xy": center.tolist(),
                "wcs_affine_validation_max_px": wcs_errors,
                "source_count": len(starts[i]),
                "source_search_stop": fitted.discoveries[i].stop_reason,
                "reserved": per_role,
            }
        )
        if compare_visit_adaptation:
            rows[-1]["patch_index"] = i
    totals = {}
    for role in roles:
        totals[role] = {}
        for method in rows[0]["reserved"][role]:
            values = [row["reserved"][role][method] for row in rows]
            pixels = sum(row["pixels"] for row in values)
            totals[role][method] = {
                "pixels": pixels,
                "rms_ujy_per_pixel": float(
                    np.sqrt(sum(row["ss_ujy2"] for row in values) / pixels)
                ),
                "whitened_rms": float(
                    np.sqrt(sum(row["chi2"] for row in values) / pixels)
                ),
            }
    result = {
        "scope": "Native pixel prediction with common pixel-discovered source topology and common final solver. No external catalogue or PSF truth.",
        "held_background_convention": "Fit a constant using valid pixels with distance greater than 7.5 px from the patch center. Score the disjoint interior.",
        "primary_endpoint": f"Pooled whitened RMS on the {roles[-1].replace('_', ' ')}",
        "ingestion_sha256": sha256(report_path),
        "source_sha256": sha256(Path(__file__)),
        "support_source_sha256": {
            name: sha256(Path(__file__).with_name(name))
            for name in ("smoke_psf_lmc_dithers.py", "bench_psf_lmc_spatial.py")
        },
        "training": [row["archive_uri"] for row in records[:2]],
        "same_visit": records[2]["archive_uri"],
        roles[-1]: records[-1]["archive_uri"],
        "setup": {
            "patches": PATCH_COUNT,
            **settings,
            "spline_basis": list(mass.shape),
            "oversampling": OVERSAMPLING,
            "photutils_rounds": OUTER_STEPS,
        },
        "torchsky": {
            "subject": identify_subject(),
            "spline_masses": fitted.response.mass_yx.tolist(),
            "initial_chi2": float(fitted.initial_chi2),
            "calibration_chi2": float(fitted.chi2),
        },
        "photutils": {**peer_details, "wheel_sha256": wheel_sha256},
        **spatial_details,
        "common_final_solver_converged": {
            method: [row[3] for row in group] for method, group in final.items()
        },
        "totals": totals,
        "patches": rows,
    }
    if registration is not None:
        result["registration"] = registration
        result["support_source_sha256"]["stage_psf_lmc_native.py"] = sha256(
            Path(__file__).with_name("stage_psf_lmc_native.py")
        )
    if compare_stationary_start:
        result["common_final_solver_training_chi2"] = {
            name: sum(row[2] for row in group) for name, group in final.items()
        }
    if compare_visit_adaptation:
        result["setup"]["training_patches"] = len(fields)
        result["visit_adaptation"] = visit_details
    if scene_transfer_product is not None:
        result["scene_transfer"] = {
            "scope": "Calibration-conditioned scene transfer between two registered exposures of one development visit",
            "source_exposure": records[-2]["archive_uri"],
            "score_exposure": records[-1]["archive_uri"],
            "source_registration_prior": records[-2]["registration"],
            "score_registration_prior": records[-1]["registration"],
            "score_response_control": VISIT_SHAPE_METHOD,
            "source_response_calibration": source_details,
            "reference_source_fit_exposures": [
                row["archive_uri"] for row in (*records[:2], records[-2])
            ],
            **transfer_diagnostics,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ingestion", type=Path, required=True)
    parser.add_argument("--photutils-wheel", type=Path, required=True)
    parser.add_argument("--compare-spatial", action="store_true")
    parser.add_argument(
        "--compare-stationary-start",
        action="store_true",
        help="Compare both bilinear starts using the common final solver.",
    )
    parser.add_argument(
        "--compare-visit-adaptation",
        action="store_true",
        help="Compare fixed and visit-adapted stationary ePSFs on a registered development exposure.",
    )
    parser.add_argument(
        "--spatial-regularization",
        action="append",
        default=[],
        type=float,
        metavar="WEIGHT",
        help="Add a regularized stationary-start arm with this positive weight. Repeat for other weights.",
    )
    products = parser.add_mutually_exclusive_group()
    products.add_argument(
        "--development-product",
        metavar="BASENAME",
        help="Score the named frozen F277W development exposure.",
    )
    products.add_argument(
        "--evaluation-product",
        metavar="BASENAME",
        help="Use the named frozen F277W evaluation exposure as the fourth product.",
    )
    parser.add_argument(
        "--scene-transfer-product",
        metavar="BASENAME",
        help="Update scenes from this earlier staged dither of the same development visit.",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = measure(
        args.ingestion,
        sha256(args.photutils_wheel),
        compare_spatial=args.compare_spatial,
        compare_stationary_start=args.compare_stationary_start,
        compare_visit_adaptation=args.compare_visit_adaptation,
        spatial_regularization=args.spatial_regularization,
        development_product=args.development_product,
        evaluation_product=args.evaluation_product,
        scene_transfer_product=args.scene_transfer_product,
    )
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
