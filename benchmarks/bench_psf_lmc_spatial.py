"""Compare stationary and detector-dependent spline ePSFs on native NIRCam pixels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
import torch

from benchmarks.smoke_psf_lmc_dithers import prepare_lmc_fields
from torchsky.catalogs import fit_crowded_epsf
from torchsky.map.operators.epsf import BilinearSplinePixelResponse, SplinePixelResponse
from torchsky_harness.subject import identify_subject, sha256


PRODUCTS = (
    "jw01476001002_02101_00001_nrcblong_cal.fits",
    "jw01476001002_02101_00002_nrcblong_cal.fits",
    "jw01476001002_02101_00003_nrcblong_cal.fits",
    "jw01476001001_02101_00001_nrcblong_cal.fits",
)
HOLDOUTS = ("same_visit", "independent_visit")
PATCH_COUNT = 12
DISCOVERY_THRESHOLD = 36
SOURCE_CAP = 5
OVERSAMPLING = 2
CALIBRATION_STEPS = 60


def _check_products(records, products=PRODUCTS):
    expected = tuple(f"mast:JWST/product/{name}" for name in products)
    if tuple(row["archive_uri"] for row in records) != expected:
        count = "four" if len(products) == 4 else str(len(products))
        raise ValueError(
            f"expected the {count} frozen NRCBLONG pilot products in order"
        )


def _detector_bounds(records, *, products=PRODUCTS):
    """Freeze the PSF domain from the training detector metadata."""
    _check_products(records, products)
    shape = tuple(records[0]["native_pixels"]["detector_shape_yx"])
    if len(shape) != 2 or any(type(edge) is not int or edge < 2 for edge in shape):
        raise ValueError("invalid training detector dimensions")
    height, width = shape
    for row in records:
        native = row["native_pixels"]
        if tuple(native["detector_shape_yx"]) != shape:
            raise ValueError("all products must cover the same detector geometry")
        x0, y0, x1, y1 = native["bounds_xyxy_zero_based_half_open"]
        if not all(type(edge) is int for edge in (x0, y0, x1, y1)) or not (
            0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height
        ):
            raise ValueError("cutout bounds fall outside the training detector")
    return (
        torch.zeros(2, dtype=torch.float64),
        torch.tensor([width - 1, height - 1], dtype=torch.float64),
    )


def _check_patches(fields, held, response, lower, upper):
    """Check search support and reject repeated native measurements."""
    boxes_by_field = []
    for field, (reserved, _) in zip(fields, held, strict=True):
        search = field.search_xy
        corners = torch.cartesian_prod(
            torch.stack((search[:, 0].min(), search[:, 0].max())),
            torch.stack((search[:, 1].min(), search[:, 1].max())),
        )
        training = [
            (ex.stamp, ex.reference_to_detector) for ex in field.exposures(response)
        ]
        boxes = []
        for stamp, transform in (*training, *reserved):
            start, stop = stamp.pixel_xy[0, 0], stamp.pixel_xy[-1, -1]
            mapped = transform(corners)
            if not bool(
                ((start >= lower) & (stop <= upper)).all()
                & ((mapped >= start) & (mapped <= stop)).all()
            ):
                raise ValueError(
                    "native stamp or search region escapes its detector support"
                )
            boxes.append((start, stop))
        boxes_by_field.append(boxes)
    for boxes in zip(*boxes_by_field, strict=True):
        for index, (lower_a, upper_a) in enumerate(boxes):
            for lower_b, upper_b in boxes[:index]:
                if bool(
                    (
                        torch.maximum(lower_a, lower_b)
                        <= torch.minimum(upper_a, upper_b)
                    ).all()
                ):
                    raise ValueError(
                        "selected fields repeat native pixels in one exposure"
                    )


def _training_support(positions, lower, upper):
    xy = ((positions - lower) / (upper - lower)).numpy()
    x, y = xy.T
    weights = np.column_stack(((1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y))
    rank = int(np.linalg.matrix_rank(weights))
    if rank != 4:
        raise ValueError(f"bilinear training weights have rank {rank}, expected 4")
    singular_values = np.linalg.svd(weights, compute_uv=False)
    return ConvexHull(xy), {
        "source_visits": len(xy),
        "rank": rank,
        "singular_values": singular_values.tolist(),
        "condition_number": float(singular_values[0] / singular_values[-1]),
        "corner_weight_sums_yx": weights.sum(axis=0).reshape(2, 2).tolist(),
        "normalized_xy_range": [xy.min(axis=0).tolist(), xy.max(axis=0).tolist()],
    }


def _support_counts(centers, hull, lower, upper):
    normalized = ((centers - lower) / (upper - lower)).numpy()
    distance = normalized @ hull.equations[:, :2].T + hull.equations[:, 2]
    inside = (distance <= 16 * np.finfo(normalized.dtype).eps).all(axis=1)
    return {"inside": int(inside.sum()), "outside": int(len(inside) - inside.sum())}


def _reserved_score(stamp, transform, scene, response):
    pixels = stamp.pixel_xy
    centroids = transform(scene.positions_xy)
    if isinstance(response, BilinearSplinePixelResponse):
        columns = response.pixel_fractions(pixels[..., None, :], centroids)
    else:
        columns = response(pixels[..., None, :] - centroids)
    prediction = columns @ scene.flux
    radius = torch.linalg.vector_norm(pixels - transform(pixels.new_zeros(2)), dim=-1)
    core = stamp.valid_mask & (radius <= 7.5)
    outer = stamp.valid_mask & (radius > 7.5)
    if not bool(core.any() & outer.any()):
        raise ValueError("reserved patch is missing score or background pixels")
    residual = stamp.data - prediction
    precision = stamp.variance[outer].reciprocal()
    background = (precision @ residual[outer]) / precision.sum()
    squared = (residual[core] - background).square()
    return {
        "pixels": int(core.sum()),
        "ss_ujy2": float(squared.sum()),
        "chi2": float((squared / stamp.variance[core]).sum()),
    }


def _pool(rows):
    pixels = sum(row["pixels"] for row in rows)
    return {
        "pixels": pixels,
        "rms_ujy_per_pixel": float(
            np.sqrt(sum(row["ss_ujy2"] for row in rows) / pixels)
        ),
        "whitened_rms": float(np.sqrt(sum(row["chi2"] for row in rows) / pixels)),
    }


def _summarize(patches, names):
    totals = {}
    for role in HOLDOUTS:
        reserved = [patch["reserved"][role] for patch in patches]
        quadrants = sorted({tuple(row["detector_quadrant_yx"]) for row in reserved})
        totals[role] = {
            "all": {
                name: _pool([row["scores"][name] for row in reserved]) for name in names
            },
            "by_detector_quadrant": [
                {
                    "quadrant_yx": list(quadrant),
                    "scores": {
                        name: _pool(
                            [
                                row["scores"][name]
                                for row in reserved
                                if tuple(row["detector_quadrant_yx"]) == quadrant
                            ]
                        )
                        for name in names
                    },
                }
                for quadrant in quadrants
            ],
            "training_hull_coverage": {
                key: sum(row["training_hull_coverage"][key] for row in reserved)
                for key in ("inside", "outside")
            },
        }
    return totals


def _fit_bilinear(fields, seed, stationary, lower, upper, settings, *, warm_starts=()):
    training_positions = torch.cat(
        [
            exposure.reference_to_detector(scene.positions_xy[scene.flux > 0])
            for field, scene in zip(fields, stationary.discoveries, strict=True)
            for exposure in field.exposures(seed)
        ]
    )
    hull, support = _training_support(training_positions, lower, upper)
    mass = seed.mass_yx
    spatial_seed = BilinearSplinePixelResponse(
        mass.expand(2, 2, *mass.shape).clone(), seed.oversampling, lower, upper
    )
    bilinear = fit_crowded_epsf(fields, spatial_seed, **settings)
    warmed = {
        weight: fit_crowded_epsf(
            fields,
            spatial_seed,
            stationary_fit=stationary,
            spatial_regularization=weight,
            **settings,
        )
        for weight in warm_starts
    }
    for fit in (bilinear, *warmed.values()):
        for initial, spatial_initial in zip(
            stationary.discoveries, fit.discoveries, strict=True
        ):
            if (
                initial.positions_xy.shape != spatial_initial.positions_xy.shape
                or initial.stop_reason != spatial_initial.stop_reason
                or not torch.allclose(
                    initial.positions_xy,
                    spatial_initial.positions_xy,
                    atol=1e-5,
                    rtol=0,
                )
            ):
                raise ValueError("spatial fit did not use the common source catalogue")
    return bilinear, warmed, hull, support


def _compare(fields, held, lower, upper, *, calibration_steps=CALIBRATION_STEPS):
    knots = torch.arange(-6, 7, dtype=torch.float64) / OVERSAMPLING
    density = torch.exp(-0.5 * (knots / 0.8) ** 2)
    mass = density[:, None] * density[None, :]
    mass /= mass.sum()
    seed = SplinePixelResponse(mass, OVERSAMPLING, center_on_mass=True)
    _check_patches(fields, held, seed, lower, upper)
    settings = {
        "min_delta_chi2": DISCOVERY_THRESHOLD,
        "max_sources": SOURCE_CAP,
        "max_calibration_steps": calibration_steps,
    }
    stationary = fit_crowded_epsf(fields, seed, **settings)
    bilinear, _, hull, support = _fit_bilinear(
        fields, seed, stationary, lower, upper, settings
    )
    fits = {"stationary": stationary, "bilinear": bilinear}

    patches = []
    for index, (reserved, wcs_errors) in enumerate(held):
        initial = stationary.discoveries[index]
        per_role = {}
        for role, (stamp, transform) in zip(HOLDOUTS, reserved, strict=True):
            center = transform(lower.new_zeros(2))
            per_role[role] = {
                "detector_center_xy": center.tolist(),
                "detector_quadrant_yx": (center >= (lower + upper) / 2)
                .long()
                .flip(0)
                .tolist(),
                "training_hull_coverage": _support_counts(
                    transform(initial.positions_xy), hull, lower, upper
                ),
                "scores": {
                    name: _reserved_score(
                        stamp, transform, fit.fields[index], fit.response
                    )
                    for name, fit in fits.items()
                },
            }
        patches.append(
            {
                "source_count": len(initial.positions_xy),
                "source_search_stop": initial.stop_reason,
                "wcs_affine_validation_max_px": wcs_errors,
                "reserved": per_role,
            }
        )
    return {
        "setup": {
            **settings,
            "patches": len(fields),
            "basis_shape_yx": list(mass.shape),
            "oversampling": OVERSAMPLING,
            "detector_lower_xy": lower.tolist(),
            "detector_upper_xy": upper.tolist(),
            "catalogue_agreement_atol_px": 1e-5,
        },
        "training_support": support,
        "training_fits": {
            name: {
                "initial_chi2": float(fit.initial_chi2),
                "calibration_chi2": float(fit.chi2),
                "spline_masses": fit.response.mass_yx.tolist(),
            }
            for name, fit in fits.items()
        },
        "totals": _summarize(patches, fits),
        "patches": patches,
    }


def measure(report_path):
    report = json.loads(report_path.read_bytes())
    lower, upper = _detector_bounds(report["records"])
    records, centers, fields, held = prepare_lmc_fields(
        report_path,
        phases=("fit", "fit", "fit", "evaluation"),
        patch_count=PATCH_COUNT,
        detector_coordinates=True,
    )
    result = _compare(fields, held, lower, upper)
    for row, center in zip(result["patches"], centers, strict=True):
        row["first_dither_cutout_xy"] = center.tolist()
    return {
        "scope": "Native F277W pixel prediction with stationary and bilinear spline ePSFs on the same detector. No external catalogue or PSF truth.",
        "primary_endpoint": "Pooled whitened RMS on the independent visit",
        "held_background_convention": "Fit a constant to valid pixels with radius greater than 7.5 px; score disjoint pixels within that radius.",
        "training_hull_convention": "Count common discovered sources mapped into each reserved detector footprint, relative to the convex hull of their positions in the training exposures. Predictions beyond that hull extrapolate the fitted spatial trend.",
        "subject": identify_subject(),
        "ingestion_sha256": sha256(report_path),
        "source_sha256": {
            "benchmark": sha256(Path(__file__)),
            "field_preparation": sha256(
                Path(__file__).with_name("smoke_psf_lmc_dithers.py")
            ),
        },
        "training": [row["archive_uri"] for row in records[:2]],
        "same_visit": records[2]["archive_uri"],
        "independent_visit": records[3]["archive_uri"],
        **result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ingestion", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = measure(args.ingestion)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
