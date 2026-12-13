"""Fit a shared empirical response on two real LMC dithers and predict a third."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter

from torchsky.catalogs import CrowdedEPSFField, CrowdedFieldExposure, fit_crowded_epsf
from torchsky.map.operators.epsf import SplinePixelResponse, native_pixel_stamp
from torchsky_harness.subject import identify_subject, sha256


def prepare_lmc_fields(
    report_path: Path,
    *,
    phases,
    patch_count,
    detector_coordinates=False,
    centers_xy=None,
    stamp_radius=9,
):
    """Build common training and reserved patches from verified native cutouts."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    records = report["records"]
    if tuple(row["phase"] for row in records) != phases or any(
        row["status"] != "verified" or row["filter"] != "F277W" for row in records
    ):
        raise ValueError(f"expected verified F277W products in phases {phases}")
    registration = report.get("registration")
    if registration is not None:
        from benchmarks.stage_psf_lmc_native import _RegisteredWCS

        if (
            not phases
            or phases[0] != "fit"
            or any(phase not in ("fit", "development") for phase in phases)
            or registration["reference_archive_uri"] != records[0]["archive_uri"]
        ):
            raise ValueError(
                "registered fields require fit/development products and the first fit anchor"
            )
    arrays, coordinates = [], []
    for row in records:
        correction = row.get("registration")
        if (correction is None) != (registration is None) or (
            correction is not None
            and correction["component"] != registration["component"]
        ):
            raise ValueError("missing or incompatible registration correction")
        cutout = row["cutout"]
        path = Path(cutout["path"])
        bundled = report_path.parent / path.name
        if bundled.exists():
            path = bundled
        if sha256(path) != cutout["sha256"]:
            raise ValueError(f"cutout checksum differs for {path}")
        native = row["native_pixels"]
        x0, y0, x1, y1 = native["bounds_xyxy_zero_based_half_open"]
        with np.load(path, allow_pickle=False) as planes:
            if detector_coordinates and any(
                planes[name].shape != (y1 - y0, x1 - x0)
                for name in ("SCI", "ERR", "AREA", "valid")
            ):
                raise ValueError("cutout planes do not match native detector bounds")
            # The product is already flat/photometry corrected. Convert surface
            # brightness to microJy per pixel with its measured solid angle.
            area = planes["AREA"].astype(np.float64)
            scale = area * row["calibration"]["pixel_area_sr"] * 1e12
            arrays.append(
                (planes["SCI"] * scale, (planes["ERR"] * scale) ** 2, planes["valid"])
            )
        header = native["native_wcs_header"]
        mapping = WCS(header, fix=False).celestial
        if correction is not None:
            shift = correction["relative_shift_mas_east_north"]
            if row is records[0] and not np.array_equal(shift, [0, 0]):
                raise ValueError("the first fit registration correction must be zero")
            mapping = _RegisteredWCS(mapping, report["box"], shift)
        coordinates.append((mapping, np.array([x0, y0])))

    if type(stamp_radius) is not int or stamp_radius < 9:
        raise ValueError("native stamp radius must be an integer of at least 9 pixels")
    if centers_xy is None:
        centers = _select_training_centers(
            arrays[0], patch_count, max(16, stamp_radius)
        )
    else:
        centers = np.asarray(centers_xy)
        if centers.shape != (patch_count, 2) or not np.issubdtype(
            centers.dtype, np.integer
        ):
            raise ValueError("fixed centers must contain one integer xy row per patch")

    fields, tests = [], []
    ref, origin = coordinates[0]
    probes = np.array([[0, 0], [-8, -8], [8, -8], [-8, 8], [8, 8], [0, 8], [8, 0]])
    validation_probes = probes * (max(8, stamp_radius - 1) / 8)
    axis = torch.arange(-6, 6.5, 0.5, dtype=torch.float64)
    for center in centers:
        world = ref.all_pix2world(center + origin + probes, 0)
        test_world = ref.all_pix2world(center + origin + validation_probes, 0)
        builders, check_rows = [], []
        for (wcs, start), (image, variance, valid) in zip(
            coordinates, arrays, strict=True
        ):
            mapped = wcs.all_world2pix(world, 0, tolerance=1e-8) - start
            coef = np.linalg.lstsq(
                np.column_stack((probes, np.ones(len(probes)))), mapped, rcond=None
            )[0]
            test_mapped = wcs.all_world2pix(test_world, 0, tolerance=1e-8) - start
            error = float(
                np.max(np.abs(validation_probes @ coef[:2] + coef[2] - test_mapped))
            )
            if error > 0.01:
                raise ValueError(
                    "local astrometric affine approximation exceeds 0.01 pixel"
                )
            x, y = map(int, np.rint(coef[2]))
            if not (
                stamp_radius <= x < image.shape[1] - stamp_radius
                and stamp_radius <= y < image.shape[0] - stamp_radius
            ):
                raise ValueError(
                    "selected region falls outside the common dither footprint"
                )
            stamp = native_pixel_stamp(
                torch.from_numpy(image),
                torch.from_numpy(variance),
                x_slice=slice(x - stamp_radius, x + stamp_radius + 1),
                y_slice=slice(y - stamp_radius, y + stamp_radius + 1),
                mask=torch.from_numpy(valid),
            )
            if detector_coordinates:
                stamp = replace(
                    stamp, pixel_xy=stamp.pixel_xy + torch.from_numpy(start)
                )
                coef[2] += start

            def transform(xy, affine=torch.from_numpy(coef)):
                return xy @ affine[:2] + affine[2]

            builders.append((stamp, transform))
            check_rows.append(error)
        training = tuple(builders[:2])
        fields.append(
            CrowdedEPSFField(
                lambda psf, rows=training: [
                    CrowdedFieldExposure(stamp, psf, transform)
                    for stamp, transform in rows
                ],
                torch.cartesian_prod(axis, axis),
            )
        )
        tests.append((builders[2:], check_rows))

    return records, centers, fields, tests


def _select_training_centers(measurement, patch_count, margin):
    """Select disjoint centres using only the first set of training pixels."""
    image, variance, valid = measurement
    contrast = np.zeros_like(image)
    contrast[valid] = (image[valid] - np.median(image[valid])) / np.sqrt(
        variance[valid]
    )
    peaks = gaussian_filter(contrast, 0.8)
    yy, xx = np.indices(peaks.shape)
    available = valid & (xx >= margin) & (xx < peaks.shape[1] - margin)
    available &= (yy >= margin) & (yy < peaks.shape[0] - margin)
    centers = []
    for _ in range(patch_count):
        if not np.any(available):
            raise ValueError("insufficient disjoint patches in the first fit dither")
        y, x = np.unravel_index(
            np.argmax(np.where(available, peaks, -np.inf)), peaks.shape
        )
        centers.append(np.array([x, y]))
        available &= (xx - x) ** 2 + (yy - y) ** 2 > (2 * margin) ** 2
    return centers


def measure(report_path: Path) -> dict:
    records, centers, fields, tests = prepare_lmc_fields(
        report_path, phases=("fit", "fit", "fit"), patch_count=3
    )
    knots = torch.arange(-4, 5, dtype=torch.float64) / 2
    weights = torch.exp(-knots.square() / (2 * 0.8**2))
    mass = weights[:, None] * weights[None, :]
    initial = SplinePixelResponse(mass / mass.sum(), 2, center_on_mass=True)
    result = fit_crowded_epsf(
        fields, initial, min_delta_chi2=36, max_sources=5, max_calibration_steps=60
    )
    scores = []
    for center, (reserved, errors), before, after in zip(
        centers, tests, result.discoveries, result.fields, strict=True
    ):
        ((stamp, transform),) = reserved
        radius = torch.linalg.vector_norm(
            stamp.pixel_xy - transform(stamp.data.new_zeros(2)), dim=-1
        )
        background = stamp.valid_mask & (radius > 7.5)
        score = stamp.valid_mask & (radius <= 7.5)
        row = {
            "first_dither_cutout_xy": center.tolist(),
            "wcs_affine_validation_max_px": errors,
            "n_sources": len(after.flux),
            "initial_stop_reason": before.stop_reason,
            "evaluation_pixels": int(score.sum()),
        }
        for label, psf, scene in (
            ("initial", initial, before),
            ("learned", result.response, after),
        ):
            prediction = (
                psf(stamp.pixel_xy[..., None, :] - transform(scene.positions_xy))
                @ scene.flux
            )
            dif = stamp.data - prediction
            # Adapt one constant offset on the outer pixels. Score only the interior.
            precision = stamp.variance[background].reciprocal()
            level = (precision @ dif[background]) / precision.sum()
            row[label + "_heldout_rms_ujy"] = float(
                (dif[score] - level).square().mean().sqrt()
            )
            row[label + "_heldout_whitened_rms"] = float(
                ((dif[score] - level).square() / stamp.variance[score]).mean().sqrt()
            )
        scores.append(row)
    return {
        "scope": "Two training dithers and one withheld dither within the same fit visit. No external PSF or source truth.",
        "ingestion_sha256": sha256(report_path),
        "subject": identify_subject(),
        "train": [row["archive_uri"] for row in records[:2]],
        "held": records[2]["archive_uri"],
        "setup": {
            "min_delta_chi2": 36,
            "max_sources": 5,
            "max_calibration_steps": 60,
            "spline_shape_yx": list(mass.shape),
            "oversampling": 2,
            "initial_width_pix": 0.8,
        },
        "initial_chi2": float(result.initial_chi2),
        "learned_chi2": float(result.chi2),
        "patches": scores,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ingestion", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = json.dumps(measure(args.ingestion), indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(result + "\n")


if __name__ == "__main__":
    main()
