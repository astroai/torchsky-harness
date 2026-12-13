"""Calibrate a catalogue-free stationary F277W ePSF on native M92 dithers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from astropy.wcs import WCS
import numpy as np
import torch

from benchmarks.bench_psf_lmc_photutils import (
    _fit_field,
    _held_metrics,
    _torch_response,
)
from benchmarks.bench_psf_lmc_spatial import _check_patches, _detector_bounds, _pool
from benchmarks.smoke_psf_lmc_dithers import prepare_lmc_fields
from benchmarks.stage_psf_m92_native import MANIFEST, PHASES
from torchsky.catalogs import fit_crowded_epsf
from torchsky.map.operators.epsf import SplinePixelResponse
from torchsky_harness.subject import identify_subject, sha256

PATCH_COUNT = 12
SETTINGS = {"min_delta_chi2": 36, "max_sources": 5, "max_calibration_steps": 60}


def _region(stamp, transform):
    lo, hi = stamp.pixel_xy[0, 0], stamp.pixel_xy[-1, -1]
    center = transform(lo.new_zeros(2))
    return {
        "native_bounds_xyxy_zero_based_half_open": torch.cat((lo, hi + 1))
        .long()
        .tolist(),
        "native_center_xy_zero_based": center.tolist(),
        "valid_pixels": int(stamp.valid_mask.sum()),
    }


def _catalogue(scene, transforms, first_wcs):
    positions = torch.from_numpy(scene[:, :2])
    native = torch.stack([transform(positions) for transform in transforms], dim=1)
    sky = first_wcs.all_pix2world(native[:, 0].numpy(), 0)
    return [
        {
            "source_index": i,
            "radec_deg": sky[i].tolist(),
            "native_xy_zero_based_by_dither": native[i].tolist(),
            "flux_ujy": float(row[2]),
        }
        for i, row in enumerate(scene)
    ]


def _flux_support(response, stamps, positions):
    """Measure retained response and conditional flux information on fit pixels."""
    fractions, center_valid, design = [], [], []
    for dither, stamp in enumerate(stamps):
        xy = stamp.pixel_xy.reshape(-1, 2)
        valid = stamp.valid_mask.flatten()
        offsets = xy[:, None, :] - positions[None, :, dither, :]
        center_valid.append(valid[offsets.square().sum(-1).argmin(0)])
        pixels = response(offsets[valid])
        fractions.append(pixels.sum(0))
        weight = stamp.variance[stamp.valid_mask].reciprocal()
        weighted_mean = (weight @ pixels) / weight.sum()
        design.append(weight.sqrt()[:, None] * (pixels - weighted_mean))
    columns = torch.cat(design)
    indices = torch.arange(columns.shape[1])
    result = []
    for index, column in enumerate(columns.mT):
        neighbors = columns[:, indices != index]
        residual = column
        if neighbors.shape[1]:
            basis, singular, _ = torch.linalg.svd(neighbors, full_matrices=False)
            tolerance = torch.finfo(columns.dtype).eps * max(neighbors.shape)
            basis = basis[:, singular > tolerance * singular[0]]
            residual = column - basis @ (basis.mT @ column)
        result.append(
            {
                "training_psf_fraction": [float(row[index]) for row in fractions],
                "training_center_pixel_valid": [
                    bool(row[index]) for row in center_valid
                ],
                "flux_information_ujy_inv2": float(residual.square().sum()),
            }
        )
    return result


def diagnose(report_path: Path, fit_path: Path) -> dict:
    """Replay a saved catalogue's response on the original masked fit pixels."""
    fit = json.loads(fit_path.read_bytes())
    if fit["ingestion_sha256"] != sha256(report_path) or fit[
        "manifest_sha256"
    ] != sha256(MANIFEST):
        raise ValueError("fit does not match the frozen M92 inputs")
    records, _, fields, _ = prepare_lmc_fields(
        report_path, phases=PHASES, patch_count=PATCH_COUNT, detector_coordinates=True
    )
    if fit["dithers"] != [row["archive_uri"] for row in records]:
        raise ValueError("fit and ingestion dither order differs")
    response = SplinePixelResponse(
        torch.tensor(fit["stationary_spline_mass_yx"], dtype=torch.float64),
        fit["setup"]["oversampling"],
        center_on_mass=True,
    )
    patches = []
    for field, patch in zip(fields, fit["patches"], strict=True):
        exposures = field.exposures(response)
        for exposure, expected in zip(
            exposures, patch["regions_by_dither"][: len(exposures)], strict=True
        ):
            actual = _region(exposure.stamp, exposure.reference_to_detector)
            center_key = "native_center_xy_zero_based"
            if not np.allclose(
                actual.pop(center_key), expected[center_key], rtol=0, atol=1e-8
            ) or any(value != expected[key] for key, value in actual.items()):
                raise ValueError("saved fit does not match the training patch geometry")
        sources = patch["sources"]
        if sources:
            positions = torch.tensor(
                [row["native_xy_zero_based_by_dither"] for row in sources],
                dtype=torch.float64,
            )
            support = _flux_support(
                response, [row.stamp for row in exposures], positions
            )
        else:
            support = []
        patches.append(
            {
                "patch_index": patch["patch_index"],
                "sources": [
                    {**row, **diagnostics}
                    for row, diagnostics in zip(sources, support, strict=True)
                ],
            }
        )
    return {
        "fit_sha256": sha256(fit_path),
        "ingestion_sha256": fit["ingestion_sha256"],
        "training": fit["training"],
        "scope": "Training-pixel flux information after profiling per-dither backgrounds and other source fluxes, at fixed positions and fitted PSF.",
        "patches": patches,
    }


def measure(
    report_path: Path, *, prepare_only: bool = False, max_sources: int | None = None
) -> dict:
    settings = (
        SETTINGS if max_sources is None else {**SETTINGS, "max_sources": max_sources}
    )
    if type(settings["max_sources"]) is not int or settings["max_sources"] < 1:
        raise ValueError("max_sources must be a positive integer")
    manifest = json.loads(MANIFEST.read_bytes())
    ingestion = json.loads(report_path.read_bytes())
    if (
        ingestion["manifest_sha256"] != sha256(MANIFEST)
        or ingestion["box"] != manifest["footprint"]["box"]
    ):
        raise ValueError("ingestion does not match the frozen M92 footprint")
    products = tuple(
        row["archive_uri"].rsplit("/", 1)[-1] for row in manifest["nominal_dithers"]
    )
    records, centers, fields, held = prepare_lmc_fields(
        report_path, phases=PHASES, patch_count=PATCH_COUNT, detector_coordinates=True
    )
    lower, upper = _detector_bounds(records, products=products)
    knots = torch.arange(-6, 7, dtype=torch.float64) / 2
    weights = torch.exp(-0.5 * (knots / 0.8).square())
    mass = weights[:, None] * weights[None, :]
    seed = SplinePixelResponse(mass / mass.sum(), 2, center_on_mass=True)
    _check_patches(fields, held, seed, lower, upper)
    training = [field.exposures(seed) for field in fields]
    regions = [
        [*((row.stamp, row.reference_to_detector) for row in exposures), *reserved]
        for exposures, (reserved, _) in zip(training, held, strict=True)
    ]
    first_wcs = WCS(
        records[0]["native_pixels"]["native_wcs_header"], fix=False
    ).celestial
    patches = []
    for index, (center, (_, errors), measurements) in enumerate(
        zip(centers, held, regions, strict=True)
    ):
        footprint = [_region(stamp, transform) for stamp, transform in measurements]
        stamp, transform = measurements[-1]
        radius = torch.linalg.vector_norm(
            stamp.pixel_xy - transform(stamp.pixel_xy.new_zeros(2)), dim=-1
        )
        score = stamp.valid_mask & (radius <= 7.5)
        outer = stamp.valid_mask & (radius > 7.5)
        if not bool(score.any() & outer.any()):
            raise ValueError("reserved M92 patch is missing score or background pixels")
        patches.append(
            {
                "patch_index": index,
                "first_dither_cutout_xy": center.tolist(),
                "patch_center_radec_deg": first_wcs.all_pix2world(
                    [footprint[0]["native_center_xy_zero_based"]], 0
                )[0].tolist(),
                "wcs_affine_validation_max_px": errors,
                "regions_by_dither": footprint,
                "reserved_score_pixels": int(score.sum()),
                "reserved_background_pixels": int(outer.sum()),
            }
        )
    output = {
        "scope": "Native M92 F277W pixel prediction within one nominal visit in the frozen inner-detector footprint",
        "footprint": manifest["footprint"],
        "ingestion_sha256": sha256(report_path),
        "manifest_sha256": sha256(MANIFEST),
        "source_sha256": {
            name: sha256(Path(__file__).with_name(name))
            for name in (
                Path(__file__).name,
                "bench_psf_lmc_photutils.py",
                "bench_psf_lmc_spatial.py",
                "smoke_psf_lmc_dithers.py",
                "stage_psf_lmc_native.py",
                "stage_psf_m92_native.py",
            )
        },
        "dithers": [row["archive_uri"] for row in records],
        "training": [row["archive_uri"] for row in records[:2]],
        "reserved": records[-1]["archive_uri"],
        "held_background_convention": "Fit one constant per method using valid pixels farther than 7.5 px from the patch centre. Score the valid interior on the reserved dither.",
        "patches": patches,
    }
    if prepare_only:
        return output

    fitted = fit_crowded_epsf(fields, seed, **settings)
    profiles = {
        "seed": _torch_response(seed),
        "stationary": _torch_response(fitted.response),
    }
    training_chi2 = dict.fromkeys(profiles, 0.0)
    convergence = {name: [] for name in profiles}
    for patch, exposures, measurements, discovery in zip(
        patches, training, regions, fitted.discoveries, strict=True
    ):
        start = torch.cat(
            (discovery.positions_xy, discovery.flux[:, None]), dim=1
        ).numpy()
        patch["source_search_stop"] = discovery.stop_reason
        patch["scores"] = {}
        for name, profile in profiles.items():
            scene, _, chi2, converged = _fit_field(exposures, profile, start)
            training_chi2[name] += chi2
            convergence[name].append(converged)
            patch["scores"][name] = _held_metrics(*measurements[-1], scene, profile)
            if name == "stationary":
                patch["sources"] = _catalogue(
                    scene, [transform for _, transform in measurements], first_wcs
                )

    output.update(
        subject=identify_subject(),
        setup={
            **settings,
            "patches": PATCH_COUNT,
            "initial_width_px": 0.8,
            "oversampling": 2,
            "spline_shape_yx": list(mass.shape),
        },
        initial_chi2=float(fitted.initial_chi2),
        calibration_chi2=float(fitted.chi2),
        final_training_chi2=training_chi2,
        final_solver_converged=convergence,
        stationary_spline_mass_yx=fitted.response.mass_yx.tolist(),
        totals={
            name: _pool([patch["scores"][name] for patch in patches])
            for name in profiles
        },
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ingestion", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--max-sources", type=int)
    mode.add_argument(
        "--diagnose", type=Path, help="Replay a saved fit's flux support."
    )
    mode.add_argument(
        "--prepare-only",
        action="store_true",
        help="Verify and export the common patch geometry without fitting.",
    )
    args = parser.parse_args()
    if args.diagnose:
        result = diagnose(args.ingestion, args.diagnose)
    else:
        result = measure(
            args.ingestion, prepare_only=args.prepare_only, max_sources=args.max_sources
        )
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
