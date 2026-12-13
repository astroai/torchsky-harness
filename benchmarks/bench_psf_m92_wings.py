"""Test masked-core discovery with an aperture-matched NIRCam response ensemble."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

from astropy.wcs import WCS
import numpy as np
import torch

from benchmarks.bench_psf_lmc_photutils import _held_metrics
from benchmarks.bench_psf_lmc_spatial import _pool
from benchmarks.bench_psf_m92_native import PATCH_COUNT, SETTINGS, _catalogue, _region
from benchmarks.smoke_psf_lmc_dithers import prepare_lmc_fields
from benchmarks.stage_psf_m92_native import MANIFEST, PHASES
from torchsky.catalogs import CrowdedFieldExposure, fit_crowded_field
from torchsky.map.operators.epsf import NativePixelStamp
from torchsky_harness.subject import identify_subject, sha256

LIBRARY_SHA256 = "265fbe268cd93a4ec0f60e0381afa91e0624f6a19941967410c877ed11952642"
WING_PERTURBATION = 0.25
APERTURE_RADIUS = 10


@dataclass(frozen=True)
class LibraryResponse:
    """DOLPHOT NIRCam detector/phase interpolation on integer native pixels."""

    table: torch.Tensor

    def pixel_fractions(self, detector_xy, source_xy):
        anchor = (source_xy + 0.5).floor()
        offset = (detector_xy - anchor).round().long()
        field = ((source_xy + 0.5) / 512).clamp(0, 4)
        phase = 5 * (source_xy - anchor) + 3
        xy = torch.cat((field, phase), dim=-1)
        lower = torch.minimum(xy.floor().long(), offset.new_tensor([3, 3, 5, 5]))
        frac = xy - lower
        corners = offset.new_tensor(list(product((0, 1), repeat=4)), dtype=torch.bool)
        weights = torch.where(corners, frac[..., None, :], 1 - frac[..., None, :]).prod(
            -1
        )
        sx, sy, px, py = (lower[..., None, :] + corners).unbind(-1)
        ix, iy = (offset.clamp(-24, 24) + 24).unbind(-1)
        samples = self.table[sy, sx, py, px, iy[..., None], ix[..., None]]
        result = (weights * samples).sum(-1)
        return result.masked_fill((offset.abs() > 24).any(-1), 0)


def _load_table(path: Path) -> torch.Tensor:
    if sha256(path) != LIBRARY_SHA256:
        raise ValueError("expected the pinned DOLPHOT NRCBLONG F277W binary library")
    table = np.fromfile(path, dtype=">f4").reshape(5, 5, 7, 7, 49, 49)
    return torch.from_numpy(table.astype(np.float64))


def _response_tables(table):
    """Normalize library samples and form an aperture-preserving wing mode."""
    axis = torch.arange(-24, 25, dtype=table.dtype, device=table.device)
    radius = (axis[:, None].square() + axis.square()).sqrt()
    aperture = radius <= APERTURE_RADIUS
    nominal = table / table[..., aperture].sum(-1)[..., None, None]
    # Transfer mass between the core and wing while preserving their original
    # structure within each region. Ramp the transfer from 2 to 4 pixels.
    wings = nominal * ((radius - 2) / 2).clamp(0, 1)
    core = nominal - wings
    wing_mass = wings[..., aperture].sum(-1)
    core_mass = core[..., aperture].sum(-1)
    mode = wings - core * (wing_mass / core_mass)[..., None, None]
    return nominal, mode


def _methods(table):
    nominal, mode = _response_tables(table)
    response = LibraryResponse(nominal)
    variants = tuple(
        LibraryResponse(nominal + delta * mode)
        for delta in (-WING_PERTURBATION, WING_PERTURBATION)
    )
    if any(bool((variant.table < 0).any()) for variant in variants):
        raise ValueError("response perturbation leaves the positive PSF domain")
    return response, {"library": (), "wing_ensemble": variants}


def _fit(exposures, search, cap):
    return fit_crowded_field(
        exposures,
        search,
        min_delta_chi2=SETTINGS["min_delta_chi2"],
        max_sources=cap,
    )


def measure(ingestion: Path, table, *, cap):
    frozen = json.loads(ingestion.read_bytes())
    if frozen["manifest_sha256"] != sha256(MANIFEST):
        raise ValueError("expected the frozen F277W M92 input manifest")
    records, centers, fields, held = prepare_lmc_fields(
        ingestion, phases=PHASES, patch_count=PATCH_COUNT, detector_coordinates=True
    )
    response, methods = _methods(table)
    wcs = WCS(records[0]["native_pixels"]["native_wcs_header"], fix=False).celestial

    def predict(xy, center):
        return response.pixel_fractions(
            torch.from_numpy(xy), torch.from_numpy(center)
        ).numpy()

    result = {}
    for name, alternatives in methods.items():
        patches = []
        for index, (field, center, ([(stamp, transform)], _)) in enumerate(
            zip(fields, centers, held, strict=True)
        ):
            train = field.exposures(response)
            exposures = [
                CrowdedFieldExposure(
                    e.stamp, response, e.reference_to_detector, alternatives
                )
                for e in train
            ]
            fit = _fit(exposures, field.search_xy, cap)
            mappings = [*(e.reference_to_detector for e in train), transform]
            scene = torch.column_stack((fit.positions_xy, fit.flux)).numpy()
            patches.append(
                {
                    "patch_index": index,
                    "first_dither_cutout_xy": center.tolist(),
                    "regions_by_dither": [
                        *(_region(e.stamp, e.reference_to_detector) for e in train),
                        _region(stamp, transform),
                    ],
                    "source_search_stop": fit.stop_reason,
                    "training_objective": float(fit.chi2),
                    "sources": _catalogue(scene, mappings, wcs),
                    "scores": _held_metrics(stamp, transform, scene, predict),
                }
            )
        result[name] = {
            "patches": patches,
            "totals": _pool([p["scores"] for p in patches]),
        }
    return {
        "scope": "Catalogue-free native M92 F277W, fixed wide response. Same mean PSF and common aperture for both methods.",
        "ingestion_sha256": sha256(ingestion),
        "training": [row["archive_uri"] for row in records[:2]],
        "reserved": records[-1]["archive_uri"],
        "max_sources": cap,
        "min_delta_chi2": SETTINGS["min_delta_chi2"],
        "results": result,
    }


def simulate(table, *, repeats):
    """Inject an off-ensemble wing strength on two dithered noisy images."""
    response, methods = _methods(table)
    nominal, mode = _response_tables(table)
    xy = torch.arange(-8, 9, dtype=torch.float64)
    yy, xx = torch.meshgrid(xy, xy, indexing="ij")
    pixels = torch.stack((xx, yy), -1)
    axis = torch.arange(-2, 2.1, 0.5, dtype=xy.dtype)
    search = torch.cartesian_prod(axis, axis)
    rows = []
    for radius, trial, injected in product(
        (0.0, 1.5, 2.5, 3.5), range(repeats), (False, True)
    ):
        rng = torch.Generator().manual_seed(1729 + trial)
        center = 0.6 * torch.rand((2,), generator=rng, dtype=xy.dtype) - 0.3
        flux = float((8, 20, 50)[trial % 3]) if injected else 0.0
        truth = LibraryResponse(nominal + (0.125 if trial % 2 else -0.125) * mode)
        measurements = []
        for shift in ((224.0, 992.0), (226.26, 1000.71)):
            delta = xy.new_tensor(shift)
            native = pixels + delta.round()
            star = center + delta
            valid = (native - star).square().sum(-1) >= radius**2
            data = flux * truth.pixel_fractions(native, star) + 0.02 * torch.randn(
                xx.shape, generator=rng, dtype=xy.dtype
            )
            stamp = NativePixelStamp(
                data, torch.full_like(data, 0.02**2), native, valid
            )

            def transform(points, delta=delta):
                return points + delta

            measurements.append((stamp, transform))
        for name, alternatives in methods.items():
            fit = _fit(
                [
                    CrowdedFieldExposure(stamp, response, transform, alternatives)
                    for stamp, transform in measurements
                ],
                search,
                2,
            )
            distance = torch.linalg.vector_norm(fit.positions_xy - center, dim=-1)
            hit = bool(injected and (distance <= 0.5).any())
            rows.append(
                {
                    "method": name,
                    "mask_radius_pixel": radius,
                    "trial": trial,
                    "injected_flux_ujy": flux,
                    "source_count": int(len(fit.flux)),
                    "matched": hit,
                    "centroid_error_pixel": float(distance.min()) if hit else None,
                    "recovered_flux_ujy": float(fit.flux[distance.argmin()])
                    if hit
                    else None,
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--ingestion", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-sources", type=int, default=12)
    parser.add_argument("--injection-repeats", type=int, default=12)
    args = parser.parse_args()
    if args.injection_repeats < 1:
        parser.error("--injection-repeats must be positive")
    table = _load_table(args.library)
    score = {
        "subject": identify_subject(),
        "library_sha256": LIBRARY_SHA256,
        "aperture_radius_pixel": APERTURE_RADIUS,
        "wing_perturbations": [-WING_PERTURBATION, 0.0, WING_PERTURBATION],
        "injections": simulate(table, repeats=args.injection_repeats),
    }
    if args.ingestion:
        score["m92"] = measure(args.ingestion, table, cap=args.max_sources)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(score, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
