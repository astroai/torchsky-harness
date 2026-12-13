"""Fit the matched M92 injection challenge without reading the scoring truth."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from benchmarks.bench_psf_lmc_photutils import _fit_native_flux
from benchmarks.bench_psf_m92_halo import (
    HALO_RADIUS,
    measure,
)
from benchmarks.bench_psf_m92_wings import (
    LibraryResponse,
    _load_table,
    _response_tables,
)
from benchmarks.smoke_psf_lmc_dithers import prepare_lmc_fields
from benchmarks.stage_psf_m92_native import PHASES
from torchsky_harness.subject import sha256


def read_positions(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ids = [row["source_id"] for row in rows]
    xy = np.array([(float(row["x"]), float(row["y"])) for row in rows]).reshape(-1, 2)
    if len(set(ids)) != len(ids) or not np.isfinite(xy).all():
        raise ValueError("positions require distinct IDs and finite x,y")
    return ids, xy


def _drop_duplicate_nuisance(targets, nuisance):
    distance = np.linalg.norm(nuisance[:, None, :] - targets, axis=-1)
    return nuisance[(distance > 0.5).all(axis=1)]


def _forced_groups(ingestion, geometry, response, targets_file, nuisance_file):
    """Return the locked target ownership and nuisance locations for each field."""
    targets, native = read_positions(targets_file)
    _, nuisance = read_positions(nuisance_file)
    nuisance = _drop_duplicate_nuisance(native, nuisance)
    patches = json.loads(geometry.read_bytes())["patches"]
    _, _, fields, _ = prepare_lmc_fields(
        ingestion,
        phases=PHASES,
        patch_count=len(patches),
        detector_coordinates=True,
        centers_xy=[p["first_dither_cutout_xy"] for p in patches],
        stamp_radius=HALO_RADIUS,
    )
    # Use the closest frozen tile as the unique owner of each supplied target.
    origins = np.array(
        [p["regions_by_dither"][0]["native_center_xy_zero_based"] for p in patches]
    )
    owner = np.linalg.norm(native[:, None, :] - origins, axis=-1).argmin(axis=1)
    for i, field in enumerate(fields):
        src = np.flatnonzero(owner == i)
        if len(src) == 0:
            continue
        exposures = field.exposures(response)
        transform = exposures[0].reference_to_detector
        basis = transform(
            torch.tensor([[0, 0], [1, 0], [0, 1]], dtype=torch.float64)
        ).numpy()
        anchor = basis[0]
        native_to_ref = np.linalg.inv(basis[1:] - anchor)
        # Keep nuisance neighbours whose tabulated library can reach the stamp.
        local = nuisance[
            (np.abs(nuisance - anchor) <= HALO_RADIUS + 24 + 1).all(axis=1)
        ]
        xy = (np.vstack((native[src], local)) - anchor) @ native_to_ref
        yield i, [targets[j] for j in src], native[src], exposures, xy


def _forced_sources(ids, native, flux):
    return [
        {
            "source_id": source_id,
            "x_px": float(position[0]),
            "y_px": float(position[1]),
            "flux_ujy": float(value),
        }
        for source_id, position, value in zip(
            ids, native, flux[: len(ids)], strict=True
        )
    ]


def force_fit(ingestion, geometry, table, targets_file, nuisance_file):
    response = LibraryResponse(_response_tables(table)[0])

    def predict(pixels, centers):
        return response.pixel_fractions(
            torch.from_numpy(pixels), torch.from_numpy(centers)
        ).numpy()

    forced, failures = [], []
    for i, ids, native, exposures, xy in _forced_groups(
        ingestion, geometry, response, targets_file, nuisance_file
    ):
        measurements = [(e.stamp, e.reference_to_detector, predict) for e in exposures]
        start = np.column_stack((xy, np.zeros(len(xy))))
        try:
            scene, _ = _fit_native_flux(measurements, start)
        except (ValueError, RuntimeError) as error:
            failures.append(
                {
                    "patch_index": i,
                    "reason": str(error),
                    "targets": ids,
                }
            )
            continue
        forced.extend(_forced_sources(ids, native, scene[:, 2]))
    return {
        "scope": "Nonnegative flux fit at common fixed targets and nuisance positions, with constant backgrounds profiled per exposure",
        "nuisance_sha256": sha256(nuisance_file),
        "targets_sha256": sha256(targets_file),
        "sources": forced,
        "failed_patches": failures,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ingestion", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--targets", type=Path)
    parser.add_argument("--nuisance", type=Path)
    args = parser.parse_args()
    if (args.targets is None) != (args.nuisance is None):
        parser.error("forced fitting requires both targets and nuisance positions")
    table = _load_table(args.library)
    if args.targets is not None:
        result = force_fit(
            args.ingestion, args.geometry, table, args.targets, args.nuisance
        )
    else:
        result = measure(args.ingestion, args.geometry, table)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
