"""Isolate the contribution of outside sources on fixed M92 native pixels."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

from astropy.wcs import WCS
import torch

from benchmarks.bench_psf_lmc_photutils import _held_metrics
from benchmarks.bench_psf_lmc_spatial import _pool
from benchmarks.bench_psf_m92_native import _catalogue, _region
from benchmarks.bench_psf_m92_wings import (
    LIBRARY_SHA256,
    LibraryResponse,
    _fit,
    _load_table,
    _response_tables,
)
from benchmarks.smoke_psf_lmc_dithers import prepare_lmc_fields
from benchmarks.stage_psf_m92_native import MANIFEST, PHASES
from torchsky_harness.subject import identify_subject, sha256

CORE_RADIUS = 9
CORE_SEARCH_RADIUS = 6.0
HALO_RADIUS = 16
HALO_SEARCH_RADIUS = 12
CORE_CAP = 12
HALO_CAP = 24


def _core_stamp(stamp):
    radius = (stamp.data.shape[0] - 1) // 2
    if stamp.data.shape != (2 * radius + 1, 2 * radius + 1) or radius < CORE_RADIUS:
        raise ValueError(
            "expected a centered square stamp containing the score footprint"
        )
    crop = slice(radius - CORE_RADIUS, radius + CORE_RADIUS + 1)
    return replace(
        stamp,
        data=stamp.data[crop, crop],
        variance=stamp.variance[crop, crop],
        pixel_xy=stamp.pixel_xy[crop, crop],
        mask=stamp.valid_mask[crop, crop],
    )


def halo_search(core_search):
    axis = torch.arange(
        -HALO_SEARCH_RADIUS,
        HALO_SEARCH_RADIUS + 1,
        dtype=core_search.dtype,
        device=core_search.device,
    )
    coarse = torch.cartesian_prod(axis, axis)
    return torch.cat((core_search, coarse[(coarse.abs() > CORE_SEARCH_RADIUS).any(-1)]))


def _scene(fit):
    return torch.column_stack((fit.positions_xy, fit.flux))


def _subtract_fixed(exposure, scene):
    if len(scene) == 0:
        return exposure
    stamp = exposure.stamp
    center = exposure.reference_to_detector(scene[:, :2])
    flux = (
        exposure.response.pixel_fractions(stamp.pixel_xy[..., None, :], center)
        @ scene[:, 2]
    )
    return replace(exposure, stamp=replace(stamp, data=stamp.data - flux))


def compare_patch(field, held, response, wcs, *, core_cap=CORE_CAP, halo_cap=HALO_CAP):
    start = time.monotonic()
    expanded = field.exposures(response)
    core = [replace(e, stamp=_core_stamp(e.stamp)) for e in expanded]
    anchor, transform = held
    score_stamp = _core_stamp(anchor)

    def predict(pixels, centers):
        return response.pixel_fractions(
            torch.from_numpy(pixels), torch.from_numpy(centers)
        ).numpy()

    reference_only = _fit(core, field.search_xy, core_cap)
    joint = _fit(expanded, halo_search(field.search_xy), halo_cap)
    joint_scene = _scene(joint)
    outside = joint_scene[(joint_scene[:, :2].abs() > CORE_SEARCH_RADIUS).any(-1)]
    corrected = [_subtract_fixed(e, outside) for e in core]
    fixed = _fit(corrected, field.search_xy, core_cap)
    methods = {
        "core_only": (reference_only, _scene(reference_only)),
        "fixed_halo": (fixed, torch.cat((_scene(fixed), outside))),
        "joint_halo": (joint, joint_scene),
    }
    mappings = [*(e.reference_to_detector for e in core), transform]
    rows = [
        *(_region(e.stamp, e.reference_to_detector) for e in core),
        _region(score_stamp, transform),
    ]
    result = {}
    for name, (fit, scene) in methods.items():
        catalogue = _catalogue(scene.numpy(), mappings, wcs)
        for source, is_outside in zip(
            catalogue,
            (scene[:, :2].abs() > CORE_SEARCH_RADIUS).any(-1).tolist(),
            strict=True,
        ):
            source["outside_core_search"] = is_outside
        result[name] = {
            "scores": _held_metrics(score_stamp, transform, scene.numpy(), predict),
            "source_search_stop": fit.stop_reason,
            "objective": float(fit.chi2),
            "sources": catalogue,
        }
    return {
        "regions_by_dither": rows,
        "expanded_training": [
            _region(e.stamp, e.reference_to_detector) for e in expanded
        ],
        "fit_wall_s": time.monotonic() - start,
        "methods": result,
    }


def measure(ingestion, geometry, table, *, patch_ids=None):
    report = json.loads(ingestion.read_bytes())
    frozen = json.loads(geometry.read_bytes())
    if report["manifest_sha256"] != sha256(MANIFEST) or frozen[
        "manifest_sha256"
    ] != sha256(MANIFEST):
        raise ValueError("expected the frozen M92 F277W footprint")
    patches = frozen["patches"]
    all_ids = [p["patch_index"] for p in patches]
    if all_ids != list(range(len(patches))):
        raise ValueError("frozen M92 geometry must use ordered unique patch indices")
    selected = all_ids if patch_ids is None else sorted(set(patch_ids))
    if not selected or not set(selected) <= set(all_ids):
        raise ValueError("patch ids must be in the original M92 geometry")
    centers = [patches[index]["first_dither_cutout_xy"] for index in selected]
    records, _, fields, held = prepare_lmc_fields(
        ingestion,
        phases=PHASES,
        patch_count=len(centers),
        detector_coordinates=True,
        centers_xy=centers,
        stamp_radius=HALO_RADIUS,
    )
    response = LibraryResponse(_response_tables(table)[0])
    wcs = WCS(records[0]["native_pixels"]["native_wcs_header"], fix=False).celestial
    rows = []
    for index, field, (reserved, errors) in zip(selected, fields, held, strict=True):
        [held_stamp] = reserved
        row = compare_patch(field, held_stamp, response, wcs)
        expected = patches[index]
        for have, want in zip(
            row["regions_by_dither"], expected["regions_by_dither"], strict=True
        ):
            key = "native_bounds_xyxy_zero_based_half_open"
            if have[key] != want[key]:
                raise ValueError(f"patch {index} differs from the frozen core geometry")
        row.update(
            patch_index=index,
            first_dither_cutout_xy=expected["first_dither_cutout_xy"],
            wcs_affine_validation_max_px=errors,
        )
        rows.append(row)
        print(f"scored patch {index} in {row['fit_wall_s']:.1f} s", flush=True)
    return {
        "subject": identify_subject(),
        "scope": "Same reserved M92 core pixels. Wider training stamps may overlap. Each patch is fitted separately and contributes disjoint reserved score pixels.",
        "ingestion_sha256": sha256(ingestion),
        "geometry_sha256": sha256(geometry),
        "library_sha256": LIBRARY_SHA256,
        "training": [row["archive_uri"] for row in records[:2]],
        "reserved": records[-1]["archive_uri"],
        "settings": {
            "core_stamp_radius_px": CORE_RADIUS,
            "core_search_radius_px": CORE_SEARCH_RADIUS,
            "core_cap": CORE_CAP,
            "halo_stamp_radius_px": HALO_RADIUS,
            "halo_search_radius_px": HALO_SEARCH_RADIUS,
            "halo_cap": HALO_CAP,
        },
        "patches": rows,
        "totals": {
            name: _pool([row["methods"][name]["scores"] for row in rows])
            for name in rows[0]["methods"]
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ingestion", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--patch", action="append", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = measure(
        args.ingestion, args.geometry, _load_table(args.library), patch_ids=args.patch
    )
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
