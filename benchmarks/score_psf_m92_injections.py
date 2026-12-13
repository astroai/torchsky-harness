"""Score real-background M92 injections using paired control catalogues."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.score_psf_blind_catalog import match_sources
from benchmarks.score_psf_m92_catalogues import _read_dolphot
from torchsky_harness.subject import sha256

BLIND_RADIUS = 0.5
FORCED_RADIUS = 0.02
SEARCH_RADIUS = 12


def _position(row):
    return np.array((row["x_px"], row["y_px"]))


def _pairs(wanted, found, radius):
    i, j = match_sources(wanted, found, radius)
    return dict(zip(i.tolist(), j.tolist(), strict=True))


def _known_flux(star, aperture):
    if not aperture:
        return star["total_flux_ujy"]
    return float(np.mean(star["aperture10_flux_ujy_by_dither"][:2]))


def _separation(left, right):
    return float(np.linalg.norm(_position(left) - _position(right)))


def _blind_rows(truth, control, injected, *, aperture):
    hits = _pairs(truth, injected, BLIND_RADIUS)
    existing = _pairs(control, injected, BLIND_RADIUS)
    already_at_position = {
        i
        for i, target in enumerate(truth)
        if any(_separation(target, row) <= BLIND_RADIUS for row in control)
    }
    preserved = set(existing.values())
    new_candidates = set(range(len(injected))) - preserved
    rows = []
    for i, star in enumerate(truth):
        row = injected[hits[i]] if i in hits else None
        flux = _known_flux(star, aperture)
        rows.append(
            {
                "source_id": star["source_id"],
                "component": star["component"],
                "boundary_case": star["boundary_case"],
                "primary_core_mask_radius_pixel": star[
                    "primary_core_mask_radius_pixel"
                ],
                "matched": row is not None,
                "matched_new_detection": i in hits and hits[i] in new_candidates,
                "confounded_by_control": i in already_at_position,
                "centroid_error_pixel": _separation(star, row)
                if row is not None
                else None,
                "flux_ujy": row["flux_ujy"] if row is not None else None,
                "injected_flux_ujy": flux,
            }
        )
    return {
        "sources": rows,
        "control_detections": len(control),
        "injected_detections": len(injected),
        "control_linked_detections": len(preserved),
        "new_detections_unmatched_to_injections": len(
            new_candidates - set(hits.values())
        ),
    }


def _forced_rows(truth, control, injected, *, aperture):
    before = _pairs(truth, control, FORCED_RADIUS)
    after = _pairs(truth, injected, FORCED_RADIUS)
    rows = []
    for i, star in enumerate(truth):
        fit = injected[after[i]]["flux_ujy"] if i in after else None
        base = control[before[i]]["flux_ujy"] if i in before else None
        rows.append(
            {
                "source_id": star["source_id"],
                "component": star["component"],
                "boundary_case": star["boundary_case"],
                "primary_core_mask_radius_pixel": star[
                    "primary_core_mask_radius_pixel"
                ],
                "matched": fit is not None,
                "control_flux_ujy": base,
                "injected_image_flux_ujy": fit,
                "paired_flux_ujy": fit - base
                if fit is not None and base is not None
                else None,
                "injected_flux_ujy": _known_flux(star, aperture),
            }
        )
    return rows


def _med(values):
    return float(np.median(values)) if len(values) else None


def _summary(rows, *, forced=False):
    sections = {
        "all": rows,
        "companions": [r for r in rows if r["component"] == "companion"],
        "boundary_companions": [
            r for r in rows if r["component"] == "companion" and r["boundary_case"]
        ],
        "masked_pair_companions": [
            r
            for r in rows
            if r["component"] == "companion" and r["primary_core_mask_radius_pixel"] > 0
        ],
    }
    result = {}
    for name, population in sections.items():
        group = {
            "truth": len(population),
            "matched": sum(row["matched"] for row in population),
        }
        if forced:
            paired = [
                row["paired_flux_ujy"] / row["injected_flux_ujy"] - 1
                for row in population
                if row["paired_flux_ujy"] is not None
            ]
            group.update(
                n_paired_flux=len(paired),
                median_signed_fractional_flux_error=_med(paired),
                median_absolute_fractional_flux_error=_med(np.abs(paired)),
            )
        else:
            clean = [row for row in population if not row["confounded_by_control"]]
            recovered = [row for row in clean if row["matched_new_detection"]]
            errors = [r["flux_ujy"] / r["injected_flux_ujy"] - 1 for r in recovered]
            group.update(
                unconfounded_truth=len(clean),
                unconfounded_new_matches=len(recovered),
                median_absolute_fractional_flux_error=_med(np.abs(errors)),
                median_centroid_error_pixel=_med(
                    [r["centroid_error_pixel"] for r in recovered]
                ),
            )
        result[name] = group
    return result


def _patch_catalogue(items, anchors):
    result = [[] for _ in anchors]
    for row in items:
        offsets = _position(row) - anchors
        nearest = int(np.square(offsets).sum(axis=-1).argmin())
        if (np.abs(offsets[nearest]) <= SEARCH_RADIUS).all():
            result[nearest].append(row)
    return result


def score(truth_path, geometry, torchsky, dolphot):
    truth = json.loads(truth_path.read_bytes())["sources"]
    frozen = json.loads(geometry.read_bytes())["patches"]
    for row in truth:
        row["x_px"], row["y_px"] = row["native_xy_zero_based_by_dither"][0]
    anchors = np.array(
        [p["regions_by_dither"][0]["native_center_xy_zero_based"] for p in frozen]
    )
    modes = ("control", "injected")
    torch_blind = [
        json.loads((torchsky / mode / "blind.json").read_bytes())["patches"]
        for mode in modes
    ]
    methods = ["core_only", "fixed_halo", "joint_halo"]
    blind = {}
    for method in methods:
        blind[method] = [
            [
                [
                    {
                        **star,
                        "x_px": star["native_xy_zero_based_by_dither"][0][0],
                        "y_px": star["native_xy_zero_based_by_dither"][0][1],
                    }
                    for star in p["methods"][method]["sources"]
                ]
                for p in rows
            ]
            for rows in torch_blind
        ]
    blind["dolphot"] = [
        _patch_catalogue(
            _read_dolphot(
                dolphot / mode / "m92-blind", dolphot / mode / "m92-blind.columns"
            )[1],
            anchors,
        )
        for mode in modes
    ]
    common_confusion = {
        star["source_id"]
        for star in truth
        if any(
            _separation(star, candidate) <= BLIND_RADIUS
            for control, _ in blind.values()
            for candidate in control[star["patch_index"]]
        )
    }
    result = {
        "truth_sha256": sha256(truth_path),
        "geometry_sha256": sha256(geometry),
        "common_control_confounded_sources": sorted(common_confusion),
        "blind": {},
        "forced": {},
    }
    for method, (control, injected) in blind.items():
        patches = [
            _blind_rows(
                [r for r in truth if r["patch_index"] == i],
                base,
                fit,
                aperture=method != "dolphot",
            )
            for i, (base, fit) in enumerate(zip(control, injected, strict=True))
        ]
        rows = [row for patch in patches for row in patch["sources"]]
        result["blind"][method] = {
            "summary": _summary(rows),
            "common_unconfounded_summary": _summary(
                [row for row in rows if row["source_id"] not in common_confusion]
            ),
            "new_detections_unmatched_to_injections": sum(
                p["new_detections_unmatched_to_injections"] for p in patches
            ),
            "patches": patches,
        }
    torch_forced = [
        json.loads((torchsky / mode / "forced.json").read_bytes()) for mode in modes
    ]
    dol_forced = [
        _read_dolphot(
            dolphot / mode / "m92-forced",
            dolphot / mode / "m92-forced.columns",
            forced=True,
        )[1]
        for mode in modes
    ]
    for method, (control, injected) in (
        ("torchsky", tuple(row["sources"] for row in torch_forced)),
        ("dolphot", dol_forced),
    ):
        rows = _forced_rows(truth, control, injected, aperture=method != "dolphot")
        result["forced"][method] = {
            "summary": _summary(rows, forced=True),
            "sources": rows,
        }
    result["forced"]["torchsky"]["failed_patches"] = [
        r["failed_patches"] for r in torch_forced
    ]
    common_forced = set.intersection(
        *(
            {
                row["source_id"]
                for row in method["sources"]
                if row["paired_flux_ujy"] is not None
            }
            for method in result["forced"].values()
        )
    )
    for method in result["forced"].values():
        method["common_measured_summary"] = _summary(
            [row for row in method["sources"] if row["source_id"] in common_forced],
            forced=True,
        )
    result["input_sha256"] = {
        "torchsky": {
            f"{mode}/{name}": sha256(torchsky / mode / name)
            for mode in modes
            for name in ("blind.json", "forced.json")
        },
        "dolphot": {
            f"{mode}/{name}": sha256(dolphot / mode / name)
            for mode in modes
            for name in (
                "m92-blind",
                "m92-blind.columns",
                "m92-forced",
                "m92-forced.columns",
            )
        },
    }
    result["scope"] = (
        "Association within 0.5 native pixel for discovery; 0.02 pixel for fixed-position output. "
        "Existing real sources identify confounding via masked controls. "
        "Unmatched new detections are a differential diagnostic on unknown real backgrounds."
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--torchsky", type=Path, required=True)
    parser.add_argument("--dolphot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = score(args.truth, args.geometry, args.torchsky, args.dolphot)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
