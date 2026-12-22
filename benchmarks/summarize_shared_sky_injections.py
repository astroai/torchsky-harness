"""Summarize paired science injections without excluding failed windows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from torchsky_harness.subject import sha256


def quantify(rows):
    contrasts = [row["contrasts"] for row in rows]
    cases = {}
    for scene in ("pair", "pair_wings"):
        windows = [r["compact_windows"][scene] for r in contrasts]
        ratios = [
            abs(w["flux_ratio_fractional_error"])
            for w in windows
            if w["flux_ratio_fractional_error"] is not None
        ]
        astrometry = [
            w["separation_vector_error_norm_mas"]
            for w in windows
            if w["separation_vector_error_norm_mas"] is not None
        ]
        cases[scene] = {
            "attempts": len(windows),
            "positive_two_window_fits": len(ratios),
            "median_abs_combined_flux_error": median(
                abs(w["combined_flux_fractional_error"]) for w in windows
            ),
            "median_abs_flux_ratio_error": median(ratios) if ratios else None,
            "median_separation_error_mas": median(astrometry) if astrometry else None,
        }
    native = [
        v
        for row in rows
        for by_visit in row["held"].values()
        for v in by_visit.values()
    ]
    return {
        "median_diffuse_throughput": median(c["diffuse_throughput"] for c in contrasts),
        "median_abs_stellar_leakage": median(
            abs(c["stellar_false_diffuse_over_diffuse_truth"]) for c in contrasts
        ),
        "median_abs_wing_leakage": median(
            abs(c["wing_change_false_diffuse_over_diffuse_truth"]) for c in contrasts
        ),
        "median_held_native_relative_l2": median(
            v["relative_incremental_l2"] for v in native
        ),
        "median_scene_grid_discrepancy_over_err": median(
            v["fit_quadrature_check_rms_over_err"] for v in native
        ),
        "max_scene_grid_discrepancy_over_err": max(
            v["fit_quadrature_check_rms_over_err"] for v in native
        ),
        "compact_scenarios": cases,
    }


def summarize(run, pedestal):
    if run["target"] != pedestal["target"]:
        raise ValueError("science and pedestal runs use different fields")
    if any(
        run[k] != pedestal[k]
        for k in ("primary_sha256", "joint_sha256", "protocol_sha256")
    ):
        raise ValueError(
            "science and pedestal runs refer to different benchmark inputs"
        )
    rows = run["results"]
    probes = {row["primary_patch_index"]: row for row in pedestal["rows"]}
    if set(probes) != {r["primary_patch_index"] for r in rows}:
        raise ValueError("pedestal replay must use the same supported patches")
    for patch in rows:
        check = probes[patch["primary_patch_index"]][
            "compensated_aperture_throughput_profiled"
        ]
        staged = patch["calibration_arms"]["staged"]["models"]["pixel_basis"][
            "contrasts"
        ]["diffuse_throughput"]
        if abs(check - staged) > 1e-7:
            raise ValueError(
                f"pedestal replay disagrees with the staged profiled fit: {check} versus {staged}"
            )
    arms = rows[0]["calibration_arms"]
    return {
        "target": run["target"],
        "patch_count": len(rows),
        "max_truth_quadrature_difference_over_err": max(
            v["max_quadrature_difference_over_err"]
            for row in rows
            for visits in row["truth_resolution"].values()
            for v in visits
        ),
        "calibrations": {
            optical: {
                sky: quantify(
                    [row["calibration_arms"][optical]["models"][sky] for row in rows]
                )
                for sky in arms[optical]["models"]
            }
            for optical in arms
        },
        "pedestal_check": pedestal["rows"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "json-out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    data = {}
    for field in ("47tuc", "m92"):
        scores = args.root / f"{field}_scores.json"
        pedestal = args.root / f"{field}_pedestal_check.json"
        data[field] = summarize(
            json.loads(scores.read_text()), json.loads(pedestal.read_text())
        )
        data[field].update(
            scores_sha256=sha256(scores), pedestal_sha256=sha256(pedestal)
        )
    data["source_sha256"] = sha256(Path(__file__))
    with args.json_out.open("x") as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
