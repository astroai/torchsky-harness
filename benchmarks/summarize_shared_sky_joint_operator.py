"""Verify complete fine-grid coverage and pair the staged/joint sky replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

from benchmarks import bench_shared_sky_47tuc as pilot
from torchsky_harness.subject import sha256


def summarize(primary, finer, joint_scene):
    config = primary["protocol"]
    held = [i for i, p in enumerate(config["products"]) if p["held"]]
    fine_by_patch = {r["primary_patch_index"]: r["refined"] for r in finer["patches"]}
    expected = {i for i, p in enumerate(primary["patches"]) if p["status"] == "scored"}
    if set(fine_by_patch) != expected or len(finer["patches"]) != len(expected):
        raise ValueError(
            "fine replay does not contain exactly the primary held cohorts"
        )
    for j, p in fine_by_patch.items():
        if p["support"] != primary["patches"][j]["support"] or p["status"] != "scored":
            raise ValueError(f"fine replay changed support for patch {j}")
    completed = [fine_by_patch.get(i, p) for i, p in enumerate(primary["patches"])]
    full = pilot.summarize(
        completed, held, config["seed"], config["bootstrap_replicates"]
    )
    sensitivity = {}
    for arm in ("gaussian", "neural"):
        q = [
            max(v["quadrature_rms_over_err"] for v in p["arms"][arm]["held"].values())
            for p in fine_by_patch.values()
        ]
        sensitivity[arm] = {
            "median": median(q),
            "maximum": max(q),
            "patches_over_one_err": sum(v > 1 for v in q),
        }
    if any(finer[k] != joint_scene[k] for k in ("fit_grid_side", "held_grid_side")):
        raise ValueError("paired science comparison changed the grid")
    joint_by_patch = {
        r["primary_patch_index"]: r["joint"] for r in joint_scene["patches"]
    }
    for j, p in joint_by_patch.items():
        if p["support"] != fine_by_patch[j]["support"] or p["status"] != "scored":
            raise ValueError(f"operator comparison changed support for patch {j}")
    matched = {}
    for arm in ("gaussian", "neural"):
        grouped = np.array(
            [
                [
                    [
                        sum(p["arms"][arm]["held"][str(i)][metric] for i in held)
                        for metric in ("weighted_squared_error", "pixels")
                    ]
                    for p in (fine_by_patch[j], candidate)
                ]
                for j, candidate in joint_by_patch.items()
            ]
        )
        pooled = grouped.sum(0)
        rms = np.sqrt(pooled[:, 0] / pooled[:, 1])
        matched[arm] = {
            "staged_rms_over_err": float(rms[0]),
            "joint_rms_over_err": float(rms[1]),
            "joint_vs_staged_rms_percent": float(100 * (rms[1] / rms[0] - 1)),
            "held_pixels": int(pooled[0, 1]),
        }
    return {
        "target": config["target"],
        "all_fine": full,
        "fine_grid_rerender_over_err": sensitivity,
        "joint_scene_subset_centers": [
            p["reference_center_xy"] for p in joint_by_patch.values()
        ],
        "joint_scene_same_grid": matched,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("primary", "finer", "joint-scene", "json-out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    primary, finer, joint_scene = [
        json.loads(p.read_text()) for p in (args.primary, args.finer, args.joint_scene)
    ]
    primary_hash = sha256(args.primary)
    if any(run["primary_sha256"] != primary_hash for run in (finer, joint_scene)):
        raise ValueError("score records disagree about the primary input")
    result = summarize(primary, finer, joint_scene)
    result.update(
        primary_sha256=primary_hash,
        finer_sha256=sha256(args.finer),
        joint_scene_sha256=sha256(args.joint_scene),
        source_sha256=sha256(Path(__file__)),
    )
    with args.json_out.open("x") as fp:
        json.dump(result, fp, indent=2, allow_nan=False)
        fp.write("\n")


if __name__ == "__main__":
    main()
