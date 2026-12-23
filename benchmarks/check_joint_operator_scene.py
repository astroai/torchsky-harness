"""Repeat a geometry-selected held-patch subset with the joint stellar operator."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torchsky.map.operators.epsf import SplinePixelResponse

from benchmarks import bench_psf_47tuc_holdout as tuc
from benchmarks import bench_shared_sky_native_operator as benchmark
from benchmarks import refine_shared_sky_native_operator as replay
from benchmarks.bench_shared_sky_representations import tensor
from torchsky_harness.subject import identify_subject, sha256


def sample_indices(primary, count):
    supported = [i for i, p in enumerate(primary["patches"]) if p["status"] == "scored"]
    rng = np.random.default_rng(primary["protocol"]["seed"] + 391)
    return sorted(rng.choice(supported, count, replace=False).tolist())


def run(primary, stellar, input_dir, count):
    config = {**primary["protocol"], "fit_grid_side": 144, "held_grid_side": 216}
    torch.set_num_threads(config["cpu_threads"])
    indices = sample_indices(primary, count)
    frames = [
        tuc.read(
            input_dir / p["file"],
            {
                "bytes": config["input_bytes"],
                "primary": config["primary"],
                "sha256": p["sha256"],
            },
        )
        for p in config["products"]
    ]
    operators = replay.restored_operators(frames, primary["calibration"])
    for i, op in enumerate(operators[1:], 1):
        candidate = stellar["visits"][str(i)]["candidate_parameters"]
        operators[i] = replace(
            op,
            psf=SplinePixelResponse(
                tensor(candidate["psf_mass_yx"]),
                op.psf.oversampling,
                center_on_mass=True,
            ),
            shift=np.array(candidate["shift_xy"]),
            linear=np.array(candidate["affine_delta"]),
            throughput=candidate["throughput"],
        )
    rows = []
    for i in indices:
        base = primary["patches"][i]
        center = np.array(base["reference_center_xy"])
        checked = benchmark.compare_patch(
            center, operators, config, config["seed"] + 10 + i
        )
        if checked["support"] != base["support"] or checked["status"] != "scored":
            raise ValueError("joint-operator science check changed the support")
        rows.append({"primary_patch_index": i, "joint": checked})
        print(f"{config['target']}: joint scene patch {center.tolist()}", flush=True)
    return {
        "target": config["target"],
        "fit_grid_side": config["fit_grid_side"],
        "held_grid_side": config["held_grid_side"],
        "patches": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--joint-stars", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=4)
    args = parser.parse_args()
    primary = json.loads(args.primary.read_text())
    stellar = json.loads(args.joint_stars.read_text())
    if stellar["primary_sha256"] != sha256(args.primary):
        raise ValueError("joint stellar result and primary run disagree")
    result = run(primary, stellar, args.input_dir, args.count)
    result.update(
        primary_sha256=sha256(args.primary),
        joint_stars_sha256=sha256(args.joint_stars),
        source_sha256=sha256(Path(__file__)),
        torchsky_subject=identify_subject(),
    )
    with args.json_out.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
