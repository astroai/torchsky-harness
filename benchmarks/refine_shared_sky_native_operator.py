"""Recheck native-grid sensitivity on patches picked by rendering disagreement."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torchsky.map.operators.epsf import SplinePixelResponse

from benchmarks import _shared_sky_native_operator as native
from benchmarks import bench_psf_47tuc_holdout as tuc
from benchmarks import bench_shared_sky_native_operator as benchmark
from benchmarks.bench_shared_sky_representations import tensor
from torchsky_harness.subject import identify_subject, sha256


def restored_operators(frames, calibration):
    best = calibration["chosen_mode"]
    coefficients = calibration["variants"][best]
    visit_psf = best.startswith("visit_")
    operators = []
    for i, frame in enumerate(frames):
        psf = SplinePixelResponse(
            tensor(calibration["psf_mass_yx"][i if visit_psf else 0]),
            calibration["psf_oversampling"],
            center_on_mass=True,
        )
        if i:
            model = coefficients[str(i)]
            shift = np.array(model["shift_xy"])
            affine = np.array(model["affine_delta"])
            gain = model["throughput"]
        else:
            shift, affine, gain = np.zeros(2), np.zeros((2, 2)), 1.0
        operators.append(
            native.NativeExposure(
                frames[0],
                frame,
                psf,
                shift,
                affine,
                gain,
                calibration["blank_proxies_microjy_per_pixel"][i],
            )
        )
    return operators


def select_patches(patches, threshold, limit):
    ranked = []
    for j, patch in enumerate(patches):
        if patch["status"] != "scored":
            continue
        sensitivity = max(
            v["quadrature_rms_over_err"]
            for arm in ("gaussian", "neural")
            for v in patch["arms"][arm]["held"].values()
        )
        if sensitivity > threshold:
            ranked.append((sensitivity, j))
    ranked.sort(key=lambda row: (-row[0], row[1]))
    return ranked[:limit], len(ranked)


def run(primary, input_dir, fit_grid_side, held_grid_side, threshold, max_patches):
    selected, count = select_patches(primary["patches"], threshold, max_patches)
    result = {
        "fit_grid_side": fit_grid_side,
        "held_grid_side": held_grid_side,
        "threshold_over_err": threshold,
        "max_patches": max_patches,
        "patches_above_threshold": count,
        "patches": [],
    }
    if not selected:
        return result
    config = {
        **primary["protocol"],
        "fit_grid_side": fit_grid_side,
        "held_grid_side": held_grid_side,
    }
    torch.set_num_threads(config["cpu_threads"])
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
    operators = restored_operators(frames, primary["calibration"])
    for sensitivity, j in selected:
        base = primary["patches"][j]
        center = np.array(base["reference_center_xy"])
        fine = benchmark.compare_patch(
            center, operators, config, config["seed"] + 10 + j
        )
        if fine["support"] != base["support"] or fine["status"] != "scored":
            raise ValueError("changed science support in grid sensitivity check")
        result["patches"].append(
            {
                "primary_patch_index": j,
                "primary_grid_disagreement": sensitivity,
                "refined": fine,
            }
        )
        print(f"{config['target']}: refined patch {center.tolist()}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", required=True, type=Path)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--json-out", required=True, type=Path)
    parser.add_argument("--fit-grid", type=int, default=144)
    parser.add_argument("--held-grid", type=int, default=216)
    parser.add_argument("--threshold-over-err", type=float, default=1.0)
    parser.add_argument("--max-patches", type=int, default=4)
    args = parser.parse_args()
    primary = json.loads(args.primary.read_text())
    if primary["native_operator_sha256"] != sha256(Path(native.__file__)):
        raise ValueError("native operator source differs from primary run")
    if primary["source_sha256"] != sha256(Path(benchmark.__file__)):
        raise ValueError("comparison source differs from primary run")
    result = run(
        primary,
        args.input_dir,
        args.fit_grid,
        args.held_grid,
        args.threshold_over_err,
        args.max_patches,
    )
    result.update(
        primary_sha256=sha256(args.primary),
        source_sha256=sha256(Path(__file__)),
        torchsky_subject=identify_subject(),
    )
    with args.json_out.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
