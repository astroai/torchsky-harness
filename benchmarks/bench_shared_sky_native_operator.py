"""Compare sky representations after off-patch calibration of native operators."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from benchmarks import _shared_sky_native_operator as native
from benchmarks import bench_psf_47tuc_holdout as tuc
from benchmarks import bench_shared_sky_47tuc as pilot
from benchmarks.bench_shared_sky_representations import (
    AtomBank,
    fit_atoms,
    fit_neural,
    grid,
)
from torchsky_harness.subject import identify_subject, sha256


def choose_patches(frames, config, exclusions):
    axis = np.arange(config["lattice_step_pixels"], 2048, config["lattice_step_pixels"])
    lattice = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    margin = config["calibration_guard_pixels"] + config["train_half_side_pixels"]
    projections = [pilot.project(frames[0].wcs, f.wcs, lattice) for f in frames]
    inside = np.logical_and.reduce(
        [((x >= margin) & (x < 2048 - margin)).all(1) for x in projections]
    )
    for low_x, low_y, high_x, high_y in exclusions:
        inside &= ~((lattice >= [low_x, low_y]) & (lattice <= [high_x, high_y])).all(1)
    available = lattice[inside]
    count = config["number_of_patches"]
    centers = np.random.default_rng(config["seed"]).choice(
        available, size=count, replace=False, axis=0
    )
    return centers, len(available)


def compare_patch(center, operators, config, patch_seed):
    train = [i for i, p in enumerate(config["products"]) if not p["held"]]
    held = [i for i, p in enumerate(config["products"]) if p["held"]]
    patches = [
        pilot.patch_pixels(
            op.reference,
            op.frame,
            pilot.Calibration(np.zeros(2), 1.0, 0.0),
            center,
            config["held_half_side_pixels" if i in held else "train_half_side_pixels"],
        )
        for i, op in enumerate(operators)
    ]
    record = {
        "reference_center_xy": center.tolist(),
        "support": [{"attempted": p.attempted, "live": p.live} for p in patches],
    }
    if any(
        p.live < config["minimum_live_fraction"] * max(1, p.attempted) for p in patches
    ):
        return {**record, "status": "insufficient_live_pixels"}
    common_scale = float(torch.cat([patches[i].sigma for i in train]).median())
    coarse_xy, coarse_area = grid(config["fit_grid_side"])
    fine_xy, fine_area = grid(config["held_grid_side"])
    scale = config["reference_pixels_per_sky_unit"]
    roundtrip = 0.0

    def matrix(i, xy, area):
        nonlocal roundtrip
        op = operators[i]
        reference_xy = center + scale * xy.numpy()
        sample = reference_xy[:: max(1, len(reference_xy) // 100)]
        error = float(np.max(np.abs(op.inverse_xy(op.forward_xy(sample)) - sample)))
        if error > 1e-3:
            raise ValueError(f"native operator coordinate round trip is {error} pixels")
        roundtrip = max(roundtrip, error)
        return op.quadrature_matrix(patches[i].xy, reference_xy, area)

    started = perf_counter()
    matrices = [matrix(i, coarse_xy, coarse_area) for i in train]
    weights = [patches[i].sigma / common_scale for i in train]
    sky_std = config["pedestal_prior_in_median_pixel_sigma"] * torch.stack(
        [sigma.median() for sigma in weights]
    )
    pixels = pilot.WeightedPixels(
        matrices,
        [patches[i].counts / common_scale for i in train],
        weights,
        [operators[i].blank / common_scale for i in train],
        sky_std,
    )
    native_seconds = perf_counter() - started
    started = perf_counter()
    gaussian = config["gaussian"]
    bank = AtomBank.build(coarse_xy, pixels, gaussian["proposal_grid_side"])
    bank_seconds = perf_counter() - started
    fits = {
        "gaussian": fit_atoms(
            coarse_xy, pixels, bank, gaussian["cap"], gaussian["refine_steps"]
        ),
        "neural": fit_neural(coarse_xy, pixels, seed=patch_seed, **config["neural"]),
    }
    arms = {
        "background_proxy": {
            "held": {
                str(i): pilot.pixel_scores(
                    patches[i].counts, operators[i].blank, patches[i].sigma
                )
                for i in held
            }
        }
    }
    for label, fit in fits.items():
        arms[label] = {
            "held": {},
            "train_profiled_chi2": fit.train_chi2,
            "seconds_fit": fit.seconds,
            "parameters": sum(
                parameter.numel() for parameter in fit.field.parameters()
            ),
            **fit.details,
        }
    densities = {
        label: (fit.evaluate(coarse_xy), fit.evaluate(fine_xy))
        for label, fit in fits.items()
    }
    for i in held:
        started = perf_counter()
        coarse, fine = matrix(i, coarse_xy, coarse_area), matrix(i, fine_xy, fine_area)
        native_seconds += perf_counter() - started
        p, op = patches[i], operators[i]
        for label, (s_coarse, s_fine) in densities.items():
            prediction = common_scale * (fine @ s_fine)
            discrepancy = (prediction - common_scale * (coarse @ s_coarse)) / p.sigma
            arms[label]["held"][str(i)] = {
                **pilot.pixel_scores(p.counts, prediction + op.blank, p.sigma),
                "quadrature_rms_over_err": float(discrepancy.square().mean().sqrt()),
            }
    return {
        **record,
        "status": "scored",
        "arms": arms,
        "max_coordinate_roundtrip_pixels": roundtrip,
        "native_matrix_seconds": native_seconds,
        "atom_bank_seconds": bank_seconds,
    }


def run(input_dir, config, protocol_path, calibration_only):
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
    excluded = list(config["excluded_bounds_xyxy"])
    earlier = config.get("excluded_prior_protocol")
    if earlier:
        path = protocol_path.parent / earlier
        prior = json.loads(path.read_text())
        old_centers, _ = pilot.choose_patches(frames, prior)
        excluded += [[x - 32, y - 32, x + 32, y + 32] for x, y in old_centers]
    centers, eligible = choose_patches(frames, config, excluded)
    print(
        f"{config['target']}: {len(centers)} scheduled patches of {eligible} eligible",
        flush=True,
    )
    started = perf_counter()
    operators, calibration = native.calibrate(frames, centers, config)
    result = {
        "protocol": config,
        "eligible_patch_centers": eligible,
        "calibration_seconds": perf_counter() - started,
        "calibration": calibration,
        "excluded_bounds_xyxy": np.asarray(excluded).tolist(),
        "scheduled_reference_centers_xy": centers.tolist(),
    }
    print(
        f"chosen native operator: {calibration['chosen_mode']} {calibration['tune_risk']}",
        flush=True,
    )
    if calibration_only:
        return result
    rows = []
    for j, center in enumerate(centers):
        row = compare_patch(center, operators, config, config["seed"] + 10 + j)
        rows.append(row)
        print(
            f"{config['target']} patch {j + 1}/{len(centers)} {center.tolist()} {row['status']}",
            flush=True,
        )
    held = [i for i, p in enumerate(config["products"]) if p["held"]]
    return {
        **result,
        "patches": rows,
        "summary": pilot.summarize(
            rows, held, config["seed"], config["bootstrap_replicates"]
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--calibration-only", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.protocol.read_text())
    scores = run(args.input_dir, config, args.protocol, args.calibration_only)
    scores.update(
        protocol_sha256=sha256(args.protocol),
        torchsky_subject=identify_subject(),
        torch_version=torch.__version__,
        source_sha256=sha256(Path(__file__)),
        native_operator_sha256=sha256(Path(native.__file__)),
    )
    with args.json_out.open("x") as output:
        json.dump(scores, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
