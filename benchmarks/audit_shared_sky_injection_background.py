"""Compare profiled and frozen science pedestals on paired diffuse injections."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from benchmarks import _shared_sky_injection_truth as truth
from benchmarks import bench_psf_47tuc_holdout as tuc
from benchmarks import bench_shared_sky_47tuc as pilot
from benchmarks import bench_shared_sky_injections as benchmark
from benchmarks.bench_shared_sky_representations import grid, tensor
from torchsky_harness.subject import identify_subject, sha256


def replay_patch(patches, operators, injection, center, train, config, settings):
    xy, area = grid(settings["fit_grid_side"])
    fine, fine_area = grid(settings["held_grid_side"])
    scale = config["reference_pixels_per_sky_unit"]
    coords = center + scale * xy.numpy()
    score_xy = center + scale * fine.numpy()
    sigma = float(torch.cat([patches[i].sigma for i in train]).median())
    components, optical_psf = benchmark.cases(center, sigma, settings)["diffuse"]
    native = {
        i: tensor(
            truth.render_components(
                components,
                injection[i],
                patches[i].xy,
                optical_psf,
                order=settings["truth_check_order"],
            ).sum(0)
        )
        for i in train
    }
    operators_matrix = [
        operators[i].quadrature_matrix(patches[i].xy, coords, area) for i in train
    ]
    sigmas = [patches[i].sigma / sigma for i in train]
    prior = config["pedestal_prior_in_median_pixel_sigma"] * torch.stack(
        [s.median() for s in sigmas]
    )
    blank = tensor([operators[i].blank / sigma for i in train])

    def make_pixels(injected, constants, *, profile):
        pixels = pilot.WeightedPixels(
            operators_matrix,
            [(patches[i].counts + native[i] * injected) / sigma for i in train],
            sigmas,
            constants.unbind(),
            prior,
        )
        if not profile:
            pixels.design = pixels.design[:, :0]
            pixels.blank_precision = pixels.blank_precision[:0]
            pixels.prior_sigma = pixels.prior_sigma[:0]
        return pixels

    profiled = make_pixels(False, blank, profile=True)
    real = benchmark.fit_pixels(xy, profiled, settings)
    _, ped_real = profiled.residual(real.evaluate(xy))
    diffuse = make_pixels(True, blank, profile=True)
    with_source = benchmark.fit_pixels(xy, diffuse, settings)
    _, ped_injected = diffuse.residual(with_source.evaluate(xy))

    # Freeze each training pedestal at the value inferred from the clean frame.
    frozen_blank = blank + ped_real
    fixed_real = benchmark.fit_pixels(
        xy, make_pixels(False, frozen_blank, profile=False), settings
    )
    fixed_diffuse = benchmark.fit_pixels(
        xy, make_pixels(True, frozen_blank, profile=False), settings
    )
    w = benchmark.diffuse_weight(score_xy, np.array(components[0].center_xy))
    truth_flux = benchmark.incident_density(components, score_xy, fine_area * scale**2)
    denominator = float(w @ truth_flux)
    if denominator <= 0:
        raise ValueError("invalid diffuse aperture contrast")

    def throughput(base, added):
        return float(
            w
            @ ((added.evaluate(fine) - base.evaluate(fine)).numpy() * sigma * fine_area)
            / denominator
        )

    return {
        "center_xy": center.tolist(),
        "compensated_aperture_throughput_profiled": throughput(real, with_source),
        "compensated_aperture_throughput_frozen": throughput(fixed_real, fixed_diffuse),
        "training_pedestal_change_microjy_per_pixel": (
            (ped_injected - ped_real) * sigma
        ).tolist(),
    }


def run(primary, joint, input_dir, settings):
    config = primary["protocol"]
    torch.set_num_threads(config["cpu_threads"])
    frames = [
        tuc.read(
            input_dir / row["file"],
            {
                "bytes": config["input_bytes"],
                "primary": config["primary"],
                "sha256": row["sha256"],
            },
        )
        for row in config["products"]
    ]
    arms = benchmark.candidate_operators(frames, primary, joint)
    injecting = benchmark.injection_geometry(arms)
    train = [i for i, row in enumerate(config["products"]) if not row["held"]]
    rows = []
    for j in benchmark.matched_patches(primary, settings):
        record = primary["patches"][j]
        center = np.array(record["reference_center_xy"])
        patches = [
            pilot.patch_pixels(
                frames[0],
                frame,
                pilot.Calibration(np.zeros(2), 1.0, 0.0),
                center,
                config[
                    "train_half_side_pixels" if i in train else "held_half_side_pixels"
                ],
            )
            for i, frame in enumerate(frames)
        ]
        if [{"attempted": p.attempted, "live": p.live} for p in patches] != record[
            "support"
        ]:
            raise ValueError("pedestal replay changed native support")
        rows.append(
            {
                "primary_patch_index": j,
                **replay_patch(
                    patches, arms["staged"], injecting, center, train, config, settings
                ),
            }
        )
    return {"target": config["target"], "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("primary", "joint", "input-dir", "protocol", "json-out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    primary = json.loads(args.primary.read_text())
    joint = json.loads(args.joint.read_text())
    if joint["primary_sha256"] != sha256(args.primary):
        raise ValueError("staged and joint calibration identities disagree")
    result = run(primary, joint, args.input_dir, json.loads(args.protocol.read_text()))
    result.update(
        source_sha256=sha256(Path(__file__)),
        primary_sha256=sha256(args.primary),
        joint_sha256=sha256(args.joint),
        protocol_sha256=sha256(args.protocol),
        torchsky_subject=identify_subject(),
    )
    with args.json_out.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
