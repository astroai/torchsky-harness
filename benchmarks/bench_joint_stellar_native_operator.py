"""Compare staged and joint native exposure calibration on independent stars."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.spatial import cKDTree
from torchsky.map.operators.epsf import SplinePixelResponse

from benchmarks import _joint_stellar_native_calibration as joint
from benchmarks import _shared_sky_native_operator as native
from benchmarks import bench_psf_47tuc_holdout as tuc
from benchmarks import bench_shared_sky_47tuc as pilot
from benchmarks import refine_shared_sky_native_operator as replay
from benchmarks.bench_shared_sky_representations import tensor
from torchsky_harness.subject import identify_subject, sha256


@dataclass(frozen=True)
class Pair:
    star_ids: np.ndarray
    role: np.ndarray
    reference_xy: np.ndarray
    reference_flux: np.ndarray
    target_stamps: np.ndarray
    measured_xy: np.ndarray


def calibration_pairs(frames, centers, primary, operators):
    config = primary["protocol"]
    peaks, snr = tuc.wir.detect(frames[0].image, frames[0].weight > 0)
    if config.get("pairwise_calibration_support"):
        positions, live = native._pairwise_support(frames, centers, peaks, config)
        offpatch = live.any(1)
    else:
        positions, offpatch = pilot.offpatch_stars(frames, centers, peaks, config)
        live = np.zeros(positions.shape[:2], dtype=bool)
        for i, frame in enumerate(frames):
            live[offpatch, i] = pilot.usable_stamps(frame, positions[offpatch, i])
    nearest = cKDTree(peaks).query(peaks, k=2)[0][:, 1]
    interior, role = native._partition(peaks, config["calibration_tile"])
    good = (
        offpatch
        & interior
        & (snr >= config["psf_snr_min"])
        & (nearest >= config["psf_neighbor_min_pixels"])
    )
    order = np.random.default_rng(config["seed"] + 1).permutation(np.flatnonzero(good))
    calibration = primary["calibration"]
    shared = operators[0].psf
    selected_mode = calibration["chosen_mode"]
    variant = calibration["variants"][selected_mode]
    same_psf_as_reference = selected_mode.startswith("shared_")
    pairs = []
    for i, frame in enumerate(frames[1:], 1):
        selected = np.concatenate(
            [
                order[(role[order] == group) & live[order, 0] & live[order, i]][
                    : config["calibration_role_limit"]
                ]
                for group in (2, 3, 4)
            ]
        )
        xy, flux, clean_ref, _ = native._fit_stars(
            frames[0], positions[selected, 0], shared, config["calibration_fit"]
        )
        own = SplinePixelResponse(
            tensor(calibration["psf_mass_yx"][i]),
            shared.oversampling,
            center_on_mass=True,
        )
        both = [
            native._fit_stars(
                frame, positions[selected, i], psf, config["calibration_fit"]
            )
            for psf in (shared, own)
        ]
        clean = clean_ref & both[0][2] & both[1][2]
        roles = role[selected][clean]
        actual = [int((roles == k).sum()) for k in (2, 3, 4)]
        expected = [
            variant[str(i)]["registered_stars"],
            variant[str(i)]["tune"]["stars"],
            variant[str(i)]["audit"]["stars"],
        ]
        if actual != expected:
            raise ValueError(
                f"calibration cohort changed on exposure {i}: {actual} != {expected}"
            )
        measurements = both[0 if same_psf_as_reference else 1][0][clean]
        pairs.append(
            Pair(
                selected[clean],
                roles,
                xy[clean],
                flux[clean],
                positions[selected, i][clean],
                measurements,
            )
        )
    return peaks, pairs


def make_training(operators, peaks, pairs, settings):
    training = [pair.role == 2 for pair in pairs]
    ids = np.concatenate([p.star_ids[t] for p, t in zip(pairs, training, strict=True)])
    unique, first = np.unique(ids, return_index=True)
    reference = np.concatenate(
        [p.reference_xy[t] for p, t in zip(pairs, training, strict=True)]
    )[first]
    flux = np.concatenate(
        [p.reference_flux[t] for p, t in zip(pairs, training, strict=True)]
    )[first]
    first_stamps, error = joint.make_stamps(
        operators[0], peaks[unique], np.arange(len(unique)), reference, settings
    )
    groups = [first_stamps]
    errors = [error]
    ranks = []
    for exposure, pair, select in zip(operators[1:], pairs, training, strict=True):
        indices = np.searchsorted(unique, pair.star_ids[select])
        result, error = joint.make_stamps(
            exposure, pair.target_stamps[select], indices, reference[indices], settings
        )
        groups.append(result)
        errors.append(error)
        x = (result.nominal.numpy() - native.ORIGIN) / native.ORIGIN
        design = np.column_stack((np.ones(len(x)), x))
        ranks.append(
            {
                "stars": len(x),
                "geometric_design_singular_values": np.linalg.svd(
                    design, compute_uv=False
                ).tolist(),
            }
        )
    return (
        groups,
        flux,
        {
            "unique_reference_stars": len(unique),
            "maximum_corner_wcs_linearization_error_px": max(errors),
            "visits": ranks,
        },
    )


def score_pair(pair, staged, candidate, selection, seed):
    """Predict with reference-only source parameters and identical target audit pixels."""
    inputs = (
        pair.target_stamps[selection],
        pair.reference_xy[selection],
        pair.reference_flux[selection],
    )
    rng = np.random.default_rng(seed)
    n = int(selection.sum())
    tile_xy = (inputs[1] // 128).astype(int)
    tiles, membership = np.unique(tile_xy, axis=0, return_inverse=True)
    values = []
    rows = {}
    for label, op in (("staged", staged), ("joint", candidate)):
        prediction = native._predict_point_loss(op, *inputs, op.frame) ** 0.5
        pos = np.linalg.norm(
            op.forward_xy(inputs[1]) - pair.measured_xy[selection], axis=1
        )
        values.append(prediction)
        rows[label] = {
            "core_median_relative_rms": float(np.median(prediction)),
            "core_p90_relative_rms": float(np.quantile(prediction, 0.9)),
            "position_proxy_median_px": float(np.median(pos)),
            "position_proxy_p90_px": float(np.quantile(pos, 0.9)),
        }

    members = [np.flatnonzero(membership == i) for i in range(len(tiles))]
    change = []
    for sampled in rng.integers(len(tiles), size=(1500, len(tiles))):
        take = np.concatenate([members[i] for i in sampled])
        change.append(float(np.median(values[1][take]) - np.median(values[0][take])))
    return {
        "stars": n,
        "spatial_tiles": len(tiles),
        "operator_metrics": rows,
        "joint_minus_staged_median_core_spatial_95": np.quantile(
            change, [0.025, 0.975]
        ).tolist(),
    }


def run(primary, input_dir, settings):
    started = perf_counter()
    config = primary["protocol"]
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
    staged = replay.restored_operators(frames, primary["calibration"])
    peaks, pairs = calibration_pairs(
        frames, np.array(primary["scheduled_reference_centers_xy"]), primary, staged
    )
    groups, flux, training = make_training(staged, peaks, pairs, settings)
    mode = primary["calibration"]["chosen_mode"]
    print(
        f"{config['target']}: {training['unique_reference_stars']} shared calibration stars",
        flush=True,
    )
    candidate, estimation = joint.fit_joint(
        staged, groups, flux, mode.endswith("_affine"), settings
    )
    print(f"{config['target']}: {estimation}", flush=True)
    visits = {}
    for i, (pair, baseline, alternative) in enumerate(
        zip(pairs, staged[1:], candidate[1:], strict=True), 1
    ):
        scored = {
            key: score_pair(
                pair, baseline, alternative, pair.role == group, config["seed"] + i
            )
            for group, key in ((3, "selection"), (4, "audit"))
        }
        for cohort, previous in (("selection", "tune"), ("audit", "audit")):
            expected = primary["calibration"]["variants"][mode][str(i)][previous][
                "predictive_core_median_relative_rms"
            ]
            np.testing.assert_allclose(
                scored[cohort]["operator_metrics"]["staged"][
                    "core_median_relative_rms"
                ],
                expected,
                atol=2e-10,
            )
        visits[str(i)] = {
            "held_science_exposure": config["products"][i]["held"],
            "file": config["products"][i]["file"],
            **scored,
            "candidate_parameters": {
                "shift_xy": alternative.shift.tolist(),
                "affine_delta": alternative.linear.tolist(),
                "throughput": alternative.throughput,
                "psf_mass_yx": alternative.psf.mass_yx.tolist(),
            },
        }
    return {
        "target": config["target"],
        "initial_operator": mode,
        "settings": asdict(settings),
        "training": training,
        "optimization": estimation,
        "visits": visits,
        "seconds": perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()
    primary = json.loads(args.primary.read_text())
    if primary["native_operator_sha256"] != sha256(Path(native.__file__)):
        raise ValueError("changed staged native operator source")
    settings = joint.JointSettings(**json.loads(args.settings.read_text()))
    result = run(primary, args.input_dir, settings)
    result.update(
        primary_sha256=sha256(args.primary),
        settings_sha256=sha256(args.settings),
        source_sha256=sha256(Path(__file__)),
        likelihood_sha256=sha256(Path(joint.__file__)),
        torchsky_subject=identify_subject(),
    )
    with args.json_out.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
