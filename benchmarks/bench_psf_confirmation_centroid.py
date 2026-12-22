"""Test whether confirmation is limited by discovery or primary centering."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from torchsky.catalogs import profile_crowded_field

from benchmarks import bench_psf_crowded_confirmation as first
from torchsky_harness.subject import identify_subject, sha256

CARD = first.protocol.CARD
LOCK = "71b9d0a9e89f675cb4da799431894d0d1499e29b2147e5815fa898a65375285a"
METHODS = ("fixed", "profile_primary")


def with_primary_fit(exposures, positions, primary, bound):
    """Refit the same primary centroid nuisance under either hypothesis."""
    center = positions[primary]
    keep = torch.arange(len(positions)) != primary
    rest = positions[keep]

    def objective(offset):
        trial = torch.from_numpy(offset).requires_grad_()
        xy = torch.cat(((center + trial)[None], rest))
        fit = profile_crowded_field(exposures, xy)
        (gradient,) = torch.autograd.grad(fit.chi2, trial)
        return float(fit.chi2.detach()), gradient.numpy()

    solution = minimize(
        objective,
        np.zeros(2),
        method="L-BFGS-B",
        jac=True,
        bounds=[(-bound, bound)] * 2,
        options={"ftol": 1e-12, "gtol": 1e-7},
    )
    if not solution.success:
        raise RuntimeError(
            f"confirmation centroid did not converge: {solution.message}"
        )
    return profile_crowded_field(
        exposures, torch.cat(((center + center.new_tensor(solution.x))[None], rest))
    )


def confirmation_gains(scene, positions, fixed, bound):
    gains = fixed.clone()
    if len(positions) < 2:
        return gains
    discovery = profile_crowded_field(first.trim(scene.exposures, (0, 1)), positions)
    primary = int(discovery.flux.argmax())
    confirm = first.trim(scene.exposures, (2,))
    profile = with_primary_fit(confirm, positions, primary, bound)
    for j in range(len(positions)):
        if j == primary:
            continue
        order_in_profile = j + 1 if j < primary else j
        if profile.flux[order_in_profile] <= 0:
            gains[j] = 0
            continue
        kept = torch.arange(len(positions)) != j
        reduced_primary = primary - int(j < primary)
        reduced = with_primary_fit(confirm, positions[kept], reduced_primary, bound)
        gains[j] = (reduced.chi2 - profile.chi2).clamp_min(0)
    return gains


def truth_gain(scene):
    exposures = first.trim(scene.exposures, (2,))
    joint = profile_crowded_field(exposures, scene.positions)
    single = profile_crowded_field(exposures, scene.positions[:1])
    return float((single.chi2 - joint.chi2).clamp_min(0)) if joint.flux[1] > 0 else 0.0


def trial(scene, config, bank, bound):
    positions, fixed, stop = first.propose(scene, config, bank)
    try:
        gains = confirmation_gains(scene, positions, fixed, bound)
    except (ValueError, RuntimeError) as err:
        # Record the failed arm. The frozen search declares no candidate when
        # confirmation cannot certify the fit.
        return positions, (fixed, torch.zeros_like(fixed)), stop, str(err)
    return positions, (fixed, gains), stop, None


def run(output):
    plan = first.protocol.config()
    cfg = plan["synthetic"]
    lock = CARD / "centroid_protocol.json"
    if sha256(lock) != LOCK:
        raise ValueError("changed centroid confirmation protocol")
    settings = json.loads(lock.read_text())
    if (
        sha256(CARD / "confirmation.json") != settings["parent_confirmation_sha256"]
        or sha256(Path(first.__file__)) != settings["parent_runner_sha256"]
    ):
        raise ValueError("changed previous confirmation")
    side = cfg["search_half_width_px"]
    grid = torch.linspace(-side, side, cfg["search_grid_side"], dtype=first.GRID.dtype)
    bank = torch.cartesian_prod(grid, grid)
    bound = settings["primary_shift_bound_px_per_axis"]
    calibration = {arm: {} for arm in METHODS}
    calibration_failures = {}
    for family, kind in enumerate(cfg["nulls"]):
        print("calibrating", kind, flush=True)
        rows = [[], []]
        failures = 0
        for j in range(settings["draws"]):
            scene = first.simulate(
                kind, j, settings["calibration_seed"] + 1000 * family
            )
            positions, gains, _, error = trial(scene, cfg, bank, bound)
            failures += error is not None
            for values, gain in zip(rows, gains, strict=True):
                values.append(first.maximum_false_gain(scene, positions, gain))
        for arm, values in zip(METHODS, rows, strict=True):
            calibration[arm][kind] = values
        calibration_failures[kind] = failures
    threshold = {
        arm: max(
            first.upper_order_statistic(values, cfg["confirmation_alpha"])
            for values in groups.values()
        )
        for arm, groups in calibration.items()
    }
    results = {}
    for kind in [*cfg["nulls"], *cfg["separations_px"]]:
        print("evaluating", kind, "thresholds", threshold, flush=True)
        summary = {arm: [] for arm in METHODS}
        candidates = []
        forced = []
        failures = []
        for j in range(settings["draws"]):
            scene = first.simulate(kind, j, settings["evaluation_seed"])
            positions, gains, stop, error = trial(scene, cfg, bank, bound)
            candidates.append(first.match_positions(scene.positions, positions))
            failures.append(error)
            if len(scene.positions) == 2:
                forced.append(truth_gain(scene))
            for arm, gain in zip(METHODS, gains, strict=True):
                measurements = first.confirm(
                    scene, positions, gain, threshold[arm], stop
                )
                summary[arm].append(measurements)
        results[str(kind)] = {
            "arms": {
                arm: first.summarize(rows, (2 * side) ** 2)
                for arm, rows in summary.items()
            },
            "primary_proposed": sum(0 in match for match in candidates),
            "companion_proposed": sum(1 in match for match in candidates)
            if forced
            else None,
            "forced_companion_above_threshold": {
                arm: sum(gain > t for gain in forced) for arm, t in threshold.items()
            }
            if forced
            else None,
            "forced_companion_gain": forced,
            "confirmation_fit_failures": failures,
            "attempts": summary,
        }
    output.write_text(
        json.dumps(
            {
                "protocol": LOCK,
                "code_sha256": sha256(Path(__file__)),
                "subject": identify_subject(),
                "threshold": threshold,
                "calibration": calibration,
                "calibration_failures": calibration_failures,
                "results": results,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
