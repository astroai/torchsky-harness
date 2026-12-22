"""Retain identified primaries after failed optional companion fits."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torchsky.catalogs import profile_crowded_field

from benchmarks import bench_psf_confirmation_merge as merge
from torchsky_harness.subject import identify_subject, sha256

previous = merge.previous
CARD = merge.CARD
LOCK = "0aa3de060a690456a90e67ae0b326839574b9e5990821198a1c573040fed6069"
ARMS = ("strict", "guarded")


@dataclass(frozen=True)
class Window:
    models: merge.Hypotheses
    failures: dict[str, str]

    def for_arm(self, arm):
        if arm == "strict" and self.failures:
            empty = self.models.single[:0]
            return merge.Hypotheses(empty, empty, 0.0, 0.0)
        return self.models


def refine_single(visits, fit, stage, bound, failures):
    try:
        return merge.centroid.with_primary_fit(visits, fit.positions_xy, 0, bound)
    except (ValueError, RuntimeError) as error:
        failures[stage] = str(error)
        return fit


def hypotheses(scene, positions, limit):
    """Preserve a positive, rank-valid anchor and consider each pair separately."""
    empty = positions[:0]
    failures = {}
    blank_model = merge.Hypotheses(empty, empty, 0.0, 0.0)
    if not len(positions):
        return Window(blank_model, failures)
    discovery = previous.trim(scene.exposures, (0, 1))
    confirmation = previous.trim(scene.exposures, (2,))
    best_single, primary_index = None, None
    for j, seed in enumerate(positions):
        try:
            fit = profile_crowded_field(discovery, seed[None])
        except ValueError as error:
            failures[f"discovery_seed_{j}"] = str(error)
            continue
        if best_single is None or fit.chi2 < best_single.chi2:
            best_single, primary_index = fit, j
    if best_single is None:
        return Window(blank_model, failures)
    start = refine_single(discovery, best_single, "discovery_centroid", limit, failures)
    try:
        fixed = profile_crowded_field(confirmation, start.positions_xy)
        blank = profile_crowded_field(confirmation, empty)
    except ValueError as error:
        failures["confirmation_linear"] = str(error)
        return Window(blank_model, failures)
    single = refine_single(
        confirmation, fixed, "confirmation_centroid", limit, failures
    )
    if single.flux[0] <= 0:
        return Window(blank_model, failures)
    anchor_gain = float((blank.chi2 - single.chi2).clamp_min(0))
    best_pair, gain = empty, 0.0
    for j, seed in enumerate(positions):
        if j == primary_index:
            continue
        try:
            pair_positions = torch.cat((start.positions_xy, seed[None]))
            pair = merge.centroid.with_primary_fit(
                confirmation, pair_positions, 0, limit
            )
        except (ValueError, RuntimeError) as error:
            failures[f"companion_{j}"] = str(error)
            continue
        improvement = float(single.chi2 - pair.chi2)
        if improvement > gain and bool((pair.flux > 0).all()):
            best_pair, gain = pair.positions_xy, improvement
    return Window(
        merge.Hypotheses(single.positions_xy, best_pair, anchor_gain, gain), failures
    )


def predict(scene, model, threshold, stop, *, guarded):
    chosen = model.accept(threshold)

    def score(positions):
        return previous.confirm(
            scene, positions, positions.new_ones(len(positions)), 0.0, stop
        )

    try:
        return score(chosen), {}
    except ValueError as error:
        failures = {"selected_flux_refit": str(error)}
    if guarded and len(chosen) == 2:
        try:
            return score(model.single), failures
        except ValueError as error:
            failures["single_flux_refit"] = str(error)
    return score(chosen[:0]), failures


def locked():
    path = CARD / "recovery_protocol.json"
    if sha256(path) != LOCK:
        raise ValueError("changed confirmation recovery protocol")
    settings = json.loads(path.read_text())
    if (
        sha256(CARD / "merge.json") != settings["parent_result_sha256"]
        or sha256(Path(merge.__file__)) != settings["parent_runner_sha256"]
    ):
        raise ValueError("changed previous merge study")
    return settings


def run(output):
    cfg = previous.protocol.config()["synthetic"]
    settings = locked()
    side = cfg["search_half_width_px"]
    axis = torch.linspace(
        -side, side, cfg["search_grid_side"], dtype=previous.GRID.dtype
    )
    bank = torch.cartesian_prod(axis, axis)
    limit = settings["primary_shift_bound_px_per_axis"]
    n = settings["draws_per_family"]
    calibration = {arm: {} for arm in ARMS}
    calibration_failures = {}
    for family, kind in enumerate(cfg["nulls"]):
        print("calibrating", kind, flush=True)
        block = {arm: [] for arm in ARMS}
        calibration_failures[kind] = []
        for j in range(n):
            scene = previous.simulate(
                kind, j, settings["calibration_seed"] + 1000 * family
            )
            candidates, _, _ = previous.propose(scene, cfg, bank)
            window = hypotheses(scene, candidates, limit)
            calibration_failures[kind].append(window.failures)
            for arm in ARMS:
                block[arm].append(
                    window.for_arm(arm).largest_false_gain(scene.positions)
                )
        for arm, scores in block.items():
            calibration[arm][kind] = scores
    thresholds = {
        arm: max(
            previous.upper_order_statistic(x, cfg["confirmation_alpha"])
            for x in values.values()
        )
        for arm, values in calibration.items()
    }

    results = {}
    for kind in [*cfg["nulls"], *cfg["separations_px"]]:
        print("evaluating", kind, thresholds, flush=True)
        attempts = {arm: [] for arm in ARMS}
        for j in range(n):
            scene = previous.simulate(kind, j, settings["evaluation_seed"])
            candidates, _, stop = previous.propose(scene, cfg, bank)
            window = hypotheses(scene, candidates, limit)
            for arm in ARMS:
                model = window.for_arm(arm)
                row, prediction_failures = predict(
                    scene,
                    model,
                    thresholds[arm],
                    stop,
                    guarded=arm == "guarded",
                )
                row.update(
                    proposals=len(candidates),
                    confirmation_gains=[model.anchor_gain, model.companion_gain],
                    failures={**window.failures, **prediction_failures},
                )
                attempts[arm].append(row)
        fixed, guarded = (
            [("0" in x["flux_errors"]) for x in attempts[arm]] for arm in ARMS
        )
        results[str(kind)] = {
            "scores": {
                arm: previous.summarize(rows, (2 * side) ** 2)
                for arm, rows in attempts.items()
            },
            "primary_matches": dict(zip(ARMS, (sum(fixed), sum(guarded)), strict=True)),
            "paired_primaries_restored": sum(
                b and not a for a, b in zip(fixed, guarded, strict=True)
            ),
            "paired_primaries_lost": sum(
                a and not b for a, b in zip(fixed, guarded, strict=True)
            ),
            "attempts": attempts,
        }
    output.write_text(
        json.dumps(
            {
                "protocol": LOCK,
                "code_sha256": sha256(Path(__file__)),
                "subject": identify_subject(),
                "thresholds": thresholds,
                "calibration_max_false_gain": calibration,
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
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
