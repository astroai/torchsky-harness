"""Confirm a proposed companion against a recentered one-star alternative."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor
from torchsky.catalogs import profile_crowded_field

from benchmarks import bench_psf_confirmation_centroid as centroid
from torchsky_harness.subject import identify_subject, sha256

previous = centroid.first
CARD = centroid.CARD
LOCK = "8ddbc7c606cc2fd3f2c990c49c20a9912e85defe4f796270bec59d18e0ff941f"
ARMS = ("fixed", "merge_aware")


@dataclass(frozen=True)
class Hypotheses:
    single: Tensor
    pair: Tensor
    anchor_gain: float
    companion_gain: float
    failure: str | None = None

    def accept(self, threshold):
        if not self.anchor_gain > threshold:
            return self.single[:0]
        if self.companion_gain > threshold:
            return self.pair
        return self.single

    def largest_false_gain(self, truth):
        def has_extra(positions):
            return len(previous.match_positions(truth, positions)) < len(positions)

        single = self.anchor_gain if has_extra(self.single) else 0
        pair = min(self.anchor_gain, self.companion_gain) if has_extra(self.pair) else 0
        return max(single, pair)


def hypotheses(scene, positions, limit):
    empty = positions[:0]
    if not len(positions):
        return Hypotheses(empty, empty, 0, 0)
    discovery = previous.trim(scene.exposures, (0, 1))
    confirmation = previous.trim(scene.exposures, (2,))
    try:
        objectives = [
            float(profile_crowded_field(discovery, p[None]).chi2) for p in positions
        ]
        primary_index = min(range(len(positions)), key=objectives.__getitem__)
        p = positions[primary_index : primary_index + 1]
        start = centroid.with_primary_fit(discovery, p, 0, limit).positions_xy
        single = centroid.with_primary_fit(confirmation, start, 0, limit)
        if single.flux[0] <= 0:
            return Hypotheses(empty, empty, 0, 0)
        blank = profile_crowded_field(confirmation, empty)
        anchor_gain = float((blank.chi2 - single.chi2).clamp_min(0))
        best, gain = empty, 0.0
        for j, position in enumerate(positions):
            if j == primary_index:
                continue
            model = centroid.with_primary_fit(
                confirmation, torch.cat((start, position[None])), 0, limit
            )
            improvement = float(single.chi2 - model.chi2)
            if improvement > gain and bool((model.flux > 0).all()):
                best, gain = model.positions_xy, improvement
        return Hypotheses(single.positions_xy, best, anchor_gain, gain)
    except (ValueError, RuntimeError) as err:
        return Hypotheses(empty, empty, 0, 0, str(err))


def run(output):
    path = CARD / "merge_protocol.json"
    if sha256(path) != LOCK:
        raise ValueError("changed merge protocol")
    settings = json.loads(path.read_text())
    for name, field in (
        ("centroid.json", "parent_centroid"),
        ("confirmation.json", "parent_confirmation"),
    ):
        if sha256(CARD / name) != settings[field + "_sha256"]:
            raise ValueError("changed confirmation result")
    cfg = previous.protocol.config()["synthetic"]
    size = cfg["search_half_width_px"]
    axis = torch.linspace(
        -size, size, cfg["search_grid_side"], dtype=previous.GRID.dtype
    )
    bank = torch.cartesian_prod(axis, axis)
    limit = settings["primary_shift_bound_px_per_axis"]
    n = settings["draws"]
    calibration = {key: {} for key in ARMS}
    failures = {}
    for family, kind in enumerate(cfg["nulls"]):
        print("calibrating", kind, flush=True)
        baseline, merged, failures[kind] = [], [], 0
        for j in range(n):
            scene = previous.simulate(
                kind, j, settings["calibration_seed"] + 1000 * family
            )
            candidates, gain, _ = previous.propose(scene, cfg, bank)
            models = hypotheses(scene, candidates, limit)
            baseline.append(previous.maximum_false_gain(scene, candidates, gain))
            merged.append(models.largest_false_gain(scene.positions))
            failures[kind] += models.failure is not None
        calibration["fixed"][kind] = baseline
        calibration["merge_aware"][kind] = merged
    thresholds = {
        key: max(
            previous.upper_order_statistic(v, cfg["confirmation_alpha"])
            for v in rows.values()
        )
        for key, rows in calibration.items()
    }
    results = {}
    for kind in [*cfg["nulls"], *cfg["separations_px"]]:
        print("testing", kind, thresholds, flush=True)
        arms = {key: [] for key in ARMS}
        errors, oracle = [], []
        for j in range(n):
            scene = previous.simulate(kind, j, settings["evaluation_seed"])
            candidates, gain, stop = previous.propose(scene, cfg, bank)
            models = hypotheses(scene, candidates, limit)
            chosen = models.accept(thresholds["merge_aware"])
            fixed = previous.confirm(scene, candidates, gain, thresholds["fixed"], stop)
            merged = previous.confirm(
                scene, chosen, chosen.new_ones(len(chosen)), 0.0, stop
            )
            merged["confirmation_gains"] = [models.anchor_gain, models.companion_gain]
            merged["proposals"] = len(candidates)
            arms["fixed"].append(fixed)
            arms["merge_aware"].append(merged)
            errors.append(models.failure)
            if len(scene.positions) == 2:
                oracle.append(centroid.truth_gain(scene))
        results[str(kind)] = {
            "summary": {
                key: previous.summarize(rows, (2 * size) ** 2)
                for key, rows in arms.items()
            },
            "failures": errors,
            "forced_companion_above_threshold": {
                key: sum(x > t for x in oracle) for key, t in thresholds.items()
            }
            if oracle
            else None,
            "attempts": arms,
        }
    output.write_text(
        json.dumps(
            {
                "protocol": LOCK,
                "code_sha256": sha256(Path(__file__)),
                "subject": identify_subject(),
                "thresholds": thresholds,
                "calibration": calibration,
                "calibration_failures": failures,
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
