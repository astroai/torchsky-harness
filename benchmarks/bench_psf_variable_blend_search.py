"""Compare static and variable-aware catalogue-free search on held fluxes."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from torchsky_harness.subject import identify_subject

from .bench_psf_variable_blends import (
    DISCOVERY_CAP,
    DISCOVERY_DELTA_CHI2,
    HELD_PHASE,
    MATCH_RADIUS_PX,
    NAMES,
    SEARCH_XY,
    SEED,
    SEPARATIONS_PX,
    TRAIN_PHASE,
    discover,
    paired_delta,
    phase_design,
    simulate,
    summarize,
)


CONFIRMATION_SEED = 2026121301


def summarize_arm(arm, names):
    models = {}
    for i, name in enumerate(names):
        models[name] = summarize(
            [scores[i] for _, scores in arm if scores[i] is not None]
        )
    extras = [
        len(fit.positions_xy) - sum(row is not None for row in scores)
        for fit, scores in arm
    ]
    return {
        "models": models,
        "detections": sum(len(fit.positions_xy) for fit, _ in arm),
        "unmatched_detections": sum(extras),
        "scenes_with_unmatched_detections": sum(count > 0 for count in extras),
        "stop_reasons": dict(Counter(fit.stop_reason for fit, _ in arm)),
        "topology_moves": dict(
            Counter(move for fit, _ in arm for move in fit.topology_moves)
        ),
    }


def compare_matches(
    reference_results,
    candidate_results,
    names,
    *,
    reference="static",
    candidate="temporal",
):
    reference_only = f"{reference}_only"
    candidate_only = f"{candidate}_only"
    comparison = {}
    for i, name in enumerate(names):
        matches = Counter()
        differences = []
        for (_, ref_scores), (_, cand_scores) in zip(
            reference_results, candidate_results, strict=True
        ):
            missing_ref = ref_scores[i] is None
            missing_cand = cand_scores[i] is None
            if missing_ref and missing_cand:
                matches["neither"] += 1
            elif missing_ref:
                matches[candidate_only] += 1
            elif missing_cand:
                matches[reference_only] += 1
            else:
                matches["both"] += 1
                differences.append(
                    cand_scores[i]["relative_rmse"] - ref_scores[i]["relative_rmse"]
                )
        comparison[name] = {
            "matched_scenes": {
                key: matches[key]
                for key in ("both", candidate_only, reference_only, "neither")
            },
            f"{candidate}_minus_{reference}_relative_rmse": paired_delta(differences),
        }
    return comparison


def evaluate_case(separation_px, n_scenes, seed, topology_steps):
    basis = SEARCH_XY.new_tensor(phase_design(TRAIN_PHASE))
    names = NAMES[:1] if separation_px is None else NAMES
    scenes = [simulate(i, separation_px, seed=seed) for i in range(n_scenes)]
    cases = []
    for steps in topology_steps:
        static = [discover(scene, max_topology_steps=steps) for scene in scenes]
        temporal = [
            discover(
                scene,
                temporal_basis=basis,
                max_topology_steps=steps,
                allow_negative_visits=True,
            )
            for scene in scenes
        ]
        cases.append(
            {
                "max_topology_steps": steps,
                "static_discovery": summarize_arm(static, names),
                "temporal_discovery": summarize_arm(temporal, names),
                "pairing_by_source": compare_matches(static, temporal, names),
            }
        )
    return {"separation_px": separation_px, "scenes": n_scenes, "cases": cases}


def evaluate(n_scenes, seeds, topology_steps):
    return {
        "subject": identify_subject(),
        "train_phase": TRAIN_PHASE,
        "held_phase": HELD_PHASE,
        "discovery_delta_chi2": DISCOVERY_DELTA_CHI2,
        "discovery_source_cap": DISCOVERY_CAP,
        "match_radius_px": MATCH_RADIUS_PX,
        "seeds": [
            {
                "scene_seed": seed,
                "cases": [
                    evaluate_case(separation, n_scenes, seed, topology_steps)
                    for separation in (None, *SEPARATIONS_PX)
                ],
            }
            for seed in seeds
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenes", type=int, default=16, help="Scenes per case and seed"
    )
    parser.add_argument(
        "--seed", type=int, action="append", help="Repeat for multiple scene blocks"
    )
    parser.add_argument("--greedy-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.scenes < 1:
        parser.error("--scenes must be positive")
    seeds = args.seed or (SEED, CONFIRMATION_SEED)
    if any(seed < 0 for seed in seeds):
        parser.error("--seed must be nonnegative")
    topology_steps = (0,) if args.greedy_only else (0, 1)
    result = evaluate(args.scenes, seeds, topology_steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
