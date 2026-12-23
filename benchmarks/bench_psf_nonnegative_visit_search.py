"""Measure the effect of rejecting negative fitted flux on discovery visits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from torchsky_harness.subject import identify_subject

from .bench_psf_variable_blend_search import (
    CONFIRMATION_SEED,
    compare_matches,
    summarize_arm,
)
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
    match_positions,
    phase_design,
    simulate,
)


REPLAY_INDEX = 1
REPLAY_SEPARATION_PX = 2.6


def visit_flux(fit, basis):
    if not len(fit.positions_xy):
        return basis.new_empty((len(basis), 0))
    return fit.flux + basis @ fit.flux_mode_coefficients.reshape(len(fit.flux), -1).mT


def summarize_search(arm, names, basis):
    result = summarize_arm(arm, names)
    negative_counts = [
        int((visit_flux(fit, basis) < 0).any(dim=0).sum()) for fit, _ in arm
    ]
    return {
        **result,
        "detections_with_negative_training_flux": sum(negative_counts),
        "scenes_with_negative_training_flux": sum(
            count > 0 for count in negative_counts
        ),
    }


def replay_arm(scene, result, basis):
    fit, scores = result
    matched_position = match_positions(scene.positions, fit.positions_xy)
    fitted_flux = visit_flux(fit, basis)
    return {
        "positions_xy": fit.positions_xy.tolist(),
        "detection_index_by_truth_source": {
            NAMES[truth_index]: detect_index
            for truth_index, detect_index in matched_position.items()
        },
        "fitted_baseline": fit.flux.tolist(),
        "fitted_amplitude": (
            fit.flux_mode_coefficients.reshape(-1, basis.shape[1]).norm(dim=1).tolist()
            if len(fit.positions_xy)
            else []
        ),
        "minimum_fitted_training_flux": fitted_flux.amin(dim=0).tolist(),
        "training_chi2": float(fit.chi2),
        "topology_moves": fit.topology_moves,
        "held_scores_by_truth_source": dict(zip(NAMES, scores, strict=True)),
    }


def evaluate_case(separation_px, n_scenes, seed):
    basis = SEARCH_XY.new_tensor(phase_design(TRAIN_PHASE))
    names = NAMES[:1] if separation_px is None else NAMES
    scenes = [simulate(i, separation_px, seed=seed) for i in range(n_scenes)]
    signed = [
        discover(
            scene,
            temporal_basis=basis,
            max_topology_steps=1,
            allow_negative_visits=True,
        )
        for scene in scenes
    ]
    guarded = [
        discover(
            scene,
            temporal_basis=basis,
            max_topology_steps=1,
            allow_negative_visits=False,
        )
        for scene in scenes
    ]
    result = {
        "separation_px": separation_px,
        "scenes": n_scenes,
        "signed_discovery": summarize_search(signed, names, basis),
        "guarded_discovery": summarize_search(guarded, names, basis),
        "pairing_by_source": compare_matches(
            signed, guarded, names, reference="signed", candidate="guarded"
        ),
    }
    if (
        seed == CONFIRMATION_SEED
        and separation_px == REPLAY_SEPARATION_PX
        and n_scenes > REPLAY_INDEX
    ):
        scene = scenes[REPLAY_INDEX]
        result["false_split_replay"] = {
            "scene_index": REPLAY_INDEX,
            "true_positions_xy": scene.positions.tolist(),
            "true_baseline": scene.baseline.tolist(),
            "true_amplitude": np.linalg.norm(scene.modes, axis=1).tolist(),
            "signed": replay_arm(scene, signed[REPLAY_INDEX], basis),
            "guarded": replay_arm(scene, guarded[REPLAY_INDEX], basis),
        }
    return result


def evaluate(n_scenes):
    return {
        "subject": identify_subject(),
        "train_phase": TRAIN_PHASE,
        "held_phase": HELD_PHASE,
        "discovery_delta_chi2": DISCOVERY_DELTA_CHI2,
        "discovery_source_cap": DISCOVERY_CAP,
        "match_radius_px": MATCH_RADIUS_PX,
        "max_topology_steps": 1,
        "seeds": [
            {
                "scene_seed": seed,
                "cases": [
                    evaluate_case(separation, n_scenes, seed)
                    for separation in (None, *SEPARATIONS_PX)
                ],
            }
            for seed in (SEED, CONFIRMATION_SEED)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenes", type=int, default=16, help="Scenes per case and seed"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.scenes < 1:
        parser.error("--scenes must be positive")
    result = evaluate(args.scenes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
