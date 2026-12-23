"""Check the frozen blended calibration and catalogue splits on fresh close pairs."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

from torchsky_harness.subject import identify_subject, sha256

from benchmarks import bench_psf_blind_width as width
from benchmarks import bench_psf_seed_budget as search
from benchmarks import bench_psf_variable_blend_search as model
from benchmarks import bench_psf_variable_blends as sim

TRANSFER_SEED = 537408


def run(scene, factor, steps):
    test = replace(scene, training=width.scaled(scene.training, factor))
    return sim.discover(
        test,
        temporal_basis=sim.SEARCH_XY.new_tensor(sim.phase_design(sim.TRAIN_PHASE)),
        max_topology_steps=steps,
        allow_negative_visits=False,
    )


def evaluate(separation, applied):
    scenes = [sim.simulate(i, separation, seed=TRANSFER_SEED) for i in range(12)]
    names = sim.NAMES[:1] if separation is None else sim.NAMES
    arms = {
        label: [run(scene, scale, steps) for scene in scenes]
        for label, scale, steps in [
            ("initial", 1.08, 0),
            ("initial_split", 1.08, 1),
            ("calibrated", applied, 0),
            ("calibrated_split", applied, 1),
        ]
    }
    pairs = [
        ("initial", "calibrated"),
        ("initial_split", "calibrated_split"),
        ("initial", "initial_split"),
        ("calibrated", "calibrated_split"),
    ]
    return {
        "separation_px": separation,
        "arms": {key: model.summarize_arm(arm, names) for key, arm in arms.items()},
        "paired": {
            f"{start}_to_{end}": model.compare_matches(
                arms[start], arms[end], names, reference=start, candidate=end
            )
            for start, end in pairs
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    ref = json.loads(args.reference.read_text())
    subject = identify_subject()
    if (
        ref["subject"]["package_content_sha256"] != subject["package_content_sha256"]
        or ref["script_sha256"] != sha256(Path(width.__file__))
        or TRANSFER_SEED in (search.SEED, ref["calibration_seed"])
    ):
        raise ValueError("subject, estimator or split mismatch")
    applied = ref["cases"]["blended_1.08"]["applied_width_factor"]
    result = {
        "subject": subject,
        "reference_sha256": sha256(args.reference),
        "code": {
            m.name: sha256(m)
            for m in map(Path, [__file__, sim.__file__, model.__file__])
        },
        "seed": TRANSFER_SEED,
        "applied_width_factor": applied,
        "scenes_per_group": 12,
        "cases": [evaluate(sep, applied) for sep in (None, sim.SEPARATIONS_PX[0])],
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
