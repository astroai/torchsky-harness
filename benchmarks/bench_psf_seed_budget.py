"""Paired crowded-catalogue discovery under a limited centroid refinement budget."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch
from torchsky.catalogs import fit_crowded_field
from torchsky_harness.subject import identify_subject, sha256

from benchmarks import bench_psf_variable_blends as sim

SEED = 82713


def trial(index, separation, width_factor, refinement):
    scene = sim.simulate(index, separation, seed=SEED)
    exposures = tuple(
        replace(
            item,
            response=replace(
                item.response, sigma_xy=item.response.sigma_xy * width_factor
            ),
        )
        for item in scene.training
    )
    basis = sim.SEARCH_XY.new_tensor(sim.phase_design(sim.TRAIN_PHASE))
    fit = fit_crowded_field(
        exposures,
        sim.SEARCH_XY,
        temporal_basis=basis,
        min_delta_chi2=sim.DISCOVERY_DELTA_CHI2,
        max_sources=sim.DISCOVERY_CAP,
        max_trial_seeds=1,
        max_refinement_steps=refinement,
        candidate_batch_size=64,
    )
    xy = fit.positions_xy
    predictions = sim.predict(exposures, xy, varying=True) if len(xy) else None
    matches = sim.match_positions(scene.positions, xy)
    errors = {}
    for truth, det in matches.items():
        errors[str(truth)] = {
            "offset_px": float(
                torch.linalg.vector_norm(xy[det] - scene.positions[truth])
            ),
            "held_flux_rmse": sim.measure(scene, predictions, truth, det)[
                "relative_rmse"
            ],
        }
    return {
        "index": index,
        "separation_px": separation,
        "width_factor": width_factor,
        "refinement": refinement,
        "sources": len(xy),
        "unmatched": len(xy) - len(matches),
        "errors": errors,
        "xy": xy.tolist(),
        "chi2": float(fit.chi2),
    }


def compare(before, after):
    if not before or len(before) != len(after):
        raise ValueError("missing paired scenes")
    common = []
    for left, right in zip(before, after, strict=True):
        if any(
            left[k] != right[k]
            for k in ("index", "separation_px", "width_factor", "refinement")
        ):
            raise ValueError("scene designs differ")
        common.extend(
            (left["errors"][k], right["errors"][k])
            for k in sorted(left["errors"].keys() & right["errors"].keys())
        )
    summary = {
        "scenes": len(before),
        "changed_catalogues": sum(
            a["xy"] != b["xy"] for a, b in zip(before, after, strict=True)
        ),
        "common_stars": len(common),
    }
    for i, (label, rows) in enumerate((("before", before), ("after", after))):
        summary[label] = {
            "primary": sum("0" in row["errors"] for row in rows),
            "companion": sum("1" in row["errors"] for row in rows),
            "unmatched": sum(row["unmatched"] for row in rows),
            "mean_training_chi2": float(np.mean([row["chi2"] for row in rows])),
            **{
                key: float(np.mean([pair[i][key] for pair in common]))
                if common
                else None
                for key in ("offset_px", "held_flux_rmse")
            },
        }
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--scenes", type=int, default=12)
    args = p.parse_args()
    if args.scenes < 1:
        p.error("positive scenes required")
    data = {
        "subject": identify_subject(),
        "seed": SEED,
        "code": sha256(Path(__file__)),
        "simulator": sha256(Path(sim.__file__)),
        "cases": {},
    }
    for refinement in (0, 12):
        for width in (1.0, 1.08):
            name = f"steps_{refinement}_width_{width}"
            data["cases"][name] = [
                trial(i, sep, width, refinement)
                for sep in (None, *sim.SEPARATIONS_PX)
                for i in range(args.scenes)
            ]
            print(name, "done", flush=True)
    if args.reference:
        ref = json.loads(args.reference.read_text())
        if any(data[k] != ref[k] for k in ("seed", "code", "simulator")):
            raise ValueError("reference experiment mismatch")
        data["comparison"] = {
            k: compare(ref["cases"][k], v) for k, v in data["cases"].items()
        }
        data["reference_sha256"] = sha256(args.reference)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(data, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
