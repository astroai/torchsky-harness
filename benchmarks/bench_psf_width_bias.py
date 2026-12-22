"""Calibrate source-confusion bias from independent single and double star simulations."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from torchsky_harness.subject import identify_subject, sha256

from benchmarks import bench_psf_blind_width as estimator
from benchmarks import bench_psf_seed_budget as search
from benchmarks import bench_psf_variable_blends as sim

INJECTION_SEEDS = (950132, 950133, 950134, 950135)


def injection(seed):
    """Apply the same PSF estimator to an independent population at nominal width."""
    calibration = [
        sim.simulate(
            i, sim.SEPARATIONS_PX[i % len(sim.SEPARATIONS_PX)], seed=seed
        ).training
        for i in range(12)
    ]
    return estimator.calibrate(calibration)


def geometric_bias(controls):
    factors = [case[-1]["correction"] for case in controls]
    if not factors or any(not math.isfinite(f) or f <= 0 for f in factors):
        raise ValueError("need positive finite injection factors")
    return math.exp(math.fsum(math.log(f) for f in factors) / len(factors))


def evaluate(before, bias):
    applied = before["applied_width_factor"] / bias
    rows = []
    for previous in before["rows"]:
        fitted = search.trial(
            previous["index"],
            previous["separation_px"],
            applied,
            previous["refinement"],
        )
        fitted["applied_width_factor"] = fitted["width_factor"]
        fitted["width_factor"] = previous["width_factor"]
        rows.append(fitted)
    return {
        "applied_width_factor": applied,
        "vs_uncorrected": search.compare(before["rows"], rows),
        "rows": rows,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nominal", required=True, type=Path)
    p.add_argument("--reference", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    ref = json.loads(args.reference.read_text())
    nominal = json.loads(args.nominal.read_text())
    subject = identify_subject()
    if (
        ref["subject"]["package_content_sha256"] != subject["package_content_sha256"]
        or ref["reference_sha256"] != sha256(args.nominal)
        or ref["script_sha256"] != sha256(Path(estimator.__file__))
        or nominal["code"] != sha256(Path(search.__file__))
        or nominal["simulator"] != sha256(Path(sim.__file__))
        or nominal["seed"] != search.SEED
        or ref["calibration_seed"] != estimator.CALIBRATION_SEED
        or len({*INJECTION_SEEDS, estimator.CALIBRATION_SEED, search.SEED})
        != len(INJECTION_SEEDS) + 2
    ):
        raise ValueError("subject, simulator, reference or split mismatch")
    controls = {str(seed): injection(seed) for seed in INJECTION_SEEDS}
    bias = geometric_bias(controls.values())
    print("multiplicative bias", bias, flush=True)
    out = {
        "subject": subject,
        "reference_sha256": sha256(args.reference),
        "script_sha256": sha256(Path(__file__)),
        "controls": controls,
        "bias": bias,
        "cases": {},
    }
    for design in ("blended", "isolated"):
        for width in (1.08, 1.0):
            key = f"{design}_{width}"
            case = evaluate(ref["cases"][key], bias)
            case["vs_nominal"] = search.compare(
                nominal["cases"][f"steps_12_width_{width}"], case["rows"]
            )
            out["cases"][key] = case
            print(key, case["applied_width_factor"], case["vs_uncorrected"], flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(out, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
