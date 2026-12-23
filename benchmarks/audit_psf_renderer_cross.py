"""Paired occupied-tile bootstrap for the M92 renderer crossover."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from benchmarks import audit_psf_nircam_camera_holdout as audit
from benchmarks import bench_psf_renderer_cross as crossed
from torchsky_harness.subject import sha256


def bootstrap(rows, coordinates, contrasts, draws=2000):
    """Resample the same regions for each renderer and recompute visit offsets."""
    labels = list(rows)
    data = np.stack(list(rows.values()))
    weights = np.array(
        [
            [contrast.get(label, 0) for label in labels]
            for contrast in contrasts.values()
        ]
    )
    center = weights @ audit.statistics(data)
    output = {}
    for side in (128, 256):
        _, region = np.unique(
            np.floor_divide(coordinates, side), axis=0, return_inverse=True
        )
        groups = [np.flatnonzero(region == label) for label in np.unique(region)]
        rng = np.random.default_rng(audit.SEED)
        replicates = []
        for sample in rng.integers(0, len(groups), size=(draws, len(groups))):
            draw = np.concatenate([groups[i] for i in sample])
            replicates.append(weights @ audit.statistics(data[:, draw]))
        lo, hi = np.quantile(replicates, (0.025, 0.975), axis=0)
        output[str(side)] = {
            "stars": len(coordinates),
            "occupied": len(groups),
            "draws": draws,
            "seed": audit.SEED,
            "contrasts": {
                name: {
                    stat: [float(center[i, j]), float(lo[i, j]), float(hi[i, j])]
                    for j, stat in enumerate(audit.LABELS)
                }
                for i, name in enumerate(contrasts)
            },
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("input-dir", "run", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    scores = args.run / "scores.json"
    attempts = args.run / "attempts.json.gz"
    parent = json.loads(scores.read_text())
    if (
        parent["protocol"] != crossed.LOCK
        or parent["code"] != sha256(Path(crossed.__file__))
        or parent["attempts_sha256"] != sha256(attempts)
    ):
        raise ValueError("changed renderer crossover evidence")
    with gzip.open(attempts, "rt") as file:
        evidence = json.load(file)
    cfg, _ = crossed.prior.locked()
    _, _, held, wcs, meta = crossed.prior.load(args.input_dir, cfg)
    if meta != parent["inputs"] or not np.array_equal(evidence["xy"], held["xy"]):
        raise ValueError("changed stellar sample")
    arms = evidence["arms"]
    common = np.logical_and.reduce(
        [(np.asarray(v["status"]) == 0).all(1) for v in arms.values()]
    )
    contrasts = {}
    names = ("sampled", "integrated", "empirical")
    for method in ("linear", "iterative"):
        for target in names:
            base = f"{method}/{target}/base"
            for source in names:
                corrected = f"{method}/{target}/pooled_{source}"
                contrasts[corrected] = {corrected: 1, base: -1}
        for source in names:
            # Target renderer intervention, holding the fitted spline and
            # source correction fixed across both target applications.
            integrated = f"{method}/integrated/"
            sampled = f"{method}/sampled/"
            contrasts[f"{method}/integrated_minus_sampled/{source}"] = {
                integrated + f"pooled_{source}": 1,
                integrated + "base": -1,
                sampled + f"pooled_{source}": -1,
                sampled + "base": 1,
            }
    rows = {}
    for key in sorted({label for pair in contrasts.values() for label in pair}):
        raw = np.asarray(arms[key]["values"], dtype=float)[common, :, :3]
        values = np.pad(raw, ((0, 0), (0, 0), (1, 0)))
        rows[key] = audit.coordinates(values, held["xy"][common], wcs)
        expected = parent["scores"][key]["common"]
        np.testing.assert_allclose(
            audit.statistics(rows[key][None])[0],
            [
                expected[metric][q]
                for q in ("median", "p90")
                for metric in ("mmag", "pixels")
            ],
            rtol=1e-9,
            atol=1e-9,
        )
    result = {
        "parent_sha256": sha256(scores),
        "code_sha256": sha256(Path(__file__)),
        "runs": bootstrap(rows, held["xy"][common, 0], contrasts),
    }
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
