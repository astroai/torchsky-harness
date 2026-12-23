"""Paired spatial resampling of the locked NIRCam transfer measurements."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torchsky_harness.subject import identify_subject, sha256

from benchmarks import bench_psf_nircam_camera_holdout as experiment

DRAWS = 2000
SEED = 20261214
LABELS = ("median_mmag", "median_pixel", "p90_mmag", "p90_pixel")
CONTRASTS = (
    ("bicubic_pooled", "bicubic_base"),
    ("bicubic_adapt_pooled", "bicubic_base"),
    ("integrated_base", "bicubic_base"),
    ("integrated_base", "bicubic_pooled"),
    ("integrated_pooled", "integrated_base"),
    ("integrated_adapt_pooled", "integrated_base"),
    ("integrated_adapt_decam", "integrated_base"),
    ("integrated_local", "integrated_base"),
)


def coordinates(values, xy, wcs):
    """Convert native offsets to one tangent grid before paired resampling."""
    if not np.isfinite(values).all() or not (values[:, :, 1] > 0).all():
        raise ValueError("expected complete matched sample with positive fluxes")
    mag = 2500 * np.log10(values[:, 1, 1] / values[:, 0, 1])
    world = wcs[1].all_pix2world(xy[:, 1] + values[:, 1, 2:], 0)
    displacement = wcs[0].all_world2pix(world, 0) - (xy[:, 0] + values[:, 0, 2:])
    return np.column_stack((mag, displacement))


def statistics(x):
    centered = x - np.median(x, axis=1, keepdims=True)
    diff = np.stack(
        [abs(centered[..., 0]), np.linalg.norm(centered[..., 1:], axis=2)], axis=2
    )
    return np.concatenate(np.quantile(diff, [0.5, 0.9], axis=1), axis=1)


def spatial(rows, tiles, comparisons, draws):
    """Resample occupied tiles, keeping all stellar methods and visits together."""
    labels = list(rows)
    index = np.array([[labels.index(a), labels.index(b)] for a, b in comparisons])
    v = np.stack(list(rows.values()))
    if v.shape[1] != len(tiles) or not np.isfinite(v).all():
        raise ValueError("invalid paired observations")
    groups = [np.flatnonzero(tiles == t) for t in np.unique(tiles)]
    if len(groups) < 2:
        raise ValueError("at least two occupied tiles required")

    def delta(data):
        stats = statistics(data)
        return stats[index[:, 0]] - stats[index[:, 1]]

    central = delta(v)
    rng = np.random.default_rng(SEED)
    simulated = []
    for sample in rng.integers(0, len(groups), size=(draws, len(groups))):
        indices = np.concatenate([groups[i] for i in sample])
        simulated.append(delta(v[:, indices]))
    low, high = np.quantile(simulated, [0.025, 0.975], axis=0)
    return dict(
        occupied=len(groups),
        stars=len(tiles),
        draws=draws,
        seed=SEED,
        contrasts={
            a + "_minus_" + b: {
                label: [float(central[j, k]), float(low[j, k]), float(high[j, k])]
                for k, label in enumerate(LABELS)
            }
            for j, (a, b) in enumerate(comparisons)
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg, _ = experiment.locked()
    parent = json.loads(args.parent.read_text())
    if parent["protocol"] != experiment.LOCK or any(
        sha256(experiment.ROOT / k) != v for k, v in parent["code"].items()
    ):
        raise ValueError("changed parent experiment")
    template, _, held, wcs, meta = experiment.load(args.input_dir, cfg)
    if meta != parent["inputs"]:
        raise ValueError("changed holdout")
    empirical, _ = experiment.wir.profile(
        template["y"][:, 0],
        template["phase"][:, 0],
        template["weight"][:, 0] > 0,
        np.ones(len(template["y"]), bool),
    )
    continuous, _ = experiment.spline(template, cfg["pixel_spline"])
    result = {}
    for kind, model in (("bicubic", empirical), ("integrated", continuous)):
        parameters = {
            k: torch.tensor(v, dtype=torch.float64)
            for k, v in parent["parameters"].items()
            if k.startswith(kind + "_") and any(k in pair for pair in CONTRASTS)
        }
        v = experiment.measure(held, model, parameters, cfg["shift_derivative_step"])
        for label, m in v.items():
            result[label] = coordinates(m, held["xy"], wcs)
            scores = parent["scores"][label]["positive"]
            expected = [
                scores[metric][q]
                for q in ("median", "p90")
                for metric in ("mmag", "pixels")
            ]
            np.testing.assert_allclose(
                statistics(result[label][None])[0], expected, rtol=1e-7, atol=1e-8
            )
    xy = held["xy"][:, 0]
    out = dict(
        parent=sha256(args.parent),
        code=sha256(Path(__file__)),
        subject=identify_subject(),
        runs={},
    )
    for side in (128, 256):
        tiles = np.floor_divide(xy, side).astype(int)
        _, labels = np.unique(tiles, axis=0, return_inverse=True)
        out["runs"][str(side)] = spatial(result, labels, CONTRASTS, DRAWS)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
