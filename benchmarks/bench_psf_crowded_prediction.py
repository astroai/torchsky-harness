"""Fit known neighbours on visit 001 and predict new 47 Tuc native stamps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torchsky.map.operators.stellar_photometry import profile_scene_background

from benchmarks import bench_psf_47tuc_holdout as prior
from benchmarks import bench_psf_renderer_cross as crossed
from torchsky_harness.subject import identify_subject, sha256

CARD = Path(__file__).with_name("scorecards") / "20261214_psf_crowded_prediction"
LOCK = "7313a047aa09d0b73e93564dd7daa91a59f7631285de5e33b275dffff0c94767"
wir = prior.wir
CORE = torch.from_numpy(wir.R2.ravel() <= 16)
OUTER = torch.from_numpy(wir.OUTER.ravel())
PLANE = crossed.cross.PLANE
ARMS = ("primary", "centers_in_stamp", "full_support")


def config():
    protocol = CARD / "protocol.json"
    if sha256(protocol) != LOCK:
        raise ValueError("changed crowded prediction protocol")
    cfg = json.loads(protocol.read_text())
    if (
        sha256(prior.CARD / "scores.json") != cfg["parent_holdout_sha256"]
        or sha256(Path(prior.__file__)) != cfg["parent_runner_sha256"]
    ):
        raise ValueError("changed parent holdout")
    return cfg


def support_half_width(response):
    mass = response.mass_yx
    pitch = 1 / response.oversampling
    xy = [(mass.shape[1] - 1) / 2, (mass.shape[0] - 1) / 2]
    axis = [
        (torch.arange(n, dtype=mass.dtype) - center) * pitch
        for n, center in zip(mass.shape[::-1], xy, strict=True)
    ]
    moment = torch.stack((mass.sum(0) @ axis[0], mass.sum(1) @ axis[1])) / mass.sum()
    return max(xy) * pitch + moment.abs().max().item() + pitch + 0.5


def linear_prediction(profiles, pixels, precision):
    """Fit shared signed source fluxes and independent training planes."""
    design = profiles[:-1]
    weight = precision[:-1]
    fit = profile_scene_background(
        pixels[:-1],
        PLANE.expand(len(design), -1, -1),
        design,
        inverse_variance=weight,
    )
    signal = profiles[-1] @ fit.background
    estimate, rank = crossed.weighted_fit(
        PLANE[None, OUTER],
        (pixels[-1] - signal)[None, OUTER],
        precision[None, -1, OUTER].sqrt(),
    )
    if not bool(rank[0]):
        raise ValueError("rank-deficient held annulus")
    keep = CORE & (precision[-1] > 0)
    residual = signal + PLANE @ estimate[0] - pixels[-1]
    error = (residual[keep].square() * precision[-1, keep]).mean().sqrt()
    return {
        "rms_sigma": error.item(),
        "source_count": design.shape[-1],
        "primary_flux": fit.background[0].item(),
        "negative_flux": int((fit.background <= 0).sum()),
        "held_pixels": int(keep.sum()),
    }


def scene_samples(frames, held, cfg, response):
    peaks, _ = wir.detect(frames[0].image, frames[0].weight > 0)
    world = frames[0].wcs.all_pix2world(peaks, 0)
    xy = np.stack(
        [peaks, *[frame.wcs.all_world2pix(world, 0) for frame in frames[1:]]], 1
    )
    trees = [cKDTree(v) for v in xy.transpose(1, 0, 2)]
    target = trees[0].query(held["reference_xy"])[1]
    ordinary = np.flatnonzero(~held["crowd"] & held["clean"])
    keep = held["crowd"] | ~held["clean"]
    rng = np.random.default_rng(cfg["seed"])
    keep[rng.permutation(ordinary)[: cfg["uncrowded_cap"]]] = True
    bound = wir.R + support_half_width(response)
    for h in np.flatnonzero(keep):
        index = target[h]
        centers = np.rint(xy[index]).astype(int)
        # Union over visits, including sources with centers beyond the stamp.
        local = {int(index)}
        for tree, center in zip(trees, centers, strict=True):
            local.update(tree.query_ball_point(center, bound, p=np.inf))
        indices = [index, *sorted(local - {index})]
        offset = xy[indices].transpose(1, 0, 2) - centers[:, None]
        coords = wir.GRID[None, None] - torch.from_numpy(offset)[:, :, None, None]
        profiles = response(coords).flatten(2).mT
        pixels = torch.from_numpy(
            np.stack(
                [
                    wir.extract(frame.image, center[None])[0].ravel()
                    for frame, center in zip(frames, centers, strict=True)
                ]
            )
        )
        weight = torch.from_numpy(
            np.stack(
                [
                    wir.extract(frame.weight, center[None])[0].ravel()
                    for frame, center in zip(frames, centers, strict=True)
                ]
            )
        )
        trained = (profiles[:-1] * (weight[:-1] > 0)[..., None]).any(dim=(0, 1))
        in_stamp = torch.from_numpy((np.abs(offset) <= wir.R + 0.5).all(-1).any(0))
        yield (
            {
                "xy": held["reference_xy"][h].tolist(),
                "crowded": bool(held["crowd"][h]),
                "saturation_masked": not bool(held["clean"][h]),
                "outside_center_sources": int((trained & ~in_stamp).sum()),
            },
            profiles,
            pixels,
            weight,
            in_stamp,
            trained,
        )


def summary(rows, config_seed):
    ok = [r for r in rows if all("rms_sigma" in r["arms"][a] for a in ARMS)]
    scores = {"attempted": len(rows), "common": len(ok), "arms": {}}
    if not ok:
        return scores
    x = np.array([[r["arms"][a]["rms_sigma"] for a in ARMS] for r in ok])
    _, tiles = np.unique(
        np.array([r["xy"] for r in ok]) // 128, axis=0, return_inverse=True
    )
    groups = [np.flatnonzero(tiles == t) for t in np.unique(tiles)]
    rng = np.random.default_rng(config_seed)
    draws = []
    for sample in rng.integers(0, len(groups), size=(2000, len(groups))):
        ids = np.concatenate([groups[t] for t in sample])
        draws.append(np.median(x[ids] - x[ids, :1], axis=0))
    lower, upper = np.quantile(draws, [0.025, 0.975], axis=0)
    for j, arm in enumerate(ARMS):
        good = [r["arms"][arm] for r in rows if "rms_sigma" in r["arms"][arm]]
        scores["arms"][arm] = {
            "successful": len(good),
            "positive_primary": sum(r["primary_flux"] > 0 for r in good),
            "median_rms_sigma": float(np.median(x[:, j])),
            "p90_rms_sigma": float(np.quantile(x[:, j], 0.9)),
            "median_paired_change": float(np.median(x[:, j] - x[:, 0])),
            "paired_interval": [float(lower[j]), float(upper[j])]
            if len(groups) > 1
            else None,
            "fraction_improved": float(np.mean(x[:, j] < x[:, 0])),
        }
    return scores


def run(input_dir, output):
    settings = config()
    cfg, records, _ = prior.frozen()
    cfg["uncrowded_cap"] = settings["real"]["uncrowded_cap"]
    fresh = json.loads((CARD / "fresh_product.json").read_text())
    if fresh["protocol"] != LOCK:
        raise ValueError("fresh product belongs to a different protocol")
    frames = [
        prior.read(input_dir / cfg["products"][key], records[key])
        for key in ("discovery", "calibration_and_comparison")
    ]
    frames.append(
        prior.read(input_dir / settings["real"]["fresh_product"], fresh["product"])
    )
    base, _, held, meta = prior.select(frames, cfg)
    previous = json.loads((prior.CARD / "scores.json").read_text())
    if meta["templates"] != previous["counts"]["templates"]:
        raise ValueError("new exposure altered the frozen template sample")
    parent = json.loads(crossed.PROTOCOL.read_text())
    response, history = prior.crossed.prior.spline(base, parent["spline"])
    rows = []
    for row, profiles, pixels, precision, inside, trained in scene_samples(
        frames, held, cfg, response
    ):
        arms = {}
        if not trained[0]:
            raise ValueError("primary missing from both training stamps")
        primary = torch.zeros_like(trained)
        primary[0] = True
        for name, mask in zip(ARMS, (primary, inside & trained, trained), strict=True):
            try:
                arms[name] = linear_prediction(profiles[..., mask], pixels, precision)
            except ValueError as err:
                arms[name] = {"failure": str(err)}
        row["arms"] = arms
        rows.append(row)
    summary_groups = {
        "all": rows,
        "crowded": [r for r in rows if r["crowded"]],
        "off_stamp_neighbour": [r for r in rows if r["outside_center_sources"]],
        "saturation_masked": [r for r in rows if r["saturation_masked"]],
    }
    result = {
        "protocol": LOCK,
        "subject": identify_subject(),
        "code_sha256": sha256(Path(__file__)),
        "fresh_product_lock": sha256(CARD / "fresh_product.json"),
        "discovery_counts": meta,
        "template_fit": history,
        "scores": {k: summary(v, settings["seed"]) for k, v in summary_groups.items()},
        "attempts": rows,
    }
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.input_dir, args.output)


if __name__ == "__main__":
    main()
