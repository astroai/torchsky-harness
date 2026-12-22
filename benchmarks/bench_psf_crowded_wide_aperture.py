"""Test wider training windows for known 47 Tuc neighbours on matched stamps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torchsky.map.operators.stellar_photometry import profile_scene_background

from benchmarks import bench_psf_crowded_prediction as narrow
from torchsky_harness.subject import identify_subject, sha256

CARD = narrow.CARD
LOCK = "02a37e513c06fcc27303c7dd68d3450486e6e8314378d209e36aefe891eca648"
CONTROLS = ("centers_in_stamp", "full_support")


def grid_and_plane(radius):
    axis = torch.arange(-radius, radius + 1, dtype=narrow.wir.GRID.dtype)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    grid = torch.stack((xx, yy), -1)
    plane = torch.stack((torch.ones_like(xx), xx, yy), -1).flatten(0, 1)
    return grid, plane


def stamp(frame, center, radius):
    x, y = center
    if not (
        radius <= x < frame.image.shape[1] - radius
        and radius <= y < frame.image.shape[0] - radius
    ):
        raise ValueError("training window crosses detector edge")
    ys, xs = slice(y - radius, y + radius + 1), slice(x - radius, x + radius + 1)
    return (
        torch.from_numpy(frame.image[ys, xs].ravel()),
        torch.from_numpy(frame.weight[ys, xs].ravel()),
    )


def source_ids(trees, primary, projected, centers, narrow_width, wide_radius):
    """Include centers in either training window and support on a narrow stamp."""
    local = {int(primary)}
    for index, (tree, center) in enumerate(zip(trees, centers, strict=True)):
        nearby = tree.query_ball_point(center, narrow_width, p=np.inf)
        if index < len(trees) - 1:
            # Positions can be subpixel. Include centers inside the last pixel's edge.
            nearby.extend(tree.query_ball_point(center, wide_radius + 0.5, p=np.inf))
        local.update(nearby)
    ordered = [primary, *sorted(local - {primary})]
    return projected[ordered].transpose(1, 0, 2) - centers[:, None]


def design(response, grid, centers):
    return response(grid[None] - centers[:, None, None]).flatten(1).mT


def fit_wide(training, images, precision, plane, target, held, held_precision):
    """Use extra training pixels while retaining the original held annulus and core."""
    trained = (training * (precision > 0)[..., None]).any(dim=(0, 1))
    if not trained[0]:
        raise ValueError("primary unavailable in training")
    fit = profile_scene_background(
        images,
        plane.expand(len(training), -1, -1),
        training[..., trained],
        inverse_variance=precision,
    )
    signal = target[:, trained] @ fit.background
    outer = narrow.OUTER
    estimate, rank = narrow.crossed.weighted_fit(
        narrow.PLANE[None, outer],
        (held - signal)[None, outer],
        held_precision[None, outer].sqrt(),
    )
    if not bool(rank[0]):
        raise ValueError("rank-deficient held annulus")
    keep = narrow.CORE & (held_precision > 0)
    residual = signal + narrow.PLANE @ estimate[0] - held
    score = (residual[keep].square() * held_precision[keep]).mean().sqrt()
    covariance = fit.background_covariance
    return {
        "rms_sigma": score.item(),
        "source_count": int(trained.sum()),
        "primary_flux": float(fit.background[0]),
        "primary_conditional_sigma": covariance[0, 0].sqrt().item(),
        "nonpositive_flux": int((fit.background <= 0).sum()),
        "held_pixels": int(keep.sum()),
        "fit_pixels": int((precision > 0).sum()),
    }


def summary(rows, settings):
    valid = [row for row in rows if "rms_sigma" in row["wide"]]
    result = {
        "attempted": len(rows),
        "successful": len(valid),
        "failure_reasons": [
            row["wide"]["failure"] for row in rows if "failure" in row["wide"]
        ],
    }
    if not valid:
        return result
    wide = np.array([row["wide"]["rms_sigma"] for row in valid])
    _, tiles = np.unique(
        np.array([row["xy"] for row in valid]) // 128, axis=0, return_inverse=True
    )
    groups = [np.flatnonzero(tiles == t) for t in np.unique(tiles)]
    rng = np.random.default_rng(settings["seed"])
    samples = [
        np.concatenate([groups[i] for i in draw])
        for draw in rng.integers(
            0, len(groups), (settings["bootstrap_draws"], len(groups))
        )
    ]
    quantiles = [0.5, 0.9]
    full = {
        name: np.array([row["arms"][name]["rms_sigma"] for row in valid])
        for name in CONTROLS
    }
    result.update(
        n_regions=len(groups),
        wide_median_p90=np.quantile(wide, quantiles).tolist(),
        wide_stamps_with_nonpositive_flux=sum(
            row["wide"]["nonpositive_flux"] > 0 for row in valid
        ),
        comparisons={},
    )
    for name, control in full.items():
        paired = np.array(
            [np.median(wide[sample] - control[sample]) for sample in samples]
        )
        result["comparisons"][name] = {
            "control_median_p90": np.quantile(control, quantiles).tolist(),
            "median_change_paired": float(np.median(wide - control)),
            "median_change_paired_interval": np.quantile(
                paired, [0.025, 0.975]
            ).tolist()
            if len(groups) > 1
            else None,
            "fraction_improved": float(np.mean(wide < control)),
        }
    return result


def run(input_dir, output):
    file = CARD / "wide_aperture_protocol.json"
    if sha256(file) != LOCK:
        raise ValueError("changed aperture protocol")
    settings = json.loads(file.read_text())
    parent = CARD / "prediction.json"
    if (
        sha256(parent) != settings["parent_prediction_sha256"]
        or sha256(Path(narrow.__file__)) != settings["parent_runner_sha256"]
    ):
        raise ValueError("changed archived narrow-aperture run")
    original = json.loads(parent.read_text())
    fresh_path = CARD / "fresh_product.json"
    if sha256(fresh_path) != original["fresh_product_lock"]:
        raise ValueError("changed held image record")
    cfg, records, _ = narrow.prior.frozen()
    fresh = json.loads(fresh_path.read_text())["product"]
    frames = [
        narrow.prior.read(input_dir / record["uri"].rsplit("/", 1)[-1], record)
        for record in (
            records["discovery"],
            records["calibration_and_comparison"],
            fresh,
        )
    ]
    base, _, _, meta = narrow.prior.select(frames, cfg)
    if meta != original["discovery_counts"]:
        raise ValueError("changed discovery cohorts")
    # Rebuild the original template from the same training photons.
    spline_settings = json.loads(narrow.crossed.PROTOCOL.read_text())["spline"]
    response, history = narrow.prior.crossed.prior.spline(base, spline_settings)
    peaks, _ = narrow.wir.detect(frames[0].image, frames[0].weight > 0)
    world = frames[0].wcs.all_pix2world(peaks, 0)
    projected = np.stack(
        [peaks, *[frame.wcs.all_world2pix(world, 0) for frame in frames[1:]]], 1
    )
    trees = [cKDTree(v) for v in projected.transpose(1, 0, 2)]
    psf_width = narrow.wir.R + narrow.support_half_width(response)
    radius = settings["aperture_half_width_px"]
    grid, plane = grid_and_plane(radius)
    rows = original["attempts"]
    for row in rows:
        distance, primary = trees[0].query(row["xy"])
        if distance != 0:
            raise ValueError("archived primary was not detected again")
        centers = np.rint(projected[primary]).astype(int)
        offsets = torch.from_numpy(
            source_ids(trees, primary, projected, centers, psf_width, radius)
        )
        try:
            pairs = [
                stamp(f, c, radius)
                for f, c in zip(frames[:-1], centers[:-1], strict=True)
            ]
            pixels, weight = (torch.stack(v) for v in zip(*pairs, strict=True))
            held, held_weight = stamp(frames[-1], centers[-1], narrow.wir.R)
            train = torch.stack([design(response, grid, xy) for xy in offsets[:-1]])
            test = design(response, narrow.wir.GRID, offsets[-1])
            row["wide"] = fit_wide(
                train, pixels, weight, plane, test, held, held_weight
            )
        except ValueError as error:
            row["wide"] = {"failure": str(error)}
    groups = {
        "all": rows,
        "crowded": [r for r in rows if r["crowded"]],
        "off_stamp_neighbour": [r for r in rows if r["outside_center_sources"]],
        "saturation_masked": [r for r in rows if r["saturation_masked"]],
    }
    result = {
        "protocol": LOCK,
        "subject": identify_subject(),
        "code_sha256": sha256(Path(__file__)),
        "template_fit": history,
        "scores": {name: summary(sample, settings) for name, sample in groups.items()},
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
