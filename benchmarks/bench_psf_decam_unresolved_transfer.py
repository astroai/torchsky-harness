"""Learn a flux-preserving combination from independent DECam repeat stars."""

from __future__ import annotations

import argparse
import gzip
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch

from benchmarks import bench_psf_decam_unresolved as replay
from benchmarks.bench_psf_decam_residual_sky import repeat, scene, tensor
from benchmarks.diagnose_psf_decam_repeats import delta, pair_rows
from torchsky_harness.subject import identify_subject, sha256


def fit_weights(flux):
    """Fit one convex mixture to centered, paired fractional residuals."""
    if (
        flux.ndim != 3
        or flux.shape[1] != 2
        or not np.isfinite(flux).all()
        or not (flux[:, :, 0] > 0).all()
    ):
        raise ValueError("invalid calibration fluxes")
    ratio = np.median(flux[:, 1, 0] / flux[:, 0, 0])
    denom = 0.5 * (flux[:, 0, 0] + flux[:, 1, 0] / ratio)
    difference = (flux[:, 1, :] / ratio - flux[:, 0, :]) / denom[:, None]
    x = difference - difference.mean(0)
    dimension = flux.shape[-1]
    best = np.inf
    result = np.zeros(dimension)
    # Three estimators. Enumerate simplex faces and solve each constrained
    # linear problem exactly by eliminating the last coefficient.
    for size in range(1, dimension + 1):
        for support in combinations(range(dimension), size):
            local = x[:, support]
            u = np.linalg.lstsq(
                local[:, :-1] - local[:, [-1]], -local[:, -1], rcond=None
            )[0]
            solution = np.r_[u, 1 - u.sum()]
            if np.any(solution < 0):
                continue
            cost = np.mean((local @ solution) ** 2)
            if cost < best:
                result.fill(0)
                result[list(support)] = solution
                best = cost
    return result


def run(work, archive, cache, previous, control, out):
    groups, _, pairs, _, mesh, ref = replay.cadence.load(work, archive, cache, previous)
    # Match the complement of the science split, preserving detector keys.
    calibration = {k: dict(s, held=~s["held"]) for k, s in groups.items()}
    train, indices = repeat.match(calibration)
    minimum = []
    for j, visit in enumerate(repeat.VISITS):

        def points(stamps):
            world = np.concatenate(
                [
                    v["world"][v["held"]]
                    for k, v in sorted(stamps.items())
                    if k[0] == visit
                ]
            )
            return repeat.pilot._coordinates(world)

        sep = cKDTree(points(groups)).query(points(calibration)[indices[j]])[0]
        minimum.append(float(7200 * np.rad2deg(np.arcsin(sep.min() / 2))))
    if min(minimum) <= 0.5:
        raise ValueError("overlap with held detections")

    def extract(field):
        return tensor(
            pair_rows(
                calibration,
                indices,
                {k: v[field][v["held"]] for k, v in calibration.items()},
            )
        )

    y, w = extract("mesh"), extract("weight")
    p = pair_rows(
        calibration, indices, {k: mesh[k][v["held"]] for k, v in calibration.items()}
    )
    power = {k: replay.calibrate(s, mesh[k])["power"] for k, s in groups.items()}
    flux = np.empty((len(p), 2, 3))
    for j, visit in enumerate(repeat.VISITS):
        print(visit, len(p), flush=True)
        design = scene(p[:, j], True)
        flux[:, j, 0] = replay.cadence.original.solve(
            design, y[:, j].flatten(1), w[:, j].flatten(1)
        )[:, 0].numpy()
        extended = torch.cat((design, torch.ones_like(design[..., :1])), 2)
        flux[:, j, 1] = replay.cadence.original.solve(
            extended, y[:, j].flatten(1), w[:, j].flatten(1)
        )[:, 0].numpy()
        for i, c in enumerate(train[("first", "second")[j]][:, 0]):
            flux[i, j, 2] = replay.measure(y[i, j], w[i, j], p[i, j], power[visit, c])[
                0
            ]
    options = {
        "without_population": np.r_[fit_weights(flux[:, :, :2]), 0.0],
        "with_population": fit_weights(flux),
    }
    print("frozen weights", options, flush=True)
    record = json.loads((control / "scores.json").read_text())
    if record["matched_sha256"] != sha256(control / "matched.json.gz") or record[
        "parent_sha256"
    ] != sha256(previous / "scores.json"):
        raise ValueError("changed held data")
    held = json.loads(gzip.decompress((control / "matched.json.gz").read_bytes()))
    for key in ("first", "second"):
        np.testing.assert_array_equal(held[key], pairs[key])
    stamps = held["measurements"]["torchsky_mesh"]
    base = np.asarray(ref["flux"]["mesh"]["torchsky_mesh"])
    held_flux = np.stack(
        [
            base,
            np.asarray(stamps["independent"])[:, :, 0],
            np.asarray(stamps["population"])[:, :, 0],
        ],
        axis=2,
    )
    chips = np.column_stack([pairs[k][:, 0] for k in ("first", "second")])
    scores = {}
    for name, weights in options.items():
        test = delta(held_flux @ weights)
        scores[name] = dict(
            weights=weights.tolist(),
            **repeat._summary(test, chips),
            minus_mesh=repeat._difference(test, delta(base), chips[:, 0]),
        )
    out.mkdir(exist_ok=False, parents=True)
    digest = repeat._write_gzip(
        out / "calibration.json.gz",
        dict(**repeat._json_ready(train), flux=flux.tolist()),
    )
    subject = identify_subject()
    report = dict(
        subject=subject,
        script_sha256=sha256(Path(__file__)),
        parent_sha256=sha256(control / "scores.json"),
        inputs={
            p.name: sha256(p)
            for p in (
                Path(replay.__file__),
                Path(subject["import_path"]).parent / "catalogs/crowded.py",
            )
        },
        calibration_sha256=digest,
        pairs=len(p),
        minimum_separation_arcsec=minimum,
        order=["mesh", "local", "population"],
        scores=scores,
    )
    (out / "scores.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("work", "archive", "cache", "previous", "control", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    run(**vars(parser.parse_args()))
