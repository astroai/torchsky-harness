"""Learn differential spatial and pixel phase corrections from other WIRCam stars."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import shutil

import numpy as np
from scipy.ndimage import map_coordinates
import torch
from torchsky.map.operators.stellar_photometry import profile_scene_background
from torchsky_harness.subject import identify_subject, sha256

from benchmarks import bench_psf_wircam_stars as s
from benchmarks import bench_psf_wircam_bulge as w
from benchmarks import bench_psf_wircam_predictive as predictive


def design(xy, positions, phase):
    """Relative quadratics plus optional first harmonics of native pixel phase."""
    visits = len(positions)
    delta = torch.eye(visits, dtype=torch.float64)[:, :-1]
    delta[-1] = -1
    poly = torch.from_numpy(s.polynomial(xy))
    matrix = (poly[:, None, :, None] * delta[None, :, None, :]).flatten(2)
    if phase:
        angle = 2 * torch.pi * torch.from_numpy(positions).transpose(0, 1)
        periodic = torch.cat([angle.sin(), angle.cos()], dim=-1)
        selectors = torch.eye(visits, dtype=poly.dtype)
        matrix = torch.cat(
            [matrix, (periodic[..., None] * selectors[None, :, None, :]).flatten(2)],
            dim=-1,
        )
    return matrix


def correction(values, matrices, train):
    """Project out the unknown reference level for every calibration star."""
    y = torch.as_tensor(values[:, train].T, dtype=torch.float64)
    m = matrices[train]
    scene = torch.ones_like(y)[..., None]
    weight = torch.ones_like(y)
    for iteration in range(4):
        fit = profile_scene_background(y, scene, m, inverse_variance=weight)
        if iteration == 3:
            return (matrices @ fit.background).T.numpy()
        error = (y - fit.scene - m @ fit.background).abs()
        scale = 1.4826 * error.median(dim=0).values
        limit = (1.345 * scale).clamp_min(torch.finfo(y.dtype).eps)
        weight = limit / error.maximum(limit)
    raise AssertionError


def comparisons(series, xy, positions, cal, snr, distance):
    valid = np.logical_and.reduce([np.isfinite(v).all((0, 2)) for v in series.values()])
    train = cal & valid
    if train.sum() < 50:
        raise ValueError("insufficient calibration stars")
    groups = {
        "all": valid & ~cal,
        "close": valid & ~cal & (distance <= 7),
        "bright": valid & ~cal & (snr >= 10),
        "faint": valid & ~cal & (snr < 10),
    }
    scores = {}
    for phase in (False, True):
        matrix = design(xy, positions, phase)
        for method, rows in series.items():
            baseline = s.calibrate(rows, xy, train)
            if not phase:
                scores[method + "_base"] = s.differences(baseline).transpose(1, 0, 2)
            changes = np.stack(
                [correction(baseline[:, :, j], matrix, train) for j in range(3)],
                axis=-1,
            )
            suffix = "_phase" if phase else "_spatial"
            scores[method + suffix] = s.differences(baseline - changes).transpose(
                1, 0, 2
            )
    return (
        {
            group: {key: x[keep] for key, x in scores.items()}
            for group, keep in groups.items()
        },
        int(train.sum()),
        np.floor_divide(xy[groups["all"]], 128).astype(int),
    )


def interpolate(cells, positions, offset):
    """Sample the cell-centred field continuously at each native pixel."""
    center = np.rint(positions).astype(int)
    y = center[:, 1, None, None] + s.Y - offset[0]
    x = center[:, 0, None, None] + s.X - offset[1]
    ij = (np.stack([y, x]) + w.MARGIN - (w.CELL - 1) / 2) / w.CELL
    return map_coordinates(cells, ij, order=1, mode="nearest")


def measure(pairs, chip, reverse=False, binary=None):
    data = []
    split = []
    offsets = []
    reference = None
    donors = []
    for obs, path, _ in pairs:
        x, m = w.read_chip(path, chip)
        spec = w.spectrum(x, m)
        if reference is None:
            reference = spec
            xy, cal, snr, distance, near = s.targets(x, m)
            if reverse:
                cal = ~cal
        off = w.shift(reference, spec)
        data.append(w.summarize(x, m, off))
        offsets.append(off)
        if obs in s.SCORE:
            split.append(predictive.split_cells(x, m, off))
        elif binary:
            sky = s.casu.nebuliser(x, m, binary)
            donors.append(w.summarize(x - sky, m, off))
        print("summary", chip, obs, flush=True)
    peer = w.peer_template(np.stack(donors)) if binary else None
    maps, _ = predictive.models(np.stack(data), np.stack(split), np.stack(offsets))
    series = {}
    positions = []
    for j, (_, path, _) in enumerate(pairs[-w.N_TEST :]):
        x, m = w.read_chip(path, chip)
        off = offsets[w.TRAIN + j]
        predicted = s.align(xy, cal, off, x, m)
        positions.append(predicted)
        delta = predicted - np.rint(predicted)
        raw = s.extract(x, predicted)
        live = s.extract(m, predicted)
        psf, _ = s.profile(raw, delta, live, cal & (snr > 10) & (snr < 30))
        diff = np.diff(x, axis=1)[m[:, 1:] & m[:, :-1]]
        noise = 1.4826 * float(np.median(abs(diff - np.median(diff)))) / np.sqrt(2)
        variants = {
            "raw": raw,
            "protected": raw - s.sky_at_stamps(maps["protected"][j], predicted, off),
            "smooth": raw - interpolate(maps["protected"][j], predicted, off),
        }
        if binary:
            sky = s.casu.nebuliser(x, m, binary)
            variants["casu"] = s.extract(x - sky, predicted)
            variants["casu_repeat"] = variants["casu"] - s.sky_at_stamps(
                peer[j], predicted, off
            )
        for name, cuts in variants.items():
            for estimator, v in s.batch_fit(
                cuts, live, delta, near, psf, noise
            ).items():
                series.setdefault(name + "_" + estimator, []).append(v)
        print("fit", chip, j, flush=True)
    return comparisons(
        {k: np.stack(v) for k, v in series.items()},
        xy,
        np.stack(positions),
        cal,
        snr,
        distance,
    )


def summarize(groups):
    return {
        g: {k: s.metrics(x) for k, x in group.items()} for g, group in groups.items()
    }


def tile_deltas(scores, tiles):
    """Equal weight per evaluation tile. Retain the paired block differences."""
    ids, index = np.unique(tiles, axis=0, return_inverse=True)

    def summarize_tiles(key):
        return np.stack(
            [np.median(scores[key][index == i], axis=(0, 1)) for i in range(len(ids))]
        )

    baseline = summarize_tiles("raw_refined_phase")
    return {
        "xy": ids.tolist(),
        "minus_raw_refined_phase": {
            name: (summarize_tiles(name) - baseline).tolist()
            for name in scores
            if name.endswith(("refined_base", "refined_phase", "annulus_base"))
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--casu", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    binary = shutil.which("nebuliser") if args.casu else None
    if args.casu and not binary:
        parser.error("requested CASU missing")
    pairs = [
        p for p in w.verified_pairs(args.root) if p[0] in (*w.IDS[: w.TRAIN], *s.SCORE)
    ]
    result = {
        "subject": identify_subject(),
        "manifest": sha256(w.MANIFEST),
        "code": sha256(Path(__file__)),
        "stellar": sha256(Path(s.__file__)),
        "sky": sha256(Path(predictive.__file__)),
        "detectors": {},
        "reverse": args.reverse,
        "binary_sha256": sha256(Path(binary)) if binary else None,
    }
    blocks = []
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        runs = {
            name: pool.submit(measure, pairs, i, args.reverse, binary)
            for i, name in enumerate(w.DETECTORS, 1)
        }
        for name, run in runs.items():
            measured, n, tiles = run.result()
            result["detectors"][name] = {
                "train": n,
                "scores": summarize(measured),
                "blocks": tile_deltas(measured["all"], tiles),
            }
            print(
                name,
                n,
                result["detectors"][name]["scores"]["all"]["protected_refined_phase"],
                flush=True,
            )
            blocks.append(measured)
    pooled = {
        group: {key: np.concatenate([b[group][key] for b in blocks]) for key in cases}
        for group, cases in blocks[0].items()
    }
    result["pooled"] = summarize(pooled)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
