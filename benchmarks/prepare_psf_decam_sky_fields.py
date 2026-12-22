"""Extract sky-selected native g/r/r cutouts with no intersecting stellar calibrators."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from benchmarks import bench_psf_decam_multiband as pilot
from benchmarks import bench_psf_decam_sky_cadence as cadence
from benchmarks.prepare_psf_decam_repeats import MANIFEST
from torchsky_harness.subject import identify_subject, sha256

VISITS = (975928, 1179801, 975918)
SEED = 874921
SEPARATION = 10.0
SIZES = (320, 48, 48)


def partition(world):
    """Assign whole 40-arcsec cells to train, validation or evaluation."""
    offset = (world - [270.89, -29.53]) * [3600 * np.cos(np.deg2rad(29.53)), 3600]
    cells = np.floor(offset / 40).astype(np.int64)
    reserved, _ = pilot._sky_split(world)
    fold = (cells[:, 0] + cells[:, 1]) % 2
    subset = np.where(reserved, 1 + fold, 0)
    # Patch corner is <4 arcsec from the center in this mosaic.
    keep = np.abs((offset % 40) - 20).max(1) < 14
    return subset, keep


def choose(c, frames, tree):
    """Use only coordinates, flags and measurement support to choose the stamps."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED, c]))
    y, x = np.mgrid[12:4081:32, 12:2033:32]
    pixels = np.column_stack((x.ravel(), y.ravel()))
    pixels = pixels[rng.permutation(len(pixels))]
    world = frames[0][2].all_pix2world(pixels, 0)
    role, use = partition(world)
    distance = tree.query(pilot._coordinates(world))[0]
    use &= distance > 2 * np.sin(np.deg2rad(SEPARATION / 3600) / 2)
    xy = []
    for _, weight, wcs in frames:
        h, w = weight.shape
        coords = wcs.all_world2pix(world, 0)
        xy.append(coords)
        centers = np.rint(coords).astype(int)
        use &= ((centers >= 10) & (centers < [w - 10, h - 10])).all(1)
        i = np.flatnonzero(use)
        grid = centers[i, None, None, :] + pilot.GRID
        use[i] &= (weight[grid[..., 1], grid[..., 0]] > 0).all((1, 2))
    chosen = [np.flatnonzero(use & (role == k))[:n] for k, n in enumerate(SIZES)]
    if any(len(rows) != n for rows, n in zip(chosen, SIZES, strict=True)):
        raise ValueError(
            f"insufficient disjoint patches CCD {c}: {[len(q) for q in chosen]}"
        )
    selected = np.concatenate(chosen)
    data, weight_out = [], []
    for (image, weight, _), at in zip(frames, xy, strict=True):
        cent = np.rint(at[selected]).astype(int)
        if cKDTree(cent).query_pairs(20, p=np.inf):
            raise ValueError("overlapping native pixels")
        grid = cent[:, None, None, :] + pilot.GRID
        r, s = grid[..., 1], grid[..., 0]
        data.append(image[r, s])
        weight_out.append(weight[r, s])
    return dict(
        role=role[selected],
        world=world[selected],
        xy=np.stack(xy, 1)[selected],
        distance_arcsec=7200 * np.rad2deg(np.arcsin(distance[selected] / 2)),
        data=np.stack(data, 1),
        weight=np.stack(weight_out, 1),
    )


def inputs(work, g):
    rows = {v["exposure_id"]: v for v in json.loads(MANIFEST.read_text())["visits"]}
    return [
        (root, pilot.stage_visit(rows[v], root, set(pilot.CHIPS)))
        for v, root in zip(VISITS, (work / "input", work / "input", g), strict=True)
    ]


def run(work, g, archive, cache, previous, out):
    groups, *_ = cadence.load(work, archive, cache, previous)
    tree = cKDTree(
        pilot._coordinates(np.concatenate([s["world"] for s in groups.values()]))
    )
    visits = inputs(work, g)
    out.mkdir(parents=True, exist_ok=False)
    files = {}
    for c in pilot.CHIPS:
        path = out / f"{c:02}.npz"
        frames = [pilot._read_chip(root, v, c) for root, v in visits]
        result = choose(c, frames, tree)
        del frames
        with path.with_suffix(".partial").open("wb") as stream:
            np.savez(stream, **result)
        path.with_suffix(".partial").replace(path)
        files[path.name] = sha256(path)
        print(c, flush=True)
    info = dict(
        subject=identify_subject(),
        script_sha256=sha256(Path(__file__)),
        pilot_sha256=sha256(Path(pilot.__file__)),
        manifest_sha256=sha256(MANIFEST),
        parent_sha256=sha256(previous / "scores.json"),
        seed=SEED,
        visits=VISITS,
        sizes=SIZES,
        files=files,
    )
    (out / "metadata.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "g", "archive", "cache", "previous", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
