"""Additional matched targets for CCDs with no independently selected repeat.

Reopen only the earlier exposure. Select targets by matching *positions*
of later reserved stars before applying the per-quadrant candidate cap.
The original calibration set and the original measurements stay fixed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree
import torch
from torchsky.map.operators.background import fit_local_background_planes

from benchmarks import bench_psf_decam_multiband as pilot
from benchmarks.prepare_psf_decam_repeats import MANIFEST, PEERS, VISITS
from torchsky_harness.subject import sha256


def _eligible(catalog, weight, wcs, old, later):
    centers = (
        np.column_stack((catalog["X_IMAGE"], catalog["Y_IMAGE"])).astype(float) - 1
    )
    world = wcs.all_pix2world(centers, 0)
    held, _ = pilot._sky_split(world)
    reference = pilot._coordinates(later["world"][later["held"]])
    distance, _ = cKDTree(reference).query(pilot._coordinates(world))
    # Preserve the entire training population for the stellar locus.
    filtered = ~held | (distance <= 2 * np.sin(np.deg2rad(0.5 / 3600) / 2))
    rows = {k: v[filtered] for k, v in catalog.items()}
    idx, xy, sky, reserved = pilot._selection(rows, wcs, weight)
    # Reject any target overlapping the primary inner stamps.
    clearance, _ = cKDTree(np.rint(old["xy"])).query(np.rint(xy), p=np.inf)
    keep = reserved & (clearance >= pilot.SIZE)
    index = np.flatnonzero(filtered)[idx[keep]]
    return index, xy[keep], sky[keep]


def _extra_stars(image, weight, seg, catalog, index, xy, world):
    if not len(index):
        raise ValueError("no additional matched targets")
    grid = pilot._grid(pilot.OUTER)
    points = np.rint(xy).astype(int)[:, None, None, :] + grid
    col, row = points[..., 0], points[..., 1]
    mask = (seg[row, col] == 0) & (np.max(np.abs(grid), -1) > pilot.R)
    sky = fit_local_background_planes(
        torch.from_numpy(image[row, col]),
        torch.from_numpy(mask),
        inverse_variance=torch.from_numpy(weight[row, col]),
        min_support=32,
    )
    local = np.rint(xy).astype(int)[:, None, None, :] + pilot.GRID
    x, y = local[..., 0], local[..., 1]
    values = image[y, x] - (
        sky.coeffs.numpy()[:, 0, None, None]
        + np.einsum("bij,kj->kbi", pilot.GRID, sky.coeffs.numpy()[:, 1:])
    )
    mesh = catalog["VIGNET"][index].reshape(-1, pilot.SIZE, pilot.SIZE).astype(float)
    valid = sky.valid.numpy() & (mesh.sum((1, 2)) > 0) & (values.sum((1, 2)) > 0)
    if not valid.any():
        raise ValueError("no usable additional sky estimates")
    extra = dict(
        xy=xy,
        world=world,
        held=np.ones(len(index), dtype=bool),
        mesh=mesh,
        plane=values,
        weight=weight[y, x],
        sky_covariance=sky.covariance.numpy(),
        number=catalog["NUMBER"][index],
    )
    return {k: v[valid] for k, v in extra.items()}


def extend(work, chip):
    if chip not in pilot.CHIPS:
        raise ValueError("unknown detector")
    data = work / "input"
    (row,) = [
        v
        for v in json.loads(MANIFEST.read_text())["visits"]
        if v["exposure_id"] == VISITS[0]
    ]
    checked = pilot.stage_visit(row, data, set(pilot.CHIPS))
    output = work / "extra"
    output.mkdir(exist_ok=True)
    files = [work / str(visit) / f"{chip:02}.npz" for visit in VISITS]
    with (
        np.load(files[0], allow_pickle=False) as first,
        np.load(files[1], allow_pickle=False) as later,
    ):
        original = {k: first[k] for k in first.files if k not in PEERS}
        image, weight, wcs = pilot._read_chip(data, checked, chip)
        with TemporaryDirectory(dir=work) as folder:
            temp = Path(folder)
            ldac, cat, seg = pilot._detect(
                temp, image, weight, shutil.which("source-extractor")
            )
            selection = _eligible(cat, weight, wcs, original, later)
            extra = _extra_stars(image, weight, seg, cat, *selection)
            combined = {k: np.concatenate([v, extra[k]]) for k, v in original.items()}
            psfex, _ = pilot._psfex(ldac, combined, temp, shutil.which("psfex"))
            piff = pilot._piff(combined)
            count = int(original["held"].sum())
            for name, kernels in (("psfex", psfex), ("piff", piff)):
                np.testing.assert_allclose(
                    kernels[:count], first[name], rtol=1e-6, atol=1e-9
                )
                extra[name] = kernels[count:]
        target = output / f"{chip:02}.npz"
        np.savez(target, **extra)
        report = dict(
            ccd=chip,
            held=len(extra["held"]),
            sha256=sha256(target),
            parents=[sha256(path) for path in files],
            script_sha256=sha256(Path(__file__)),
        )
        pilot._write_summary(target.with_suffix(".json"), report)
        print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--chip", type=int, required=True)
    args = parser.parse_args()
    extend(args.work.resolve(), args.chip)
