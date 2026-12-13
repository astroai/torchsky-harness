"""Measure g and i at locked r positions without using any r-band amplitudes."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
import torchfits
from torchsky.map.operators.epsf import GaussianPixelResponse
from torchsky.map.operators.stellar_photometry import stellar_shape_modes

from benchmarks import bench_psf_decam_sky_cadence as cadence
from benchmarks.bench_psf_decam_residual_sky import repeat, tensor
from benchmarks.diagnose_psf_decam_repeats import pair_rows
from torchsky_harness.subject import identify_subject, sha256

MANIFEST = Path("campaigns/continuous_sky/protocol/in/psf_decam_east_20261205.json.gz")
BANDS = {"g": 975918, "i": 975929}
GRID = tensor(repeat.pilot.GRID)


def proxy_counts(image, weight, xy, fwhm):
    """Local PSF proxy with a free background and first-order centroid shifts."""
    anchors = np.rint(xy).astype(int)
    offset = tensor(xy - anchors)
    p = GaussianPixelResponse(tensor(fwhm / np.sqrt(8 * np.log(2))))(
        GRID - offset[:, None, None]
    )
    # Fix the same central template for the colour-selection support test.
    a = (
        torch.cat(
            (p[:, None], stellar_shape_modes(p)[:, :2], torch.ones_like(p[:, None])), 1
        )
        .flatten(2)
        .mT
    )
    r = anchors[:, None, None] + repeat.pilot.GRID
    row, col = r[..., 1], r[..., 0]
    y = tensor(image[row, col]).flatten(1)
    w = tensor(weight[row, col]).flatten(1)
    available = ((w > 0) * p.flatten(1).square()).sum(1) / p.flatten(1).square().sum(1)
    result = np.zeros((len(y), 3))
    result[:, 2] = available.numpy()
    keep = available >= 0.5
    if keep.any():
        design, values, wt = a[keep], y[keep], w[keep]
        coeff = cadence.original.solve(design, values, wt)
        _, sensitivity = cadence.original.flux_weights(design, wt)
        result[keep.numpy(), 0] = coeff[:, 0].numpy()
        result[keep.numpy(), 1] = sensitivity.norm(dim=1).numpy()
    return result


def measure(root, row, world, chips, held):
    pilot = repeat.pilot
    verified = pilot.stage_visit(row, root, set(pilot.CHIPS))
    product = verified["products"]["image"]
    path = str(root / product["file"])
    primary = torchfits.read_header(path, hdu=0)
    zpt = float(primary["MAGZERO"])
    if not np.isclose(
        zpt, primary["MAGZPT"] + 2.5 * np.log10(primary["EXPTIME"]), atol=0.003
    ):
        raise ValueError("inconsistent exposure and count-rate zero points")
    result = np.zeros((len(world), 3))
    clear = np.ones(len(world), bool)
    widths = {}
    for chip in pilot.CHIPS:
        image, weight, wcs = pilot._read_chip(root, verified, chip)
        hdu = product["ccd"][chip]["hdu"]
        fwhm = float(torchfits.read_header(path, hdu=hdu)["FWHM"])
        widths[chip] = fwhm
        indices = np.flatnonzero(chips == chip)
        xy = wcs.all_world2pix(world[indices], 0)
        middle = np.rint(xy)
        inside = ((middle >= 10) & (middle < np.array(image.shape[::-1]) - 10)).all(1)
        idx = indices[inside]
        if len(idx):
            result[idx] = proxy_counts(image, weight, xy[inside], fwhm)
            # Never use calibration colours assembled from the same native
            # pixels as a held colour. Discard overlapping *training* data.
            active = middle[inside]
            mask = held[idx]
            if mask.any() and (~mask).any():
                dist = cKDTree(active[mask]).query(active[~mask], p=np.inf)[0]
                clear[idx[~mask]] = dist > 20
    return (
        result,
        clear,
        dict(
            exposure=row["exposure_id"],
            zero_point=zpt,
            airmass=primary["AIRMASS"],
            fwhm=widths,
        ),
    )


def locked(groups):
    records = []
    for held in (False, True):
        sample = {k: dict(s, held=s["held"] == held) for k, s in groups.items()}
        pairs, indices = repeat.match(sample)
        pos = pair_rows(
            sample, indices, {k: s["world"][s["held"]] for k, s in sample.items()}
        )
        np.testing.assert_array_equal(pairs["first"][:, 0], pairs["second"][:, 0])
        records.append(
            dict(
                world=pos.mean(axis=1),
                held=np.full(len(pos), held),
                first=pairs["first"],
                second=pairs["second"],
            )
        )
    return {k: np.concatenate([r[k] for r in records]) for k in records[0]}


def run(work, g, i, archive, cache, previous, out):
    groups, *_ = cadence.load(work, archive, cache, previous)
    targets = locked(groups)
    rows = {
        r["exposure_id"]: r
        for r in json.loads(gzip.decompress(MANIFEST.read_bytes()))["visits"]
    }
    out.mkdir(parents=True, exist_ok=False)
    meta = {}
    for band, root in (("g", g), ("i", i)):
        values, clear, calibration = measure(
            root,
            rows[BANDS[band]],
            targets["world"],
            targets["first"][:, 0],
            targets["held"],
        )
        targets[band] = values
        targets[band + "_clear"] = clear
        meta[band] = calibration
        print(
            band,
            len(values),
            int((values[:, 1] > 0).sum()),
            int(clear.sum()),
            flush=True,
        )
    digest = repeat._write_gzip(out / "colours.json.gz", repeat._json_ready(targets))
    record = dict(
        subject=identify_subject(),
        script_sha256=sha256(Path(__file__)),
        pilot_sha256=sha256(Path(repeat.pilot.__file__)),
        manifest_sha256=sha256(MANIFEST),
        parent_sha256=sha256(previous / "scores.json"),
        fields=["count_proxy", "formal_sigma", "fraction_of_profile_power_valid"],
        bands=meta,
        colours_sha256=digest,
    )
    (out / "metadata.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "g", "i", "archive", "cache", "previous", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
