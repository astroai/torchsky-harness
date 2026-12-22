"""Freeze the HATS partition roster for the DECaPS-East repeat positions."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from torchsky.sphere.healpix import ang2pix_nested, query_disc
from torchsky_harness.subject import sha256


def prepare(colours, inputs, out, target_tiles=False):
    data = json.loads(gzip.decompress((colours / "colours.json.gz").read_bytes()))
    ra, dec = np.deg2rad([270.89, -29.53])
    vector = [np.cos(ra) * np.cos(dec), np.sin(ra) * np.cos(dec), np.sin(dec)]
    spec = dict(world=data["world"])
    if target_tiles:
        # A sampled halo around the nominal counterpart position accounts
        # for motion over 4.7 years and small astrometric shifts. This is a
        # bandwidth-saving subset, not an all-proper-motion coverage claim.
        xy = torch.tensor(data["world"], dtype=torch.float64)
        v = torch.arange(-40, 41, 10, dtype=torch.float64) / 3600
        points = xy[:, None, :] + torch.cartesian_prod(v, v)
    for key, filename in (("dr4", "dr4-main-part"), ("dr4_xp_continuous", "dr4-part")):
        path = inputs / filename
        order, pixel = np.loadtxt(path, delimiter=",", skiprows=1, dtype=int).T
        hp = query_disc(
            2 ** int(order.max()), vector, np.deg2rad(1.25), nest=True, inclusive=True
        ).numpy()
        if target_tiles:
            active = (
                ang2pix_nested(2 ** int(order.max()), points[:, :, 0], points[:, :, 1])
                .unique()
                .numpy()
            )
            hp = np.intersect1d(hp, active)
        use = np.any(
            pixel[:, None] == (hp[None, :] >> (2 * (order.max() - order[:, None]))),
            axis=1,
        )
        spec[key] = dict(
            partition_sha256=sha256(path),
            partitions=np.column_stack((order[use], pixel[use])).tolist(),
        )
    if target_tiles:
        out.write_text(json.dumps(spec, allow_nan=False))
    else:
        out.write_text(json.dumps(spec, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-tiles", action="store_true")
    for k in ("colours", "inputs", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    prepare(**vars(parser.parse_args()))
