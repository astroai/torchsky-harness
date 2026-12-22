"""Read small, position-matched DR4 XP subsets on a CANFAR HATS mount."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial import cKDTree


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def vectors(coords):
    ra, dec = np.deg2rad(coords).T
    return np.column_stack(
        [np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]
    )


def propagated(table):
    """Move DR4 positions from J2017.5 to the mean epoch of the two r visits."""
    delta = 2022.2 - 2017.5
    dec = table["dec"].to_numpy()
    ra = table["ra"].to_numpy()
    return np.column_stack(
        (
            ra
            + delta
            * np.nan_to_num(table["pmra"].to_numpy())
            / (3.6e6 * np.cos(np.deg2rad(dec))),
            dec + delta * np.nan_to_num(table["pmdec"].to_numpy()) / 3.6e6,
        )
    )


def paths(root, key, request):
    catalogue = root / key
    if digest(catalogue / "partition_info.csv") != request[key]["partition_sha256"]:
        raise ValueError("changed HATS partition map")
    for order, pixel in request[key]["partitions"]:
        yield (
            catalogue
            / "dataset"
            / f"Norder={order}"
            / f"Dir={pixel // 10000 * 10000}"
            / f"Npix={pixel}.parquet"
        )


def run(request, root, out):
    spec = json.loads(request.read_text())
    targets = vectors(np.array(spec["world"]))
    search = cKDTree(targets)
    near = []
    sizes = {}
    for path in paths(root, "dr4", spec):
        print(path.name, flush=True)
        sizes[str(path.relative_to(root))] = path.stat().st_size
        table = pq.ParquetFile(path).read(
            columns=["source_id", "ra", "dec", "pmra", "pmdec"]
        )
        positions = propagated(table)
        distance, _ = search.query(
            vectors(positions), distance_upper_bound=np.deg2rad(2.0 / 3600)
        )
        valid = np.isfinite(distance)
        if valid.any():
            near.append(table.filter(valid))
    candidates = pa.concat_tables(near)
    d, indices = cKDTree(vectors(propagated(candidates))).query(targets, 2)
    arcsec = np.rad2deg(2 * np.arcsin(d / 2)) * 3600
    chosen = (arcsec[:, 0] <= 0.5) & (arcsec[:, 1] > 1)
    astrometry = candidates.take(indices[chosen, 0])
    ids = astrometry["source_id"].to_numpy()
    if not len(ids) or len(np.unique(ids)) != len(ids):
        raise ValueError("empty or duplicated DR4 associations")
    print("unambiguous", len(ids), flush=True)
    found = []
    for path in paths(root, "dr4_xp_continuous", spec):
        print(path.name, flush=True)
        sizes[str(path.relative_to(root))] = path.stat().st_size
        pf = pq.ParquetFile(path)
        for j in range(pf.num_row_groups):
            local = pf.read_row_group(j, columns=["source_id"])["source_id"].to_numpy()
            take = np.flatnonzero(np.isin(local, ids))
            if len(take):
                found.append(pf.read_row_group(j).take(take))
    xp = pa.concat_tables(found)
    if len(np.unique(xp["source_id"].to_numpy())) != len(xp):
        raise ValueError("duplicate DR4 spectra")
    print("spectra", len(xp), flush=True)
    astrometry = astrometry.append_column(
        "row", pa.array(np.flatnonzero(chosen))
    ).append_column("distance", pa.array(arcsec[chosen, 0]))
    out.mkdir(parents=True, exist_ok=False)
    results = {}
    for name, table in (("xp.parquet", xp), ("sky.parquet", astrometry)):
        pq.write_table(table, out / name, compression="zstd")
        results[name] = digest(out / name)
    info = dict(
        selector_sha256=digest(Path(__file__)),
        request_sha256=digest(request),
        files=results,
        bytes_by_partition=sizes,
        targets=len(targets),
        astrometric_matches=len(ids),
        xp_rows=len(xp),
        pyarrow=pa.__version__,
        numpy=np.__version__,
        world_sha256=sha256(np.array(spec["world"], dtype="<f8").tobytes()).hexdigest(),
    )
    (out / "selection.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("/arc/projects/hats/gaia"))
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
