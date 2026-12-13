"""Prepare both full DECaPS-East r visits for paired repeat photometry.

Keep calibrated cutouts and pixel predictions in scratch to allow multiple
estimators to be compared without repeating source detection or PSF fits.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from benchmarks import bench_psf_decam_multiband as pilot
from torchsky_harness.subject import identify_subject, sha256

VISITS = (975928, 1179801)
ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "campaigns/continuous_sky/protocol/in/psf_decam_full_plane_pilot.json"
PEERS = ("psfex", "piff")


def _version(binary):
    run = subprocess.run([binary, "-v"], capture_output=True, text=True, check=True)
    return (run.stdout + run.stderr).strip()


def provenance():
    import galsim
    import piff
    import torchfits

    subject = identify_subject()
    files = [Path(__file__), Path(pilot.__file__)]
    files += [
        files[0].with_name(name)
        for name in (
            "stage_psf_decam_mosaic.py",
            "_psfex.py",
            "bench_psf_matched_shapes.py",
            "bench_piff_reserved_stars.py",
            "_psf_decam_model.py",
        )
    ]
    return dict(
        manifest_sha256=sha256(MANIFEST),
        subject=subject,
        scripts={f.name: sha256(f) for f in files},
        piff=piff.__version__,
        galsim=galsim.__version__,
        torchfits=torchfits.__version__,
        torch=pilot.torch.__version__,
        numpy=np.__version__,
        psfex=_version("psfex"),
        extractor=_version("source-extractor"),
    )


def _job(args):
    data, checked, ccd, output = args
    start = perf_counter()
    target = output / f"{ccd:02}.npz"
    report = target.with_suffix(".json")
    result = dict(exposure=checked["exposure_id"], ccd=ccd, failures={}, seconds={})
    try:
        with TemporaryDirectory(dir=output) as temp:
            directory = Path(temp)
            image, weight, wcs = pilot._read_chip(data, checked, ccd)
            catalog, stars, info = pilot._stars(
                directory, image, weight, wcs, shutil.which("source-extractor")
            )
            del image, weight
            held = stars["held"]
            result.update(**info, training=int((~held).sum()), held=int(held.sum()))
            result["seconds"]["extract"] = perf_counter() - start
            predictions = {}
            for name in PEERS:
                tick = perf_counter()
                try:
                    if name == "psfex":
                        kernels, info = pilot._psfex(
                            catalog, stars, directory, shutil.which("psfex")
                        )
                        result["accepted_psfex"] = info["accepted_rows"]
                    else:
                        kernels = pilot._piff(stars)
                    # Confirm every reserved row supports the common estimator.
                    pilot._measure(stars, kernels)
                    predictions[name] = kernels
                except Exception as exc:
                    result["failures"][name] = f"{type(exc).__name__}: {str(exc)[:260]}"
                result["seconds"][name] = perf_counter() - tick
            tmp = directory / target.name
            np.savez(tmp, **stars, **predictions)
            result["sha256"] = sha256(tmp)
            tmp.replace(target)
    except Exception as exc:
        result["failures"]["extraction"] = f"{type(exc).__name__}: {str(exc)[:260]}"
    pilot._write_summary(report, result)
    print(
        "CCD",
        result["exposure"],
        ccd,
        result.get("training"),
        result.get("held"),
        result.get("accepted_psfex"),
        result["failures"],
        round(perf_counter() - start, 2),
        flush=True,
    )
    return not result["failures"]


def prepare(work, visit, workers):
    if visit not in VISITS or workers < 1:
        raise ValueError("require a frozen r-band visit and positive worker count")
    config = json.loads(MANIFEST.read_text())
    (row,) = [v for v in config["visits"] if v["exposure_id"] == visit]
    if row["filter"].split()[0] != "r":
        raise ValueError("unexpected band")
    data = work / "input"
    data.mkdir(parents=True, exist_ok=True)
    checked = pilot.stage_visit(row, data, set(pilot.CHIPS))
    output = work / str(visit)
    setup = provenance()
    output.mkdir(exist_ok=True)
    header = output / "setup.json"
    if header.exists() and json.loads(header.read_text()) != setup:
        raise ValueError("materialized CCDs belong to a different experiment")
    pilot._write_summary(header, setup)
    tasks = []
    for ccd in pilot.CHIPS:
        target = output / f"{ccd:02}.npz"
        report = target.with_suffix(".json")
        if report.exists():
            saved = json.loads(report.read_text())
            if not saved["failures"] and saved["sha256"] == sha256(target):
                continue
        tasks.append((data, checked, ccd, output))
    # Use fresh processes for CPU-native BLAS, GalSim, Piff and torch.
    if tasks:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            successful = list(pool.map(_job, tasks))
        if not all(successful):
            raise RuntimeError("incomplete visit, see per-CCD failure reports")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--visit", required=True, type=int, choices=VISITS)
    parser.add_argument("--workers", type=int, default=2)
    options = parser.parse_args()
    prepare(options.work.resolve(), options.visit, options.workers)
