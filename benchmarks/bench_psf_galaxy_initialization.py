"""Ablate empirical initialization and logit scaling on frozen galaxy inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torchfits

from benchmarks.bench_psf_galaxies import (
    GRID,
    SKY,
    StarStamps,
    _galaxy_fit,
    _neural,
    _photocentres,
    _psf_diagnostics,
    _render,
    _write,
)
from benchmarks.score_psf_science import score_files
from torchsky_harness.subject import identify_subject, sha256


def _baseline(directory, seed, oversampling):
    record = json.loads((directory / "block.json").read_text())["record"]
    if record["seed"] != seed or any(
        sha256(directory / name) != record["input_sha256"][name]
        for name in ("stars.fits", "galaxies.fits", "anchors.txt")
    ):
        raise ValueError("the replay requires the frozen exposures and anchors")
    with torchfits.open(str(directory / "stars.ldac")) as hdus:
        rows = hdus["LDAC_OBJECTS"].read(mmap=False)
    xy = (
        np.column_stack((rows["X_IMAGE"], rows["Y_IMAGE"]))[
            np.asarray(rows["FLAGS"]) == 0
        ].astype(float)
        - 1
    )
    pixels = np.rint(xy).astype(int)[:, None, None, :] + GRID
    stars = np.asarray(torchfits.read(str(directory / "stars.fits")))
    stamps = (stars[pixels[..., 1], pixels[..., 0]] - SKY).astype(float)
    for array, key in ((xy, "star_centres_sha256"), (stamps, "star_pixels_sha256")):
        if hashlib.sha256(array.tobytes()).hexdigest() != record[key]:
            raise ValueError("training data differ from reference calibration")
    anchors = np.loadtxt(directory / "anchors.txt", dtype=int)
    predictions, fit = _neural(
        StarStamps(xy, pixels, stamps),
        anchors,
        refine=True,
        conditioned=False,
        oversampling=oversampling,
        fixed_sky=True,
    )
    shift, metrics = _psf_diagnostics(predictions, _render(anchors))
    image = np.asarray(torchfits.read(str(directory / "galaxies.fits")))
    xy = anchors[:, None, None, :] + GRID
    rows = [
        _galaxy_fit(stamp, model)
        for stamp, model in zip(image[xy[..., 1], xy[..., 0]], predictions, strict=True)
    ]
    return _photocentres(rows, shift), dict(**fit, **metrics)


def run(work, out):
    setup = json.loads((work / "setup.json").read_text())
    subject = identify_subject()
    if subject["package_content_sha256"] != setup["torchsky"]["package_content_sha256"]:
        raise ValueError("installed torchsky changed since the original fit")
    reference = json.loads((out / "reference.json").read_text())
    archived = json.loads((out / "provenance.json").read_text())
    if setup != archived["setup"]:
        raise ValueError("wrong experiment for this scorecard")
    measurements = {}
    runs = {}
    for seed, block in zip(setup["seeds"], archived["blocks"], strict=True):
        directory = work / str(seed)
        original = json.loads((directory / "block.json").read_text())["record"]
        if any(original[key] != block[key] for key in original):
            raise ValueError("block differs from the scored calibration")
        rows, metrics = _baseline(directory, seed, setup["oversampling"])
        runs[str(seed)] = metrics
        measurements.update({f"{seed}_{i:03}": row for i, row in enumerate(rows)})
    tool = "gaussian_initialization"
    destination = out / f"{tool}.json"
    _write(
        destination,
        dict(
            reference,
            rows=measurements,
            tool=tool,
            source=subject["import_path"],
            version=subject["version"],
        ),
    )
    report = score_files(
        out / "reference.json", out / "torchsky.json", destination, tool
    )
    _write(
        out / "initialization.json",
        dict(
            compared="fixed Gaussian initialization and ordinary logits vs empirical reference and scaled logit updates",
            script_sha256=sha256(Path(__file__)),
            baseline=runs,
            scores=report,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.work, args.out)
