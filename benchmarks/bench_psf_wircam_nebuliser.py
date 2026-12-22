"""Measure CASU Nebuliser on the matched WIRCam background experiment."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torchfits
from torchsky_harness.subject import sha256

from benchmarks import bench_psf_wircam_bulge as w

# Widths in native pixels. The mesh comparators use 64-pixel cells.
MEDIAN, LINEAR = 65, 33


def nebuliser(image, live, executable):
    """Return the additive background from the actual CASU command."""
    if (
        image.ndim != 2
        or min(image.shape) < MEDIAN
        or image.shape != live.shape
        or live.dtype != np.bool_
        or not live.any()
        or not np.isfinite(image[live]).all()
    ):
        raise ValueError(
            "expected a 2D image with live finite pixels and a boolean mask"
        )
    pixels = np.where(live, image, 0).astype(np.float32)
    with TemporaryDirectory() as tmp:
        cwd = Path(tmp)
        torchfits.write(str(cwd / "input.fits"), torch.from_numpy(pixels))
        torchfits.write(
            str(cwd / "confidence.fits"), torch.from_numpy(live.astype(np.int16) * 100)
        )
        subprocess.run(
            [
                executable,
                "input.fits",
                "confidence.fits",
                "output.fits",
                str(MEDIAN),
                str(LINEAR),
                "--takeout_sky",
                "--backmap=background.fits",
            ],
            cwd=cwd,
            check=True,
        )
        header = torchfits.read_header(str(cwd / "output.fits"), hdu=0)
        if not header.get("NEBULSED"):
            raise ValueError("missing CASU processing marker")
        output = torchfits.read(str(cwd / "output.fits")).float().numpy()
        sky = torchfits.read(str(cwd / "background.fits")).float().numpy().copy()
        if (
            sky.shape != image.shape
            or output.shape != image.shape
            or not np.isfinite(sky).all()
            or not np.array_equal(output[live], (pixels - sky)[live])
        ):
            raise ValueError("CASU output does not match input minus the requested sky")
    return sky


def measure(pairs, chip, executable):
    """Use the same frozen registration, masks, probes and cells as the mesh comparison."""
    products = defaultdict(list)
    reference = None
    for obs, path, reduced in pairs:
        image, live = w.read_chip(path, chip)
        power = w.spectrum(image, live)
        if reference is None:
            reference = power
        offset = w.shift(reference, power)
        products["offset"].append(offset)
        signals = w.injection(offset)
        added = image + (signals["diffuse"] + signals["stars"])
        sky = nebuliser(image, live, executable)
        augmented = nebuliser(added, live, executable)
        # Keep even sentinel predictions on live input in the scored sample.
        products["sentinels"].append(
            [int(((b == -999) & live).sum()) for b in (sky, augmented)]
        )
        if obs in w.IDS[: w.TRAIN]:
            products["casu_donor"].append(w.summarize(image - sky, live, offset))
            products["casu_perturbed"].append(
                w.summarize(added - augmented, live, offset)
            )
        else:
            _, good = w.read_chip(reduced, chip)
            common = live & good
            products["live_pixels"].append(int(common.sum()))
            products["unsubtracted"].append(w.summarize(image, common, offset))
            products["casu"].append(w.summarize(image - sky, common, offset))
            for kind, pair in w.moments(
                augmented - sky, signals, common, offset
            ).items():
                products["casu_" + kind].append(pair)
                products[kind].append(w.signal_weights(signals[kind], common, offset))
        print(f"CASU detector {chip}, exposure {obs}", flush=True)
    return {k: np.stack(v) for k, v in products.items()}


def evaluate(products):
    """Separate the native filter from an equal-data repeat correction."""
    w.validate_offsets(products["offset"])
    earlier = w.peer_template(products["casu_donor"])
    change = w.peer_template(products["casu_perturbed"]) - earlier
    control = products["unsubtracted"]
    native = products["casu"]
    if not np.array_equal(np.isfinite(control), np.isfinite(native)):
        raise ValueError("inconsistent support for CASU and input control")
    differences = {
        key: w.differences(value)
        for key, value in {
            "unsubtracted": control,
            "casu": native,
            "casu_repeat": native - earlier,
        }.items()
    }
    transfer = {"casu": {}, "casu_repeat": {}}
    for kind in ("diffuse", "stars"):
        pair = products["casu_" + kind].sum(axis=0)
        for branch in transfer.values():
            branch["single_" + kind] = pair
        transfer["casu"][kind] = pair
        transfer["casu_repeat"][kind] = pair + [(change * products[kind]).sum(), 0.0]
    return differences, transfer


def score_window(sequences, start, reference):
    errors = defaultdict(list)
    terms = defaultdict(lambda: defaultdict(list))
    result = {}
    for detector, sequence in zip(w.DETECTORS, sequences, strict=True):
        data = w.window({k: v for k, v in sequence.items() if k != "sentinels"}, start)
        diff, measures = evaluate(data)
        row = w.summarize_scores(diff, measures)
        ref = reference["detectors"][detector]
        if (
            data["offset"].tolist() != ref["dy_dx_pixels"]
            or data["live_pixels"].tolist() != ref["live_pixels_s_p"]
            or row["paired_cells"] != ref["paired_cells"]
            or row["methods"]["unsubtracted"] != ref["methods"]["unsubtracted"]
        ):
            raise ValueError(f"unmatched WIRCam control on {detector}")
        result[detector] = row
        for name, values in diff.items():
            errors[name].append(values)
        for name, values in measures.items():
            for key, pair in values.items():
                terms[name][key].append(pair)
    pooled = w.summarize_scores(
        {k: np.concatenate(v) for k, v in errors.items()},
        {
            m: {k: np.sum(v, axis=0) for k, v in measures.items()}
            for m, measures in terms.items()
        },
    )
    return {
        "evaluation_exposures": reference["evaluation_exposures"],
        "pooled": pooled,
        "detectors": result,
    }


REFERENCE = (
    Path(__file__).with_name("scorecards") / "20261213_psf_wircam_bulge" / "scores.json"
)


def score(sequences, binary, source_archive=None):
    reference = json.loads(REFERENCE.read_text())
    if (
        reference["manifest_sha256"] != sha256(w.MANIFEST)
        or reference["benchmark_sha256"] != sha256(Path(w.__file__))
        or reference["calibration_exposures"] != list(w.IDS[: w.TRAIN])
        or reference["development"]["evaluation_exposures"]
        + reference["later"]["evaluation_exposures"]
        != list(w.IDS[w.TRAIN :])
    ):
        raise ValueError("WIRCam parent evidence changed")
    return {
        "comparator": "CASU Nebuliser",
        "binary": str(binary),
        "binary_sha256": sha256(binary),
        "source_archive_sha256": None
        if source_archive is None
        else sha256(source_archive),
        "args": [MEDIAN, LINEAR, "--takeout_sky", "--backmap=background.fits"],
        "reference_sha256": sha256(REFERENCE),
        "measurement_sha256": sha256(Path(__file__)),
        "manifest_sha256": reference["manifest_sha256"],
        "calibration_exposures": list(w.IDS[: w.TRAIN]),
        "live_minus999_counts_per_frame_original_injected": {
            d: s["sentinels"].tolist()
            for d, s in zip(w.DETECTORS, sequences, strict=True)
        },
        "development": score_window(sequences, 0, reference["development"]),
        "later": score_window(sequences, w.N_TEST, reference["later"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--nebuliser", default="nebuliser")
    parser.add_argument("--source-archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    binary = shutil.which(args.nebuliser)
    if not binary:
        parser.error("missing required CASU nebuliser binary")
    path = Path(binary).resolve()
    pairs = w.verified_pairs(args.root)
    sequences = [measure(pairs, i, str(path)) for i in range(1, len(w.DETECTORS) + 1)]
    result = score(sequences, path, args.source_archive)
    payload = json.dumps(result, allow_nan=False, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload + "\n")


if __name__ == "__main__":
    main()
