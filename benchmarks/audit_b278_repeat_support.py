"""Count live sky support across one WIRCam frame and two VIRCAM pawprints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torchfits

from benchmarks.audit_b278_anchor_support import (
    cutout_origin,
    image_extension,
    inside_mask,
    native_wcs,
    provenance,
)
from benchmarks.bench_psf_wircam_bulge import read_chip
from torchsky_harness.subject import sha256


def verified_frame(image, confidence, receipt):
    recorded = receipt["vircam"]
    if (
        sha256(image) != recorded["science_cutout_sha256"]
        or sha256(confidence) != recorded["confidence_cutout_sha256"]
    ):
        raise ValueError("VIRCAM files differ from their native anchor audit")
    counts, _ = image_extension(image)
    weights, _ = image_extension(confidence)
    return native_wcs(image, 1), np.isfinite(counts) & np.isfinite(weights) & (
        weights > 0
    )


def frame_from_original_confidence(image, confidence, parent_bundle, first):
    """Join a science cutout to its original weight map by detector index."""
    counts, science_chip = image_extension(image)
    detector = science_chip["EXTNAME"]
    if detector != first["detector"]:
        raise ValueError("expected the same VIRCAM detector in both pawprints")
    science_primary = torchfits.read_header(str(image), 0)
    confidence_primary = torchfits.read_header(str(confidence), 0)
    if confidence_primary.get("PRODCATG") != "ANCILLARY.WEIGHTMAP":
        raise ValueError("expected an original VIRCAM weight map")
    for path, hdu in ((image, 0), (confidence, 0), (confidence, detector)):
        if not torchfits.verify_checksums(str(path), hdu)["ok"]:
            raise ValueError(f"{path.name}: invalid FITS checksum for HDU {hdu}")
    science_parent = next(
        frame
        for frame in parent_bundle["frames"]
        if frame["primary"]["ARCFILE"] == science_primary["ARCFILE"]
    )
    raw_ids = provenance(science_parent)
    if not raw_ids or raw_ids != provenance({"primary": confidence_primary}):
        raise ValueError("science and confidence have different raw exposures")
    if not set(first["raw_parents"]).isdisjoint(raw_ids):
        raise ValueError("VIRCAM pawprints reuse a raw exposure")
    parent_chip = next(
        chip["header"]
        for chip in science_parent["detectors"]
        if chip["detector_id"] == detector
    )
    _, weight_shape = torchfits.read_shape(str(confidence), hdu=detector)
    if tuple(weight_shape) != (parent_chip["NAXIS2"], parent_chip["NAXIS1"]):
        raise ValueError("science and confidence parent detector shapes differ")
    origin = cutout_origin(science_chip, parent_chip, counts.shape)
    x0, y0 = map(int, origin)
    ny, nx = counts.shape
    weights = torchfits.read_subset(
        str(confidence), detector, x0, y0, x0 + nx, y0 + ny
    ).numpy()
    if weights.shape != counts.shape:
        raise ValueError("native confidence subset differs in size from science cutout")
    live = np.isfinite(counts) & np.isfinite(weights) & (weights > 0)
    return (native_wcs(image, 1), live), {
        "detector": detector,
        "science_parent": science_primary["ARCFILE"],
        "confidence_parent": confidence_primary["ARCFILE"],
        "raw_parents": raw_ids,
        "native_crop_origin_xy_zero_based": origin.tolist(),
        "native_crop_shape_yx": list(counts.shape),
        "science_cutout_sha256": sha256(image),
        "original_confidence_sha256": sha256(confidence),
    }


def count_overlap(source, reference, other):
    w_source, mask_source = source
    w_ref, mask_ref = reference
    w_other, mask_other = other
    y, x = np.nonzero(mask_source)
    ref_count = other_count = both = 0
    for start in range(0, len(x), 150_000):
        sl = slice(start, start + 150_000)
        sky = w_source.pixel_to_world(x[sl], y[sl])
        in_ref = inside_mask(w_ref, mask_ref, sky)
        in_other = inside_mask(w_other, mask_other, sky)
        ref_count += int(in_ref.sum())
        other_count += int(in_other.sum())
        both += int((in_ref & in_other).sum())
    return {
        "live_source_pixels": len(x),
        "on_live_wircam": ref_count,
        "on_live_other_pawprint": other_count,
        "on_live_wircam_and_other_pawprint": both,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "wircam",
        "first-science",
        "first-confidence",
        "first-receipt",
        "second-science",
        "second-confidence",
        "second-science-parent-bundle",
        "json-out",
    ):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    r1 = json.loads(args.first_receipt.read_text())
    wircam_hash = sha256(args.wircam)
    if wircam_hash != r1["reference"]["sha256"]:
        raise ValueError("WIRCam frame differs from the native anchor audit")
    hdu = r1["reference"]["hdu"]
    _, mask = read_chip(args.wircam, hdu)
    reference = native_wcs(args.wircam, hdu), mask
    first = verified_frame(args.first_science, args.first_confidence, r1)
    second, second_receipt = frame_from_original_confidence(
        args.second_science,
        args.second_confidence,
        json.loads(args.second_science_parent_bundle.read_text()),
        r1["vircam"],
    )
    results = {
        "scope": "pixel-center intersections in each calibrated detector WCS; two distinct pawprints from the September 2015 development template",
        "source_sha256": sha256(Path(__file__)),
        "described_from_first": count_overlap(first, reference, second),
        "described_from_second": count_overlap(second, reference, first),
        "inputs": {
            "first_receipt_sha256": sha256(args.first_receipt),
            "second_science_parent_bundle_sha256": sha256(
                args.second_science_parent_bundle
            ),
            "second": second_receipt,
            "wircam_sha256": wircam_hash,
        },
    }
    with args.json_out.open("x") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
