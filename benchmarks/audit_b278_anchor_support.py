"""Audit usable contributor pixels and provisional anchors on one B278 chip pair."""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import torchfits
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS, FITSFixedWarning
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
from scipy.spatial import cKDTree

from benchmarks.bench_psf_wircam_bulge import read_chip
from benchmarks.stage_eso_footprint_headers import WCS_PREFIXES
from torchsky_harness.subject import sha256


def native_wcs(path, hdu):
    cards = torchfits.read_header(str(path), hdu)
    header = {
        key: value for key, value in cards.items() if key.startswith(WCS_PREFIXES)
    }
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="RADECSYS=.*", category=FITSFixedWarning
        )
        return WCS(header, fix=False).celestial


def image_extension(path):
    if torchfits.read_num_hdus(str(path)) != 2:
        raise ValueError(f"{path.name}: expected one science-detector cutout")
    header = torchfits.read_header(str(path), 1)
    if not torchfits.verify_checksums(str(path), 1)["ok"]:
        raise ValueError(f"{path.name}: bad cutout FITS checksum")
    return torchfits.read(str(path), hdu=1).float().numpy(), header


def inside_mask(wcs, keep, sky):
    x, y = wcs.world_to_pixel(sky)
    good = np.isfinite(x) & np.isfinite(y)
    xmax, ymax = keep.shape[1] - 0.5, keep.shape[0] - 0.5
    good &= (x >= -0.5) & (x < xmax) & (y >= -0.5) & (y < ymax)
    index = np.flatnonzero(good)
    good[index] &= keep[
        np.floor(y[index] + 0.5).astype(int), np.floor(x[index] + 0.5).astype(int)
    ]
    return good


def provisional_peaks(image, keep, threshold=7.0):
    if keep.sum() < 100:
        raise ValueError("insufficient usable native pixels")
    fill = np.where(keep, image, np.median(image[keep]))
    highpass = gaussian_filter(fill, 1.0) - gaussian_filter(fill, 5.0)
    sample = highpass[keep]
    location = np.median(sample)
    sigma = 1.4826 * np.median(np.abs(sample - location))
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("invalid high-pass scale")
    interior = minimum_filter(keep, size=7, mode="constant", cval=False)
    y, x = np.nonzero(
        interior
        & (highpass == maximum_filter(highpass, 5))
        & (highpass > location + threshold * sigma)
    )
    axis = np.arange(-2, 3)
    dy, dx = np.meshgrid(axis, axis, indexing="ij")
    mass = np.maximum(
        highpass[y[:, None, None] + dy, x[:, None, None] + dx] - location, 0
    )
    total = mass.sum((1, 2))
    col = x + (mass * dx).sum((1, 2)) / total
    row = y + (mass * dy).sum((1, 2)) / total
    return np.column_stack((col, row))


def reciprocal_pairs(reference, target, radius):
    """Match nearby peaks only when both neighbor lookups agree."""
    if not len(reference) or not len(target):
        return np.empty((0, 2), dtype=int)
    distance, storage = cKDTree(target).query(reference)
    partner = cKDTree(reference).query(target)[1]
    indices = np.arange(len(reference))
    good = (distance <= radius) & (partner[storage] == indices)
    return np.column_stack((indices[good], storage[good]))


def offsets(sky, frame):
    local = sky.transform_to(frame)
    return np.column_stack((local.lon.arcsec, local.lat.arcsec))


def offset_peak(ref, target, search=15.0, bin_width=0.4):
    neighbors = cKDTree(target).query_ball_point(ref, search)
    pairs = np.concatenate(
        [
            target[np.asarray(indices, dtype=int)] - ref[i]
            for i, indices in enumerate(neighbors)
        ]
    )
    if len(pairs) == 0:
        raise ValueError("no coordinate pairs in the coarse offset search")
    edges = np.arange(-search, search + bin_width, bin_width)
    hist, _, _ = np.histogram2d(*pairs.T, bins=[edges, edges])
    smooth = gaussian_filter(hist, 1.0)
    peak = np.array(np.unravel_index(smooth.argmax(), smooth.shape))
    center = edges[peak] + bin_width / 2
    region = np.linalg.norm(pairs - center, axis=1) <= 2 * bin_width
    if not np.any(region):
        raise ValueError("empty local offset peak")
    return np.median(pairs[region], axis=0), float(smooth.max())


def describe_pairs(ref, target, radius):
    search, tile_side, guard = 15.0, 120.0, 17.0
    tiles = np.floor(ref / tile_side).astype(int)
    inside = ref % tile_side
    interior = ((inside > guard) & (inside < tile_side - guard)).all(axis=1)
    parity = tiles.sum(axis=1) % 2
    control_offsets = ((10, 0), (-10, 0), (0, 10), (0, -10))
    diagnostics = []
    matched = []
    for k in (0, 1):
        fit = ref[interior & (parity != k)]
        held = ref[interior & (parity == k)]
        if min(len(fit), len(held)) < 5:
            raise ValueError("poor spatial support after splitting provisional anchors")
        translation, peak = offset_peak(fit, target, search=search)
        if np.linalg.norm(translation) + radius >= guard:
            raise ValueError(
                "coarse translation exceeds the predeclared tile safety margin"
            )
        aligned = target - translation
        pairs = reciprocal_pairs(held, aligned, radius)
        if len(pairs) < 5:
            raise ValueError("insufficient shifted reciprocal anchors on an audit fold")
        p = held[pairs[:, 0]]
        d_shift = np.linalg.norm(aligned[pairs[:, 1]] - p, axis=1)
        matched.append(p)
        diagnostics.append(
            {
                "held_input_peaks": len(held),
                "fit_input_peaks": len(fit),
                "fitted_target_minus_reference_arcsec": translation.tolist(),
                "smoothed_offset_peak_pairs_per_bin": peak,
                "header_only_reciprocal_pairs": len(
                    reciprocal_pairs(held, target, radius)
                ),
                "translated_reciprocal_pairs": len(pairs),
                "translated_offset_p90_arcsec_conditional_on_match": float(
                    np.quantile(d_shift, 0.9)
                ),
                "translated_shifted_control_counts": [
                    len(reciprocal_pairs(held, aligned + s, radius))
                    for s in control_offsets
                ],
            }
        )
    p = np.concatenate(matched)
    xy = p - p.mean(0)
    width = np.linalg.norm(np.ptp(xy, axis=0))
    return {
        "radius_arcsec": radius,
        "coarse_search_radius_arcsec": search,
        "tile_side_arcsec": tile_side,
        "tile_guard_arcsec": guard,
        "header_only_reciprocal_pairs_full_patch": len(
            reciprocal_pairs(ref, target, radius)
        ),
        "header_only_shifted_control_counts_full_patch": [
            len(reciprocal_pairs(ref, target + s, radius)) for s in control_offsets
        ],
        "translated_reciprocal_pairs_across_held_tiles": len(p),
        "tiles_with_matches": len(np.unique(np.floor(p / tile_side), axis=0)),
        "matched_span_arcsec": np.ptp(p, axis=0).tolist(),
        "affine_design_singular_values": np.linalg.svd(
            np.column_stack((np.ones(len(p)), xy / width)), compute_uv=False
        ).tolist(),
        "checkerboard_translation_test": diagnostics,
    }


def cutout_origin(cutout, parent, shape):
    """Recover the native pixel translation SODA applied to this parent."""
    for key in (
        "CRVAL1",
        "CRVAL2",
        "CTYPE1",
        "CTYPE2",
        "CD1_1",
        "CD1_2",
        "CD2_1",
        "CD2_2",
    ):
        if cutout.get(key) != parent.get(key):
            raise ValueError(f"source and cutout WCS disagree on {key}")
    offset = np.array([parent[k] - cutout[k] for k in ("CRPIX1", "CRPIX2")])
    origin = np.rint(offset).astype(int)
    dimensions = np.array([parent["NAXIS1"], parent["NAXIS2"]])
    if not np.allclose(origin, offset, rtol=0, atol=1e-5) or np.any(origin < 0):
        raise ValueError("expected an integer crop of the original detector")
    if np.any(origin + np.array(shape[::-1]) > dimensions):
        raise ValueError("cutout extends past the original detector")
    return origin


def provenance(frame):
    return sorted(
        v
        for k, v in frame["primary"].items()
        if k.startswith("PROV") and k[4:].isdigit()
    )


def audit(reference, science, confidence, reference_hdu, parents):
    image_r, mask_r = read_chip(reference, reference_hdu)
    image_s, h_s = image_extension(science)
    conf, h_c = image_extension(confidence)
    if image_s.shape != conf.shape or h_s.get("EXTNAME") != h_c.get("EXTNAME"):
        raise ValueError(
            "VIRCAM confidence cutout does not match the science rectangle and detector"
        )
    detector = h_s["EXTNAME"]
    primary_s = torchfits.read_header(str(science), 0)["ARCFILE"]
    primary_c = torchfits.read_header(str(confidence), 0)["ARCFILE"]
    frame_s, frame_c = (parents[key] for key in (primary_s, primary_c))
    parent_s, parent_c = (
        next(
            chip["header"]
            for chip in frame["detectors"]
            if chip["detector_id"] == detector
        )
        for frame in (frame_s, frame_c)
    )
    raw_ids = provenance(frame_s)
    if not raw_ids or raw_ids != provenance(frame_c):
        raise ValueError("science and confidence have different raw exposures")
    origin = cutout_origin(h_s, parent_s, image_s.shape)
    if not np.array_equal(origin, cutout_origin(h_c, parent_c, conf.shape)):
        raise ValueError(
            "science and confidence start at different parent detector pixels"
        )
    mask_s = np.isfinite(image_s) & np.isfinite(conf) & (conf > 0)
    w_r, w_s = native_wcs(reference, reference_hdu), native_wcs(science, 1)
    y, x = np.nonzero(mask_s)
    matched_pixels = 0
    for offset in range(0, len(x), 200_000):
        sample = slice(offset, offset + 200_000)
        matched_pixels += int(
            inside_mask(w_r, mask_r, w_s.pixel_to_world(x[sample], y[sample])).sum()
        )
    peak_r, peak_s = (
        provisional_peaks(image_r, mask_r),
        provisional_peaks(image_s, mask_s),
    )
    sky_r = w_r.pixel_to_world(*peak_r.T)
    sky_s = w_s.pixel_to_world(*peak_s.T)
    sky_r = sky_r[inside_mask(w_s, mask_s, sky_r)]
    sky_s = sky_s[inside_mask(w_r, mask_r, sky_s)]
    frame = SkyCoord(271.42, -30.67, unit="deg", frame="icrs").skyoffset_frame()
    match = describe_pairs(offsets(sky_r, frame), offsets(sky_s, frame), radius=1.2)
    return {
        "support_scope": "SODA cutout and one inspected WIRCam exposure, provisional matches with no proper-motion standards",
        "reference": {
            "filename": reference.name,
            "hdu": reference_hdu,
            "sha256": sha256(reference),
            "detector": torchfits.read_header(str(reference), reference_hdu)["EXTNAME"],
        },
        "vircam": {
            "detector": h_s["EXTNAME"],
            "shape_yx": list(image_s.shape),
            "science_parent": primary_s,
            "confidence_parent": primary_c,
            "raw_parents": raw_ids,
            "same_cutout_origin_xy_zero_based_in_both_parents": origin.tolist(),
            "science_cutout_sha256": sha256(science),
            "confidence_cutout_sha256": sha256(confidence),
            "science_cutout_bytes": science.stat().st_size,
            "confidence_cutout_bytes": confidence.stat().st_size,
            "valid_confidence_range": [
                float(conf[mask_s].min()),
                float(conf[mask_s].max()),
            ],
            "positive_confidence_finite_pixels": int(mask_s.sum()),
            "also_on_live_wircam_pixels": matched_pixels,
        },
        "provisional_peaks_on_live_overlap": {
            "wircam": len(sky_r),
            "vircam": len(sky_s),
        },
        "position_diagnostic": match,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wircam", type=Path, required=True)
    parser.add_argument("--wircam-hdu", type=int, default=3)
    parser.add_argument("--vircam-cutout", type=Path, required=True)
    parser.add_argument("--confidence-cutout", type=Path, required=True)
    parser.add_argument("--parent-bundle", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    parents = {
        frame["primary"]["ARCFILE"]: frame
        for bundle in args.parent_bundle
        for frame in json.loads(bundle.read_text())["frames"]
    }
    result = audit(
        args.wircam,
        args.vircam_cutout,
        args.confidence_cutout,
        args.wircam_hdu,
        parents,
    )
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
