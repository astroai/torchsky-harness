"""Measure native dither, covariance and local information on one B278 development patch."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torchfits
from astropy.coordinates import SkyCoord
from scipy.ndimage import distance_transform_edt

from benchmarks._b278_native_covariance import estimate_background
from benchmarks._b278_patch_information import audit_information
from benchmarks.audit_b278_anchor_support import (
    image_extension,
    inside_mask,
    native_wcs,
    offset_peak,
    offsets,
    provisional_peaks,
    reciprocal_pairs,
)
from benchmarks.audit_b278_repeat_support import (
    frame_from_original_confidence,
    verified_frame,
)
from benchmarks.bench_psf_wircam_bulge import read_chip
from torchsky_harness.subject import sha256


@dataclass
class Frame:
    name: str
    camera: str
    wcs: object
    image: np.ndarray
    live: np.ndarray
    mjd: float
    path: Path
    correction: np.ndarray
    peaks: np.ndarray


def load_frames(protocol):
    paths = {k: Path(v) for k, v in protocol["paths"].items()}
    r1 = json.loads(paths["first_receipt"].read_text())
    repeat = json.loads(paths["repeat_receipt"].read_text())
    hashes = {
        "first_receipt": repeat["inputs"]["first_receipt_sha256"],
        "parent": repeat["inputs"]["second_science_parent_bundle_sha256"],
        "w1": r1["reference"]["sha256"],
        "v1": r1["vircam"]["science_cutout_sha256"],
        "v2": repeat["inputs"]["second"]["science_cutout_sha256"],
        "v1_confidence": r1["vircam"]["confidence_cutout_sha256"],
        "v2_confidence": repeat["inputs"]["second"]["original_confidence_sha256"],
        "w2": protocol["wircam_repeat_sha256"],
    }
    identities = {key: sha256(path) for key, path in paths.items()}
    if any(h != identities[key] for key, h in hashes.items()):
        raise ValueError("development input differs from the frozen B278 provenance")
    frames = []
    hdu_w = r1["reference"]["hdu"]
    for name in ("w1", "w2", "v1", "v2"):
        path = paths[name]
        hdu = hdu_w if name.startswith("w") else 1
        if name.startswith("w"):
            hdr = torchfits.read_header(str(path), hdu)
            if hdr["EXTNAME"] != r1["reference"]["detector"]:
                raise ValueError("unexpected WIRCam detector")
            image, live = read_chip(path, hdu)
            wcs = native_wcs(path, hdu)
        elif name == "v1":
            wcs, live = verified_frame(path, paths["v1_confidence"], r1)
            image, _ = image_extension(path)
        else:
            (wcs, live), matched = frame_from_original_confidence(
                path,
                paths["v2_confidence"],
                json.loads(paths["parent"].read_text()),
                r1["vircam"],
            )
            if matched != repeat["inputs"]["second"]:
                raise ValueError(
                    "second VIRCAM native crop differs from repeat receipt"
                )
            image, _ = image_extension(path)
        mjd = float(torchfits.read_header(str(path), 0)["MJD-OBS"])
        frames.append(
            Frame(
                name,
                name[0],
                wcs,
                image,
                live,
                mjd,
                path,
                np.zeros(2),
                provisional_peaks(image, live),
            )
        )
    return frames, identities


def sky_in_frame(frame, coordinates, tangent):
    """Tangent-plane arcsec to pixel coordinates with the measured guide offset."""
    shifted = coordinates + frame.correction
    sky = SkyCoord(
        shifted[:, 0] / 3600, shifted[:, 1] / 3600, unit="deg", frame=tangent
    ).icrs
    return np.column_stack(frame.wcs.world_to_pixel(sky))


def tangent_positions(frame, xy, tangent):
    return offsets(frame.wcs.pixel_to_world(*xy.T), tangent) - frame.correction


def guide_alignment(reference, target, tangent, blank_radius, match_radius):
    """Use exterior peaks for provisional registration, with spatial audit folds."""
    ref_pos = tangent_positions(reference, reference.peaks, tangent)
    tar_pos = offsets(target.wcs.pixel_to_world(*target.peaks.T), tangent)
    search = 15.0
    ref_xy = sky_in_frame(target, ref_pos, tangent)
    nx, ny = target.live.shape[::-1]
    # A fixed inset leaves room for the search/registration and detector edge.
    mid = np.array([nx, ny]) / 2
    ref_ok = (np.abs(ref_xy - mid) < mid - 48).all(1)
    ref_pos = ref_pos[ref_ok & (np.max(abs(ref_pos), axis=1) > blank_radius + search)]
    tar_pos = tar_pos[np.max(abs(tar_pos), axis=1) > blank_radius + search]
    tiles = np.floor(ref_pos / 60).astype(int)
    parity = tiles.sum(1) % 2
    reports, shifts = [], []
    for fold in (0, 1):
        train = ref_pos[parity != fold]
        held = ref_pos[parity == fold]
        shift, _ = offset_peak(train, tar_pos, search=search)
        training_pairs = reciprocal_pairs(train, tar_pos - shift, match_radius)
        if len(training_pairs) < 12:
            raise ValueError(f"{target.name}: too few exterior astrometric guides")
        shift = np.median(
            tar_pos[training_pairs[:, 1]] - train[training_pairs[:, 0]], axis=0
        )
        pairs = reciprocal_pairs(held, tar_pos - shift, match_radius)
        if len(pairs) < 12:
            raise ValueError(f"{target.name}: too few exterior audit matches")
        delta = tar_pos[pairs[:, 1]] - held[pairs[:, 0]] - shift
        shifts.append(shift)
        reports.append(
            {
                "train_reciprocal": len(training_pairs),
                "audit_reciprocal": len(pairs),
                "audit_offset_p90_arcsec": float(
                    np.quantile(np.linalg.norm(delta, axis=1), 0.9)
                ),
                "fit_offset_arcsec": shift.tolist(),
                "shifted_audit_controls": [
                    len(reciprocal_pairs(held, tar_pos - shift + control, match_radius))
                    for control in ((8, 0), (-8, 0), (0, 8), (0, -8))
                ],
            }
        )
    target.correction = np.mean(shifts, axis=0)
    return {"offset_arcsec": target.correction.tolist(), "folds": reports}


def wrap_phase(value):
    return (value + 0.5) % 1 - 0.5


def phase_summary(delta):
    delta = wrap_phase(delta)
    resultant = np.exp(2j * np.pi * delta).mean(axis=0)
    center = np.angle(resultant) / (2 * np.pi)
    return {
        "samples": len(delta),
        "circular_center_xy_pixel": center.tolist(),
        "resultant_length_xy": abs(resultant).tolist(),
        "circular_p90_deviation_xy_pixel": np.quantile(
            abs(wrap_phase(delta - center)), 0.90, axis=0
        ).tolist(),
    }


def phase_modes(xy):
    """First phase harmonic information after a constant shift is profiled."""
    angle = 2 * np.pi * wrap_phase(xy)
    result = []
    for s, c in zip(np.sin(angle).T, np.cos(angle).T, strict=True):
        design = np.column_stack((s, c))
        singular = np.linalg.svd(design - design.mean(0), compute_uv=False)
        result.append((singular / np.sqrt(len(xy))).tolist())
    return result


def phase_diagnostics(a, b, tangent, half_side, match_radius):
    """Measure same-camera relative phase at detector centers and tentative stars."""
    x0 = sky_in_frame(a, np.zeros((1, 2)), tangent)[0]
    offsets_xy = np.arange(-80, 81, 4)
    ax, ay = np.meshgrid(offsets_xy, offsets_xy)
    a_xy = np.rint(x0) + np.column_stack((ax.ravel(), ay.ravel()))
    a_sky = tangent_positions(a, a_xy, tangent)
    b_xy = sky_in_frame(b, a_sky, tangent)
    on_patch = np.max(abs(a_sky), axis=1) <= half_side
    for frame, xy in ((a, a_xy), (b, b_xy)):
        on_patch &= inside_mask(frame.wcs, frame.live, frame.wcs.pixel_to_world(*xy.T))
    if not on_patch.any():
        raise ValueError(f"{a.name}/{b.name}: no live phase samples")
    a_centers = a_xy[on_patch]
    b_centers = b_xy[on_patch]
    delta = b_centers - a_centers
    native_jac, *_ = np.linalg.lstsq(
        np.column_stack((np.ones(len(a_centers)), a_centers - a_centers.mean(0))),
        b_centers,
        rcond=None,
    )
    pa = tangent_positions(a, a.peaks, tangent)
    pb = tangent_positions(b, b.peaks, tangent)
    a_select, b_select = [np.max(abs(p), axis=1) < half_side for p in (pa, pb)]
    pairs = reciprocal_pairs(pa[a_select], pb[b_select], match_radius)
    measured_a = a.peaks[a_select][pairs[:, 0]]
    measured_b = b.peaks[b_select][pairs[:, 1]]
    prediction_on_b = sky_in_frame(
        b, tangent_positions(a, measured_a, tangent), tangent
    )
    detector_resid = measured_b - prediction_on_b
    return {
        "reference_native_centers": phase_summary(delta),
        "target_xy_jacobian_wrt_source_xy": native_jac[1:].T.tolist(),
        "matched_source_phase_delta": phase_summary(measured_b - measured_a)
        if len(pairs)
        else None,
        "within_exposure_phase_singular_values_xy": {
            a.name: phase_modes(measured_a) if len(pairs) else None,
            b.name: phase_modes(measured_b) if len(pairs) else None,
        },
        "matched_source_target_prediction_residual_pixel_p90": (
            float(np.quantile(np.linalg.norm(detector_resid, axis=1), 0.9))
            if len(pairs)
            else None
        ),
    }


def crop_background(frame, frames, tangent, protocol):
    half_side = protocol["patch_half_side_arcsec"]
    extent = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]) * half_side
    ext = sky_in_frame(frame, extent, tangent)
    lo = np.maximum(0, np.floor(ext.min(axis=0)).astype(int) - 2)
    hi = np.minimum(frame.image.shape[::-1], np.ceil(ext.max(axis=0)).astype(int) + 3)
    x, y = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]))
    xy = np.column_stack((x.ravel(), y.ravel()))
    position = tangent_positions(frame, xy, tangent)
    live = np.max(abs(position), axis=1) <= half_side
    for peer in frames:
        p = sky_in_frame(peer, position, tangent)
        live &= inside_mask(peer.wcs, peer.live, peer.wcs.pixel_to_world(*p.T))
    live = live.reshape(x.shape)
    image = frame.image[lo[1] : hi[1], lo[0] : hi[0]]
    # Mask the union of the detected peaks from all cameras in the common sky.
    peak_mask = np.zeros_like(live)
    for peer in frames:
        projected = sky_in_frame(
            frame, tangent_positions(peer, peer.peaks, tangent), tangent
        )
        index = np.floor(projected + 0.5).astype(int) - lo
        kept = ((index >= 0) & (index < hi - lo)).all(axis=1)
        peak_mask[tuple(index[kept, ::-1].T)] = True
    distance = distance_transform_edt(~peak_mask)
    backgrounds = {}
    for radius in protocol["source_mask_native_radii"]:
        blank = live & (distance > radius)
        report, residual = estimate_background(image, live, blank, protocol["max_lag"])
        backgrounds[str(radius)] = report
    fixed = frames[0]
    # Compact likelihood window is a sky subset of the larger covariance window.
    fit = live.ravel() & (
        np.max(abs(position), axis=1) <= protocol["rank_half_side_arcsec"]
    )
    return {
        "frame": frame.name,
        "camera": frame.camera,
        "mjd": frame.mjd,
        "native_crop_origin_xy": lo.tolist(),
        "native_crop_shape_yx": list(x.shape),
        "candidate_common_pixels": int(
            (np.max(abs(position), axis=1) <= half_side).sum()
        ),
        "common_live_pixels": int(live.sum()),
        "rank_live_pixels": int(fit.sum()),
        "backgrounds_by_native_mask_radius": backgrounds,
        "native_xy": xy[fit],
        "sky_coordinates": position[fit],
        "blank_positions": position[blank.ravel()],
        "blank_residual": np.where(blank, residual, np.nan),
        "map_to_detector": lambda coordinates: sky_in_frame(
            frame, coordinates, tangent
        ),
        "epoch_offset_years": (frame.mjd - fixed.mjd) / 365.25,
    }


def sky_coincident_background(source, target):
    """Correlation of native blank samples at nearest sky coordinates, with controls."""
    pos = source["blank_positions"]
    values = source["blank_residual"]
    r1 = values[np.isfinite(values)]
    residual = target["blank_residual"]
    result = []
    for delta in ((0, 0), (6, 0), (-6, 0), (0, 6), (0, -6)):
        target_xy = target["map_to_detector"](pos + delta)
        index = np.floor(target_xy + 0.5).astype(int) - target["native_crop_origin_xy"]
        inside = ((index >= 0) & (index < np.asarray(residual.shape[::-1]))).all(1)
        v = np.full(len(pos), np.nan)
        v[inside] = residual[tuple(index[inside, ::-1].T)]
        good = np.isfinite(v)
        count = int(good.sum())
        a, b = r1[good], v[good]
        correlation = None
        if count >= 3 and a.std() > 0 and b.std() > 0:
            correlation = float(np.corrcoef(a, b)[0, 1])
        result.append(
            {"offset_east_north_arcsec": delta, "pairs": count, "pearson": correlation}
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    protocol = json.loads(args.protocol.read_text())
    frames, identities = load_frames(protocol)
    w1, w2, v1, v2 = frames
    origin = v2.wcs.pixel_to_world(*((np.array(v2.image.shape[::-1]) - 1) / 2))
    tangent = origin.skyoffset_frame()
    guides = {
        frame.name: guide_alignment(
            w1,
            frame,
            tangent,
            protocol["patch_half_side_arcsec"],
            protocol["guide_match_radius_arcsec"],
        )
        for frame in frames[1:]
    }
    guides["v2_from_w1_control"] = guides["v2"]
    guides["v2"] = guide_alignment(
        v1,
        v2,
        tangent,
        protocol["patch_half_side_arcsec"],
        protocol["same_camera_vircam_guide_match_radius_arcsec"],
    )
    phase = {
        f"{a.name}_{b.name}": phase_diagnostics(
            a,
            b,
            tangent,
            protocol["patch_half_side_arcsec"],
            protocol["phase_match_radius_arcsec"],
        )
        for a, b in ((w1, w2), (v1, v2))
    }
    patches = [crop_background(frame, frames, tangent, protocol) for frame in frames]
    cross_background = {
        f"{patches[i]['frame']}_{patches[j]['frame']}": sky_coincident_background(
            patches[i], patches[j]
        )
        for i, j in ((0, 1), (2, 3), (0, 2))
    }
    information = audit_information(patches, protocol)
    for patch in patches:
        for key in (
            "native_xy",
            "sky_coordinates",
            "blank_positions",
            "blank_residual",
            "map_to_detector",
        ):
            del patch[key]
    results = {
        "scope": "previously inspected 2015 development observations; no science fit",
        "origin_icrs_deg": [origin.icrs.ra.deg, origin.icrs.dec.deg],
        "guides": guides,
        "phase": phase,
        "sky_coincident_background": cross_background,
        "patches": patches,
        "information": information,
        "elapsed_seconds": perf_counter() - started,
        "input_sha256": identities,
        "protocol_sha256": sha256(args.protocol),
        "source_sha256": sha256(Path(__file__)),
    }
    with args.json_out.open("x") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
