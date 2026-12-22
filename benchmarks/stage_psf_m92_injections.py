"""Freeze paired injected and control M92 CAL planes for both fitters."""

from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from importlib.metadata import version
import json
from pathlib import Path
import shutil

from astropy.wcs import WCS
import numpy as np
import torchfits

from benchmarks.stage_psf_m92_native import MANIFEST
from torchsky_harness.subject import sha256

REFERENCE_SHA256 = "dd052a1133672cbaab4e245733850e44338186b8a4dfa7af67516f8c4b1dcfb1"
REFERENCE_URL = (
    "https://stsci.app.box.com/v/jwst-simulated-psf-library/file/1025332264870"
)
SEED = 846917
NRCBLONG_GAIN = 1.80


def pixel_response(model, oversampling, x, y, center):
    """Integrate the shifted piecewise-constant reference image over native pixels."""
    fy, fx = model.shape

    def overlap(detector, midpoint, count):
        left = (np.arange(count) - count / 2) / oversampling + midpoint
        right = left + 1 / oversampling
        low = np.maximum(detector[:, None] - 0.5, left)
        high = np.minimum(detector[:, None] + 0.5, right)
        return np.maximum(high - low, 0) * oversampling

    return overlap(y, center[1], fy) @ model @ overlap(x, center[0], fx).T


def _reference(path: Path):
    if sha256(path) != REFERENCE_SHA256:
        raise ValueError("expected the pinned STScI F277W simulation")
    header = torchfits.read_header(path, "OVERDIST")
    data = torchfits.read(path, hdu="OVERDIST").numpy().astype(np.float64)
    sampling = int(header["OVERSAMP"])
    if (
        header["FILTER"] != "F277W"
        or sampling != 4
        or not np.isfinite(data).all()
        or data.min() < 0
    ):
        raise ValueError("unexpected STScI PSF header or invalid intensity")
    return (
        data / data.sum(),
        sampling,
        {
            "url": REFERENCE_URL,
            "sha256": REFERENCE_SHA256,
            "asset": "PSF_NIRCam_in_flight_opd_filter_F277W.fits",
            "hdu": "OVERDIST",
            "version": header["VERSION"],
            "opd": header["OPD_FILE"],
            "pixel_scale_arcsec": float(header["PIXELSCL"]),
            "oversampling": sampling,
        },
    )


def _placements(patches, mappings):
    """Geometry-only deterministic pair positions and a mask on selected primaries."""
    rows = []
    rng = np.random.default_rng(SEED)
    for patch in patches:
        index = patch["patch_index"]
        anchor = np.array(patch["regions_by_dither"][0]["native_center_xy_zero_based"])
        phase = rng.uniform(-0.35, 0.35, size=2)
        separation = (1.20, 1.80, 3.20)[index % 3]
        contrast = (0.08, 0.18, 0.35)[(index // 3 + index % 3) % 3]
        direction = np.array(((-1.0) ** (index // 2), 0))
        if index % 2:
            direction = direction[::-1]
        boundary = index % 4 in (1, 2)
        start = anchor + phase + (5.1 if boundary else 1.0) * direction
        faint = start + separation * direction
        radius = (0, 1.5, 0, 2.5)[index % 4]
        primary_flux = (20.0, 35.0, 60.0)[(index + index // 3) % 3]
        for component, xy, flux, mask in (
            ("primary", start, primary_flux, radius),
            ("companion", faint, primary_flux * contrast, 0),
        ):
            sky = mappings[0].all_pix2world([xy], 0)
            native = [
                wcs.all_world2pix(sky, 0, tolerance=1e-8)[0].tolist()
                for wcs in mappings
            ]
            rows.append(
                {
                    "source_id": f"m92-{index:02d}-{component}",
                    "patch_index": index,
                    "component": component,
                    "separation_pixel": separation,
                    "contrast": contrast,
                    "boundary_case": boundary,
                    "primary_core_mask_radius_pixel": radius,
                    "component_core_mask_radius_pixel": mask,
                    "native_xy_zero_based_by_dither": native,
                    "ra_dec_deg": sky[0].tolist(),
                    "total_flux_ujy": flux,
                    "aperture10_flux_ujy_by_dither": [],
                }
            )
    return rows


def _subset(path, extension, bounds):
    return torchfits.read_subset(path, extension, *bounds).numpy().copy()


def _native_npz(image, old, destination):
    bounds = old["native_pixels"]["bounds_xyxy_zero_based_half_open"]
    x0, y0, x1, y1 = bounds
    original = Path(old["cutout"]["path"])
    with np.load(original, allow_pickle=False) as packaged:
        inbox = packaged["in_box"]
    planes = {
        ext: _subset(image, ext, (x0, y0, x1, y1))
        for ext in ("SCI", "ERR", "DQ", "AREA")
    }
    valid = (
        inbox
        & (planes["DQ"] == 0)
        & np.isfinite(planes["SCI"])
        & np.isfinite(planes["ERR"])
        & (planes["ERR"] > 0)
    )
    np.savez_compressed(destination, **planes, in_box=inbox, valid=valid)


def _add_to_planes(signal, science, error, variance, dq, mask, scale, e_per_mjysr, rng):
    if not np.isfinite(e_per_mjysr) or e_per_mjysr <= 0:
        raise ValueError("exposure time and photometric conversion must be positive")
    good = (
        np.isfinite(science)
        & np.isfinite(error)
        & (error > 0)
        & np.isfinite(scale)
        & (scale > 0)
    )
    expected_electrons = np.divide(
        signal * e_per_mjysr, scale, out=np.zeros_like(signal), where=good
    )
    perturbed = science.copy()
    perturbed[good] += rng.poisson(expected_electrons[good]) / e_per_mjysr
    variance_added = expected_electrons / e_per_mjysr**2
    injected_err = error.copy()
    injected_err[good] = np.sqrt(
        np.square(error[good].astype(np.float64)) + variance_added[good]
    )
    injected_var = variance.copy()
    injected_var[good] += variance_added[good]
    control = science.copy()
    control[mask] = np.nan
    perturbed[mask] = np.nan
    updated_dq = dq.copy()
    updated_dq[mask] = updated_dq[mask] | 1
    return (control, error, variance, updated_dq), (
        perturbed,
        injected_err,
        injected_var,
        updated_dq,
    )


def _inject_exposure(image, out, row, truth, index, model, sampling):
    bounds = row["native_pixels"]["bounds_xyxy_zero_based_half_open"]
    x0, y0, x1, y1 = bounds
    # Include the actual support of the shifted PSFs, clipped only by the detector.
    centers = np.array(
        [source["native_xy_zero_based_by_dither"][index] for source in truth]
    )
    height, width = row["native_pixels"]["detector_shape_yx"]
    pad_y, pad_x = (np.array(model.shape) / (2 * sampling) + 1).astype(int)
    low = np.floor(centers.min(0)).astype(int) - [pad_x, pad_y]
    high = np.ceil(centers.max(0)).astype(int) + [pad_x, pad_y] + 1
    x0, y0 = np.maximum(np.minimum([x0, y0], low), [0, 0])
    x1, y1 = np.minimum(np.maximum([x1, y1], high), [width, height])
    x, y = np.arange(x0, x1), np.arange(y0, y1)
    box = (int(x0), int(y0), int(x1), int(y1))
    scale = (
        _subset(image, "AREA", box).astype(np.float64)
        * row["calibration"]["pixel_area_sr"]
        * 1e12
    )
    signal = np.zeros((len(y), len(x)))
    masked = np.zeros_like(signal, dtype=bool)
    for source, center in zip(truth, centers, strict=True):
        fraction = pixel_response(model, sampling, x, y, center)
        nx, ny = np.floor(center + 0.5)
        aperture = (y[:, None] - ny) ** 2 + (x - nx) ** 2 <= 100
        truth_flux = source["total_flux_ujy"]
        source["aperture10_flux_ujy_by_dither"].append(
            float(truth_flux * fraction[aperture].sum())
        )
        signal += truth_flux * fraction
        radius = source["component_core_mask_radius_pixel"]
        if radius:
            masked |= (y[:, None] - center[1]) ** 2 + (x - center[0]) ** 2 <= radius**2
    planes = {
        ext: _subset(image, ext, box) for ext in ("SCI", "ERR", "VAR_POISSON", "DQ")
    }
    exp = float(torchfits.read_header(image)["EFFEXPTM"])
    e_per_mjysr = (
        NRCBLONG_GAIN * exp / row["calibration"]["photom_mjysr_per_dn_per_second"]
    )
    versions = _add_to_planes(
        signal,
        planes["SCI"],
        planes["ERR"],
        planes["VAR_POISSON"],
        planes["DQ"],
        masked,
        scale,
        e_per_mjysr,
        np.random.default_rng(SEED + index),
    )
    for mode, arrays in zip(("control", "injected"), versions, strict=True):
        view = out / mode
        path = view / "images" / image.name
        shutil.copyfile(image, path)
        for ext, plane in zip(("SCI", "ERR", "VAR_POISSON", "DQ"), arrays, strict=True):
            torchfits.write_subset(path, plane, (int(y0), int(x0)), ext)
        staged = view / Path(row["cutout"]["path"]).name
        _native_npz(path, row, staged)


def stage(input_dir, ingestion, geometry, reference, out, patch_ids):
    source = json.loads(ingestion.read_bytes())
    frozen = json.loads(geometry.read_bytes())
    measurement = json.loads(MANIFEST.read_bytes())
    if source["manifest_sha256"] != sha256(MANIFEST) or frozen[
        "ingestion_sha256"
    ] != sha256(ingestion):
        raise ValueError("injection requires the frozen M92 geometry and observations")
    selected = [p for p in frozen["patches"] if p["patch_index"] in patch_ids]
    if len(selected) != len(patch_ids) or not selected:
        raise ValueError("select distinct frozen M92 patches")
    table, sampling, ref_info = _reference(reference)
    mappings = [
        WCS(r["native_pixels"]["native_wcs_header"], fix=False).celestial
        for r in source["records"]
    ]
    truth = _placements(selected, mappings)
    for mode in ("control", "injected"):
        (out / mode / "images").mkdir(parents=True, exist_ok=False)
    reports = {mode: deepcopy(source) for mode in ("control", "injected")}
    for i, (row, pinned) in enumerate(
        zip(source["records"], measurement["nominal_dithers"], strict=True)
    ):
        name = pinned["archive_uri"].rsplit("/", 1)[-1]
        image = input_dir / name
        if image.stat().st_size != pinned["bytes"] or sha256(image) != pinned["sha256"]:
            raise ValueError(f"M92 CAL identity differs for {name}")
        path = Path(row["cutout"]["path"])
        original = ingestion.parent / path.name
        if sha256(original) != row["cutout"]["sha256"]:
            raise ValueError(f"M92 cutout identity differs for {name}")
        row["cutout"]["path"] = str(original)
        _inject_exposure(image, out, row, truth, i, table, sampling)
        for mode, report in reports.items():
            dst = out / mode
            file = dst / path.name
            cal = dst / "images" / name
            rec = report["records"][i]
            rec["cutout"] = {
                "path": file.name,
                "sha256": sha256(file),
                "bytes": file.stat().st_size,
            }
            rec["benchmark_cal"] = {"path": f"images/{cal.name}", "sha256": sha256(cal)}
    for mode, report in reports.items():
        (out / mode / "ingestion.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "forced").mkdir()
    with (out / "forced" / "targets.csv").open(
        "x", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(("source_id", "x", "y"))
        for star in truth:
            writer.writerow(
                (star["source_id"], *star["native_xy_zero_based_by_dither"][0])
            )
    (out / "truth.json").write_text(
        json.dumps(
            {
                "scope": "Matched real M92 CAL backgrounds with a shared artificial mask in the control and injected variants.",
                "reference": ref_info,
                "seed": SEED,
                "geometry_sha256": sha256(geometry),
                "noise": "Independent Poisson electrons using FITS EFFEXPTM, PHOTMJSR, and nominal 1.80 e-/DN gain. Add variances to original ERR and VAR_POISSON; no ramp-level effects.",
                "torchfits_version": version("torchfits"),
                "sources": truth,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--ingestion", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--patch", action="append", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    stage(
        args.input_dir,
        args.ingestion,
        args.geometry,
        args.reference,
        args.out,
        args.patch if args.patch is not None else list(range(12)),
    )


if __name__ == "__main__":
    main()
