"""Matched calibrators, held stars and repeat photometry over all DECaPS-East CCDs.

The five-mosaic pilot is an in-visit calibration test. Its 2023 stars are
not part of a blind season-transfer score. One sky split is shared across
detectors, bands and seasons. No external catalogue or stellar flux truth.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
import warnings

import numpy as np
from scipy.spatial import cKDTree
import torch
import torchfits

from benchmarks._psfex import fit_psfex, render_psfex
from benchmarks.bench_piff_reserved_stars import StarStamps
from benchmarks.bench_psf_matched_shapes import _fit_piff
from benchmarks.stage_psf_decam_mosaic import stage_visit
from torchsky_harness.subject import identify_subject, sha256


CHIPS = tuple(i for i in range(1, 63) if i != 61)
VISITS = {975918: "g", 975921: "i", 975928: "r", 1179801: "r", 1179803: "z"}
SIZE = 21
R = SIZE // 2
OUTER = 23
ARMS = ("psfex", "piff", "torchsky_mesh", "torchsky_plane", "torchsky_plane_blocks")


def _grid(radius):
    axis = np.arange(-radius, radius + 1)
    return np.stack(np.meshgrid(axis, axis), axis=-1)


GRID = _grid(R)


def _sky_split(world):
    # A fixed sky partition at this pointing. Leave a one-arcsecond
    # guard on each side against centroid errors across epochs.
    arcsec = (world - np.array([270.89, -29.53])) * [
        3600 * np.cos(np.deg2rad(29.53)),
        3600,
    ]
    cell = np.floor(arcsec / 40).astype(np.int64)
    phase = arcsec - cell * 40
    interior = ((phase > 1) & (phase < 39)).all(-1)
    held = (cell[:, 0] + 2 * cell[:, 1]) % 3 == 0
    return held, interior


def _detect(directory, image, weight, extractor):
    torchfits.write(str(directory / "science.fits"), torch.from_numpy(image))
    torchfits.write(str(directory / "weight.fits"), torch.from_numpy(weight))
    (directory / "stars.param").write_text(
        "NUMBER\nX_IMAGE\nY_IMAGE\nFLUX_RADIUS\nSNR_WIN\nFLUX_APER(1)\nFLUXERR_APER(1)\n"
        f"ELONGATION\nFLAGS\nVIGNET({SIZE},{SIZE})\n"
    )
    catalog = directory / "stars.ldac"
    command = [
        extractor,
        "science.fits",
        "-CATALOG_NAME",
        "stars.ldac",
        "-CATALOG_TYPE",
        "FITS_LDAC",
        "-PARAMETERS_NAME",
        "stars.param",
        "-WEIGHT_TYPE",
        "MAP_WEIGHT",
        "-WEIGHT_IMAGE",
        "weight.fits",
        "-FILTER",
        "N",
        "-DETECT_THRESH",
        "5",
        "-ANALYSIS_THRESH",
        "5",
        "-PHOT_APERTURES",
        "18",
        "-MASK_TYPE",
        "NONE",
        "-SATUR_LEVEL",
        "1e20",
        "-BACK_SIZE",
        "64",
        "-CHECKIMAGE_TYPE",
        "SEGMENTATION",
        "-CHECKIMAGE_NAME",
        "segments.fits",
        "-VERBOSE_TYPE",
        "QUIET",
    ]
    run = subprocess.run(command, cwd=directory, capture_output=True, text=True)
    if run.returncode:
        raise RuntimeError(f"Source Extractor failed: {run.stderr[-240:]}")
    with torchfits.open(str(catalog)) as hdus:
        stars = {
            name: np.asarray(value)
            for name, value in hdus["LDAC_OBJECTS"].read(mmap=False).items()
        }
    return catalog, stars, np.asarray(torchfits.read(str(directory / "segments.fits")))


def _selection(stars, wcs, weight):
    xy = np.column_stack((stars["X_IMAGE"], stars["Y_IMAGE"])).astype(float) - 1
    world = wcs.all_pix2world(xy, 0)
    if not np.isfinite(world).all():
        raise ValueError("nonfinite sky coordinates")
    held, interior = _sky_split(world)
    height, width = weight.shape
    anchors = np.rint(xy).astype(int)
    # Bright calibration candidates on unflagged pixels. Exclude footprints
    # sharing any pixels, including across the train/evaluation boundary.
    snr = stars["SNR_WIN"].reshape(-1)
    radius = stars["FLUX_RADIUS"].reshape(-1)
    keep = (
        interior
        & (stars["FLAGS"] == 0)
        & (snr > 40)
        & (stars["ELONGATION"] < 1.45)
        & (radius > 0)
    )
    keep &= ((anchors >= OUTER) & (anchors < np.array([width, height]) - OUTER)).all(-1)
    keep &= np.isfinite(stars["VIGNET"]).all(-1) & (stars["VIGNET"].min(-1) > -1e10)
    if not keep.any():
        raise ValueError(f"no usable star candidates out of {len(keep)}")
    # Estimate the stellar locus from training candidates only.
    locus = radius[keep & ~held]
    if len(locus) < 6:
        raise ValueError(
            "insufficient training candidates to estimate the stellar locus"
        )
    median = np.median(locus)
    keep &= (radius > 0.7 * median) & (radius < 1.35 * median)
    occupied = set()
    selected = []
    counts = np.zeros((2, 4), dtype=int)
    quadrants = (xy[:, 0] >= width / 2).astype(int) + 2 * (xy[:, 1] >= height / 2)
    for i in np.argsort(-snr, kind="stable"):
        region = int(held[i]), quadrants[i]
        if not keep[i] or counts[region] >= (10 if held[i] else 24):
            continue
        x, y = anchors[i]
        if not (weight[y - R : y + R + 1, x - R : x + R + 1] > 0).all():
            continue
        if any(abs(x - a) < SIZE and abs(y - b) < SIZE for a, b in occupied):
            continue
        occupied.add((x, y))
        counts[region] += 1
        selected.append(i)
    index = np.array(sorted(selected), dtype=int)
    return index, xy[index], world[index], held[index]


def _stars(directory, image, weight, wcs, extractor):
    from torchsky.map.operators.background import fit_local_background_planes

    catalog, stars, seg = _detect(directory, image, weight, extractor)
    index, xy, world, held = _selection(stars, wcs, weight)
    if not len(index):
        raise ValueError("empty clean sample")
    grid = _grid(OUTER)
    wide = np.rint(xy).astype(int)[:, None, None, :] + grid
    col, row = wide[..., 0], wide[..., 1]
    w = weight[row, col]
    sky_mask = (seg[row, col] == 0) & (np.max(np.abs(grid), -1) > R)
    sky = fit_local_background_planes(
        torch.from_numpy(image[row, col]),
        torch.from_numpy(sky_mask),
        inverse_variance=torch.from_numpy(w),
        min_support=32,
    )
    raw = image[row, col][:, OUTER - R : OUTER + R + 1, OUTER - R : OUTER + R + 1]
    wt = w[:, OUTER - R : OUTER + R + 1, OUTER - R : OUTER + R + 1]
    plane = sky.coeffs.numpy()[:, 0, None, None] + np.einsum(
        "bij,kj->kbi", GRID, sky.coeffs.numpy()[:, 1:]
    )
    mesh = stars["VIGNET"][index].reshape(-1, SIZE, SIZE).astype(float)
    local = raw - plane
    valid = sky.valid.numpy() & (mesh.sum((1, 2)) > 0) & (local.sum((1, 2)) > 0)
    if (valid & ~held).sum() < 6 or not (valid & held).any():
        raise ValueError(
            f"insufficient support, candidates={len(index)}, train={(valid & ~held).sum()}, reserved={(valid & held).sum()}"
        )
    stars_used = dict(
        xy=xy,
        world=world,
        held=held,
        mesh=mesh,
        plane=local,
        weight=wt,
        sky_covariance=sky.covariance.numpy(),
        number=stars["NUMBER"][index],
    )
    return (
        catalog,
        {k: v[valid] for k, v in stars_used.items()},
        dict(
            detections=len(stars["NUMBER"]),
            candidates=len(index),
            rejected_sky_or_flux=int((~valid).sum()),
            median_sky_pixels=float(np.median(sky.support_count.numpy()[valid])),
            median_formal_center_sky_sigma=float(
                np.median(np.sqrt(stars_used["sky_covariance"][valid, 0, 0]))
            ),
        ),
    )


def _read_chip(directory, visit, ccd):
    from astropy.wcs import WCS, FITSFixedWarning

    products = visit["products"]

    def read(name):
        product = products[name]
        chip = product["ccd"][ccd]
        h, w = chip["shape_yx"]
        path = str(directory / product["file"])
        return (
            np.asarray(torchfits.read_subset(path, chip["hdu"], 0, 0, w, h)),
            path,
            chip["hdu"],
        )

    pixels, path, index = read("image")
    dq, _, _ = read("dqmask")
    valid = (dq == 0) & np.isfinite(pixels)
    del dq
    weight, _, _ = read("wtmap")
    valid &= np.isfinite(weight) & (weight > 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        wcs = WCS(dict(torchfits.read_header(path, hdu=index))).celestial
    if wcs.pixel_n_dim != 2:
        raise ValueError("missing celestial WCS")
    return (
        np.where(valid, pixels, 0).astype("f4"),
        np.where(valid, weight, 0).astype("f4"),
        wcs,
    )


def _psfex(catalog, stars, directory, executable):
    held = stars["held"]
    model, record = fit_psfex(
        catalog,
        stars["number"][~held],
        directory / "fit",
        executable=executable,
        sampling=1.0,
        recenter=True,
    )
    xy = stars["xy"][held]
    return render_psfex(model, xy, np.rint(xy).astype(int) - R, SIZE), record


def _piff(stars):
    import piff
    import galsim

    def subset(which, training):
        xy = stars["xy"][which]
        coords = np.rint(xy).astype(int)[:, None, None, :] + GRID
        images = stars["mesh"][which] if training else np.zeros((len(xy), SIZE, SIZE))
        return StarStamps(xy, coords, images)

    held = stars["held"]
    return _fit_piff(
        subset(~held, True),
        subset(held, False),
        "pixelgrid",
        piff,
        galsim,
        pitch=1.0,
        knots=17,
        order=2,
        trust_pos=False,
    )


def _rms(values):
    values = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(np.square(values))))


def _measure(stars, kernels):
    """One weighted flux fit for all PSFs. The reference is a finite aperture."""
    held = stars["held"]
    profile = np.asarray(kernels, dtype=float)
    counts = stars["plane"][held]
    precision = stars["weight"][held].astype(float)
    if (
        profile.shape != counts.shape
        or not np.isfinite(profile).all()
        or (profile.sum((1, 2)) <= 0).any()
    ):
        raise ValueError("invalid or incomplete held ePSFs")

    def total(array):
        return array.sum((1, 2))

    profile = profile / total(profile)[:, None, None]
    # Joint GLS over the flux and a correction to the independent outer
    # sky plane. Its three correlated coefficients have a Gaussian prior.
    basis = np.concatenate((np.ones((*GRID.shape[:2], 1)), GRID), axis=-1)
    design = np.concatenate(
        (profile[..., None], np.broadcast_to(basis, (*profile.shape, 3))), axis=-1
    )
    normal = np.einsum("nhwi,nhwj,nhw->nij", design, design, precision)
    rhs = np.einsum("nhwi,nhw->ni", design, precision * counts)
    free_amplitude = np.linalg.solve(normal[:, :2, :2], rhs[:, :2, None])[:, 0, 0]
    normal[:, 1:, 1:] += np.linalg.inv(stars["sky_covariance"][held].astype(float))
    solution = np.linalg.solve(normal, rhs[..., None])[..., 0]
    amplitude = solution[:, 0]
    if (amplitude <= 0).any() or not np.isfinite(amplitude).all():
        raise ValueError("unusable held flux")
    residual = counts - np.einsum("nhwi,ni->nhw", design, solution)
    reference = total(counts)
    return amplitude, dict(
        aperture_fractional_rms=_rms(amplitude / reference - 1),
        aperture_median_fractional_bias=float(np.median(amplitude / reference - 1)),
        free_sky_aperture_fractional_rms=_rms(free_amplitude / reference - 1),
        relative_pixel_rms=_rms(
            np.sqrt(total(precision * residual**2) / total(precision * counts**2))
        ),
        median_absolute_aperture_error=float(np.median(abs(amplitude / reference - 1))),
    )


def _coordinates(world):
    lon, lat = np.deg2rad(world).T
    return np.column_stack(
        (np.cos(lon) * np.cos(lat), np.sin(lon) * np.cos(lat), np.sin(lat))
    )


def _check_split(groups):
    sky = np.vstack([rows["world"] for rows in groups.values()])
    held = np.concatenate([rows["held"] for rows in groups.values()])
    vectors = _coordinates(sky)
    distance = cKDTree(vectors[~held]).query(vectors[held])[0].min()
    if distance < 2 * np.sin(np.deg2rad(1 / 3600) / 2):
        raise ValueError("cross-visit train/held sky collision")
    return float(np.rad2deg(2 * np.arcsin(distance / 2)) * 3600)


def _repeat(groups, fluxes):
    """Mutual nearest on the sky within 0.5 arcsec, across all CCD boundaries."""
    selected = [k for k in groups if k in fluxes and all(a in fluxes[k] for a in ARMS)]

    def take(visit):
        keys = [k for k in selected if k[0] == visit]
        if not keys:
            return None
        world = np.vstack([groups[k]["world"][groups[k]["held"]] for k in keys])
        return _coordinates(world), {
            a: np.concatenate([fluxes[k][a] for k in keys]) for a in ARMS
        }

    first, second = take(975928), take(1179801)
    if first is None or second is None:
        return dict(pairs=0, reason="missing complete r visit")
    distance, idx = cKDTree(second[0]).query(first[0])
    reverse = cKDTree(first[0]).query(second[0])[1]
    keep = (reverse[idx] == np.arange(len(idx))) & (
        distance <= 2 * np.sin(np.deg2rad(0.5 / 3600) / 2)
    )
    if keep.sum() < 2:
        return dict(pairs=int(keep.sum()), reason="too few matched sources")
    scores = {}
    for arm in ARMS:
        delta = -2.5 * np.log10(second[1][arm][idx[keep]] / first[1][arm][keep])
        zero = float(np.median(delta))
        scores[arm] = dict(
            median_offset_mag=zero,
            rms_mag=_rms(delta - zero),
            median_abs_mag=float(np.median(np.abs(delta - zero))),
        )
    return dict(pairs=int(keep.sum()), methods=scores)


def _aggregate(records, visits=VISITS, chips=CHIPS):
    expected = {(visit, chip) for visit in visits for chip in chips}
    if not set(records) <= expected:
        raise ValueError("unexpected visit or CCD")
    common = {
        k for k, r in records.items() if all(a in r.get("metrics", {}) for a in ARMS)
    }

    def summarize(keys):
        shared = sorted(keys & common)
        arms = {}
        for arm in ARMS:
            rows = [records[k]["metrics"][arm] for k in shared]
            if rows:
                arms[arm] = {
                    name: (
                        _rms([r[name] for r in rows])
                        if name.endswith("rms")
                        else float(np.median([r[name] for r in rows]))
                    )
                    for name in rows[0]
                }
                worst = max(
                    shared,
                    key=lambda k: records[k]["metrics"][arm]["aperture_fractional_rms"],
                )
                arms[arm]["worst_aperture_rms"] = records[worst]["metrics"][arm][
                    "aperture_fractional_rms"
                ]
                arms[arm]["worst_visit_ccd"] = worst
        return dict(
            expected=len(keys),
            paired=len(shared),
            held=sum(records[k]["held"] for k in shared),
            methods=arms,
        )

    return dict(
        complete=expected == common,
        overall=summarize(expected),
        missing=sorted(expected - common),
        by_band={
            band: summarize({k for k in expected if visits[k[0]] == band})
            for band in sorted(set(visits.values()))
        },
        by_exposure={v: summarize({k for k in expected if k[0] == v}) for v in visits},
    )


def _chip(data, checked, ccd, temp, extractor, psfex):
    start = perf_counter()
    image, weight, wcs = _read_chip(data, checked, ccd)
    catalog, stars, stats = _stars(temp, image, weight, wcs, extractor)
    del image, weight
    held = stars["held"]
    record = dict(
        **stats,
        training=int((~held).sum()),
        held=int(held.sum()),
        metrics={},
        failures={},
        split_sha256=hashlib.sha256(
            stars["number"].tobytes() + held.tobytes()
        ).hexdigest(),
        seconds={"extract": perf_counter() - start},
    )
    fluxes = {}
    for arm in ("psfex", "piff"):
        start = perf_counter()
        try:
            if arm == "psfex":
                prediction, meta = _psfex(catalog, stars, temp, psfex)
                record["accepted_psfex"] = meta["accepted_rows"]
            else:
                prediction = _piff(stars)
            fluxes[arm], record["metrics"][arm] = _measure(stars, prediction)
        except Exception as exc:
            record["failures"][arm] = f"{type(exc).__name__}: {str(exc)[:180]}"
        record["seconds"][arm] = perf_counter() - start
    return stars, record, fluxes


def _write_summary(path, summary):
    temporary = path.with_suffix(".part")
    temporary.write_text(
        json.dumps(summary, allow_nan=False, separators=(",", ":")) + "\n"
    )
    temporary.replace(path)


def run(manifest, work, device):
    import piff
    import galsim
    from benchmarks._psf_decam_model import fit_joint

    config = json.loads(manifest.read_text())
    visits = config["visits"]
    if (
        len(visits) != len(VISITS)
        or {v["exposure_id"]: v["filter"].split()[0] for v in visits} != VISITS
        or set(config["excluded_ccds"]) != {"61"}
    ):
        raise ValueError("the five frozen visits must cover griz with only N30 offline")
    extractor = shutil.which("source-extractor") or shutil.which("sex")
    psfex = shutil.which("psfex")
    if not extractor or not psfex:
        raise RuntimeError("missing Source Extractor or PSFEx")

    def version(exe):
        result = subprocess.run([exe, "-v"], capture_output=True, text=True, check=True)
        return (result.stdout + result.stderr).strip()

    work.mkdir(parents=True, exist_ok=False)
    summary = dict(
        manifest_sha256=sha256(manifest),
        torchsky=identify_subject(),
        piff=piff.__version__,
        extractor=version(extractor),
        psfex=version(psfex),
        galsim=galsim.__version__,
        torch=torch.__version__,
        device=device,
        hardware=torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        expected_chips=CHIPS,
        visits=VISITS,
        failed_visits={},
        joint={},
        complete=False,
    )
    groups, records, fluxes = {}, {}, {}

    def checkpoint():
        summary.update(
            coverage=_aggregate(records),
            ccd={f"{k[0]}/{k[1]}": v for k, v in records.items()},
        )
        _write_summary(work / "summary.json", summary)
        if destination := os.environ.get("DECAM_CHECKPOINT"):
            try:
                _write_summary(Path(destination) / "summary.json", summary)
            except OSError as exc:
                print("DECAM_CHECKPOINT_FAILED", str(exc), flush=True)

    checkpoint()
    for visit in visits:
        exposure = visit["exposure_id"]
        with TemporaryDirectory(dir=work) as folder:
            data = Path(folder)
            print("DECAM_STAGE", exposure, flush=True)
            try:
                for attempt in range(3):
                    try:
                        checked = stage_visit(visit, data, set(CHIPS))
                        break
                    except OSError:
                        if attempt == 2:
                            raise
            except Exception as exc:
                summary["failed_visits"][exposure] = str(exc)[:240]
                print("DECAM_STAGE_FAILED", exposure, str(exc)[:240], flush=True)
                checkpoint()
                continue
            for chip in CHIPS:
                key = exposure, chip
                try:
                    with TemporaryDirectory(dir=data) as temp:
                        stars, record, f = _chip(
                            data, checked, chip, Path(temp), extractor, psfex
                        )
                    groups[key], records[key], fluxes[key] = stars, record, f
                    print(
                        "DECAM_CCD",
                        exposure,
                        chip,
                        record["training"],
                        record["held"],
                        record["failures"],
                        flush=True,
                    )
                except Exception as exc:
                    records[key] = dict(error=f"{type(exc).__name__}: {str(exc)[:200]}")
                    print("DECAM_CCD_FAILED", *key, records[key]["error"], flush=True)
            checkpoint()
    if groups:
        summary["minimum_split_distance_arcsec"] = _check_split(groups)
        for field in ("mesh", "plane", "plane_blocks"):
            arm = "torchsky_" + field
            print("DECAM_FIT", arm, flush=True)
            start = perf_counter()
            try:
                predictions, meta = fit_joint(
                    groups,
                    field=field.split("_")[0],
                    coherent=field == "plane_blocks",
                    grid=GRID,
                    visits=VISITS,
                    detectors=CHIPS,
                    device=device,
                )
                summary["joint"][arm] = dict(**meta, seconds=perf_counter() - start)
            except Exception as exc:
                summary["joint"][arm] = dict(failure=str(exc)[:320])
                print("DECAM_FIT_FAILED", arm, str(exc)[:320], flush=True)
                checkpoint()
                continue
            for key, stars in groups.items():
                try:
                    fluxes[key][arm], records[key]["metrics"][arm] = _measure(
                        stars, predictions[key]
                    )
                except Exception as exc:
                    records[key]["failures"][arm] = str(exc)[:200]
            checkpoint()
        summary["r_repeat"] = _repeat(groups, fluxes)
    summary["complete"] = summary["coverage"]["complete"] and bool(
        summary.get("r_repeat", {}).get("methods")
    )
    checkpoint()
    print("DECAM_COVERAGE", json.dumps(summary["coverage"]["overall"]), flush=True)
    if not summary["complete"]:
        raise RuntimeError("partial focal plane or missing repeated photometry")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    run(args.manifest, args.work, args.device)
