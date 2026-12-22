"""Matched stellar flux and astrometric repeatability in the WIRCam bulge field."""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree
import torch
from torch.nn.functional import grid_sample
from torchsky.map.operators.stellar_photometry import (
    fit_iterative_stellar_scene,
    stellar_shape_modes,
)
from torchsky_harness.subject import identify_subject, sha256

from benchmarks import bench_psf_wircam_bulge as w
from benchmarks import bench_psf_wircam_nebuliser as casu
from benchmarks import bench_psf_wircam_predictive as predictive

R = 7
Y, X = np.indices((2 * R + 1, 2 * R + 1)) - R
R2 = Y**2 + X**2
OUTER = R2 >= 25
GRID = torch.as_tensor(np.stack([X, Y], -1), dtype=torch.float64)
SCORE = w.IDS[-w.N_TEST :]


def extract(image, xy):
    centers = np.rint(xy).astype(int)
    return image[centers[:, 1, None, None] + Y, centers[:, 0, None, None] + X]


def detect(image, live):
    """Select reference peaks without using any later visit."""
    fill = np.where(live, image, np.median(image[live]))
    hp = gaussian_filter(fill, 1) - gaussian_filter(fill, 5)
    scale = 1.4826 * np.median(abs(hp - np.median(hp)))
    y, x = np.where((maximum_filter(hp, 5) == hp) & (hp > 4 * scale) & live)
    select = (x > R) & (x < w.SIDE - R - 1) & (y > R) & (y < w.SIDE - R - 1)
    centers = np.column_stack([x[select], y[select]])
    stamps = extract(fill, centers)
    signal = (stamps - np.median(stamps[:, OUTER], axis=1)[:, None, None]).clip(min=0)
    weighted = signal * np.exp(-R2 / 4)
    offsets = np.column_stack(
        [(weighted * k).sum((1, 2)) for k in (X, Y)]
    ) / weighted.sum((1, 2))[:, None].clip(min=1)
    return centers + offsets, hp[y[select], x[select]] / scale


def polynomial(points):
    x, y = (points.T - w.SIDE / 2) / (w.SIDE / 2)
    return np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])


def transform(xy, delta, fit):
    """Fit offset, scale, shear and quadratic distortion on reference stars."""
    matrix = polynomial(xy)
    good = fit & np.isfinite(delta).all(1)
    for _ in range(4):
        if good.sum() < 30:
            raise ValueError("too few stars for registration")
        coeff, _, rank, _ = np.linalg.lstsq(matrix[good], delta[good], rcond=None)
        if rank != matrix.shape[1]:
            raise ValueError("rank deficient distortion fit")
        predicted = matrix @ coeff
        err = np.linalg.norm(delta - predicted, axis=1)
        good = good & (err <= 4 * np.median(err[good]))
    return predicted


def targets(frame, live):
    peaks, snr = detect(frame, live)
    # Keep a common footprint across the five dithers. Use alternating
    # 128-pixel tiles for registration/PSF calibration and evaluation.
    ix = np.flatnonzero(((peaks > 340) & (peaks < w.SIDE - 340)).all(1) & (snr >= 5))
    xy = peaks[ix]
    calibration = (np.floor_divide(xy, 128).sum(axis=1) % 2) == 0
    distance, neighbor = cKDTree(peaks).query(xy, k=5)
    return (
        xy,
        calibration,
        snr[ix],
        distance[:, 1],
        peaks[neighbor[:, 1:]] - xy[:, None, :],
    )


def align(ref, cal, offset, image, valid):
    peaks, _ = detect(image, valid)
    expected = ref + offset[::-1]
    distances, ids = cKDTree(peaks).query(expected)
    return expected + transform(ref, peaks[ids] - expected, cal & (distances < 3))


def translated(psf, delta):
    """Bicubic shifts, no artificial wrap or per-shift flux normalization."""
    grid = (GRID[None] - delta[:, None, None, :]) / R
    return grid_sample(
        psf[None, None].expand(len(delta), 1, -1, -1),
        grid,
        mode="bicubic",
        align_corners=True,
    )[:, 0]


def profile(stamps, delta, live, bright):
    candidates = bright & live[:, R2 <= 16].all(1) & (live[:, OUTER].mean(1) > 0.9)
    samples = stamps[candidates]
    valid = live[candidates]
    if len(samples) < 30:
        raise ValueError("insufficient PSF calibration sample")
    outer = np.nanmedian(np.where(valid[:, OUTER], samples[:, OUTER], np.nan), axis=1)
    samples = np.where(valid, samples - outer[:, None, None], 0)
    scale = samples[:, R2 <= 9].sum(1)
    good = scale > 0
    if good.sum() < 30:
        raise ValueError("insufficient positive PSF calibration stars")
    batch = torch.from_numpy(samples[good] / scale[good, None, None]).double()
    grid = (
        GRID[None] + torch.from_numpy(delta[candidates][good])[:, None, None, :]
    ) / R
    centered = grid_sample(batch[:, None], grid, mode="bicubic", align_corners=True)[
        :, 0
    ]
    model = centered.median(0).values.clamp_min(0)
    return model / model.sum(), int(good.sum())


def batch_fit(stamps, live, delta, near, psf, noise):
    """Use the same native empirical PSF and candidate list in all sky arms."""
    plane = torch.cat([torch.ones_like(GRID[..., :1]), GRID], dim=-1).reshape(-1, 3)
    total = len(delta)
    good = (
        live[:, R, R]
        & (live[:, R2 <= 4].sum(1) >= 10)
        & (live[:, OUTER].mean(1) >= 0.75)
    )
    results = {
        key: np.full((total, 3), np.nan) for key in ("annulus", "neighbors", "refined")
    }
    indices = np.flatnonzero(good)
    for low in range(0, len(indices), 192):
        ids = indices[low : low + 192]
        b = len(ids)
        subset = stamps[ids]
        mask = live[ids]
        level = np.nanmedian(np.where(mask[:, OUTER], subset[:, OUTER], np.nan), axis=1)
        y = torch.from_numpy(subset - level[:, None, None]).double().flatten(1)
        precision = torch.from_numpy(mask).double().flatten(1) / noise**2
        displacement = torch.from_numpy(delta[ids])
        response = translated(psf, displacement)
        design = (
            torch.cat([response[:, None], stellar_shape_modes(response)[:, :2]], dim=1)
            .flatten(2)
            .mT
        )
        candidates = torch.from_numpy(near[ids]) + displacement[:, None, :]
        bank = translated(psf, candidates.flatten(0, 1)).reshape(b, -1, y.shape[1]).mT
        # Exclude centres beyond the data footprint. A PSF evaluated only
        # through its truncated outskirts has poorly constrained amplitude.
        bank *= (candidates.abs().amax(-1) <= R)[:, None, :]
        root = precision.sqrt()
        initial = torch.linalg.lstsq(
            design * root[..., None], (y * root)[..., None]
        ).solution.squeeze(-1)
        fit = fit_iterative_stellar_scene(
            y,
            design,
            bank,
            plane[None].expand(b, -1, -1),
            inverse_variance=precision,
            iterations=8,
            background_updates=(4, 8),
            min_delta_chi2=25,
            background_mask=torch.from_numpy(OUTER.ravel()).expand(b, -1),
            cauchy_scale=3.0,
        )
        for key, coeff in (("annulus", initial), ("neighbors", fit.scene)):
            coefficients = coeff.numpy()
            flux = coefficients[:, 0]
            offset = coefficients[:, 1:] / np.where(flux > 0, flux, np.nan)[:, None]
            ok = (flux > 0) & (np.linalg.norm(offset, axis=1) <= 1)
            results[key][ids[ok]] = np.column_stack([flux[ok], offset[ok]])
        # Keep the provisional companions and residual sky fixed. Re-render
        # the empirical PSF at the updated location on the native pixel grid.
        cleaned = (
            y - (bank @ fit.neighbors[..., None]).squeeze(-1) - fit.background @ plane.T
        )
        shift = torch.zeros_like(displacement)
        directions = torch.eye(2, dtype=shift.dtype) * 0.01
        for _ in range(3):
            center = displacement + shift
            profile = translated(psf, center)
            deriv = [
                (translated(psf, center + d) - translated(psf, center - d)) / 0.02
                for d in directions
            ]
            a = torch.stack((profile, *deriv), dim=-1).reshape(b, -1, 3)
            coeff = torch.linalg.lstsq(
                a * root[..., None], (cleaned * root)[..., None]
            ).solution.squeeze(-1)
            shift = shift + (coeff[:, 1:] / coeff[:, :1].clamp_min(1)).clamp(-0.5, 0.5)
        p = translated(psf, displacement + shift).flatten(1)
        flux = (p * precision * cleaned).sum(1) / (p.square() * precision).sum(1)
        ok = (flux > 0) & (torch.linalg.vector_norm(shift, dim=1) <= 1)
        results["refined"][ids[ok.numpy()]] = torch.cat((flux[:, None], shift), 1)[
            ok
        ].numpy()
    return results


def sky_at_stamps(cells, expected, offset):
    """Apply the registered cell correction at each native sample."""
    center = np.rint(expected).astype(int)
    row = (center[:, 1, None, None] + Y - offset[0] + w.MARGIN) // w.CELL
    col = (center[:, 0, None, None] + X - offset[1] + w.MARGIN) // w.CELL
    return cells[row, col]


def calibrate(fit, ref, cal):
    """Remove the spatial transform and a scalar log zero point per visit."""
    rows = []
    flux = fit[:, :, 0]
    common = cal & np.isfinite(flux).all(0)
    if common.sum() < 30:
        raise ValueError("insufficient shared calibrators")
    for visit in fit:
        f = np.log(visit[:, 0])
        delta = visit[:, 1:]
        rows.append(
            np.column_stack(
                [f - np.median(f[common]), delta - transform(ref, delta, common)]
            )
        )
    return np.stack(rows)


def differences(values):
    deltas = np.stack([a - b for a, b in combinations(values, 2)])
    return np.stack(
        [
            np.abs(deltas[:, :, 0]) * 2500 / np.log(10),
            np.linalg.norm(deltas[:, :, 1:], axis=2),
        ],
        axis=-1,
    )


def metrics(values):
    if len(values) == 0:
        return {"stars": 0}
    out = {"stars": len(values)}
    if not np.isfinite(values).all():
        raise ValueError("nonfinite differential measurement")
    for k, name in enumerate(("mmag", "pixels")):
        z = values[..., k]
        med, tail = np.percentile(z, [50, 90])
        out[name] = {"median": float(med), "p90": float(tail)}
    return out


def summarize(catalogues, xy, cal, snr, distance):
    ok = {k: np.isfinite(v).all((0, 2)) for k, v in catalogues.items()}
    common = np.logical_and.reduce(list(ok.values()))
    measurements = {}
    diagnostics = {
        "reference": len(xy),
        "calibration": int(cal.sum()),
        "evaluation": int((~cal).sum()),
        "retained": {k: int((v & ~cal).sum()) for k, v in ok.items()},
    }
    for k, v in catalogues.items():
        values = calibrate(v, xy, common & cal)
        measurements[k] = differences(values).transpose(1, 0, 2)
    groups = {
        "all": ~cal,
        "close": (~cal) & (distance <= 7),
        "sparse": (~cal) & (distance > 7),
        "faint": (~cal) & (snr < 10),
        "bright": (~cal) & (snr >= 10),
    }
    return diagnostics, {
        k: {name: values[choose & common] for name, values in measurements.items()}
        for k, choose in groups.items()
    }


def pixel_holes(offset, parity):
    """Reserve this pixel parity only on checkerboard scoring cells."""
    y = (np.arange(w.SIDE) - offset[0])[:, None]
    x = (np.arange(w.SIDE) - offset[1])[None, :]
    return ((y // w.CELL + x // w.CELL) % 2 == 0) & ((x + y) % 2 == parity)


def run_detector(pairs, chip, binary):
    t0 = time.monotonic()
    base = []
    half = []
    offsets = []
    donors = []
    reference = None
    for obs, path, _ in pairs:
        x, m = w.read_chip(path, chip)
        spec = w.spectrum(x, m)
        if reference is None:
            reference = spec
            xy, cal, snr, sep, near = targets(x, m)
        off = w.shift(reference, spec)
        offsets.append(off)
        base.append(w.summarize(x, m, off))
        if obs in SCORE:
            half.append(predictive.split_cells(x, m, off))
        else:
            sky = casu.nebuliser(x, m, binary)
            donors.append(w.summarize(x - sky, m, off))
        print("summary", chip, obs, flush=True)
    offsets = np.stack(offsets)
    maps, gain = predictive.models(np.stack(base), np.stack(half), offsets)
    peer = w.peer_template(np.stack(donors))
    stars = {}
    baseline = []
    raw_cells = []
    half_test = []
    casu_test = []
    per_visit = []
    for j, (obs, path, reduced) in enumerate(pairs[-w.N_TEST :]):
        off = offsets[w.TRAIN + j]
        x, m = w.read_chip(path, chip)
        _, good = w.read_chip(reduced, chip)
        common = m & good
        sky = casu.nebuliser(x, m, binary)
        baseline.append(w.summarize(x - sky, common, off) - peer[j])
        raw_cells.append(w.summarize(x, common, off))
        half_test.append(predictive.split_cells(x, common, off))
        prediction = []
        for parity in (0, 1):
            hide = pixel_holes(off, parity)
            cross = casu.nebuliser(x, m & ~hide, binary)
            if np.any((cross == -999) & common & hide):
                raise ValueError("CASU missing prediction on reserved pixels")
            prediction.append(
                predictive.split_cells(x - cross, common, off)[parity] - peer[j]
            )
        casu_test.append(prediction)
        pred = align(xy, cal, off, x, m)
        delta = pred - np.rint(pred)
        raw = extract(x, pred)
        live = extract(m, pred)
        psf, n = profile(raw, delta, live, cal & (snr > 10) & (snr < 30))
        residual = extract(x - sky, pred)
        # A robust, per-exposure noise scale only sets the candidate
        # activation threshold and sky influence. All arms share it.
        diff = np.diff(x, axis=1)[m[:, 1:] & m[:, :-1]]
        noise = 1.4826 * float(np.median(abs(diff - np.median(diff)))) / np.sqrt(2)
        variants = {
            "raw": raw,
            "casu": residual,
            "casu_repeat": residual - sky_at_stamps(peer[j], pred, off),
        }
        for name in ("held", "pooled", "protected"):
            variants[name] = raw - sky_at_stamps(maps[name][j], pred, off)
        for key, stamps in variants.items():
            for method, values in batch_fit(
                stamps, live, delta, near, psf, noise
            ).items():
                stars.setdefault(key + "_" + method, []).append(values)
        per_visit.append({"obs": obs, "psf_stars": n, "noise_adu": float(noise)})
        print("stellar", chip, obs, n, round(noise, 2), flush=True)
    diagnostics, measurements = summarize(
        {k: np.stack(v) for k, v in stars.items()}, xy, cal, snr, sep
    )
    cv = predictive.paired_pixels(np.stack(half_test), maps)
    cv["casu_repeat"] = np.concatenate(
        [w.differences(np.array(casu_test)[:, i]) for i in (0, 1)]
    )
    if len(cv["cross"]) != len(cv["casu_repeat"]):
        raise ValueError("different pixel evaluation support")
    diffs = {"casu_repeat": w.differences(np.stack(baseline))}
    for k in ("held", "protected", "pooled"):
        diffs[k] = w.differences(np.stack(raw_cells) - maps[k])
    info = {
        "chip": w.DETECTORS[chip - 1],
        "subject": identify_subject(),
        "benchmark": sha256(Path(__file__)),
        "sources": {
            Path(module.__file__).name: sha256(Path(module.__file__))
            for module in (w, casu, predictive, predictive.g)
        },
        "binary": str(binary),
        "binary_sha256": sha256(Path(binary)),
        "manifest": sha256(w.MANIFEST),
        "seconds": time.monotonic() - t0,
        "stellar": diagnostics,
        "visits": per_visit,
        "offset": offsets.tolist(),
        "gain": gain,
    }
    return info, measurements, cv, diffs


def describe(values, cv, diffs):
    return {
        "stellar": {
            group: {name: metrics(data) for name, data in cases.items()}
            for group, cases in values.items()
        },
        "split": {k: predictive.percentiles(v) for k, v in cv.items()},
        "repeat": {k: predictive.percentiles(v) for k, v in diffs.items()},
        "paired_cells": len(diffs["casu_repeat"]),
        "paired_split_cells": len(cv["cross"]),
    }


def pool(root):
    arrays = []
    reports = {}
    for chip, name in enumerate(w.DETECTORS, 1):
        p = root / f"chip{chip}.npz"
        info = json.loads(p.with_suffix(".json").read_text())
        if (
            info["chip"] != name
            or info["raw_sha256"] != sha256(p)
            or info["benchmark"] != sha256(Path(__file__))
        ):
            raise ValueError("inconsistent detector report")
        reports[name] = info
        with np.load(p) as data:
            arrays.append(dict(data))
    for key in ("sources", "binary_sha256", "manifest", "subject"):
        if any(item[key] != info[key] for item in reports.values()):
            raise ValueError("inconsistent run identities")
    data = {k: np.concatenate([part[k] for part in arrays]) for k in arrays[0]}
    groups = {
        group: {
            k.split("/")[1]: x for k, x in data.items() if k.startswith(group + "/")
        }
        for group in ("all", "close", "sparse", "faint", "bright", "cv", "diffs")
    }
    cv, diffs = groups.pop("cv"), groups.pop("diffs")
    out = describe(groups, cv, diffs)
    return {"pooled": out, "detectors": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--chip", type=int, choices=range(1, 5))
    parser.add_argument("--binary", default="nebuliser")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if args.chip is None:
        result = pool(args.output)
        (args.output / "stars.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        print(
            "completed",
            result["pooled"]["paired_cells"],
            result["pooled"]["stellar"]["all"]["raw_annulus"],
            flush=True,
        )
        return
    binary = shutil.which(args.binary)
    if not binary or not args.root:
        parser.error("CASU and data root required")
    pairs = [
        p for p in w.verified_pairs(args.root) if p[0] in (*w.IDS[: w.TRAIN], *SCORE)
    ]
    info, measured, cv, diffs = run_detector(
        pairs, args.chip, str(Path(binary).resolve())
    )
    info["scores"] = describe(measured, cv, diffs)
    path = args.output / f"chip{args.chip}.npz"
    np.savez(
        path,
        **{
            f"{k}/{name}": x
            for k, d in {**measured, "cv": cv, "diffs": diffs}.items()
            for name, x in d.items()
        },
    )
    info["raw_sha256"] = sha256(path)
    path.with_suffix(".json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )
    print(info["stellar"], flush=True)


if __name__ == "__main__":
    main()
