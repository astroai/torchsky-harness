"""Compare sky subtraction on native crowded CFHT WIRCam dither sequences."""

from __future__ import annotations

import argparse
from collections import defaultdict
from importlib.metadata import version
from itertools import combinations
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy import fft
import torch
import torchfits
from torchsky.map.operators.background import fit_local_background_planes
from torchsky.map.operators.stellar_photometry import profile_scene_background
from torchsky_harness.subject import identify_subject, sha256

from benchmarks.stage_psf_wircam_bulge import DETECTORS, IDS, MANIFEST, verified_pairs

SIDE = 2048
CELL = 32
TRAIN = 10
N_TEST = 5


def read_chip(path, chip):
    """The public s and p files store an artificial pedestal on unsigned ADUs."""
    header = torchfits.read_header(str(path), hdu=chip)
    frame = torchfits.read_subset(str(path), chip, 0, 0, SIDE, SIDE).float().numpy()
    valid = (frame > 0) & (frame < header["SATURATE"])
    return frame - float(header["CHIPBIAS"]), valid


def spectrum(image, valid):
    """Limit the leverage of saturated wings before phase correlation."""
    sampled = image[::4, ::4][valid[::4, ::4]]
    center = np.median(sampled)
    scale = np.median(abs(sampled - center))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("registration needs nonconstant supported pixels")
    stars = np.where(valid, np.clip((image - center) / scale, 1, 8) - 1, 0)
    return fft.rfft2(stars)


def shift(reference, current):
    """Integer displacement of the same sky in current detector coordinates."""
    power = current * reference.conj()
    corr = fft.irfft2(power / np.maximum(abs(power), np.finfo(power.real.dtype).tiny))
    shape = np.array(corr.shape)
    peak = np.unravel_index(corr.argmax(), corr.shape)
    dy, dx = (np.array(peak) + shape // 2) % shape - shape // 2
    return int(dy), int(dx)


def meshes(image, valid, executable):
    """Native SExtractor and Photutils with a 64-pixel mesh and 3-cell filter."""
    from astropy.stats import SigmaClip
    from photutils.background import Background2D, SExtractorBackground

    with TemporaryDirectory() as tmp:
        cwd = Path(tmp)
        (cwd / "stars.param").write_text("X_IMAGE\nY_IMAGE\n")
        config = subprocess.check_output([executable, "-d"], text=True, cwd=cwd)
        (cwd / "default.sex").write_text(config)
        torchfits.write(
            str(cwd / "image.fits"), torch.from_numpy(image.astype(np.float32))
        )
        torchfits.write(
            str(cwd / "weight.fits"), torch.from_numpy(valid.astype(np.float32))
        )
        command = [
            executable,
            "image.fits",
            "-c",
            "default.sex",
            "-CATALOG_TYPE",
            "NONE",
            "-PARAMETERS_NAME",
            "stars.param",
            "-CHECKIMAGE_TYPE",
            "BACKGROUND",
            "-CHECKIMAGE_NAME",
            "sky.fits",
            "-VERBOSE_TYPE",
            "QUIET",
            "-FILTER",
            "N",
            "-WEIGHT_TYPE",
            "MAP_WEIGHT",
            "-WEIGHT_IMAGE",
            "weight.fits",
            "-WEIGHT_THRESH",
            "0.5",
            "-BACK_SIZE",
            "64",
            "-BACK_FILTERSIZE",
            "3",
            "-NTHREADS",
            "1",
        ]
        subprocess.run(command, cwd=cwd, check=True)
        sex = torchfits.read(str(cwd / "sky.fits")).float().numpy().copy()

    phot = Background2D(
        image,
        box_size=64,
        filter_size=3,
        mask=~valid,
        exclude_percentile=50,
        bkg_estimator=SExtractorBackground(),
        sigma_clip=SigmaClip(sigma=3, maxiters=5),
    ).background
    for mesh in (sex, phot):
        if mesh.shape != image.shape or not np.isfinite(mesh).all():
            raise ValueError("invalid comparator background")
    return {"sextractor": sex, "photutils": phot}


# Use one integer-aligned grid over the union. No wrap at the detector edges.
MARGIN = 320
AXIS = np.arange(-MARGIN, SIDE + MARGIN, CELL)
Y, X = np.meshgrid(AXIS, AXIS, indexing="ij")
HELD = ((Y + X) // CELL) % 2 == 0


def footprints(offset):
    dy, dx = offset
    rows = (AXIS + dy >= 0) & (AXIS + dy + CELL <= SIDE)
    cols = (AXIS + dx >= 0) & (AXIS + dx + CELL <= SIDE)
    y, x = AXIS[rows] + dy, AXIS[cols] + dx
    return np.ix_(rows, cols), (slice(y[0], y[-1] + CELL), slice(x[0], x[-1] + CELL))


def blocks(image, offset):
    sel, window = footprints(offset)
    frame = image[window]
    return sel, frame.reshape(frame.shape[0] // CELL, CELL, -1, CELL).transpose(
        0, 2, 1, 3
    )


def summarize(image, valid, offset):
    """A robust scene measurement only where at least half a cell is live."""
    sel, values = blocks(image, offset)
    _, support = blocks(valid, offset)
    present = support.sum((2, 3)) >= CELL**2 // 2
    cells = np.full(present.shape, np.nan)
    masked = np.where(support[present], values[present], np.nan)
    cells[present] = np.nanmedian(
        masked.reshape(len(masked), CELL**2), axis=1, overwrite_input=True
    )
    out = np.full(Y.shape, np.nan)
    out[sel] = cells
    return out


def injection(offset):
    """Disjoint truncated diffuse knots and Moffat stars, fixed on the sky."""
    dy, dx = offset
    axes = np.arange(SIDE, dtype=np.float32)
    signals = {}
    # Periodic 384-pixel lattice. Both centres fall in held cells.
    for name, center in (("diffuse", 80), ("stars", 272)):
        v, u = [(axes - d - center + 192) % 384 - 192 for d in (dy, dx)]
        r2 = v[:, None] ** 2 + u[None, :] ** 2
        if name == "diffuse":
            signals[name] = np.where(r2 <= 144**2, 200 * np.exp(-0.5 * r2 / 48**2), 0)
        else:
            signals[name] = np.where(r2 <= 12**2, 1500 * (1 + r2 / 2.5**2) ** -2.5, 0)
    return signals


def moments(delta_background, signals, valid, offset):
    """Matched-amplitude leakage numerator and denominator on live held pixels."""
    sel, support = blocks(valid, offset)
    out = {}
    for name, template in signals.items():
        _, signal = blocks(template, offset)
        _, delta = blocks(delta_background, offset)
        mask = support & HELD[sel][..., None, None] & (signal > 0)
        t = signal[mask].astype(np.float64)
        out[name] = float(t @ delta[mask]), float(t @ t)
    return out


def signal_weights(template, valid, offset):
    """Integrate the native template for projection of cellwise sky offsets."""
    sel, pixels = blocks(np.where(valid, template, 0), offset)
    w = np.zeros(Y.shape)
    w[sel] = pixels.sum((2, 3), dtype=np.float64)
    return w * HELD


def measure(pairs, chip, executable, reference):
    """Compute both unmodified and re-injected summaries, one frame at a time."""

    products = defaultdict(list)
    for obs, path, reduced in pairs:
        image, live = read_chip(path, chip)
        power = spectrum(image, live)
        offset = shift(reference, power)
        if max(map(abs, offset)) > MARGIN:
            raise ValueError(f"displacement outside the joined grid for {obs}")
        products["offset"].append(offset)
        signals = injection(offset)
        added = image + (signals["diffuse"] + signals["stars"])
        products["base"].append(summarize(image, live, offset))
        products["injected"].append(summarize(added, live, offset))
        baseline = meshes(image, live, executable)
        perturbed = meshes(added, live, executable)
        pipeline, good = read_chip(reduced, chip)
        if obs in IDS[:TRAIN]:
            products["iiwi_donor"].append(summarize(pipeline, live & good, offset))
            for name, background in baseline.items():
                products[f"{name}_donor"].append(
                    summarize(image - background, live, offset)
                )
                products[f"{name}_perturbed"].append(
                    summarize(added - perturbed[name], live, offset)
                )
            print(f"measured calibration detector {chip}, exposure {obs}", flush=True)
            continue
        # p is used for the I'iwi controls and common scoring mask only.
        common = live & good
        products["live_pixels"].append(int(common.sum()))
        products["unsubtracted"].append(summarize(image, common, offset))
        products["iiwi"].append(summarize(pipeline, common, offset))
        for name, background in baseline.items():
            products[name].append(summarize(image - background, common, offset))
            leakage = moments(perturbed[name] - background, signals, common, offset)
            for kind, value in leakage.items():
                products[f"{name}_{kind}"].append(value)
        for kind, template in signals.items():
            products[kind].append(signal_weights(template, common, offset))
        print(f"measured detector {chip}, exposure {obs}, dy dx {offset}", flush=True)
    return {k: np.stack(v) for k, v in products.items()}


def modes(offsets, degree, detector_order):
    """Visit contrasts in sky coordinates and a shared detector cosine basis."""
    n = len(offsets)
    y = torch.as_tensor((Y.ravel() + CELL / 2) / SIDE, dtype=torch.float64)
    x = torch.as_tensor((X.ravel() + CELL / 2) / SIDE, dtype=torch.float64)
    spatial = torch.stack(
        [
            (2 * y - 1) ** i * (2 * x - 1) ** (k - i)
            for k in range(degree + 1)
            for i in range(k + 1)
        ],
        dim=-1,
    )
    # Common polynomial coefficients cannot be separated from the sky.
    contrast = torch.eye(n, dtype=x.dtype)[:, :-1]
    contrast[-1, :] = -1
    visit = (spatial[:, None, :, None] * contrast[None, :, None, :]).flatten(2)
    delta = torch.as_tensor(offsets, dtype=x.dtype) / SIDE
    yd, xd = y[:, None] + delta[:, 0], x[:, None] + delta[:, 1]
    detector = torch.stack(
        [
            torch.cos(torch.pi * i * yd) * torch.cos(torch.pi * (k - i) * xd)
            for k in range(1, detector_order + 1)
            for i in range(k + 1)
        ],
        dim=-1,
    )
    return visit, detector


def fit(cells, design):
    """Profile one unknown scene level per sky cell, refit with Huber weights."""
    keep = (~HELD.ravel()) & (torch.isfinite(cells).sum(1).numpy() >= 2)
    data = cells[keep]
    matrix = design[keep]
    live = torch.isfinite(data)
    scene = torch.ones_like(data)[..., None]
    weights = live.double()
    for step in range(3):
        result = profile_scene_background(data, scene, matrix, inverse_variance=weights)
        if step == 2:
            return result.background
        error = (data - result.scene - matrix @ result.background).abs()
        # A robust scale estimated on fitting cells only, with an ADU
        # quantization floor. Saturated wings are strong positive outliers.
        scale = (1.4826 * torch.median(error[live])).clamp_min(1.0)
        weights = torch.where(
            live, (1.345 * scale) / error.clamp_min(1.345 * scale), 0.0
        )
    raise AssertionError("empty fit")


def local_adjustment(cells, sky, *, protect=False):
    """Fit a local plane to residuals after eliminating the common scene."""
    from torch.nn.functional import pad

    residual = torch.as_tensor(cells - sky, dtype=torch.float64)
    live = torch.isfinite(residual) & ~torch.from_numpy(HELD)
    count = live.sum(0)
    scene = torch.where(live, residual, 0).sum(0) / count.clamp_min(1)
    delta = torch.where(live & (count >= 2), residual - scene, float("nan"))
    # Seven cells span 224 pixels. Missing/singleton cells and the entire
    # scoring lattice are excluded even from estimating the shared light.
    patches = (
        pad(delta, (3, 3, 3, 3), value=float("nan")).unfold(1, 7, 1).unfold(2, 7, 1)
    )
    held = patches[:, HELD].reshape(-1, 7, 7)
    precision = torch.ones_like(held)
    if protect:
        # Compare a residual to other cells from this exposure before
        # building the local fit. A broad transient can otherwise raise
        # the local clipping scale and be fitted away as sky.
        scale = 1.4826 * delta.abs().flatten(1).nanmedian(dim=1).values
        cutoff = 4.685 * scale.clamp_min(1)[:, None, None, None]
        u = held.reshape(len(cells), -1, 7, 7) / cutoff
        precision = (1 - u.square()).clamp_min(0).square().reshape_as(held)
    planes = fit_local_background_planes(
        held, torch.isfinite(held), inverse_variance=precision
    )
    correction = torch.zeros_like(residual)
    correction[:, HELD] = torch.where(planes.valid, planes.coeffs[:, 0], 0).reshape(
        len(cells), -1
    )
    return correction.numpy()


def repeat_template(donor):
    """Empirical dither contrasts measured at each position on earlier passes."""
    visits = donor.reshape(len(donor), 2, N_TEST)
    # Remove the frame level and the scene shared between dither positions.
    residual = visits - visits.nanmedian(dim=0, keepdim=True).values
    centered = residual - residual.nanmean(dim=2, keepdim=True)
    both = torch.isfinite(centered).all(dim=1)
    return torch.where(both, centered.mean(dim=1), 0.0)


def calibrate(cells, offsets):
    """Transfer a common detector response then estimate relative sky drift."""
    donor = torch.as_tensor(cells.reshape(TRAIN, -1).T, dtype=torch.float64)
    train_poly, train_detector = modes(offsets[:TRAIN], 1, 8)
    visit, detector = modes(offsets[TRAIN:], 2, 8)
    coeff = fit(donor, torch.cat([train_poly, train_detector], dim=-1))
    pattern = detector @ coeff[train_poly.shape[-1] :]
    return visit, pattern, repeat_template(donor)


def model(cells, calibration):
    """Estimate relative sky in the five test exposures, on fit cells only."""
    visit, pattern, template = calibration
    target = torch.as_tensor(cells.reshape(N_TEST, -1).T, dtype=torch.float64)

    def apply(background):
        return background.T.reshape((N_TEST, *Y.shape)).numpy()

    relative = apply(visit @ fit(target, visit))
    joint = apply(pattern + visit @ fit(target - pattern, visit))
    empirical = torch.cat([visit, template[..., None]], dim=-1)
    repeated = apply(empirical @ fit(target, empirical))
    return {
        "torchsky_relative": relative,
        "torchsky_detector": apply(pattern),
        "torchsky_joint": joint,
        "torchsky_local": relative + local_adjustment(cells, relative),
        "torchsky_joint_local": joint + local_adjustment(cells, joint),
        "repeat_only": apply(template),
        "torchsky_repeat": repeated,
        "torchsky_repeat_local": repeated + local_adjustment(cells, repeated),
        "torchsky_repeat_protected": repeated
        + local_adjustment(cells, repeated, protect=True),
    }


def differences(values):
    """Pair-centred differences on common, reserved sky cells in ADU."""

    out = []
    for a, b in combinations(values, 2):
        valid = HELD & np.isfinite(a) & np.isfinite(b)
        if not valid.any():
            raise ValueError("empty dither overlap")
        delta = a[valid] - b[valid]
        out.append(delta - np.median(delta))
    return np.concatenate(out)


def peer_template(donors):
    cells = torch.as_tensor(donors.reshape(TRAIN, -1).T, dtype=torch.float64)
    return repeat_template(cells).T.reshape(N_TEST, *Y.shape).numpy()


def evaluate(products):
    offsets = products["offset"]
    validate_offsets(offsets)
    original, added = products["base"], products["injected"]
    calibration = calibrate(original[:TRAIN], offsets)
    baseline = model(original[TRAIN:], calibration)
    injected = model(added[TRAIN:], calibrate(added[:TRAIN], offsets))
    # A static scene is a modelling assumption. Test what happens when the
    # exact same light appears in just one exposure. Refit each time.
    transient = {key: np.empty_like(v) for key, v in baseline.items()}
    for i in range(N_TEST):
        single = original[TRAIN:].copy()
        single[i] = added[TRAIN + i]
        for key, sky in model(single, calibration).items():
            transient[key][i] = sky[i]

    control = products["unsubtracted"]
    residuals = {
        key: products[key]
        for key in ("unsubtracted", "iiwi", "sextractor", "photutils")
    }
    transfer = {}
    residuals["iiwi_repeat"] = products["iiwi"] - peer_template(products["iiwi_donor"])
    for key in ("sextractor", "photutils"):
        earlier = peer_template(products[f"{key}_donor"])
        delta = peer_template(products[f"{key}_perturbed"]) - earlier
        repeated = key + "_repeat"
        residuals[repeated] = products[key] - earlier
        transfer[key], transfer[repeated] = {}, {}
        for kind in ("diffuse", "stars"):
            pair = products[f"{key}_{kind}"].sum(axis=0)
            transfer[key][kind] = pair
            transfer[repeated][kind] = pair + [(delta * products[kind]).sum(), 0]
            # A one-visit injection does not modify earlier calibration data.
            transfer[key]["single_" + kind] = pair
            transfer[repeated]["single_" + kind] = pair
    for key, sky in baseline.items():
        residuals[key] = control - sky
        transfer[key] = {}
        for kind in ("diffuse", "stars"):
            norm = transfer["sextractor"][kind][1]
            if norm != transfer["photutils"][kind][1]:
                raise ValueError("inconsistent injection support")
            for prefix, refit in (("", injected), ("single_", transient)):
                leaked = ((refit[key] - sky) * products[kind]).sum()
                transfer[key][prefix + kind] = np.array([leaked, norm])
    if not all(
        np.array_equal(np.isfinite(v), np.isfinite(control)) for v in residuals.values()
    ):
        raise ValueError("inconsistent masks across methods")
    return {key: differences(residual) for key, residual in residuals.items()}, transfer


def summarize_scores(errors, transfer):
    out = {}
    for key, difference in errors.items():
        if not np.isfinite(difference).all():
            raise ValueError("nonfinite differences")
        mad, p90, p99 = np.percentile(abs(difference), [50, 90, 99])
        row = {"mad_adu": float(mad), "p90_adu": float(p90), "p99_adu": float(p99)}
        if key in transfer:
            for kind, (num, den) in transfer[key].items():
                if not np.isfinite([num, den]).all() or den <= 0:
                    raise ValueError("invalid injection projection")
                row[kind + "_response"] = float(1 - num / den)
        else:
            row["transfer_unavailable"] = (
                "archive pipeline cannot be reinjected"
                if key.startswith("iiwi")
                else "unmodified input control"
            )
        out[key] = row
    return {"paired_cells": len(errors["unsubtracted"]), "methods": out}


def validate_offsets(offsets):
    """Reject a mistaken dither sequence or registration to detector defects."""
    if offsets.shape != (TRAIN + N_TEST, 2) or not np.isfinite(offsets).all():
        raise ValueError("need all displacements")
    visits = offsets.reshape(3, N_TEST, 2)
    # The measured sequence places the same dither within one native
    # pixel. Allow two, while distinct dithers must span at least one cell.
    if np.any(abs(offsets) > MARGIN) or np.any(np.ptp(visits, axis=0) > 2):
        raise ValueError("unregistered repeat")
    for left, right in combinations(visits[0], 2):
        if np.max(abs(left - right)) < CELL:
            raise ValueError("duplicate dither")


def window(products, start):
    """Reuse the original ten calibration frames for each evaluation pass."""
    if start not in (0, N_TEST):
        raise ValueError("unknown evaluation pass")
    result = {}
    for key, values in products.items():
        if key in ("base", "injected", "offset"):
            if len(values) != len(IDS):
                raise ValueError("incomplete sequence")
            result[key] = np.concatenate(
                (values[:TRAIN], values[TRAIN + start : TRAIN + start + N_TEST])
            )
        elif key.endswith(("_donor", "_perturbed")):
            if len(values) != TRAIN:
                raise ValueError("incomplete donor control")
            result[key] = values
        else:
            if len(values) != 2 * N_TEST:
                raise ValueError("incomplete evaluation control")
            result[key] = values[start : start + N_TEST]
    return result


def score_window(products_by_detector, start):
    """Stream detector products and pool all pair differences without averaging quantiles."""
    all_errors = defaultdict(list)
    all_transfer = defaultdict(lambda: defaultdict(list))
    results = {}
    for detector, sequence in zip(DETECTORS, products_by_detector, strict=True):
        products = window(sequence, start)
        errors, transfer = evaluate(products)
        results[detector] = {
            "dy_dx_pixels": products["offset"].tolist(),
            "live_pixels_s_p": products["live_pixels"].tolist(),
            **summarize_scores(errors, transfer),
        }
        for key, x in errors.items():
            all_errors[key].append(x)
        for key, measurements in transfer.items():
            for kind, x in measurements.items():
                all_transfer[key][kind].append(x)
    pooled = summarize_scores(
        {k: np.concatenate(v) for k, v in all_errors.items()},
        {
            k: {t: np.sum(z, axis=0) for t, z in values.items()}
            for k, values in all_transfer.items()
        },
    )
    return {
        "evaluation_exposures": list(IDS[TRAIN + start : TRAIN + start + N_TEST]),
        "detectors": results,
        "pooled": pooled,
    }


def score(products_by_detector, executable):
    # Only cell reductions persist across detector passes.
    sequences = list(products_by_detector)
    binary = Path(executable)
    return {
        "experiment": "CFHT WIRCam 15AD91 H OGLE-2008-BLG-270",
        "scope": "one-night development set, no absolute sky or source-flux truth",
        "manifest_sha256": sha256(MANIFEST),
        "benchmark_sha256": sha256(Path(__file__)),
        "staging_sha256": sha256(Path(__file__).with_name("stage_psf_wircam_bulge.py")),
        "subject": identify_subject(),
        "versions": {
            pkg: version(pkg)
            for pkg in ["torch", "torchfits", "numpy", "scipy", "photutils", "astropy"]
        },
        "sextractor": {
            "path": str(binary),
            "sha256": sha256(binary),
            "version": subprocess.check_output(
                [binary, "-v"], text=True, stderr=subprocess.STDOUT
            ).strip(),
        },
        "calibration_exposures": list(IDS[:TRAIN]),
        "registered_cell_size_pixels": CELL,
        "weighting": "all paired cells pooled, pairs sharing exposures and sky are dependent",
        "transfer": "matched response to static and one-visit additive probes on unmodified masks",
        "development": score_window(sequences, 0),
        "later": score_window(sequences, N_TEST),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--extractor", default="source-extractor")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    binary = shutil.which(args.extractor)
    if binary is None:
        parser.error("the SExtractor comparator is required")
    executable = str(Path(binary).resolve())
    pairs = verified_pairs(args.root)

    def measurements():
        for chip in range(1, len(DETECTORS) + 1):
            reference = spectrum(*read_chip(pairs[0][1], chip))
            yield measure(pairs, chip, executable, reference)

    result = score(measurements(), executable)
    payload = json.dumps(result, allow_nan=False, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload + "\n")
    print(
        json.dumps({k: result[k]["pooled"] for k in ("development", "later")}, indent=2)
    )


if __name__ == "__main__":
    main()
