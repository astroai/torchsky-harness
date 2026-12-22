"""Blind spatial transfer to native DECam r from independent images of the bulge."""

from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import torchfits
from scipy import ndimage

from benchmarks import prepare_psf_decam_sky_fields as fields
from benchmarks.bench_psf_decam_residual_sky import repeat
from torchsky_harness.subject import identify_subject, sha256

MANIFEST = Path("campaigns/continuous_sky/protocol/in/psf_shared_bulge.json")
SIDE = 21
RADIUS = 5
SEARCH = 40
WIDTH = 760
KEYS = ("other_r", "g", "cfht", "hst")


def read_reference(root, cfg):
    from astropy.wcs import WCS, FITSFixedWarning

    path = root / cfg["file"]
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "md5").hexdigest()
    if path.stat().st_size != cfg["bytes"] or digest != cfg["md5"]:
        raise ValueError(f"invalid reference {path.name}")
    index = cfg["hdu"]
    header = dict(torchfits.read_header(str(path), hdu=index))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        wcs = WCS(header).celestial
    prefix = "Z" if header.get("ZIMAGE") else ""
    width, height = (header[f"{prefix}NAXIS{i}"] for i in (1, 2))

    def read(i):
        return np.asarray(
            torchfits.read_subset(str(path), i, 0, 0, width, height), dtype=np.float32
        )

    y = read(index)
    good = np.isfinite(y)
    if "weight_hdu" in cfg:
        w = read(cfg["weight_hdu"])
        good &= np.isfinite(w) & (w > 0)
    else:
        if header["EXTNAME"].lower().strip() != cfg["detector"]:
            raise ValueError("wrong CCD")
        left, right, bottom, top = cfg["data_section_1based"]
        good[: bottom - 1] = False
        good[top:] = False
        good[:, : left - 1] = False
        good[:, right:] = False
        good &= (y > 0) & (y < header["SATURATE"])
    return np.where(good, y, 0), good, wcs


def sample(frame, world, sigma):
    # Only reference images are interpolated. Normalize over valid support.
    y, weight, wcs = frame
    xy = wcs.all_world2pix(world, 0)
    valid = (weight > 0).astype("f4")
    if sigma:
        valid = ndimage.gaussian_filter(valid, sigma, mode="constant")
        y = ndimage.gaussian_filter(y, sigma, mode="constant")

    def project(a):
        return ndimage.map_coordinates(
            a, xy[:, ::-1].T, order=1, mode="constant"
        ).reshape(WIDTH, WIDTH)

    norm = project(valid)
    return np.where(norm > 0.99, project(y) / np.maximum(norm, 0.99), np.nan)


def read_frames(work, g, external):
    cfg = json.loads(MANIFEST.read_text())
    visits = fields.inputs(work, g)
    decam = [fields.pilot._read_chip(root, v, cfg["decam_ccd"]) for root, v in visits]
    extra = [read_reference(external, cfg["references"][k]) for k in KEYS[2:]]
    return decam + extra


def project(frames, j):
    hst = frames[-1]
    ctr = hst[2].all_pix2world(
        [[(hst[0].shape[1] - 1) / 2, (hst[0].shape[0] - 1) / 2]], 0
    )
    y, w, wcs = frames[j]
    origin = np.rint(wcs.all_world2pix(ctr, 0)[0]).astype(int) - WIDTH // 2
    row, col = np.indices((WIDTH, WIDTH))
    u, v = col + origin[0], row + origin[1]
    if min(origin) < 0 or u.max() >= y.shape[1] or v.max() >= y.shape[0]:
        raise ValueError("target boundary")
    target = np.where(w[v, u] > 0, y[v, u], np.nan)
    world = wcs.all_pix2world(np.column_stack((u.ravel(), v.ravel())), 0)
    refs = {
        key: sample(frames[idx], world, sigma)
        for key, idx, sigma in zip(
            KEYS, (1 - j, 2, 3, 4), (0, 0, 0.7, 3.3), strict=True
        )
    }
    return target, refs, origin


# 42-row gaps leave room for reference convolution and interpolation.
STRIPS = ((20, 15), (377, 6), (545, 9))
MODELS = dict(
    repeat=("other_r",),
    blue=("g",),
    cfht=("cfht",),
    hst=("hst",),
    external=("cfht", "hst"),
    blue_cfht=("g", "cfht"),
    blue_hst=("g", "hst"),
    no_repeat=("g", "cfht", "hst"),
    decam=("other_r", "g"),
    r_cfht=("other_r", "cfht"),
    r_hst=("other_r", "hst"),
    decam_cfht=("other_r", "g", "cfht"),
    decam_hst=("other_r", "g", "hst"),
    joint=KEYS,
)
GUARDS = dict(
    guarded_external=("cfht", "hst", "external"),
    guarded_hst=("repeat", "hst", "r_hst"),
    guarded_cfht=("repeat", "cfht", "r_cfht"),
    guarded_joint=("repeat", "no_repeat", "joint"),
)
RIDGE = (1e-7, 1e-5, 1e-3, 1e-1, 1.0, 10.0)


def registration_map(a, b, start):
    """Subpixel tile matches and a full affine correction in target pixels."""
    from scipy.signal import fftconvolve

    points = []
    offsets = []
    size = 64
    for y in range(SEARCH, len(a) - size - SEARCH + 1, 56):
        for x in range(SEARCH, a.shape[1] - size - SEARCH + 1, size):
            tile = a[y : y + size, x : x + size]
            cut = b[y - SEARCH : y + size + SEARCH, x - SEARCH : x + size + SEARCH]
            cross = fftconvolve(cut, tile[::-1, ::-1], mode="valid")
            i, j = np.unravel_index(cross.argmax(), cross.shape)
            if min(i, j, 2 * SEARCH - i, 2 * SEARCH - j) == 0:
                continue
            peak = cross[i, j]
            norm = np.linalg.norm(tile) * np.linalg.norm(
                cut[i : i + size, j : j + size]
            )
            if norm <= 0 or peak < 0.25 * norm:
                continue

            def adjust(left, right):
                return 0.5 * (right - left) / (2 * peak - left - right)

            offsets.append(
                [
                    i - SEARCH + adjust(cross[i - 1, j], cross[i + 1, j]),
                    j - SEARCH + adjust(cross[i, j - 1], cross[i, j + 1]),
                ]
            )
            points.append([1.0, start + y + (size - 1) / 2, x + (size - 1) / 2])
    if len(points) < 6 or np.linalg.matrix_rank(points) < 3:
        raise ValueError("insufficient affine constraints")
    matrix = np.linalg.lstsq(points, offsets, rcond=None)[0]
    return matrix, len(points)


def register(target, ref, *, affine=False):
    """Use only the training strip, including for estimating the intensity scale."""
    from scipy.signal import fftconvolve

    start, n = STRIPS[0]

    def clipped(y):
        y = y[start : start + n * SIDE].astype(float)
        center = np.nanmedian(y)
        scale = np.nanmedian(np.abs(y - center))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("insufficient registration support")
        a = np.nan_to_num(np.clip((y - center) / scale, -3, 3))
        return np.where(np.isfinite(y), a - ndimage.gaussian_filter(a, 5), 0.0)

    a, b = clipped(target), clipped(ref)
    if affine:
        matrix, count = registration_map(a, b, start)
        grid = np.indices(ref.shape)
        shift = matrix[0, :, None, None] + np.einsum("ij,ihw->jhw", matrix[1:], grid)
        # The first gap is 42 rows. Bound the warp on both sides, plus
        # two 5-pixel stencils, bilinear support and a 0.7-pixel prefilter.
        if np.abs(shift[0]).max() > 12:
            raise ValueError("registration crosses the split guard")
        aligned = ndimage.map_coordinates(ref, grid + shift, order=1, cval=np.nan)
        return aligned, dict(affine_yx=matrix.tolist(), ties=count)
    cross = fftconvolve(b, a[::-1, ::-1], mode="full")
    r, c = np.array(a.shape) - 1
    scores = cross[r - SEARCH : r + SEARCH + 1, c - SEARCH : c + SEARCH + 1]
    shift = np.array(np.unravel_index(scores.argmax(), scores.shape)) - SEARCH
    if np.abs(shift).max() == SEARCH or abs(shift[0]) > 12:
        raise ValueError("registration maximum on search boundary")
    aligned = ndimage.shift(ref, -shift, order=0, cval=np.nan)
    return aligned, dict(integer_yx=shift.tolist())


def tiles(target, refs):
    """Use identical complete support for all methods within a target visit."""
    aligned, shifts = {}, {}
    for k in KEYS:
        aligned[k], shifts[k] = register(target, refs[k], affine=k == "cfht")
    full = np.logical_and.reduce([np.isfinite(t) for t in aligned.values()])
    usable = ndimage.minimum_filter(
        full, 2 * RADIUS + 1, mode="constant"
    ) & np.isfinite(target)
    positions = [[], [], []]
    for fold, (row, n) in enumerate(STRIPS):
        for y in range(row, row + n * SIDE, SIDE):
            for x in range(23, WIDTH - SIDE - RADIUS, SIDE):
                if usable[y : y + SIDE, x : x + SIDE].all():
                    positions[fold].append((y, x))
        if not positions[fold]:
            raise ValueError("empty spatial partition")
    return aligned, shifts, [np.array(p) for p in positions]


def design(y, refs, at):
    """Contrast within each independent stamp profiles out a free sky level."""

    def center(bundle):
        a = bundle.astype(np.float64)
        return (a - a.mean(1, keepdims=True)).reshape(-1, a.shape[2])

    row, col = np.indices((SIDE, SIDE)).reshape(2, -1)
    y0, x0 = at[:, 0, None], at[:, 1, None]
    r, c = y0 + row, x0 + col
    b = center(y[r, c, None]).ravel()
    x = []
    for k in KEYS:
        v = np.lib.stride_tricks.sliding_window_view(refs[k], (2 * RADIUS + 1,) * 2)
        block = v[r - RADIUS, c - RADIUS].reshape(len(at), len(row), -1)
        x.append(center(block))
    return np.column_stack(x), b


def moments(y, refs, positions, scale=None):
    g = None
    for a in range(0, len(positions), 24):
        x, b = design(y, refs, positions[a : a + 24])
        xp = np.column_stack((x, b))
        m = xp.T @ xp
        g = m if g is None else g + m
    g /= len(positions) * SIDE**2
    if scale is None:
        scale = np.r_[np.sqrt(np.diag(g)[:-1]), 1.0]
    if not (np.isfinite(scale) & (scale > 0)).all():
        raise ValueError("invalid feature scale")
    return g / scale[:, None] / scale[None, :], scale


def fit(train, valid, keys, *, order=KEYS):
    """Per-instrument transfer filters using training and validation moments."""
    from scipy.linalg import solve

    index = np.arange(len(train) - 1).reshape(len(order), -1)
    use = index[[order.index(k) for k in keys]].ravel()
    gram = train[np.ix_(use, use)]
    best = None
    for ridge in RIDGE:
        theta = np.zeros(len(train))
        theta[-1] = -1
        theta[use] = solve(
            gram + ridge * np.eye(len(use)), train[use, -1], assume_a="pos"
        )
        mse = theta @ valid @ theta
        if best is None or mse < best[0]:
            best = (mse, ridge, theta[:-1])
    return best


def probe(residual):
    """Noiseless target-only injection. Return error relative to the added flux."""
    # Include the unknown local DC in the flux fit. The references are
    # unchanged by a transient in the target, including training and masks.
    side = int(np.sqrt(residual.shape[1]))
    y, x = np.indices((side, side)) - side // 2
    p = np.exp(-4 * np.log(2) * (x * x + y * y) / 4.5**2).ravel()
    p /= p.sum()
    contrast = p - p.mean()
    flux = 1000.0
    return ((residual + flux * p) @ contrast) / (contrast @ contrast) - flux


def stats(err):
    return dict(
        pixel_rms=float(np.sqrt(np.mean(err**2))),
        median_tile_rms=float(np.median(np.sqrt(np.mean(err**2, axis=1)))),
        median_abs_pixel=float(np.median(np.abs(err))),
        probe_rms=float(np.sqrt(np.mean(probe(err) ** 2))),
        median_abs_probe=float(np.median(np.abs(probe(err)))),
        p90_abs_probe=float(np.quantile(np.abs(probe(err)), 0.9)),
        mean_probe=float(probe(err).mean()),
    )


def blend(valid, anchor, extended):
    """Least-squares multiplier in [0,1] on the extra prediction, held validation only."""
    start = np.r_[anchor, -1.0]
    step = np.r_[extended - anchor, 0.0]
    power = step @ valid @ step
    if power <= 0:
        return 0.0
    return float(np.clip(-(step @ valid @ start) / power, 0, 1))


def reliability(anchor, auxiliary, scale):
    """Reduce the auxiliary contribution where the references disagree."""
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError("invalid reference disagreement scale")
    return scale / (scale + np.mean((auxiliary - anchor) ** 2, axis=1, keepdims=True))


def calibrate_guard(anchor, auxiliary, joint, truth):
    """Fit one bounded multiplier on validation tiles, after attenuation."""
    scale = float(np.median(np.mean((anchor - auxiliary) ** 2, axis=1)))
    step = reliability(anchor, auxiliary, scale) * (joint - anchor)
    power = np.sum(step**2)
    gain = (
        0.0
        if power == 0
        else float(np.clip(np.sum(step * (truth - anchor)) / power, 0, 1))
    )
    return dict(scale=scale, gain=gain)


def predict(target, aligned, positions, frozen, scale):
    # Limit the number of materialized sliding windows. The target supplies
    # only the scoring vector and never enters the predictor columns.
    machine = np.column_stack([f[2] for f in frozen.values()]) / scale[:-1, None]
    preds = []
    truth = []
    for start in range(0, len(positions), 24):
        x, y = design(target, aligned, positions[start : start + 24])
        preds.append(x @ machine)
        truth.append(y)
    values = np.concatenate(preds)
    return (
        {k: values[:, i].reshape(-1, SIDE**2) for i, k in enumerate(frozen)},
        np.concatenate(truth).reshape(-1, SIDE**2),
    )


def compare(target, refs, origin):
    aligned, shifts, positions = tiles(target, refs)
    print("samples", list(map(len, positions)), shifts, flush=True)
    train, scale = moments(target, aligned, positions[0])
    valid, _ = moments(target, aligned, positions[1], scale)
    frozen = {k: fit(train, valid, keys) for k, keys in MODELS.items()}
    alpha = blend(valid, frozen["repeat"][2], frozen["joint"][2])
    control, labels = predict(target, aligned, positions[1], frozen, scale)
    gates = {
        key: calibrate_guard(control[a], control[b], control[j], labels)
        for key, (a, b, j) in GUARDS.items()
    }
    prediction, y = predict(target, aligned, positions[2], frozen, scale)
    coefficients = {}
    for key, (a, b, j) in GUARDS.items():
        weight = gates[key]["gain"] * reliability(
            prediction[a], prediction[b], gates[key]["scale"]
        )
        coefficients[key] = weight.ravel().tolist()
        prediction[key] = prediction[a] + weight * (prediction[j] - prediction[a])
    errors = dict(level=y)
    for key, p in prediction.items():
        errors[key] = y - p
    errors["blend"] = errors["repeat"] + alpha * (errors["joint"] - errors["repeat"])
    blocks = positions[2][:, 1] // 100
    base = errors["repeat"]
    scores = {}
    for key, e in errors.items():
        info = stats(e)
        if key in frozen:
            info.update(
                validation_rms=float(np.sqrt(frozen[key][0])), ridge=frozen[key][1]
            )
        deletions = [
            np.sqrt(np.mean(e[blocks != b] ** 2))
            - np.sqrt(np.mean(base[blocks != b] ** 2))
            for b in np.unique(blocks)
        ]
        info.update(
            delete_column_delta_rms=[float(min(deletions)), float(max(deletions))],
            blocks=len(deletions),
        )
        scores[key] = info
        print(
            key,
            round(info["pixel_rms"], 2),
            round(info["probe_rms"], 2),
            round(info["median_abs_probe"], 2),
            flush=True,
        )
    records = dict(
        top_left_xy=[(p[:, ::-1] + origin).tolist() for p in positions],
        coefficients=coefficients,
        test_sse={k: (e**2).sum(1).tolist() for k, e in errors.items()},
        probe_error={k: probe(e).tolist() for k, e in errors.items()},
        filters={
            k: (f[2] / scale[:-1])
            .reshape(len(KEYS), 2 * RADIUS + 1, 2 * RADIUS + 1)
            .tolist()
            for k, f in frozen.items()
        },
    )
    return (
        dict(
            origin_xy=origin.tolist(),
            joint_weight=alpha,
            calibration=gates,
            shifts_yx=shifts,
            counts=list(map(len, positions)),
            scores=scores,
        ),
        records,
        errors,
    )


def run(work, g, external, out):
    frames = read_frames(work, g, external)
    results, records = {}, {}
    for j in (0, 1):
        v = str(fields.VISITS[j])
        results[v], records[v], _ = compare(*project(frames, j))
    out.mkdir(exist_ok=False, parents=True)
    digest = repeat._write_gzip(out / "tiles.json.gz", records)
    info = dict(
        subject=identify_subject(),
        script_sha256=sha256(Path(__file__)),
        input_sha256=sha256(MANIFEST),
        decam_sha256=sha256(fields.MANIFEST),
        extractor_sha256=sha256(Path(fields.__file__)),
        pilot_sha256=sha256(Path(fields.pilot.__file__)),
        tiles_sha256=digest,
        results=results,
        models=MODELS,
        guard_order=GUARDS,
        filter_order=KEYS,
        side=SIDE,
        radius=RADIUS,
        search=SEARCH,
        strips=STRIPS,
        ridge=RIDGE,
        scope="Spatially held native DECam differential signal. One common footprint. Flux probe is a noiseless Gaussian addition, FWHM 4.5 native pixels, 1000 counts, fixed position and free constant. Column deletions relative to repeat. No stellar catalog, shared absolute flux or static source completeness claim.",
    )
    (out / "scores.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "g", "external", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
