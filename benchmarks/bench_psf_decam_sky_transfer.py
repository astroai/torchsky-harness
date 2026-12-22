"""Measure the incremental contribution of g to two r visits on all DECam chips."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from benchmarks import bench_psf_decam_field_covariance as calibration
from benchmarks import bench_psf_shared_bulge as transfer
from benchmarks import prepare_psf_decam_sky_fields as fields
from benchmarks.bench_psf_decam_residual_sky import repeat, tensor
from torchsky_harness.subject import identify_subject, sha256

SIDE = 13
TAPS = 5
KEYS = ("other_r", "g")
MODELS = dict(repeat=KEYS[:1], blue=KEYS[1:], joint=KEYS)


def aligned_design(pixels, xy, target):
    """Map reference cutouts to the target grid by their subpixel center phases."""
    values = tensor(pixels)
    order = [1 - target, 2]
    rows = len(values)
    phase = tensor(xy) - tensor(xy).round()
    translation = phase[:, order] - phase[:, target, None]
    # The 13x13 target and 5x5 taps leave two more pixels on each
    # reference edge for bicubic interpolation with offsets below one.
    extent = (SIDE + TAPS - 2) // 2
    coord = torch.arange(-extent, extent + 1, dtype=values.dtype)
    y, x = torch.meshgrid(coord, coord, indexing="ij")
    grid = torch.stack((x, y), -1) + translation.reshape(-1, 1, 1, 2)
    if bool((grid.abs() >= 9).any()):
        raise ValueError("reference boundary")
    ref = torch.nn.functional.grid_sample(
        values[:, order].reshape(-1, 1, 21, 21),
        grid / 10,
        mode="bicubic",
        align_corners=True,
    )
    design = (
        ref.unfold(2, TAPS, 1).unfold(3, TAPS, 1).reshape(rows, 2, SIDE**2, TAPS**2)
    )
    design = design.permute(0, 2, 1, 3).reshape(rows, SIDE**2, -1)
    y0 = (21 - SIDE) // 2
    b = values[:, target, y0 : y0 + SIDE, y0 : y0 + SIDE].reshape(rows, SIDE**2, 1)
    obs = torch.cat((design, b), 2)
    return (obs - obs.mean(1, keepdim=True)).numpy()


def solve(data, role):
    """Fit weights and select regularization strictly before scoring test patches."""

    def moments(k):
        a = data[role == k].reshape(-1, data.shape[2])
        return a.T @ a / len(a)

    train = moments(0)
    scale = np.r_[np.sqrt(np.diag(train)[:-1]), 1.0]
    if not (np.isfinite(scale) & (scale > 0)).all():
        raise ValueError("degenerate predictor")
    norm = scale[:, None] * scale[None, :]
    valid = moments(1) / norm
    frozen = {
        k: transfer.fit(train / norm, valid, keys, order=KEYS)
        for k, keys in MODELS.items()
    }
    alpha = transfer.blend(valid, frozen["repeat"][2], frozen["joint"][2])
    test = data[role == 2]
    y = test[:, :, -1]
    errors = {"level": y}
    for k, (_, _, theta) in frozen.items():
        errors[k] = y - test[:, :, :-1] @ (theta / scale[:-1])
    errors["blend"] = errors["repeat"] + alpha * (errors["joint"] - errors["repeat"])
    params = dict(
        joint_weight=alpha,
        ridge={k: f[1] for k, f in frozen.items()},
        filters={k: (f[2] / scale[:-1]).tolist() for k, f in frozen.items()},
    )
    return errors, params


def summary(e, b):
    """Keep all tiles and delete complete CCDs for the sensitivity analysis."""

    def rms(a):
        return np.sqrt((a**2).mean(axis=tuple(range(1, a.ndim))))

    def compare(x, y):
        delta = rms(x) - rms(y)

        def deleted(a):
            mse = rms(a) ** 2
            return np.sqrt((mse.sum() - mse) / (len(a) - 1))

        change = deleted(x) - deleted(y)
        return dict(
            improved_ccds=int((delta < 0).sum()),
            median_ccd_difference=float(np.median(delta)),
            delete_ccd_range=[float(change.min()), float(change.max())],
        )

    err = e.reshape(-1, SIDE**2)
    return dict(
        **transfer.stats(err),
        pixel_vs_repeat=compare(e, b),
        probe_vs_repeat=compare(
            transfer.probe(err).reshape(e.shape[:2]),
            transfer.probe(b.reshape(-1, SIDE**2)).reshape(b.shape[:2]),
        ),
    )


def run(sky, previous, out):
    meta = calibration.validate(sky, previous)
    errors = {v: {} for v in fields.VISITS[:2]}
    record = {}
    for c in fields.pilot.CHIPS:
        sample = calibration.load_chip(sky, c, meta)
        role = sample["role"]
        record[str(c)] = dict(
            world=sample["world"].tolist(),
            role=role.tolist(),
            separation=float(sample["distance_arcsec"].min()),
            models={},
        )
        for j, v in enumerate(fields.VISITS[:2]):
            data = aligned_design(sample["data"], sample["xy"], j)
            err, params = solve(data, role)
            record[str(c)]["models"][str(v)] = dict(
                **params,
                test_sse={k: (e**2).sum(1).tolist() for k, e in err.items()},
                probe_error={k: transfer.probe(e).tolist() for k, e in err.items()},
            )
            for k, e in err.items():
                errors[v].setdefault(k, []).append(e)
        print(c, flush=True)
    scores = {}
    for v, group in errors.items():
        ref = np.stack(group["repeat"])
        scores[v] = {k: summary(np.stack(seq), ref) for k, seq in group.items()}
        print(
            v, {k: round(q["pixel_rms"], 3) for k, q in scores[v].items()}, flush=True
        )
    out.mkdir(exist_ok=False, parents=True)
    digest = repeat._write_gzip(out / "measurements.json.gz", record)
    info = dict(
        subject=identify_subject(),
        script_sha256=sha256(Path(__file__)),
        sky_sha256=sha256(sky / "metadata.json"),
        transfer_sha256=sha256(Path(transfer.__file__)),
        validation_sha256=sha256(Path(calibration.__file__)),
        measurements_sha256=digest,
        models=MODELS,
        side=SIDE,
        taps=TAPS,
        scores=scores,
        scope="Independent transfer per CCD. Bicubic center translation neglects within-cutout WCS gradients. Native r contrast on central 13x13. Target-only probe adds a 1000 count Gaussian of FWHM 4.5 pixels with no new noise or mask changes. Training and scoring never use catalog fluxes.",
    )
    (out / "scores.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("sky", "previous", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
