"""Calibrate PSF corrections on paired repeats and test on disjoint detectors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torchsky.map.operators.stellar_photometry import (
    fit_shared_response,
    stellar_shape_modes,
)
from torchsky_harness.subject import identify_subject, sha256

from benchmarks import bench_psf_decam_detector_response as parent
from benchmarks.bench_psf_decam_learned_background import solve
from benchmarks.bench_psf_decam_residual_sky import GRID, scene, tensor
from benchmarks.bench_psf_decam_wing_transfer import ARMS, TEST, TRAIN

# Both visits of one object stay together. The two images have the same
# pointing to within a chip in this particular matched sample.
FOLDS = 4
STEPS = 4


def split(chips):
    if (
        chips.ndim != 2
        or chips.shape[1] != 2
        or not np.array_equal(chips[:, 0], chips[:, 1])
    ):
        raise ValueError("expected two visits with the same CCD for each star")
    fold = chips[:, 0] % FOLDS
    if len(np.unique(fold)) != FOLDS:
        raise ValueError("empty detector fold")
    return fold


def local_design(p, plane):
    """Two first differences per visit, optionally three sky terms as well."""
    b, e, n = p.shape
    modes = stellar_shape_modes(p.reshape(b * e, 21, 21)).reshape(b, e, 5, n)
    out = modes[:, :, :2].transpose(2, 3)
    if plane:
        sky = torch.cat((torch.ones_like(GRID[:, :1]), GRID), 1)
        out = torch.cat((out, sky.expand(b, e, n, 3)), dim=-1)
    return out


def shape_modes(p):
    """Two width corrections, shear and a ring of copies at four pixels."""
    b, e, n = p.shape
    grid = p.reshape(b * e, 21, 21)
    shape = stellar_shape_modes(grid)[:, 2:].flatten(2).mT
    pad = torch.nn.functional.pad(grid, (4, 4, 4, 4))
    blur = (
        pad[:, 4:-4, 8:] + pad[:, 4:-4, :-8] + pad[:, 8:, 4:-4] + pad[:, :-8, 4:-4]
    ) / 4
    # Signed, flux-conserving perturbation under the full-stamp convention.
    ring = blur - blur.sum((1, 2), keepdim=True) * grid
    return torch.cat((shape, ring.flatten(1)[..., None]), dim=-1).reshape(b, e, n, 4)


def fluxes(y, w, p, plane):
    design = torch.cat((p[..., None], local_design(p, plane)), dim=-1)
    f = solve(design.flatten(0, 1), y.flatten(0, 1), w.flatten(0, 1))[:, 0].reshape(
        len(y), 2
    )
    if not bool((torch.isfinite(f) & (f > 0)).all()):
        raise ValueError("nonpositive repeat flux, preserve failure in the benchmark")
    return f


def separate(columns):
    """Convert (batch, 2, pixels, L) to disjoint per-visit columns."""
    eye = torch.eye(2, dtype=columns.dtype)
    return (columns[..., None, :] * eye[None, :, None, :, None]).flatten(-2)


def calibrate(y, w, p, scale, *, plane, linked):
    # Separate local astrometric modes even in the common-flux fit.
    local = separate(local_design(p, plane))
    light = p[..., None]
    change = separate(shape_modes(p))
    if linked:
        gain = p.new_tensor([1, scale])[None, :, None, None]
        light = light * gain
        change = (change * gain).unsqueeze(-2)
    else:
        light = separate(light)
        change = (
            change.unsqueeze(-2) * torch.eye(2, dtype=p.dtype)[None, :, None, :, None]
        )
    nominal = torch.cat((light, local), -1).flatten(1, 2)
    # Give patches equal leverage in fractional squared pixel loss. We
    # do not interpret the resulting covariance as a noise covariance.
    power = (w * y.square()).sum((1, 2))
    if not bool((torch.isfinite(power) & (power > 0)).all()):
        raise ValueError("invalid training image power")
    weights = w.flatten(1) / power[:, None]
    result = fit_shared_response(
        y.flatten(1),
        nominal,
        change.flatten(1, 2),
        inverse_variance=weights,
        max_steps=STEPS,
    )
    return result.response.reshape(2, -1), result.loss_history


def apply(p, coeff):
    corrected = p + (shape_modes(p) * coeff[None, :, None, :]).sum(-1)
    torch.testing.assert_close(
        corrected.sum(-1), torch.ones_like(p[..., 0]), atol=2e-12, rtol=0
    )
    return corrected


def ring_prediction(y, w, p, f, scale, plane):
    """Transport only the other visit's amplitude, in both directions."""
    transported = f.flip(1) * f.new_tensor([1 / scale, scale])
    residual = y - p * transported[..., None]
    a = local_design(p, plane)
    fit = solve(
        a[:, :, TRAIN].flatten(0, 1),
        residual[:, :, TRAIN].flatten(0, 1),
        w[:, :, TRAIN].flatten(0, 1),
    ).reshape(len(y), 2, -1)
    held = residual[:, :, TEST] - (a[:, :, TEST] @ fit[..., None])[..., 0]
    return (w[:, :, TEST] * held.square()).mean(-1).sqrt()


def evaluate_arm(y, w, p, fold, *, plane, linked):
    # Only pre-existing calibrations and these arrays cross detector folds.
    flux = torch.empty_like(y[..., 0])
    ring = torch.empty_like(flux)
    scales = torch.empty_like(flux[:, 0])
    logs = []
    for j in range(FOLDS):
        train = fold != j
        held = ~train
        yt, wt, pt = y[train], w[train], p[train]
        base = fluxes(yt, wt, pt, plane)
        scale = float(torch.quantile(base[:, 1] / base[:, 0], 0.5))
        ph = p[held]
        record = dict(
            fold=j, training=int(train.sum()), held=int(held.sum()), scale=scale
        )
        if linked is not None:
            coeff, history = calibrate(yt, wt, pt, scale, plane=plane, linked=linked)
            record.update(coefficients=coeff.tolist(), loss=history.tolist())
            ph = apply(ph, coeff)
        flux[held] = fluxes(y[held], w[held], ph, plane)
        ring[held] = ring_prediction(y[held], w[held], ph, flux[held], scale, plane)
        scales[held] = scale
        logs.append(record)
    return flux.numpy(), ring.numpy(), scales.numpy(), logs


def summary(flux, ring, scales, chips):
    offsets = parent.delta(flux)
    mag = 1000 * (offsets + 2.5 * np.log10(scales))
    if not np.isfinite(ring).all() or not np.isfinite(mag).all():
        raise ValueError("incomplete prediction")
    return dict(
        rms_mmag=float(np.mean(mag**2) ** 0.5),
        median_abs_mmag=float(np.median(abs(mag))),
        p90_abs_mmag=float(np.quantile(abs(mag), 0.9)),
        bias_mmag=float(np.median(mag)),
        conventional=parent.repeat._summary(offsets, chips),
        median_weighted_ring_rms=np.median(ring, axis=0).tolist(),
        p90_weighted_ring_rms=np.quantile(ring, 0.9, axis=0).tolist(),
    )


def load(work, cache, fits, cards):
    groups, kernels, pairs, indices, *_ = parent.load(
        work,
        cards / "20261211_decam_r_repeat",
        cache,
        cards / "20261212_psf_residual_learning/decam",
    )
    model = fits / "unit_huber.npz"
    path = cards / "20261212_psf_detector_response/scores.json"
    record = json.loads(path.read_text())["fits"]["unit_huber"]
    if record["prediction_sha256"] != sha256(model) or record[
        "data_sha256"
    ] != parent.input_hash(groups):
        raise ValueError("changed Unit Huber calibration inputs or predictions")
    with np.load(model, allow_pickle=False) as file:
        for v, c in groups:
            kernels[v, c]["unit_huber"] = file[f"{v}/{c}"]
    chips = np.column_stack([pairs[k][:, 0] for k in ("first", "second")])
    if len(chips) != 301 or set(chips[:, 0]) != set(parent.repeat.pilot.CHIPS):
        raise ValueError("incomplete paired sample")
    split(chips)

    def pixels(name):
        values = {k: r[name][r["held"]] for k, r in groups.items()}
        return tensor(parent.pair_rows(groups, indices, values)).flatten(2)

    profiles = {}
    for name in ARMS:
        raw = parent.pair_rows(
            groups, indices, {k: v[name] for k, v in kernels.items()}
        )
        profiles[name] = scene(raw.reshape(-1, 21, 21), False).reshape(
            len(chips), 2, -1
        )
    y, w = pixels("mesh"), pixels("weight")
    if not (torch.isfinite(y).all() and torch.isfinite(w).all() and (w > 0).all()):
        raise ValueError("expected complete native stamps")
    evidence = dict(
        mesh_sha256=sha256(cache),
        unit_huber_sha256=sha256(model),
        parent_sha256=sha256(path),
        first=pairs["first"].tolist(),
        second=pairs["second"].tolist(),
    )
    return y, w, profiles, chips, evidence


def run(work, cache, fits, cards):
    y, w, profiles, chips, evidence = load(work, cache, fits, cards)
    fold = split(chips)
    scores = {}
    for name, p in profiles.items():
        scores[name] = {}
        for label, plane, linked in (
            ("mesh", False, None),
            ("plane", True, None),
            ("independent", True, False),
            ("joint", True, True),
            ("joint_mesh", False, True),
        ):
            f, r, s, logs = evaluate_arm(y, w, p, fold, plane=plane, linked=linked)
            stats = summary(f, r, s, chips)
            print(
                name,
                label,
                stats["rms_mmag"],
                stats["median_abs_mmag"],
                stats["median_weighted_ring_rms"],
                flush=True,
            )
            scores[name][label] = dict(
                **stats, folds=logs, flux=f.tolist(), ring=r.tolist()
            )
    return dict(
        subject=identify_subject(),
        script_sha256=sha256(Path(__file__)),
        inputs=evidence,
        steps=STEPS,
        fold=fold.tolist(),
        scores=scores,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "cache", "fits", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cards", type=Path, default=Path("benchmarks/scorecards"))
    args = parser.parse_args()
    result = run(args.work, args.cache, args.fits, args.cards)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as file:
        file.write(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
