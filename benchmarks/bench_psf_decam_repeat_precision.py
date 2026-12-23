"""Estimate a native residual scale on separate stars before repeat photometry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import ndtri
import torch
from torchsky_harness.subject import identify_subject, sha256

from benchmarks import bench_psf_decam_joint_calibration as joint
from benchmarks import bench_psf_detector_injections as injection
from benchmarks.bench_psf_decam_learned_background import solve
from benchmarks.bench_psf_decam_residual_sky import scene, tensor

NU = 4
UPDATES = 6
GUARD_ARCSEC = 10
ARMS = ("shape", "learned", "student", "learned_student")


def estimate_scale(y, weight, design):
    """Empirical absolute residual scale per visit and pixel, in noise units."""
    if not bool(torch.isfinite(weight).all() and (weight > 0).all()):
        raise ValueError("calibration requires finite positive weights")
    root = weight.sqrt()
    q, r = torch.linalg.qr(design * root[..., None], mode="reduced")
    if not bool((torch.linalg.matrix_rank(r) == r.shape[-1]).all()):
        raise ValueError("rank-deficient calibration")
    dof = 1 - q.square().sum(-1)
    if not bool((dof > torch.finfo(q.dtype).eps * design.shape[-2]).all()):
        raise ValueError("unit leverage pixel")
    white = (root * y)[..., None]
    error = (white - q @ (q.mT @ white)).squeeze(-1) / dof.sqrt()
    scale = torch.quantile(error.abs(), 0.5, dim=0) / float(ndtri(0.75))
    if not torch.isfinite(scale).all():
        raise ValueError("nonfinite empirical scale")
    return scale.clamp_min(1)


def measure(y, w, design, scale, arm):
    """Fit each visit independently. Robust fits start at the Gaussian optimum."""
    if arm not in ARMS:
        raise ValueError("unknown precision arm")
    base = w / scale.square() if "learned" in arm else w
    weights = base
    for step in range(1 + (UPDATES if "student" in arm else 0)):
        coeff = solve(
            design.flatten(0, 1), y.flatten(0, 1), weights.flatten(0, 1)
        ).reshape(*y.shape[:2], -1)
        if step < UPDATES and "student" in arm:
            err = y - (design @ coeff[..., None])[..., 0]
            weights = base / (NU + base * err.square())
    return coeff[..., 0].numpy()


def fit_repeats(y, w, p, gain, *, plane):
    """Accumulate the exact local weighted design in triangular form.

    For each pair use [light, nuisance, response, observation]. Left
    orthogonal transformations preserve the squared residual at *every*
    candidate calibration, even when the response multiplies a free flux.
    Include the observation in QR to retain the residual norm.
    """
    rows = []
    ratio = p.new_tensor([1, gain])[None, :, None, None]
    for data, weight, profile in zip(
        y.split(32), w.split(32), p.split(32), strict=True
    ):
        light = profile[..., None] * ratio
        local = joint.separate(joint.local_design(profile, plane))
        modes = joint.separate(joint.shape_modes(profile)) * ratio
        power = (weight * data.square()).sum((1, 2), keepdim=True)
        full = torch.cat((light, local, modes, data[..., None]), -1)
        weighted = full * (weight / power).sqrt()[..., None]
        rows.append(torch.linalg.qr(weighted.flatten(1, 2), mode="r").R)
    block = torch.cat(rows)
    target = block[..., -1]
    fit = joint.fit_shared_response(
        target,
        block[..., :-9],
        block[..., -9:-1].unsqueeze(-2),
        inverse_variance=torch.ones_like(target),
        max_steps=joint.STEPS,
    )
    return dict(
        coefficients=fit.response.reshape(2, 4).tolist(), loss=fit.loss_history.tolist()
    )


def calibration(work, cache, cards):
    parent = joint.parent
    groups, _, _, held_rows, mesh, _ = parent.load(
        work,
        cards / "20261211_decam_r_repeat",
        cache,
        cards / "20261212_psf_residual_learning/decam",
    )
    train = {k: dict(s, held=~s["held"]) for k, s in groups.items()}
    pairs, rows = parent.repeat.match(train)

    def gather(records, idx, name):
        return parent.pair_rows(
            records, idx, {k: s[name][s["held"]] for k, s in records.items()}
        )

    def unit(records, idx):
        return parent.repeat.pilot._coordinates(
            gather(records, idx, "world").reshape(-1, 2)
        )

    # Both visits of each matched calibration source must clear every scored
    # source in both visits. The guard is wider than two stamp half-diagonals.
    dist = cKDTree(unit(groups, held_rows)).query(unit(train, rows))[0].reshape(-1, 2)
    gap = 7200 * np.rad2deg(np.arcsin(dist.min(1) / 2))
    keep = gap > GUARD_ARCSEC
    if len(keep) != 925 or not keep.any():
        raise ValueError("changed calibration split")
    profiles = parent.pair_rows(
        train, rows, {k: mesh[k][v["held"]] for k, v in train.items()}
    )
    a = scene(profiles[keep].reshape(-1, 21, 21), True).reshape(-1, 2, 441, 6)
    y, w = [
        tensor(gather(train, rows, name)[keep]).flatten(2)
        for name in ("mesh", "weight")
    ]
    scale = estimate_scale(y, w, a)
    ref = measure(y, w, a, scale, "shape")
    ratio = ref[:, 1] / ref[:, 0]
    if not (np.isfinite(ref) & (ref > 0)).all():
        raise ValueError("invalid training photometry")
    gain = float(np.median(ratio))
    return scale, dict(
        guard_arcsec=GUARD_ARCSEC,
        nearest_arcsec=float(gap[keep].min()),
        accepted=int(keep.sum()),
        original=len(keep),
        scale=scale.tolist(),
        first=pairs["first"][keep].tolist(),
        second=pairs["second"][keep].tolist(),
        gain=gain,
        responses={
            name: fit_repeats(y, w, a[..., 0], gain, plane=use)
            for name, use in (("mesh", False), ("plane", True))
        },
    )


def synthetic(scale):
    """Reuse the independent pixel-integral generator. No fitted profile as truth."""
    _, truth = injection.simulate(seed=2026121319, chips=4, training=8, reserved=48)

    def gather(key):
        return np.stack(
            [np.concatenate([truth[v, c][key] for c in range(4)]) for v in (0, 1)], 1
        )

    a = scene(gather("aligned").reshape(-1, 21, 21), True).reshape(-1, 2, 441, 6)
    result = {}
    for name in ("clean", "blended"):
        y = tensor(gather(name)).flatten(2)
        w = tensor(gather(name + "_w")).flatten(2)
        result[name] = {}
        for arm in ARMS:
            error = measure(y, w, a, scale, arm) / gather("flux") - 1
            result[name][arm] = dict(
                stamps=int(error.size),
                rms=float(np.sqrt(np.mean(error**2))),
                median_bias=float(np.median(error)),
                p90_abs=float(np.quantile(abs(error), 0.9)),
            )
    return result


def run(work, cache, fits, cards):
    scale, cal = calibration(work, cache, cards)
    y, w, profiles, chips, inputs = joint.load(work, cache, fits, cards)
    for label, record in cal["responses"].items():
        profiles["trained_" + label] = joint.apply(
            profiles["torchsky_mesh"], tensor(record["coefficients"])
        )
    scores = {}
    for name, p in profiles.items():
        design = scene(p.reshape(-1, 21, 21), True).reshape(-1, 2, 441, 6)
        scores[name] = {}
        for arm in ARMS:
            flux = measure(y, w, design, scale, arm)
            mag = joint.parent.delta(flux)
            fixed = 1000 * (mag + 2.5 * np.log10(cal["gain"]))
            stats = joint.parent.repeat._summary(mag, chips)
            scores[name][arm] = dict(
                **stats,
                flux=flux.tolist(),
                frozen_rms_mmag=float(np.sqrt(np.mean(fixed**2))),
                frozen_median_abs_mmag=float(np.median(abs(fixed))),
            )
            print(
                name,
                arm,
                stats["rms_mag"] * 1000,
                stats["median_abs_mag"] * 1000,
                flush=True,
            )
    return dict(
        subject=identify_subject(),
        diagnostics=check_tails(y, scores, inputs),
        inputs=inputs,
        training=cal,
        script_sha256={
            p.name: sha256(p)
            for p in map(Path, (__file__, joint.__file__, injection.__file__))
        },
        scores=scores,
        simulation=synthetic(scale),
        student_df=NU,
        updates=UPDATES,
    )


def check_tails(y, scores, inputs):
    """Keep every pair and compare the largest residuals with direct apertures."""

    def residual(counts):
        m = joint.parent.delta(np.asarray(counts))
        return 1000 * (m - np.median(m))

    values = {name: residual(group["shape"]["flux"]) for name, group in scores.items()}
    ordered = np.argsort(-abs(values["unit_huber"]))[:3]
    stars = [
        dict(index=int(i), first=inputs["first"][i], second=inputs["second"][i])
        for i in ordered
    ]
    arms = {}
    for name, z in values.items():
        arms[name] = dict(
            top_indices=np.argsort(-abs(z))[:3].tolist(),
            selected_mmag=z[ordered].tolist(),
            squared_share=float(z[ordered] @ z[ordered] / (z @ z)),
        )
    apertures = {}
    for size in (7, 13, 21):
        inside = joint.GRID.abs().amax(-1) <= size // 2
        z = residual(y[:, :, inside].sum(-1))
        apertures[str(size)] = z[ordered].tolist()
    return dict(
        selection="three largest absolute centered unit_huber shape differences",
        stars=stars,
        shape=arms,
        mesh_aperture_mmag=apertures,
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
