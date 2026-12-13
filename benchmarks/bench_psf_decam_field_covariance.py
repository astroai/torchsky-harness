"""Test learned sky covariances on locked DECam stellar repeats with free visit fluxes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.fft import dct
from scipy.special import ndtri

from benchmarks import bench_psf_decam_unresolved as base
from benchmarks import prepare_psf_decam_sky_fields as fields
from benchmarks.bench_psf_decam_residual_sky import ARMS, repeat, scene, tensor
from benchmarks.bench_psf_decam_unresolved_transfer import fit_weights
from benchmarks.diagnose_psf_decam_repeats import delta, pair_rows
from torchsky.catalogs import CrowdedFieldExposure, profile_crowded_field
from torchsky.map.operators.epsf import NativePixelStamp
from torchsky_harness.subject import identify_subject, sha256

DCT = dct(np.eye(21), axis=0, norm="ortho")
MODES = np.kron(DCT, DCT)[1:]
NAMES = ("mesh", "level", "separate", "joint", "nonnegative_level")


def validate(sky, previous):
    meta = json.loads((sky / "metadata.json").read_text())
    if (
        meta["script_sha256"] != sha256(Path(fields.__file__))
        or meta["pilot_sha256"] != sha256(Path(fields.pilot.__file__))
        or meta["manifest_sha256"] != sha256(fields.MANIFEST)
        or meta["parent_sha256"] != sha256(previous / "scores.json")
        or meta["sizes"] != list(fields.SIZES)
        or meta["visits"] != list(fields.VISITS)
        or set(meta["files"]) != {f"{c:02}.npz" for c in fields.pilot.CHIPS}
    ):
        raise ValueError("changed calibration or detector roster")
    return meta


def load_chip(sky, c, meta):
    p = sky / f"{c:02}.npz"
    if sha256(p) != meta["files"][p.name]:
        raise ValueError("sky patches changed")
    with np.load(p, allow_pickle=False) as f:
        sample = {k: f[k] for k in f.files}
    role, keep = fields.partition(sample["world"])
    if (
        not keep.all()
        or not np.array_equal(role, sample["role"])
        or not np.array_equal(np.bincount(role), fields.SIZES)
        or not (sample["distance_arcsec"] > fields.SEPARATION).all()
        or not np.isfinite(sample["data"]).all()
        or not (np.isfinite(sample["weight"]) & (sample["weight"] > 0)).all()
    ):
        raise ValueError("invalid sky support or split")
    return sample


def learn(sample):
    """Gaussian-equivalent core scales and cross-correlations, CCD by CCD."""
    use = sample["role"] == 0
    y = sample["data"][use, :2].astype(float).reshape(-1, 2, 441)
    w = sample["weight"][use, :2].astype(float).reshape(-1, 2, 441)
    coeff = y @ MODES.T
    noise = (1 / w).mean(0) @ (MODES**2).T

    def sigma(a):
        return np.median(np.abs(a - np.median(a, axis=0)), axis=0) / ndtri(0.75)

    scale = sigma(coeff)
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("degenerate mode")
    left, right = (coeff / scale).transpose(1, 0, 2)
    rho = np.clip((sigma(left + right) ** 2 - sigma(left - right) ** 2) / 4, -1, 1)
    power = np.zeros((len(MODES), 2, 2))
    power[:, 0, 0], power[:, 1, 1] = scale**2 - noise
    power[:, 0, 1] = power[:, 1, 0] = rho * scale.prod(0)
    values, vectors = np.linalg.eigh(power)
    # Nearest PSD correction after noise subtraction. Retain every positive
    # eigenvalue. An unmodelled off-diagonal noise term can still bias it.
    root = vectors * np.sqrt(np.maximum(values, 0))[:, None, :]
    cross = (
        MODES.T[None, :, :, None] * root.transpose(1, 0, 2)[:, None, :, :]
    ).reshape(2, 441, -1)
    cross = cross[:, :, np.any(cross != 0, axis=(0, 1))]
    separate = MODES.T[None, :, :] * np.linalg.norm(root, axis=2).T[:, None, :]
    if cross.shape[2] == 0:
        raise ValueError("no measured covariance")
    return tensor(separate), tensor(cross)


def observations(y, w, p, joint):
    basis = scene(p.clip(min=0), True).reshape(2, 21, 21, -1)
    result = []
    for j in range(2):
        stamp = NativePixelStamp(
            y[j], torch.where(w[j] > 0, w[j], 1).reciprocal(), base.PIXELS, w[j] > 0
        )
        psf = basis[j, ..., 0]
        modes = basis[j, ..., 1:]
        if joint:
            # Response multiplies mean flux. Opposite, signed PSF columns
            # multiply the difference. Neither amplitude is tied or penalized.
            columns = y.new_zeros((21, 21, 11))
            columns[..., 0] = (1 - 2 * j) * psf
            columns[..., 1 + j * 5 : 6 + j * 5] = modes
        else:
            columns = modes
        result.append(
            CrowdedFieldExposure(
                stamp, base.ShiftedProfile(psf), background_templates=columns
            )
        )
    return result


def paired(y, w, p, factors):
    fit = profile_crowded_field(
        observations(y, w, p, True),
        base.ORIGIN,
        covariance_factors=None
        if factors is None
        else list(factors.reshape(2, 21, 21, -1).unbind()),
    )
    mean = float(fit.flux[0])
    half = float(fit.background_coefficients[0])
    return np.array([mean + half, mean - half])


def marginal(y, w, p, factors):
    return np.array(
        [
            float(
                profile_crowded_field(
                    [e], base.ORIGIN, covariance_factors=[f.reshape(21, 21, -1)]
                ).flux[0]
            )
            for e, f in zip(observations(y, w, p, False), factors, strict=True)
        ]
    )


def measure(groups, profiles, pairs, indices, factors):
    def gather(v):
        return pair_rows(groups, indices, v)

    np.testing.assert_array_equal(pairs["first"][:, 0], pairs["second"][:, 0])
    chips = pairs["first"][:, 0]

    def pixels(name):
        return tensor(gather({k: s[name][s["held"]] for k, s in groups.items()}))

    y, w = pixels("mesh"), pixels("weight")
    p = gather(profiles)
    raw = scene(p.reshape(-1, 21, 21), True)
    output = np.empty((len(y), 2, len(NAMES)))
    for j, a in enumerate((raw, torch.cat((raw, torch.ones_like(raw[..., :1])), 2))):
        output[:, :, j] = base.cadence.original.solve(
            a, y.reshape(-1, 441), w.reshape(-1, 441)
        )[:, 0].reshape(-1, 2)
    for i, c in enumerate(chips):
        args = y[i], w[i], p[i]
        sep, cross = factors[c]
        output[i, :, 4] = paired(*args, None)
        output[i, :, 2] = marginal(*args, sep)
        output[i, :, 3] = paired(*args, cross)
    if not np.isfinite(output).all():
        raise ValueError("nonfinite stellar fluxes")
    return output


def score(data, chips):
    values = {k: data[:, :, j] for j, k in enumerate(NAMES)}
    scores = {}
    for key, v in values.items():
        s = dict(positive_pairs=int((v > 0).all(1).sum()))
        if (v > 0).all():
            d = delta(v)
            s.update(repeat._summary(d, chips))
            s.update(
                minus_mesh=repeat._difference(d, delta(values["mesh"]), chips[:, 0])
            )
        scores[key] = s
    return scores


def run(work, archive, cache, previous, sky, out):
    groups, profiles, pairs, indices, mesh, ref = base.cadence.load(
        work, archive, cache, previous
    )
    meta = validate(sky, previous)
    factors = {c: learn(load_chip(sky, c, meta)) for c in fields.pilot.CHIPS}
    print("trained all CCDs", flush=True)
    calibration = {k: dict(s, held=~s["held"]) for k, s in groups.items()}
    train, train_indices = repeat.match(calibration)
    training = measure(
        calibration,
        {k: mesh[k][s["held"]] for k, s in calibration.items()},
        train,
        train_indices,
        factors,
    )
    np.testing.assert_allclose(
        training[:, :, 4], training[:, :, 1], rtol=1e-9, atol=1e-8
    )
    weights = np.r_[fit_weights(training[:, :, :4]), 0.0]
    print("training", len(training), weights, flush=True)
    chips = np.column_stack([pairs[k][:, 0] for k in ("first", "second")])
    output, scores = {}, {}
    for arm in ARMS:
        values = measure(
            groups, {k: v[arm] for k, v in profiles.items()}, pairs, indices, factors
        )
        for j, original in enumerate(("mesh", "local_level")):
            np.testing.assert_allclose(
                values[:, :, j], ref["flux"][original][arm], rtol=1e-9, atol=1e-8
            )
        scores[arm] = score(values, chips)
        if arm == "torchsky_mesh":
            np.testing.assert_allclose(
                values[:, :, 4], values[:, :, 1], rtol=1e-9, atol=1e-8
            )
            flux = values @ weights
            change = delta(flux)
            scores[arm]["mixture"] = dict(
                **repeat._summary(change, chips),
                minus_mesh=repeat._difference(
                    change, delta(values[:, :, 0]), chips[:, 0]
                ),
            )
        print(arm, {k: v.get("rms_mag") for k, v in scores[arm].items()}, flush=True)
        output[arm] = values.tolist()
    out.mkdir(parents=True, exist_ok=False)
    digest = repeat._write_gzip(
        out / "matched.json.gz",
        dict(
            calibration=dict(**repeat._json_ready(train), flux=training.tolist()),
            test=dict(**repeat._json_ready(pairs), flux=output),
        ),
    )
    subject = identify_subject()
    info = dict(
        subject=subject,
        script_sha256=sha256(Path(__file__)),
        sky_sha256=sha256(sky / "metadata.json"),
        parent_sha256=sha256(previous / "scores.json"),
        matched_sha256=digest,
        model_order=NAMES,
        inputs={
            p.name: sha256(p)
            for p in (
                Path(base.__file__),
                Path(base.cadence.__file__),
                Path(fit_weights.__code__.co_filename),
                Path(subject["import_path"]).parent / "catalogs/crowded.py",
                Path(subject["import_path"]).parent
                / "map/operators/stellar_photometry.py",
            )
        },
        pairs=len(chips),
        training_pairs=len(training),
        weights=weights.tolist(),
        scores=scores,
        scope="Two r visits. Independent paired fluxes, independent shape coefficients, per-visit constants except for original mesh. Native empirical DCT covariance from disjoint raw sky. Separate and joint share identical within-visit covariance. Calibration-only convex combination for Torchsky.",
    )
    (out / "scores.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "archive", "cache", "previous", "sky", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
