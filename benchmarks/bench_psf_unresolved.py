"""Test blind detection above a common, unresolved stellar population."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from benchmarks import bench_psf_sbf as sbf
from benchmarks.bench_psf_structured_sky import threshold
from torchsky.catalogs import (
    CrowdedFieldExposure,
    fit_crowded_field,
    profile_crowded_field,
    surface_brightness_fluctuation_nll,
)
from torchsky.map.operators.epsf import NativePixelStamp
from torchsky_harness.subject import identify_subject, sha256

CAMERAS = (sbf.CAMERAS[0], replace(sbf.CAMERAS[1], width=1.42))
PIXELS = sbf._pixels(4)
CELLS = torch.from_numpy(sbf._pixels(14).reshape(-1, 2))
SEARCH = torch.from_numpy(sbf._pixels(3).reshape(-1, 2))
TRIALS = torch.cat(
    [torch.zeros(1, dtype=torch.float64), torch.logspace(1, 5, 33, dtype=torch.float64)]
)
NOISE = 10.0
FLUX = 320.0
DENSITY = 2.5
LIMITS = (5.0, 80.0)


def simulate(rng, count, signal):
    """Integrate independently drawn continuous star positions, shared across visits."""
    for _ in range(count):
        n = rng.poisson(29**2 * DENSITY)
        stars = rng.uniform(-14.5, 14.5, (n, 2))
        counts = np.exp(rng.uniform(*np.log(LIMITS), size=n))
        target = rng.uniform(-2.5, 2.5, (1, 2)) if signal else None
        frames = []
        for i, camera in enumerate(CAMERAS):
            h = sbf._render(PIXELS[..., None, :] - (stars + camera.shift), camera)
            data = h @ counts + (300 + 40 * i)
            if target is not None:
                data += FLUX * sbf._render(PIXELS - (target + camera.shift), camera)
            data += rng.normal(0, NOISE, data.shape)
            frames.append(
                NativePixelStamp(
                    torch.from_numpy(data),
                    torch.full(data.shape, NOISE**2, dtype=torch.float64),
                    torch.from_numpy(PIXELS),
                )
            )
        yield frames, None if target is None else torch.from_numpy(target)


def bind(frames, responses):
    return [
        CrowdedFieldExposure(
            stamp, response, lambda xy, d=stamp.data.new_tensor(cam.shift): xy + d
        )
        for cam, stamp, response in zip(CAMERAS, frames, responses, strict=True)
    ]


def calibrate_psfs(rng):
    responses = {"core": [], "wings": []}
    fits = {key: [] for key in responses}
    for camera in CAMERAS:
        stamp, positions = sbf._calibration(camera, rng)
        for key, family in (("core", "core"), ("wings", "power_law")):
            operator, details = sbf._calibrate(stamp, positions, family=family)
            responses[key].append(operator)
            fits[key].append(details)
    return responses, fits


def estimate(fields, responses):
    total = torch.zeros_like(TRIALS)
    for frames, _ in fields:
        total += surface_brightness_fluctuation_nll(
            bind(frames, responses), CELLS, torch.ones_like(CELLS[:, 0]), TRIALS
        )
    return dict(power=float(TRIALS[total.argmin()]), nll=total.tolist())


def search(exposures, options):
    fit = fit_crowded_field(
        exposures,
        SEARCH,
        max_sources=1,
        min_delta_chi2=1e-10,
        max_refinement_steps=6,
        max_trial_seeds=1,
        candidate_batch_size=len(SEARCH),
        **options,
    )
    if not len(fit.flux):
        return 0.0, None, None
    return float(fit.accepted_delta_chi2[0]), fit.positions_xy[0], float(fit.flux[0])


def measure(frames, position, responses, options):
    observations = bind(frames, responses)
    gain, loc, flux = search(observations, options)
    if position is None:
        return gain
    # The supplied-position control is separate from blind selection.
    fit = profile_crowded_field(
        observations, position, return_flux_covariance=True, **options
    )
    return dict(
        gain=gain,
        distance=None if loc is None else float((loc - position[0]).norm()),
        blind_flux=flux,
        forced_flux=float(fit.flux[0]),
        sigma=float(fit.flux_covariance[0, 0].sqrt()),
    )


def summarize(train, null, injected):
    cut = threshold(train, 0.05)
    selected = np.array([r["gain"] > cut for r in injected])
    correct = (
        np.array(
            [r["distance"] is not None and r["distance"] <= 0.75 for r in injected]
        )
        & selected
    )
    err = np.asarray([r["forced_flux"] for r in injected]) - FLUX
    sigma = np.asarray([r["sigma"] for r in injected])
    found = [r for i, r in enumerate(injected) if correct[i]]
    score = dict(
        cut=cut,
        false=int((np.asarray(null) > cut).sum()),
        correct=int(correct.sum()),
        wrong=int((selected & ~correct).sum()),
        missed=int((~selected).sum()),
        forced_rms=float(np.sqrt(np.mean(err**2)) / FLUX),
        forced_bias=float(err.mean() / FLUX),
        pull_rms=float(np.mean((err / sigma) ** 2) ** 0.5),
        coverage_95=float(np.mean(abs(err) <= 1.959963984540054 * sigma)),
        mean_sigma=float(sigma.mean()),
    )
    if found:
        score.update(
            conditional_blind_centroid_rms=float(
                np.mean([r["distance"] ** 2 for r in found]) ** 0.5
            ),
            conditional_blind_flux_rms=float(
                np.mean([(r["blind_flux"] / FLUX - 1) ** 2 for r in found]) ** 0.5
            ),
        )
    return score


def run(count=128, calibration=24, seed=412881):
    psf_rng, population, calibrate, null, targets = [
        np.random.default_rng(x) for x in np.random.SeedSequence(seed).spawn(5)
    ]
    responses, psfs = calibrate_psfs(psf_rng)
    fields = list(simulate(population, calibration, False))
    learned = {key: estimate(fields, ops) for key, ops in responses.items()}
    print("learned", {k: v["power"] for k, v in learned.items()}, flush=True)

    def evaluate(rng, signal):
        rows = {}
        for i, (frames, position) in enumerate(simulate(rng, count, signal)):
            for family, ops in responses.items():
                power = learned[family]["power"]
                for key, options in (
                    ("independent", {}),
                    (
                        "shared",
                        dict(
                            unresolved_xy=CELLS,
                            unresolved_variance=torch.full_like(CELLS[:, 0], power),
                        ),
                    ),
                ):
                    rows.setdefault(family + "_" + key, []).append(
                        measure(frames, position, ops, options)
                    )
            if (i + 1) % 32 == 0:
                print("injected" if signal else "null", i + 1, flush=True)
        return rows

    base = evaluate(calibrate, False)
    held = evaluate(null, False)
    injected = evaluate(targets, True)
    return dict(
        seed=seed,
        per_split=count,
        population_calibration=calibration,
        psfs=psfs,
        noise=NOISE,
        flux=FLUX,
        trials=TRIALS.tolist(),
        density=DENSITY,
        limits=LIMITS,
        truth_second_moment=DENSITY
        * (LIMITS[1] ** 2 - LIMITS[0] ** 2)
        / (2 * np.log(LIMITS[1] / LIMITS[0])),
        learned=learned,
        scores={k: summarize(base[k], held[k], injected[k]) for k in injected},
        draws=dict(calibration=base, null=held, signal=injected),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    subject = identify_subject()
    root = Path(subject["import_path"]).parent
    report = dict(
        subject=subject,
        script_sha256=sha256(Path(__file__)),
        inputs={
            p.name: sha256(p)
            for p in (
                Path(sbf.__file__),
                Path(sbf.__file__).with_name("bench_psf_structured_sky.py"),
                root / "catalogs/crowded.py",
                root / "map/operators/epsf.py",
            )
        },
        **run(),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
