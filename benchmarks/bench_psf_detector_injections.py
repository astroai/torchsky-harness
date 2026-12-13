"""Test detector trends and calibration-star centring on independent analytic mixtures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr
import torch

from benchmarks import bench_psf_decam_detector_response as study
from torchsky_harness.subject import identify_subject, sha256

SEED = 481135


def mixture(phase, width, wing, coma):
    """Two rectangular Gaussian integrals with an exactly centred parent distribution."""
    edge = np.arange(-10.5, 11.5)

    def integrated(center, sigma):
        cdf = ndtr((edge - center[..., None]) / sigma[..., None])
        x, y = np.diff(cdf, axis=-1).transpose(1, 0, 2)
        return x[:, None, :] * y[:, :, None]

    core = integrated(phase - wing[:, None] * coma, width)
    tail = integrated(phase + (1 - wing[:, None]) * coma, 2.7 * width)
    return core * (1 - wing[:, None, None]) + tail * wing[:, None, None]


def simulate(seed=SEED, *, chips=8, training=96, reserved=32):
    """Render the same reserved primary with and without an unmodelled neighbour."""
    rng = np.random.default_rng(seed)
    groups, truth = {}, {}
    n = training + reserved
    held = np.arange(n) >= training
    background, read = 160.0, 5.0
    for visit in range(2):
        for chip in range(chips):
            xy = rng.uniform([13, 13], [2034, 4082], (n, 2))
            x, y = (xy / [1024, 2048] - 1).T
            # Opposite gradients on different detectors. Train and test positions
            # come from the same continuous field. Nominal centres have errors.
            s = (-1.0) ** (chip + visit)
            phase = xy - np.rint(xy)
            error = rng.normal(0.0, 0.12, (n, 2))
            at = phase + error
            width = np.stack(
                [
                    1.45 + 0.18 * visit + s * (0.21 * x + 0.09 * y * y),
                    1.72 - 0.14 * visit + s * (0.21 * y - 0.11 * x * y),
                ],
                axis=1,
            )
            wing = 0.075 + s * 0.035 * y
            coma = np.stack([s * (1.5 + y), -1.1 + x], axis=1)
            central = mixture(at, width, wing, coma)
            aligned = mixture(phase, width, wing, coma)
            angle = rng.uniform(0, 2 * np.pi, n)
            delta = np.stack([np.cos(angle), np.sin(angle)], 1) * rng.uniform(
                4.0, 8.0, (n, 1)
            )
            companion = mixture(at + delta, width, wing, coma)
            flux = rng.uniform(300000.0, 850000.0, (n, 1, 1))
            signal = central * flux
            noise_var = background + read**2
            clean = (
                rng.poisson(signal + background)
                - background
                + rng.normal(0, read, signal.shape)
            )
            added = 0.2 * flux * companion
            blended = clean + rng.poisson(added)
            contam = (rng.random(n) < 0.25) & ~held
            groups[visit, chip] = dict(
                xy=xy,
                held=held,
                mesh=np.where(contam[:, None, None], blended, clean),
                weight=1 / (noise_var + signal + contam[:, None, None] * added),
            )
            truth[visit, chip] = dict(
                aligned=aligned[held],
                error=error[held],
                flux=signal[held].sum((1, 2)),
                clean=clean[held],
                blended=blended[held],
                clean_w=1 / (noise_var + signal[held]),
                blended_w=1 / (noise_var + signal[held] + added[held]),
                contaminated=int(contam.sum()),
            )
    return groups, truth


def assess(predicted, truth):
    keys = sorted(truth)

    def gather(name):
        return np.concatenate([truth[k][name] for k in keys])

    def norm(p):
        return p / p.sum((1, 2), keepdims=True)

    p = np.concatenate([predicted[k] for k in keys]).astype(float)
    exact = gather("aligned")
    rel = np.linalg.norm(
        (norm(p) - norm(exact)).reshape(len(p), -1), axis=1
    ) / np.linalg.norm(norm(exact).reshape(len(p), -1), axis=1)
    summary = dict(
        psf_rms=float(np.mean(rel**2) ** 0.5),
        median_psf_error=float(np.median(rel)),
        mean_crop_loss=float(np.mean(1 - exact.sum((1, 2)))),
    )
    for mode in ("clean", "blended"):
        measured = study.measure(p, gather(mode), gather(mode + "_w"))
        error = measured["shift_xy"] - gather("error")
        summary[mode] = dict(
            position_rms_pixels=float(np.mean((error**2).sum(1)) ** 0.5)
        )
        for label in ("fixed", "shift", "shape"):
            frac = measured[label] / gather("flux") - 1
            summary[mode][label] = dict(
                rms=float(np.mean(frac**2) ** 0.5), bias=float(frac.mean())
            )
    return summary


def run(out):
    groups, truth = simulate()
    results = {
        "true_profile": assess({k: r["aligned"] for k, r in truth.items()}, truth)
    }
    for arm, config in study.CONFIGS.items():
        p, _ = study.response.train(groups, **config)
        results[arm] = assess(p, truth)
        print(arm, results[arm]["psf_rms"], results[arm]["clean"]["shape"], flush=True)
    report = dict(
        seed=SEED,
        training=sum(int((~s["held"]).sum()) for s in groups.values()),
        held=sum(int(s["held"].sum()) for s in groups.values()),
        blended_calibrators=sum(r["contaminated"] for r in truth.values()),
        scores=results,
        subject=identify_subject(),
        torch=torch.__version__,
        hashes={
            p.name: sha256(p)
            for p in (
                Path(__file__),
                Path(study.__file__),
                Path(study.response.__file__),
            )
        },
    )
    with out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
