"""Test the historical hybrid wavefront fit at fixed calibration pixels.

Re-run with a different optimizer seed to perturb both the initial coefficient
draw and the minibatch order. Use the same fixture and update budget for paired
comparisons, then use a new fixture to vary the stellar positions, colours,
and calibration noise together.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.bench_psf_wavediff import Q, SEED, SIZE, _sha, _write


def _read_fixture(directory):
    protocol = json.loads((directory / "protocol.json").read_text())
    input_path = directory / "input.npz"
    truth_path = directory / "truth.npy"
    for path, key in ((input_path, "input_sha256"), (truth_path, "truth_sha256")):
        if _sha(path) != protocol[key]:
            raise ValueError(f"{path} does not match the frozen fixture protocol")
    with np.load(input_path, allow_pickle=False) as archive:
        inputs = dict(archive)
    truth = np.load(truth_path, allow_pickle=False)
    if int(inputs.get("fixture_seed", SEED)) != protocol["rng_seed"]:
        raise ValueError("stellar inputs disagree with the protocol's fixture seed")
    if (
        inputs["train"].shape != (protocol["train"], SIZE, SIZE)
        or truth.shape != (protocol["reserved"], SIZE, SIZE)
        or len(inputs["positions"]) != protocol["train"] + protocol["reserved"]
    ):
        raise ValueError("stellar inputs disagree with the protocol's sample counts")
    return protocol, inputs, truth


def _held_star_metrics(pred, truth):
    import galsim

    from benchmarks.bench_psf_weak_lensing import _adaptive_shapes

    if pred.shape != truth.shape or not np.isfinite(pred).all():
        raise ValueError("wavefront fit did not predict every reserved star")
    if (pred < 0).any() or not np.allclose(pred.sum((-2, -1)), 1, atol=2e-6, rtol=0):
        raise ValueError("wavefront predictions broke the finite-stamp flux convention")
    truth_t, truth_e, _ = _adaptive_shapes(galsim, truth)
    fit_t, fit_e, _ = _adaptive_shapes(galsim, pred)

    def rms(values):
        return float(np.sqrt(np.mean(np.abs(values) ** 2)))

    return {
        "relative_pixel_rms": rms(pred - truth) / rms(truth),
        "fractional_size_rms": rms(fit_t / truth_t - 1),
        "ellipticity_rms": rms(fit_e - truth_e),
    }


def run(fixture, output, *, optimizer_seed, steps, polish_steps):
    import torch

    from benchmarks._psf_wavefront_fit import fit_wavefront

    protocol, inputs, truth = _read_fixture(fixture)
    output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    pred, fit = fit_wavefront(
        inputs,
        steps,
        pixel_samples=Q,
        stamp_size=SIZE,
        seed=optimizer_seed,
        residual=True,
        polish_steps=polish_steps,
    )
    wall_seconds = perf_counter() - start
    metrics = _held_star_metrics(pred, truth)
    predictions = output / "predictions.npy"
    np.save(predictions, pred, allow_pickle=False)
    noise_variance = protocol["training_noise_per_normalized_pixel"] ** 2
    _write(
        output / "score.json",
        {
            "protocol": protocol,
            "optimizer_seed": optimizer_seed,
            "calibration_noise_variance": noise_variance,
            "calibration_mse_over_noise_variance": (
                fit["calibration_mse_after_polish"] / noise_variance
            ),
            "metrics": metrics,
            "fit": fit,
            "predictions_sha256": _sha(predictions),
            "torch": torch.__version__,
            "torch_cpu_threads": torch.get_num_threads(),
            "wall_seconds": wall_seconds,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--optimizer-seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--polish-steps", type=int, default=16)
    args = parser.parse_args()
    if args.optimizer_seed < 0 or args.steps < 1 or args.polish_steps < 0:
        parser.error("require a nonnegative optimizer seed and a positive fit budget")
    run(
        args.fixture,
        args.output,
        optimizer_seed=args.optimizer_seed,
        steps=args.steps,
        polish_steps=args.polish_steps,
    )


if __name__ == "__main__":
    main()
