"""Measure low-photon blend recovery with spatially varying frame PSFs."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr
import torch
from torchsky.map.operators.epsf import GaussianPixelResponse
from torchsky_harness.subject import identify_subject

from .bench_psf_trippy import write_json


SEED = 20261205
N_FRAMES = 64
SIZE = 17
SKY = 0.015
GUIDE_E = 2500.0
PRIMARY_E = 2.4
COMPANION_RATES = (0.22, 0.5, 0.85)
FALSE_ALARM_CEILING = 0.1
N_DEVELOPMENT = 48
N_EVALUATION = 24
METHODS = ("field_conditioned", "field_averaged", "phase_coadded", "lucky_frames")
XY = np.moveaxis(np.indices((SIZE, SIZE), dtype=float)[::-1], 0, -1)
CENTER = np.array([SIZE // 2, SIZE // 2], dtype=float)
GUIDE_ORDER = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]])
PHASE = (1 + np.cos(2 * np.pi * np.arange(N_FRAMES) / 16)) / 2


def field_weights(position):
    return (1 + GUIDE_ORDER * position).prod(-1) / 4


def reference_profile(center, sigma):
    delta = (XY - center[..., None, None, :]) / sigma[..., None, None, :]
    half = 0.5 / sigma[..., None, None, :]
    return (ndtr(delta + half) - ndtr(delta - half)).prod(-1)


def simulate(split, index, budget, injected):
    """Use separate random blocks for development and the paired evaluation."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED, split, index]))
    local_field = rng.uniform(-0.94, 0.94, 2)
    tiptilt = rng.normal(0, 0.36, (N_FRAMES, 1, 2))
    differential = rng.normal(0, 0.53, (N_FRAMES, 4, 2))
    corner_shifts = tiptilt + differential + 0.55 * GUIDE_ORDER
    width = rng.uniform(0.69, 1.49, (N_FRAMES, 4, 2))
    guides = rng.poisson(
        SKY + GUIDE_E * reference_profile(CENTER + corner_shifts, width)
    )
    weights = field_weights(local_field)
    true_shift = weights @ corner_shifts
    true_width = weights @ width
    theta = rng.uniform(0, 2 * np.pi)
    positions = np.array([CENTER + rng.uniform(-0.48, 0.48, 2)] * 2)
    separation = (1.15, 1.65)[index % 2]
    positions[1] += separation * np.array([np.cos(theta), np.sin(theta)])
    template = reference_profile(positions[:, None] + true_shift, true_width)
    truth_rates = PRIMARY_E * template[0]
    if injected:
        truth_rates += (budget * (0.5 + PHASE))[:, None, None] * template[1]
    frames = rng.poisson(SKY + truth_rates)
    return frames, guides, local_field, positions, separation


def learn_guide_states(guides):
    # A bright guide samples the integrated profile. These pixel moments
    # approximate the optical variances after the unit pixel's 1/12 variance.
    net = guides - SKY
    total = net.sum(axis=(-2, -1))
    local = XY - CENTER
    shift = np.einsum("...ij,ijc->...c", net, local) / total[..., None]
    second = np.einsum("...ij,ijc->...c", net, local**2) / total[..., None]
    variance = second - shift**2 - 1 / 12
    if np.any(variance <= 0):
        raise ValueError("guide moments must yield a positive width")
    return shift, np.sqrt(variance)


def native_design(positions, shifts, widths):
    offsets = torch.from_numpy(XY[None] - positions[:, None, None, :])
    profile = torch.stack(
        [
            GaussianPixelResponse(torch.from_numpy(width))(
                offsets - torch.from_numpy(delta)
            )
            for delta, width in zip(shifts, widths, strict=True)
        ]
    ).numpy()
    peak = PHASE[:, None, None]
    return np.stack(
        (profile[:, 0], profile[:, 1] * peak, profile[:, 1] * (1 - peak)), axis=-1
    )


def fit_rates(counts, design, sky):
    """Profile an independent Poisson model with a nonnegative source rate."""
    design = design.reshape(-1, design.shape[-1])
    sky = np.broadcast_to(sky, counts.shape).ravel()
    observed = counts.ravel()
    hits = observed > 0
    event = design[hits] / sky[hits, None]
    photons = observed[hits]
    expectation = design.sum(axis=0)

    def objective(parameters):
        relative_rate = event @ parameters
        return (
            float(expectation @ parameters - photons @ np.log1p(relative_rate)),
            expectation - (photons / (1 + relative_rate)) @ event,
        )

    result = minimize(
        objective,
        np.full(design.shape[-1], 0.5),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0, None)] * design.shape[-1],
        options={"ftol": 1e-11, "gtol": 1e-6, "maxls": 50},
    )
    _, gradient = objective(result.x)
    projected_gradient = np.where(result.x > 1e-9, gradient, gradient.clip(max=0))
    if not np.isfinite(result.fun) or (
        not result.success
        and np.abs(projected_gradient).max() > 1e-6 * expectation.max()
    ):
        raise RuntimeError(f"burst likelihood fit failed: {result.message}")
    return result.x, float(result.fun)


def fit_methods(frames, guides, position, sources):
    shift, widths = learn_guide_states(guides)
    weights = field_weights(position)
    width = weights @ widths
    field = native_design(sources, weights @ shift, width)
    averaged = native_design(sources, shift.mean(axis=1), widths.mean(axis=1))
    groups = np.argsort(PHASE).reshape(8, -1)
    lucky = np.argsort(width.prod(-1))[: N_FRAMES // 3]
    rows = {}
    for name, data, design, sky in (
        ("field_conditioned", frames, field, SKY),
        ("field_averaged", frames, averaged, SKY),
        (
            "phase_coadded",
            frames[groups].sum(axis=1),
            field[groups].sum(axis=1),
            SKY * groups.shape[1],
        ),
        ("lucky_frames", frames[lucky], field[lucky], SKY),
    ):
        _, null_loss = fit_rates(data, design[..., :1], sky)
        (primary, peak, trough), fitted_loss = fit_rates(data, design, sky)
        rows[name] = {
            "likelihood_ratio": max(0.0, 2 * (null_loss - fitted_loss)),
            "companion_e_per_frame": float((peak + trough) / 2),
            "periodic_amplitude_e_per_frame": float((peak - trough) / 2),
            "primary_e_per_frame": float(primary),
        }
    return rows


def evaluate():
    def measure(split, index, budget, injected):
        frames, guides, field, sources, separation = simulate(
            split, index, budget, injected
        )
        return {
            "budget_e_per_frame": budget,
            "injected": injected,
            "separation_px": separation,
            "field_xy": field.tolist(),
            "positions_xy": sources.tolist(),
            "frames_sha256": hashlib.sha256(frames.astype("<i8").tobytes()).hexdigest(),
            "guides_sha256": hashlib.sha256(guides.astype("<i8").tobytes()).hexdigest(),
            "models": fit_methods(frames, guides, field, sources),
        }

    development = [measure(0, i, 0.0, False) for i in range(N_DEVELOPMENT)]
    thresholds = {
        name: float(
            np.quantile(
                [row["models"][name]["likelihood_ratio"] for row in development],
                1 - FALSE_ALARM_CEILING,
                method="higher",
            )
        )
        for name in METHODS
    }
    testing = [
        measure(1, i, budget, injected)
        for i, (budget, injected) in enumerate(
            [(0.0, False)] * (2 * N_EVALUATION)
            + [
                (budget, True)
                for budget in COMPANION_RATES
                for _ in range(N_EVALUATION)
            ]
        )
    ]
    scores = {}
    for name, threshold in thresholds.items():
        blank = [row for row in testing if not row["injected"]]
        report = {
            "false_detections": sum(
                row["models"][name]["likelihood_ratio"] > threshold for row in blank
            ),
            "blank_trials": len(blank),
            "by_companion_rate": [],
        }
        for budget in COMPANION_RATES:
            rows = [
                row["models"][name]
                for row in testing
                if row["injected"] and row["budget_e_per_frame"] == budget
            ]
            amp_error = np.array(
                [row["periodic_amplitude_e_per_frame"] - 0.5 * budget for row in rows]
            )
            flux_error = np.array(
                [row["companion_e_per_frame"] - budget for row in rows]
            )
            report["by_companion_rate"].append(
                {
                    "companion_e_per_frame": budget,
                    "trials": len(rows),
                    "detections": sum(
                        row["likelihood_ratio"] > threshold for row in rows
                    ),
                    "median_absolute_flux_error_e_per_frame": float(
                        np.median(np.abs(flux_error))
                    ),
                    "median_absolute_amplitude_error_e_per_frame": float(
                        np.median(np.abs(amp_error))
                    ),
                }
            )
        scores[name] = report
    return {
        "subject": identify_subject(),
        "seed": SEED,
        "frames_per_burst": N_FRAMES,
        "scope": "Synthetic photon-counting blends with a known primary and a supplied companion trial position. Four contemporaneous guides have independent noise. Per-frame guide moments fit an elliptical axis-aligned PSF and its local field interpolation. The phase-coadded control retains exact summed native Poisson means in eight phase groups.",
        "thresholds": thresholds,
        "false_alarm_ceiling": FALSE_ALARM_CEILING,
        "scores": scores,
        "development": development,
        "evaluation": testing,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    summary = evaluate()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "score.json", summary)
