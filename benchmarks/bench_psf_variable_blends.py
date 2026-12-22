"""Predict held stellar fluxes from native training visits of simulated blends."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import ndtr
import torch
from torch import Tensor
from torchsky.catalogs import (
    CrowdedFieldExposure,
    fit_crowded_field,
    profile_crowded_field,
)
from torchsky.map.operators.epsf import GaussianPixelResponse, NativePixelStamp
from torchsky_harness.subject import identify_subject


SEED = 20261213
SIZE = 13
SEPARATIONS_PX = (0.95, 1.65, 2.6)
TRAIN_PHASE = (0.00, 0.07, 0.20, 0.31, 0.42, 0.56, 0.69, 0.79, 0.91)
HELD_PHASE = (0.11, 0.28, 0.62, 0.86)
MATCH_RADIUS_PX = 0.45
DISCOVERY_DELTA_CHI2 = 25.0
DISCOVERY_CAP = 4
CENTRAL_95_NORMAL = 1.959963984540054
NAMES = ("variable", "constant_companion")

PIXELS = np.moveaxis(np.indices((SIZE, SIZE), dtype=float)[::-1], 0, -1).copy()
SEARCH_AXIS = torch.arange(3.0, 9.01, 0.5, dtype=torch.float64)
SEARCH_XY = torch.cartesian_prod(SEARCH_AXIS, SEARCH_AXIS)


@dataclass(frozen=True)
class Scene:
    training: tuple[CrowdedFieldExposure, ...]
    positions: Tensor
    baseline: np.ndarray
    modes: np.ndarray
    held_truth: np.ndarray


@dataclass(frozen=True)
class Prediction:
    held_flux: np.ndarray
    held_sigma: np.ndarray
    amplitude: np.ndarray


def phase_design(phase):
    radians = 2 * np.pi * np.asarray(phase)
    return np.column_stack((np.cos(radians), np.sin(radians)))


def simulate(
    index,
    separation_px,
    *,
    noisy=True,
    seed=SEED,
    variable=0,
    train_phase=TRAIN_PHASE,
    held_phase=HELD_PHASE,
):
    """Pair seeing, dithers, latent fluxes and noise across separation cases."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    primary = (SIZE - 1) / 2 + rng.uniform(-0.45, 0.45, 2)
    angle = rng.uniform(0, 2 * np.pi)
    companion = primary + (separation_px or 0) * np.array(
        [np.cos(angle), np.sin(angle)]
    )
    positions = np.stack((primary, companion))
    primary_flux = rng.uniform(1500, 2200)
    baseline = primary_flux * np.array([1.0, rng.uniform(0.26, 0.55)])
    phase = rng.uniform(0, 1)
    modes = np.zeros((2, 2))
    fraction = rng.uniform(0.35, 0.60)
    if separation_px is None:
        positions, baseline, modes = positions[:1], baseline[:1], modes[:1]
    if variable is not None:
        modes[variable] = baseline[variable] * fraction * phase_design([phase])[0]
    training_flux = baseline + phase_design(train_phase) @ modes.T
    held_truth = baseline + phase_design(held_phase) @ modes.T

    exposures = []
    for flux in training_flux:
        shift = rng.uniform(-0.49, 0.49, 2)
        width = rng.uniform(0.80, 1.38) * np.array([1, rng.uniform(0.84, 1.16)])
        sky = rng.uniform(750, 1200)
        variance = np.broadcast_to(
            sky * (0.9 + 0.2 * PIXELS[..., 0] / (SIZE - 1)) + 25, PIXELS.shape[:2]
        ).copy()
        # Simulate independently of Torchsky's response. Reflect the CDF
        # interval away from the upper tail to retain small pixel integrals.
        delta = -np.abs(PIXELS[None] - (positions + shift)[:, None, None, :])
        fractions = (ndtr((delta + 0.5) / width) - ndtr((delta - 0.5) / width)).prod(-1)
        mean = sky + np.einsum("s,shw->hw", flux, fractions)
        noise = rng.normal(size=mean.shape) * np.sqrt(variance)
        stamp = NativePixelStamp(
            torch.from_numpy(mean + noise if noisy else mean),
            torch.from_numpy(variance),
            torch.from_numpy(PIXELS),
        )
        exposures.append(
            CrowdedFieldExposure(
                stamp,
                GaussianPixelResponse(torch.from_numpy(width)),
                lambda xy, dither=torch.from_numpy(shift): xy + dither,
            )
        )
    return Scene(
        tuple(exposures), torch.from_numpy(positions), baseline, modes, held_truth
    )


def source_modes(phase, positions):
    """Use both phase columns for every position, independent of source labels."""
    time = positions.new_tensor(phase_design(phase))
    count = len(positions)
    identity = torch.eye(count, dtype=positions.dtype, device=positions.device)
    return (identity[None, :, :, None] * time[:, None, None, :]).reshape(
        len(time), count, 2 * count
    )


def predict(training, positions, *, varying):
    fit_args = {"flux_modes": source_modes(TRAIN_PHASE, positions)} if varying else {}
    fit = profile_crowded_field(
        training, positions, return_flux_covariance=True, **fit_args
    )
    identity = torch.eye(len(positions), dtype=positions.dtype, device=positions.device)
    rows = identity.expand(len(HELD_PHASE), -1, -1)
    flux = fit.flux.expand(len(HELD_PHASE), -1)
    amplitude = torch.zeros_like(fit.flux)
    if varying:
        held_modes = source_modes(HELD_PHASE, positions)
        rows = torch.cat((rows, held_modes), dim=-1)
        flux = flux + held_modes @ fit.flux_mode_coefficients
        amplitude = fit.flux_mode_coefficients.reshape(-1, 2).norm(dim=-1)
    variance = torch.einsum("esk,kl,esl->es", rows, fit.flux_covariance, rows)
    return Prediction(flux.numpy(), variance.sqrt().numpy(), amplitude.numpy())


def match_positions(truth_xy, detected_xy):
    """Maximize the one-to-one match count within the fixed astrometric radius."""
    distance = torch.cdist(truth_xy, detected_xy).numpy()
    close = distance <= MATCH_RADIUS_PX
    penalty = 1 + len(truth_xy) * MATCH_RADIUS_PX
    truth_indices, detection_indices = linear_sum_assignment(
        np.where(close, distance, penalty)
    )
    return {
        int(i): int(j)
        for i, j in zip(truth_indices, detection_indices, strict=True)
        if close[i, j]
    }


def measure(scene, prediction, truth_index, prediction_index):
    true_flux = scene.held_truth[:, truth_index]
    delta = prediction.held_flux[:, prediction_index] - true_flux
    baseline = scene.baseline[truth_index]
    injected_amplitude = np.linalg.norm(scene.modes[truth_index])
    return {
        "relative_bias": float(delta.mean() / baseline),
        "relative_rmse": float(np.sqrt(np.mean(delta**2)) / baseline),
        "relative_amplitude_error": float(
            (prediction.amplitude[prediction_index] - injected_amplitude) / baseline
        ),
        "held_in_conditional_95": int(
            (
                np.abs(delta)
                <= CENTRAL_95_NORMAL * prediction.held_sigma[:, prediction_index]
            ).sum()
        ),
    }


def trial(scene):
    training = scene.training
    positions = scene.positions
    # Fit the same flexible light curve independently at each supplied position
    # while ignoring every other source in the patch.
    independent = [
        measure(scene, predict(training, position[None], varying=True), i, 0)
        for i, position in enumerate(positions)
    ]
    fits = {"independent_varying": independent}
    for name, varying in (("joint_static", False), ("joint_varying", True)):
        prediction = predict(training, positions, varying=varying)
        fits[name] = [measure(scene, prediction, i, i) for i in range(len(positions))]
    discovery, fits["discovered_varying"] = discover(scene)
    unmatched = len(discovery.positions_xy) - sum(
        row is not None for row in fits["discovered_varying"]
    )
    return fits, unmatched, discovery.stop_reason


def discover(
    scene, *, temporal_basis=None, max_topology_steps=0, allow_negative_visits=True
):
    fit_args = (
        {}
        if temporal_basis is None
        else {
            "temporal_basis": temporal_basis,
            "allow_negative_visits": allow_negative_visits,
        }
    )
    discovery = fit_crowded_field(
        scene.training,
        SEARCH_XY,
        min_delta_chi2=DISCOVERY_DELTA_CHI2,
        max_sources=DISCOVERY_CAP,
        max_trial_seeds=2,
        max_refinement_steps=20,
        max_topology_steps=max_topology_steps,
        **fit_args,
    )
    detected = discovery.positions_xy
    # Fix the entire training catalogue (including false detections) before
    # refitting its flux modes or looking at truth for evaluation.
    discovered = (
        predict(scene.training, detected, varying=True) if len(detected) else None
    )
    matches = match_positions(scene.positions, detected)
    return discovery, [
        measure(scene, discovered, i, matches[i]) if i in matches else None
        for i in range(len(scene.positions))
    ]


def summarize(rows):
    if not rows:
        return {"matched_scenes": 0, "scored_visits": 0}
    return {
        "matched_scenes": len(rows),
        "mean_relative_bias": float(np.mean([r["relative_bias"] for r in rows])),
        "relative_flux_rmse": float(
            np.sqrt(np.mean([r["relative_rmse"] ** 2 for r in rows]))
        ),
        "mean_relative_amplitude_error": float(
            np.mean([r["relative_amplitude_error"] for r in rows])
        ),
        "conditional_95_covered_visits": sum(r["held_in_conditional_95"] for r in rows),
        "scored_visits": len(rows) * len(HELD_PHASE),
    }


def paired_delta(deltas):
    if not deltas:
        return {"paired_scenes": 0}
    delta = np.array(deltas)
    resamples = np.random.default_rng(SEED).choice(
        delta, size=(2048, len(delta)), replace=True
    )
    return {
        "paired_scenes": len(delta),
        "mean_relative_rmse_difference": float(delta.mean()),
        "paired_scene_bootstrap_95_interval": np.quantile(
            resamples.mean(axis=1), [0.025, 0.975]
        ).tolist(),
    }


def evaluate_case(separation_px, n_scenes):
    all_fits, false_detections, stops = zip(
        *(trial(simulate(i, separation_px)) for i in range(n_scenes)), strict=True
    )
    methods = all_fits[0]
    names = NAMES[:1] if separation_px is None else NAMES
    models = {}
    comparisons = {}
    for method in methods:
        models[method] = {}
        comparisons[method] = {}
        for i, name in enumerate(names):
            keep = [fit for fit in all_fits if fit[method][i] is not None]
            models[method][name] = summarize([fit[method][i] for fit in keep])
            if method != "joint_varying":
                comparisons[method][name] = paired_delta(
                    [
                        fit[method][i]["relative_rmse"]
                        - fit["joint_varying"][i]["relative_rmse"]
                        for fit in keep
                    ]
                )
    return {
        "separation_px": separation_px,
        "scenes": n_scenes,
        "models": models,
        "paired_relative_rmse_differences_from_joint_varying": {
            key: value for key, value in comparisons.items() if value
        },
        "discovery": {
            "false_detections": sum(false_detections),
            "scenes_with_false_detections": sum(n > 0 for n in false_detections),
            "stop_reasons": dict(Counter(stops)),
        },
    }


def evaluate(n_scenes):
    return {
        "subject": identify_subject(),
        "seed": SEED,
        "train_phase": TRAIN_PHASE,
        "held_phase": HELD_PHASE,
        "patch_size_px": SIZE,
        "discovery_delta_chi2": DISCOVERY_DELTA_CHI2,
        "discovery_source_cap": DISCOVERY_CAP,
        "match_radius_px": MATCH_RADIUS_PX,
        "cases": [
            evaluate_case(separation, n_scenes)
            for separation in (None, *SEPARATIONS_PX)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=16, help="Scenes per case")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.scenes < 1:
        parser.error("--scenes must be positive")
    result = evaluate(args.scenes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
