"""Calibrate residual source discovery on nulls and score fresh injected scenes."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr
from scipy.stats import binomtest
from torch import Tensor
from torchsky.catalogs import (
    CrowdedFieldExposure,
    fit_crowded_field,
    profile_crowded_field,
)
from torchsky.map.operators.epsf import GaussianPixelResponse, NativePixelStamp

from benchmarks import bench_psf_crowded_prediction as protocol
from benchmarks.bench_psf_variable_blends import match_positions
from torchsky_harness.subject import identify_subject, sha256

GRID = protocol.wir.GRID


@dataclass(frozen=True)
class Scene:
    exposures: tuple[CrowdedFieldExposure, ...]
    positions: Tensor
    flux: Tensor
    held_incident: Tensor


def simulate(kind, index, seed):
    """Independent Gaussian-CDF pixel truth with fixed, known visit geometry."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    center = rng.uniform(-0.4, 0.4, 2)
    angle = rng.uniform(0, 2 * np.pi)
    if kind == "empty":
        positions, flux = np.empty((0, 2)), np.empty(0)
    elif isinstance(kind, float):
        companion = center + kind * np.array([np.cos(angle), np.sin(angle)])
        positions = np.stack((center, companion))
        flux = np.array([rng.uniform(1100, 1550), rng.uniform(125, 245)])
    else:
        positions, flux = center[None], np.array([rng.uniform(1100, 1550)])
    pattern = gaussian_filter(rng.standard_normal(GRID.shape[:2]), 1.0)
    pattern *= 7 / pattern.std()
    slopes = rng.uniform(-1.1, 1.1, (4, 2))
    phases = rng.uniform(-0.49, 0.49, (4, 2))
    exposures = []
    for j, shift in enumerate(phases):
        sigma = rng.uniform(0.72, 1.05) * np.array([1.0, rng.uniform(0.86, 1.13)])
        sigmas = np.array([sigma, 2.1 * sigma, 2.1 * sigma])
        wing = np.array([0.75, -0.45]) if kind == "asymmetric" else np.zeros(2)
        offset = GRID.numpy()[None, None] - (positions + shift)[:, None, None, None]
        offset = -np.abs(
            offset - np.stack((np.zeros(2), wing, -0.5 * wing))[None, :, None, None]
        )
        fractions = ndtr((offset + 0.5) / sigmas[None, :, None, None]) - ndtr(
            (offset - 0.5) / sigmas[None, :, None, None]
        )
        incident = np.einsum(
            "s,c,schw->hw", flux, [0.82, 0.06, 0.12], fractions.prod(-1)
        )
        noise = rng.normal(0, 8, incident.shape)
        if kind == "correlated":
            noise = noise + np.array([1.0, 0.85, 1.1, 0.9])[j] * pattern
        sky = rng.uniform(23, 36) + GRID.numpy() @ slopes[j]
        image = GRID.new_tensor(incident + sky + noise)
        variance = torch.full_like(image, 64)
        mask = np.ones(incident.shape, dtype=bool)
        mask[rng.integers(1, 14, 4), rng.integers(1, 14, 4)] = False
        stamp = NativePixelStamp(image, variance, GRID, torch.tensor(mask))
        core = GaussianPixelResponse(GRID.new_tensor(sigma))
        tail = GaussianPixelResponse(GRID.new_tensor(2.1 * sigma))

        def response(xy, core=core, tail=tail):
            return 0.82 * core(xy) + 0.18 * tail(xy)

        background = GRID.new_zeros((*GRID.shape[:2], 8))
        background[..., 2 * j : 2 * j + 2] = GRID
        dither = GRID.new_tensor(shift)
        exposures.append(
            CrowdedFieldExposure(
                stamp,
                response,
                lambda xy, shift=dither: xy + shift,
                background_templates=background,
            )
        )
    return Scene(
        tuple(exposures),
        GRID.new_tensor(positions),
        GRID.new_tensor(flux),
        GRID.new_tensor(incident),
    )


def trim(exposures, indices):
    """Select visits and the corresponding independent detector plane slopes."""
    from dataclasses import replace

    columns = [column for j in indices for column in (2 * j, 2 * j + 1)]
    return tuple(
        replace(
            exposures[j],
            background_templates=exposures[j].background_templates[..., columns],
        )
        for j in indices
    )


def propose(scene, cfg, bank):
    search = fit_crowded_field(
        trim(scene.exposures, (0, 1)),
        bank,
        min_delta_chi2=cfg["proposal_delta_chi2"],
        max_sources=cfg["max_sources"],
        max_refinement_steps=cfg["refinement_steps"],
        max_topology_steps=cfg["topology_steps"],
    )
    positions = search.positions_xy
    gains = torch.zeros(len(positions), dtype=positions.dtype)
    if not len(positions):
        return positions, gains, search.stop_reason
    confirmation = trim(scene.exposures, (2,))
    full = profile_crowded_field(confirmation, positions)
    for j in range(len(positions)):
        if full.flux[j] > 0:
            mask = torch.arange(len(positions)) != j
            drop = profile_crowded_field(confirmation, positions[mask])
            gains[j] = (drop.chi2 - full.chi2).clamp_min(0)
    return positions, gains, search.stop_reason


def maximum_false_gain(scene, positions, gains):
    real = set(match_positions(scene.positions, positions).values())
    return max(
        (float(gain) for j, gain in enumerate(gains) if j not in real), default=0
    )


def upper_order_statistic(values, alpha):
    """Finite-sample split-conformal upper threshold for strictly larger gains."""
    rank = math.ceil((len(values) + 1) * (1 - alpha))
    if rank > len(values):
        raise ValueError(
            "insufficient independent null draws for finite confirmation threshold"
        )
    return sorted(values)[rank - 1]


def confirm(scene, proposed, gains, threshold, stop):
    accepted = proposed[gains > threshold]
    matched = match_positions(scene.positions, accepted)
    training = trim(scene.exposures, (0, 1, 2))
    fit = profile_crowded_field(training, accepted)
    held = scene.exposures[3]
    centers = held.reference_to_detector(accepted)
    prediction = (
        held.response(GRID[None] - centers[:, None, None]) * fit.flux[:, None, None]
    ).sum(0)
    error = (prediction - scene.held_incident).norm()
    relative = float(error / scene.held_incident.norm()) if len(scene.flux) else None
    return {
        "true_sources": len(scene.flux),
        "proposals": len(proposed),
        "confirmed": len(accepted),
        "matched": len(matched),
        "false": len(accepted) - len(matched),
        "stop": str(stop),
        "held_scene_relative_l2": relative,
        "held_scene_rms_noise": float(error / GRID[..., 0].numel() ** 0.5 / 8),
        "flux_errors": {
            str(i): float((fit.flux[k] - scene.flux[i]) / scene.flux[i])
            for i, k in matched.items()
        },
        "signed_flux": fit.flux.tolist(),
        "positions": accepted.tolist(),
        "confirmation_gains": gains.tolist(),
        "negative_fitted": int((fit.flux < 0).sum()),
    }


def summarize(rows, area):
    false = [r["false"] for r in rows]
    misses = [r["true_sources"] - r["matched"] for r in rows]
    errors = [
        r["held_scene_relative_l2"]
        for r in rows
        if r["held_scene_relative_l2"] is not None
    ]
    photo = [r["flux_errors"]["1"] for r in rows if "1" in r["flux_errors"]]
    with_false = sum(n > 0 for n in false)
    interval = binomtest(with_false, len(rows)).proportion_ci()
    return {
        "windows": len(rows),
        "false_windows": with_false,
        "false_window_95_ci": [interval.low, interval.high],
        "false_sources": sum(false),
        "false_per_1000_px2_per_window": 1000 * sum(false) / (len(rows) * area),
        "missed_sources": sum(misses),
        "companions_found": len(photo)
        if any(r["true_sources"] == 2 for r in rows)
        else None,
        "companion_rmse_conditional": float(np.sqrt(np.mean(np.square(photo))))
        if photo
        else None,
        "median_held_scene_relative_l2": float(np.median(errors)) if errors else None,
        "median_held_scene_rms_noise": float(
            np.median([r["held_scene_rms_noise"] for r in rows])
        ),
    }


def run(output):
    settings = protocol.config()
    cfg = settings["synthetic"]
    axis = torch.linspace(
        -cfg["search_half_width_px"],
        cfg["search_half_width_px"],
        cfg["search_grid_side"],
        dtype=GRID.dtype,
    )
    bank = torch.cartesian_prod(axis, axis)
    area = (2 * cfg["search_half_width_px"]) ** 2
    calibration, rows = {}, {}
    for family, kind in enumerate(cfg["nulls"]):
        print("calibrating", kind, flush=True)
        calibration[kind] = []
        for j in range(cfg["calibration_draws_per_null"]):
            scene = simulate(kind, j, settings["seed"] + 1000 * family)
            xy, gains, _ = propose(scene, cfg, bank)
            calibration[kind].append(maximum_false_gain(scene, xy, gains))
    component = {
        k: upper_order_statistic(v, cfg["confirmation_alpha"])
        for k, v in calibration.items()
    }
    threshold = max(component.values())
    for kind in [*cfg["nulls"], *cfg["separations_px"]]:
        print("testing", kind, "threshold", threshold, flush=True)
        rows[str(kind)] = []
        for j in range(cfg["evaluation_draws_per_case"]):
            scene = simulate(kind, j, settings["seed"] + 1)
            xy, gains, stop = propose(scene, cfg, bank)
            rows[str(kind)].append(confirm(scene, xy, gains, threshold, stop))
    output.write_text(
        json.dumps(
            {
                "protocol": protocol.LOCK,
                "code_sha256": sha256(Path(__file__)),
                "subject": identify_subject(),
                "search_area_px2": area,
                "calibration_max_false_gains": calibration,
                "threshold_by_null": component,
                "confirmation_threshold": threshold,
                "scores": {k: summarize(v, area) for k, v in rows.items()},
                "attempts": rows,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
