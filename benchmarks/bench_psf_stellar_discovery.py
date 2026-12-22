"""Measure the effect of searching for neighbors without a source catalogue."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr
import torch

from torchsky.catalogs import CrowdedFieldExposure, fit_crowded_field
from torchsky.map.operators.epsf import GaussianPixelResponse, NativePixelStamp
from torchsky_harness.subject import identify_subject, sha256


def discover(pixels, sigma, variance, limit):
    """Only detector geometry, noisy pixels, estimated variance and calibrated widths enter."""
    assert pixels.shape == (21, 21)
    y, x = torch.meshgrid(
        torch.arange(-10, 11, dtype=torch.float64),
        torch.arange(-10, 11, dtype=torch.float64),
        indexing="ij",
    )
    grid = torch.stack((x, y), dim=-1)
    stamp = NativePixelStamp(torch.from_numpy(pixels), torch.from_numpy(variance), grid)
    exposure = CrowdedFieldExposure(
        stamp, GaussianPixelResponse(torch.from_numpy(sigma))
    )
    result = fit_crowded_field(
        [exposure],
        grid[2:-2, 2:-2].reshape(-1, 2),
        max_sources=limit,
        min_delta_chi2=25.0,
        max_trial_seeds=1,
        candidate_batch_size=64,
        max_refinement_steps=24,
    )
    order = torch.argsort(result.flux, descending=True)
    return result.positions_xy[order].numpy(), result.flux[order].numpy()


def simulate(rng, flux, blend):
    center = rng.uniform(-1.25, 1.25, 2)
    angle = rng.uniform(0, 2 * np.pi)
    sigma = rng.uniform(1.45, 2.1, 2)
    neighbor = center + 5 * np.array([np.cos(angle), np.sin(angle)])
    positions = np.stack([center, neighbor]) if blend else center[None]
    counts = flux * np.array([1, 0.2] if blend else [1.0])
    edge = np.arange(-10.5, 11.5)
    x, y = np.diff(
        ndtr((edge - positions[:, :, None]) / sigma[:, None]), axis=-1
    ).transpose(1, 0, 2)
    signal = (counts[:, None, None] * x[:, None, :] * y[:, :, None]).sum(0)
    pixels = rng.poisson(400 + signal) + rng.normal(0, 5, signal.shape)
    # Estimate photon noise from the noisy image itself. This deliberately
    # avoids revealing the true catalogue through a noiseless weight map.
    variance = 25 + pixels.clip(min=400)
    return pixels, sigma, variance, positions


def score(rows):
    pos = []
    flux = []
    missed = extra = recovered = 0
    for truth, total, found, counts in rows:
        if not len(counts):
            missed += 1
            continue
        pos.append(float(np.linalg.norm(found[0] - truth[0])))
        flux.append(float(counts[0] / total - 1))
        if len(truth) == 2 and len(counts) > 1:
            recovered += int(np.min(np.linalg.norm(found[1:] - truth[1], axis=1)) <= 1)
        extra += int(len(counts) > len(truth))
    return dict(
        scenes=len(rows),
        missing_primary=missed,
        excess_count_scenes=extra,
        companion_within_one_pixel=recovered if len(rows[0][0]) == 2 else None,
        primary_rms_fraction=float(np.sqrt(np.mean(np.square(flux)))) if flux else None,
        primary_bias_fraction=float(np.mean(flux)) if flux else None,
        primary_position_rms_pixel=float(np.sqrt(np.mean(np.square(pos))))
        if pos
        else None,
    )


def trial(seed=9601, count=32):
    rng = np.random.default_rng(seed)
    scores = {}
    for total in (5000, 500000):
        for blend in (False, True):
            estimates = {1: [], 3: []}
            for _ in range(count):
                image, widths, noise, positions = simulate(rng, total, blend)
                for limit, rows in estimates.items():
                    found, counts = discover(image, widths, noise, limit)
                    rows.append((positions, total, found, counts))
            name = f"{total}_{'pair' if blend else 'single'}"
            scores[name] = {
                str(limit): score(rows) for limit, rows in estimates.items()
            }
            print(name, scores[name], flush=True)
    return dict(
        seed=seed,
        scenes_per_case=count,
        sky_electrons=400,
        read_sigma_electrons=5,
        companion_fraction=0.2,
        separation_pixels=5,
        design="21 by 21 native pixels, exact calibrated Gaussian widths. Search the central 17 by 17 integer grid and refine continuously. Free constant sky. Primary is the brightest detection. No input positions or true noise map. Contrasts are source limits one and three.",
        threshold_delta_chi2=25,
        estimates=scores,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    subject = identify_subject()
    package = Path(subject["import_path"]).parent
    report = dict(
        subject=subject,
        script_sha256=sha256(Path(__file__)),
        crowded_sha256=sha256(package / "catalogs/crowded.py"),
        epsf_sha256=sha256(package / "map/operators/epsf.py"),
        **trial(),
    )
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
