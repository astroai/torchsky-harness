"""Fit data-only empirical PSFs to broadband pixels and score unseen passbands."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torchsky.catalogs import CrowdedFieldExposure, fit_crowded_field
from torchsky.map.operators.empirical_psf import EmpiricalNeuralPSF
from torchsky.map.operators.epsf import NativePixelStamp

from benchmarks.bench_psf_empirical_crowding import _score_catalogue
from benchmarks.bench_psf_empirical_transfer import (
    DETECTOR_SEEDS,
    FIELD_SIZE,
    _pixel_truth,
    _profile,
)
from torchsky_harness.subject import identify_subject, sha256

CASE = "synthetic-broadband-empirical-psf-v1"
SEED = 7093
STEPS = 260
FIT_ORDER = 7
TRUTH_ORDER = 28
FIT_CONFIG = {"knot_shape": (15, 15), "oversampling": 2, "hidden_features": 24}
TRAIN_BANDS = ((555, 63), (700, 70), (845, 70))
HELDOUT_BAND = (745, 88)
DITHERS = ((-0.30, 0.35), (0.23, -0.18), (0.48, 0.53))
SEARCH = {
    "min_delta_chi2": 50.0,
    "max_sources": 4,
    "candidate_batch_size": 24,
    "max_trial_seeds": 2,
    "max_refinement_steps": 20,
    "max_topology_steps": 1,
}
NOISE_E = 7.0


def _photon_weights(order, band, slope, bump):
    nodes, spacing = np.polynomial.legendre.leggauss(order)
    wave_nm = 700 + 200 * nodes
    band = np.asarray(band)
    center, width = np.moveaxis(band, -1, 0)
    transmission = np.exp(-0.5 * ((wave_nm[:, None] - center) / width) ** 2)
    continuum = (wave_nm[:, None] / 700) ** np.asarray(slope)
    broad_feature = (
        1 + np.asarray(bump) * np.exp(-0.5 * ((wave_nm - 760) / 95) ** 2)[:, None]
    )
    weights = spacing[:, None] * transmission * continuum * broad_feature
    return wave_nm, weights / weights.sum(axis=0)


def _truth(pixels, positions, band, slope, bump):
    waves, weights = _photon_weights(TRUTH_ORDER, band, slope, bump)
    return sum(
        np.broadcast_to(weight, (len(positions),))[:, None]
        * _pixel_truth(
            DETECTOR_SEEDS[-1], positions, pixels, np.full(len(positions), wave)
        )
        for wave, weight in zip(waves, weights, strict=True)
    )


def _integrated(model, pixels, centers, wave, weights, chromatic):
    if not chromatic:
        return model(pixels, centers, condition=wave.new_zeros(1))
    rank = max(pixels.ndim, centers.ndim)
    condition = wave.reshape((-1,) + (1,) * rank)
    fractions = model(pixels[None], centers[None], condition=condition)
    return (
        fractions * weights.reshape(weights.shape + (1,) * (rank - weights.ndim))
    ).sum(0)


def _stamps(rng, *, training):
    count = 72 if training else 24
    axis = np.arange(14, 51)
    grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    grid = grid[grid.sum(-1) % 2 == int(training)]
    anchor = grid[rng.choice(len(grid), count, replace=False)]
    phase = (
        rng.uniform(0.05, 0.46, (count, 2))
        if training
        else rng.uniform(-0.47, -0.05, (count, 2))
    )
    centers = anchor + phase
    axis = np.arange(-4, 5)
    offsets = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    pixels = anchor[:, None] + offsets
    if training:
        bands = np.tile(TRAIN_BANDS, (count // len(TRAIN_BANDS), 1))
        slope = rng.uniform(-4.0, 4.0, count)
        bump = rng.uniform(0.0, 0.8, count)
    else:
        bands = HELDOUT_BAND
        slope = np.repeat((-4.0, 4.0), count // 2)
        bump = np.tile((0.15, 0.65), count // 2)
    truth = _truth(pixels, centers, bands, slope, bump)
    flux = rng.uniform(12000, 22000, (count, 1))
    sky = rng.uniform(15, 60, (count, 1))
    mean = flux * truth + sky
    image = rng.poisson(mean) + rng.normal(0, 3.0, mean.shape)
    wave, weight = _photon_weights(FIT_ORDER, bands, slope, bump)
    return pixels, centers, (wave - 700) / 200, weight, image, truth


def _model(seed):
    bounds = torch.tensor([[0.0, 0.0], [FIELD_SIZE, FIELD_SIZE]])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return EmpiricalNeuralPSF(
            **FIT_CONFIG, condition_features=1, detector_bounds_xy=bounds
        )


def _fit(arrays, chromatic):
    pixels, centers, wave, weights, image, _ = (
        torch.as_tensor(value, dtype=torch.float32) for value in arrays
    )
    model = _model(SEED)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.025)
    for _ in range(STEPS):
        optimizer.zero_grad()
        prediction = _integrated(
            model, pixels, centers[:, None], wave, weights, chromatic
        )
        _, _, profiled = _profile(prediction, image)
        loss = ((profiled - image) / 18000).square().mean()
        loss.backward()
        optimizer.step()
    return model.eval().requires_grad_(False), float(loss.detach())


def _reserved_metrics(model, arrays, chromatic):
    pixels, centers, wave, weights, _, truth = (
        torch.as_tensor(value, dtype=torch.float32) for value in arrays
    )
    with torch.no_grad():
        prediction = _integrated(
            model, pixels, centers[:, None], wave, weights, chromatic
        )
    error = (prediction - truth).square()
    blue, red = error.chunk(2)
    return {
        "pixel_fraction_rmse": float(error.mean().sqrt()),
        "blue_pixel_fraction_rmse": float(blue.mean().sqrt()),
        "red_pixel_fraction_rmse": float(red.mean().sqrt()),
    }


@dataclass(frozen=True)
class _Response:
    model: EmpiricalNeuralPSF
    wave: torch.Tensor
    weights: torch.Tensor
    chromatic: bool

    def pixel_fractions(self, detector_xy, source_xy):
        return _integrated(
            self.model, detector_xy, source_xy, self.wave, self.weights, self.chromatic
        )


def _scene(center, slope, separation, seed):
    rng = np.random.default_rng(seed)
    xy = np.asarray(center)
    angle = rng.uniform(0, 2 * np.pi)
    half_pair = 0.5 * separation * np.array([np.cos(angle), np.sin(angle)])
    positions = xy + rng.uniform(-0.3, 0.3, 2) + np.stack((-half_pair, half_pair))
    flux = np.array([6700.0, 3900.0])
    axis = np.arange(-5, 6)
    lattice = xy + np.stack(np.meshgrid(axis, axis), axis=-1)
    stamps, signals = [], []
    for dither, sky in zip(DITHERS, (39.0, 54.0, 46.0), strict=True):
        truth = _truth(
            lattice.reshape(-1, 2), positions + dither, HELDOUT_BAND, slope, 0.22
        )
        signal = (flux @ truth).reshape(lattice.shape[:2])
        data = torch.tensor(
            signal + sky + rng.normal(0, NOISE_E, signal.shape), dtype=torch.float32
        )
        stamps.append(
            NativePixelStamp(
                data, torch.full_like(data, NOISE_E**2), data.new_tensor(lattice)
            )
        )
        signals.append(signal)
    return positions, flux, stamps, signals[-1]


def _recover(model, chromatic, center, slope, scene):
    positions, flux, stamps, heldout = scene
    wave, weights = _photon_weights(FIT_ORDER, HELDOUT_BAND, slope, 0.22)
    reference = stamps[0].data
    response = _Response(
        model,
        reference.new_tensor((wave - 700) / 200),
        reference.new_tensor(weights[:, 0]),
        chromatic,
    )
    exposures = [
        CrowdedFieldExposure(
            stamp, response, lambda xy, shift=reference.new_tensor(dither): xy + shift
        )
        for stamp, dither in zip(stamps[:2], DITHERS[:2], strict=True)
    ]
    axis = torch.arange(-2.5, 2.51, 0.5)
    search_xy = torch.cartesian_prod(axis, axis) + axis.new_tensor(center)
    fit = fit_crowded_field(exposures, search_xy, **SEARCH)
    with torch.no_grad():
        xy = fit.positions_xy + reference.new_tensor(DITHERS[-1])
        templates = response.pixel_fractions(
            stamps[-1].pixel_xy[None], xy[:, None, None]
        )
        prediction = torch.einsum("n,nyx->yx", fit.flux, templates).numpy()
    return {
        **_score_catalogue(positions, flux, fit.positions_xy.numpy(), fit.flux.numpy()),
        "heldout_signal_rmse_e": float(np.sqrt(np.mean((prediction - heldout) ** 2))),
        "stop_reason": fit.stop_reason,
    }


def run():
    source = identify_subject()
    training = _stamps(np.random.default_rng(SEED), training=True)
    reserved = _stamps(np.random.default_rng(SEED + 1), training=False)
    scenes = [
        (center, slope, separation, _scene(center, slope, separation, seed))
        for center, slope, separation, seed in (
            ((20, 23), -4.0, 1.35, SEED + 2),
            ((43, 40), +4.0, 1.65, SEED + 3),
        )
    ]
    digest = hashlib.sha256()
    for batch in (training, reserved):
        for array in batch:
            digest.update(np.asarray(array, dtype="<f8").tobytes())
    for xy, flux, stamps, truth in (scene[-1] for scene in scenes):
        for array in (xy, flux, *(stamp.data.numpy() for stamp in stamps), truth):
            digest.update(np.asarray(array, dtype="<f8").tobytes())
    results = {}
    for label, chromatic in (("chromatic", True), ("constant_condition", False)):
        model, loss = _fit(training, chromatic)
        results[label] = {
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "final_training_loss": loss,
            "reserved": _reserved_metrics(model, reserved, chromatic),
            "crowded": [
                _recover(model, chromatic, center, slope, scene)
                for center, slope, _, scene in scenes
            ],
        }
    return {
        "case": CASE,
        "subject": source,
        "implementation_sha256": sha256(Path(__file__)),
        "fixture_sha256": digest.hexdigest(),
        "protocol": {
            "seed": SEED,
            "wavelength_range_nm": (500, 900),
            "gaussian_training_passband_center_width_nm": TRAIN_BANDS,
            "gaussian_heldout_passband_center_width_nm": HELDOUT_BAND,
            "quadrature_truth_fit_orders": (TRUTH_ORDER, FIT_ORDER),
            "star_counts_train_reserved": (72, 24),
            "model_settings": FIT_CONFIG,
            "steps": STEPS,
            "crowded_search": SEARCH,
            "crowded_spectral_input": "Known common photon SED per scene, with source positions, fluxes and count inferred from pixels.",
            "dithers_fit_heldout": DITHERS,
        },
        "scenes": [
            {"patch_xy_pix": center, "photon_slope": slope, "separation_pix": sep}
            for center, slope, sep, _ in scenes
        ],
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(run(), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
