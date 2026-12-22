"""Test photon-count calibration and spline support on reserved neural PSFs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from benchmarks.bench_piff_reserved_stars import FIELD_SIZE, SIZE, StarStamps
from benchmarks.bench_psf_matched_shapes import (
    _components,
    _fixture,
    _integrate,
    _measure,
    _score,
)
from torchsky.map.operators.empirical_psf import EmpiricalNeuralPSF
from torchsky_harness.subject import identify_subject, sha256

FIT_SEEDS = {"gaussian": 3807, "asymmetric_wings": 8279}
EVALUATION_SEEDS = {"gaussian": 43701, "asymmetric_wings": 59469}
STEPS = 240
LEARNING_RATE = 0.02
INCIDENT_PHOTONS = 12000
SUPPORTS = (19, 27)
PROBABILITY_FLOOR = 1e-12


def _reserved(fixture):
    rng = np.random.default_rng(EVALUATION_SEEDS[fixture])
    centers = rng.uniform(19.0, 77.0, size=(32, 2))
    x = np.arange(SIZE) - SIZE // 2
    grid = np.stack(np.meshgrid(x, x, indexing="xy"), axis=-1)
    detector_pixels = np.rint(centers)[:, None, None, :] + grid
    blank = StarStamps(centers, detector_pixels, np.empty((0, SIZE, SIZE)))
    truth = _integrate(blank, *_components(blank, fixture))
    return StarStamps(centers, detector_pixels, truth)


def _objective(model, data, kind):
    if kind == "least_squares":
        # Profile a freely fitted incident flux on each observed stamp.
        amplitude = (model * data).sum((-2, -1), keepdim=True) / model.square().sum(
            (-2, -1), keepdim=True
        )
        return (amplitude * model - data).square().mean()
    if kind != "photon_likelihood":
        raise ValueError(f"unrecognized objective {kind!r}")
    # Condition on the photon count in each recorded stamp. This profiles
    # the source scale in the background-free Poisson measurement model.
    probability = model + PROBABILITY_FLOOR
    probability = probability / probability.sum((-2, -1), keepdim=True)
    return -(data * probability.log()).sum((-2, -1)).mean()


def _fit(train, reserved, photon_counts, support, objective):
    def coords(stamps):
        return (
            torch.from_numpy(stamps.pixel_xy).double(),
            torch.from_numpy(stamps.center_xy)[:, None, None, :],
        )

    observed = torch.from_numpy(photon_counts).double()
    fractions = observed / observed.sum((-2, -1), keepdim=True)
    fit_coords = coords(train)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3473)
        model = EmpiricalNeuralPSF(
            knot_shape=(support, support),
            oversampling=2,
            hidden_features=24,
            detector_bounds_xy=observed.new_tensor([[0, 0], [FIELD_SIZE, FIELD_SIZE]]),
        )
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    for _ in range(STEPS):
        loss = _objective(model(*fit_coords), fractions, objective)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        fitted = model(*fit_coords)
        diagnostics = {
            "fitting_objective": float(_objective(fitted, fractions, objective)),
            "photon_fraction_outside_model_support": float(fractions[fitted == 0].sum())
            / len(fractions),
        }
        return model(*coords(reserved)).numpy(), diagnostics


def measure():
    results = {}
    for fixture, seed in FIT_SEEDS.items():
        # Generate an independent reserved sample after fixing objectives,
        # capacities, random seeds and update budget in this source file.
        train, _ = _fixture(fixture)
        counts = np.random.default_rng(seed).poisson(INCIDENT_PHOTONS * train.images)
        reserved = _reserved(fixture)
        truth = _measure(reserved, reserved.images)
        variants = {}
        for support in SUPPORTS:
            for objective in ("least_squares", "photon_likelihood"):
                prediction, diagnostics = _fit(
                    train, reserved, counts, support, objective
                )
                variants[f"{objective}_{support}"] = {
                    **_score(reserved, prediction, truth),
                    "training": diagnostics,
                }
        results[fixture] = {
            "calibration_stamps": len(train.images),
            "reserved_stamps": len(reserved.images),
            "reserved_centroids_xy": reserved.center_xy.tolist(),
            "truth_by_star": {k: v.tolist() for k, v in truth.items()},
            "predictions": variants,
        }
    return {
        "scope": "Background-free Poisson calibration on supplied star centroids. Independent noiseless native pixels provide reserved truth.",
        "subject": identify_subject(),
        "source_sha256": sha256(Path(__file__)),
        "protocol": {
            "incident_photons_per_stamp": INCIDENT_PHOTONS,
            "fit_seeds": FIT_SEEDS,
            "evaluation_seeds": EVALUATION_SEEDS,
            "optimizer": "Adam",
            "updates": STEPS,
            "learning_rate": LEARNING_RATE,
            "knot_supports": SUPPORTS,
            "photon_probability_floor": PROBABILITY_FLOOR,
            "stamp_weighting": "Each stamp contributes equally after conditioning on its own recorded photons.",
        },
        "cases": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    content = json.dumps(measure(), indent=2, allow_nan=False)
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(content + "\n")


if __name__ == "__main__":
    main()
