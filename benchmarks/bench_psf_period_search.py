"""Search for periodic variability in fixed, blended stars without source labels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
import torch
from torchsky.catalogs import profile_crowded_field
from torchsky_harness.subject import identify_subject

from . import bench_psf_variable_blends as blends

SEED = 2026121317
TRAIN_DAYS = np.array([0.0, 0.37, 1.14, 1.78, 2.12, 3.33, 5.77, 6.34, 7.86])
HELD_DAYS = np.array([0.70, 2.40, 5.10, 9.22])
FREQUENCIES = np.arange(20, 81) / 40.0
FAMILY_ALPHA = 0.05


def scan(training, positions):
    """Test each star with all neighbours free to vary arbitrarily by visit."""
    if len(training) != len(TRAIN_DAYS) or not len(positions):
        raise ValueError("expected the training cadence and at least one position")
    fits = [
        profile_crowded_field([visit], positions, return_flux_covariance=True)
        for visit in training
    ]
    y = torch.stack([fit.flux for fit in fits]).T
    sigma = torch.stack([fit.flux_covariance.diagonal() for fit in fits]).T.sqrt()
    # A per-visit marginal variance profiles out all other stellar fluxes
    # and the sky. Different visits in this fixture have independent noise.
    angles = y.new_tensor(2 * np.pi * FREQUENCIES[:, None] * TRAIN_DAYS)
    basis = torch.stack((torch.ones_like(angles), angles.cos(), angles.sin()), dim=-1)
    q, r = torch.linalg.qr(basis[None] / sigma[:, None, :, None], mode="reduced")
    if (torch.linalg.matrix_rank(r) < 3).any():
        raise ValueError("degenerate period grid")
    projected = torch.einsum("nfek,ne->nfk", q[..., 1:], y / sigma)
    gain = projected.square().sum(-1)
    maximum, index = gain.max(dim=1)
    # Under a constant-star null, each fixed-frequency improvement is
    # chi-square(2). Bonferroni remains valid for correlated trial scores.
    cutoff = -2 * np.log(FAMILY_ALPHA / gain.numel())
    chosen = FREQUENCIES[index.numpy()]
    active = maximum.numpy() > cutoff
    refined = chosen.copy()
    if active.sum() == 1:
        refined[active] = refine_single(fits, int(np.flatnonzero(active)[0]))
    return chosen, active, gain.numpy(), refined


def refine_single(fits, variable):
    """Keep selection fixed and re-profile the period with static neighbours."""
    # These per-visit estimates and full covariances are sufficient for the
    # linear Gaussian pixel likelihood with fixed positions and private skies.
    flux = np.stack([v.flux.numpy() for v in fits])
    cov = np.stack([v.flux_covariance.numpy() for v in fits])
    n = flux.shape[1]
    chol = np.linalg.cholesky(cov)
    white = np.linalg.solve(chol, np.broadcast_to(np.eye(n), cov.shape))
    data = np.einsum("eij,ej->ei", white, flux).ravel()
    constant = white.reshape(-1, n)

    def loss(f):
        angle = 2 * np.pi * f * TRAIN_DAYS
        harmonic = np.stack((np.cos(angle), np.sin(angle)), axis=1)
        wave = white[:, :, variable, None] * harmonic[:, None, :]
        columns = np.column_stack((constant, wave.reshape(-1, 2)))
        residual = data - columns @ np.linalg.lstsq(columns, data, rcond=None)[0]
        return float(residual @ residual)

    costs = [loss(f) for f in FREQUENCIES]
    i = int(np.argmin(costs))
    bounds = (FREQUENCIES[max(i - 1, 0)], FREQUENCIES[min(i + 1, len(costs) - 1)])
    solution = minimize_scalar(
        loss, bounds=bounds, method="bounded", options={"xatol": 1e-10}
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.x if solution.fun < costs[i] else FREQUENCIES[i]


def refit(training, positions, frequencies, active):
    """Joint native-pixel refit at the chosen frequencies with static neighbours."""
    selected = np.flatnonzero(active)
    n = len(positions)

    def modes(days):
        phase = positions.new_tensor(2 * np.pi * days[:, None] * frequencies[selected])
        value = torch.stack((phase.cos(), phase.sin()), dim=-1)
        identity = torch.eye(n, dtype=positions.dtype)[:, selected]
        return (identity[None, :, :, None] * value[:, None]).flatten(2)

    fit = profile_crowded_field(
        training,
        positions,
        return_flux_covariance=True,
        flux_modes=modes(TRAIN_DAYS) if len(selected) else None,
    )
    rows = torch.eye(n, dtype=positions.dtype).expand(len(HELD_DAYS), n, n)
    amplitudes = torch.zeros_like(fit.flux)
    flux = fit.flux.expand(len(HELD_DAYS), n)
    if len(selected):
        terms = modes(HELD_DAYS)
        rows = torch.cat((rows, terms), dim=2)
        flux = flux + terms @ fit.flux_mode_coefficients
        amplitudes[selected] = fit.flux_mode_coefficients.reshape(-1, 2).norm(dim=1)
    variance = torch.einsum("esk,kl,esl->es", rows, fit.flux_covariance, rows)
    return blends.Prediction(flux.numpy(), variance.sqrt().numpy(), amplitudes.numpy())


def fixture(index, separation, variable, off_grid, *, noisy=True):
    """Use independent constant-pair controls and paired variable injections."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED, index, 2]))
    frequency = float(rng.choice(FREQUENCIES[:-1])) + (0.0125 if off_grid else 0.0)
    scene = blends.simulate(
        index,
        separation,
        variable=variable,
        seed=SEED + int(variable is None),
        train_phase=TRAIN_DAYS * frequency,
        held_phase=HELD_DAYS * frequency,
        noisy=noisy,
    )
    return scene, frequency


def evaluate_case(n, separation, variable, off_grid=False):
    selected, exact, scores = [], [], {}
    refined_exact = []
    for index in range(n):
        scene, truth = fixture(index, separation, variable, off_grid)
        frequency, active, _, refined = scan(scene.training, scene.positions)
        selected.append(active)
        if variable is not None:
            refined_exact.append(
                active[variable] and abs(refined[variable] - truth) <= 0.0125 + 1e-12
            )
            exact.append(
                active[variable] and abs(frequency[variable] - truth) <= 0.0125 + 1e-12
            )
        arms = {
            "static": (frequency, [False, False]),
            "all_scanned": (frequency, [True, True]),
            "selected": (frequency, active),
            "refined": (refined, active),
        }
        if variable is not None:
            arms["supplied_frequency"] = (np.full(2, truth), [True, True])
        for name, args in arms.items():
            prediction = refit(scene.training, scene.positions, *args)
            rows = scores.setdefault(name, [[], []])
            for i in range(2):
                rows[i].append(blends.measure(scene, prediction, i, i))
    return {
        "separation_px": separation,
        "variable_index": variable,
        "half_bin_offset": off_grid,
        "scenes": n,
        "selected_by_star": np.sum(selected, axis=0).tolist(),
        "any_selected": int(np.any(selected, axis=1).sum()),
        "refined_within_half_bin": int(sum(refined_exact))
        if variable is not None
        else None,
        "variable_selected_within_half_bin": int(sum(exact))
        if variable is not None
        else None,
        "scores_by_star": {
            name: [blends.summarize(r) for r in rows] for name, rows in scores.items()
        },
        "selected_minus_all_scanned_by_star": [
            blends.paired_delta(
                [
                    a["relative_rmse"] - b["relative_rmse"]
                    for a, b in zip(
                        scores["selected"][i], scores["all_scanned"][i], strict=True
                    )
                ]
            )
            for i in range(2)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = {
        "subject": identify_subject(),
        "seed": SEED,
        "script_sha256": {
            Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in (__file__, blends.__file__)
        },
        "train_days": TRAIN_DAYS.tolist(),
        "held_days": HELD_DAYS.tolist(),
        "cycles_per_day": FREQUENCIES.tolist(),
        "family_alpha": FAMILY_ALPHA,
        "cases": [
            evaluate_case(
                128 if variable is None else 32, separation, variable, off_grid
            )
            for separation in blends.SEPARATIONS_PX
            for variable, off_grid in (
                (None, False),
                (0, False),
                (1, False),
                (0, True),
                (1, True),
            )
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        out.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
