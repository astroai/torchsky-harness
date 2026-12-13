"""Refit the sky during blind training, then freeze the basis for photometry."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from benchmarks import bench_psf_decam_sky_cadence as cadence
from benchmarks import bench_psf_learned_background as old
from benchmarks import bench_psf_structured_sky as study
from torchsky.catalogs import profile_crowded_field
from torchsky.map.operators.background import learn_background_templates
from torchsky.map.operators.stellar_photometry import fit_iterative_stellar_scene
from torchsky_harness.subject import identify_subject, sha256


def center(t):
    return (t - t.mean((2, 3), keepdim=True)).flatten(1)


def cleaned(rows, candidates, initial, steps, cut, counts):
    """Yield source-subtracted stacks, retaining the fitted diffuse signal."""
    for batch in rows:
        y = center(batch)
        fit = fit_iterative_stellar_scene(
            y,
            y.new_empty((*y.shape, 0)),
            candidates.expand(len(batch), -1, -1),
            initial.reshape(y.shape[1], -1).expand(len(batch), -1, -1),
            inverse_variance=torch.full_like(y, study.NOISE**-2),
            iterations=9,
            background_updates=steps,
            min_delta_chi2=(cut / study.NOISE) ** 2,
            cauchy_scale=2.0,
        )
        counts.extend((fit.neighbors > 0).sum(1).tolist())
        yield fit.stellar_residual.reshape_as(batch)


def train(rng, blank, size):
    bank = old.bank()
    z = center(bank).T
    empty = old.patches(blank, np.zeros(512, dtype=int))
    cut = study.threshold((center(empty) @ (z / z.norm(dim=0))).amax(1).numpy(), 0.05)
    population = rng.integers(0, 6, size=size)
    # Replay identical draws in bounded batches for every training pass.
    seeds = rng.integers(0, 2**63, size=(size + 31) // 32, dtype=np.uint64)

    def batches():
        for i, seed in enumerate(seeds):
            yield old.patches(
                np.random.default_rng(seed), population[i * 32 : (i + 1) * 32]
            )

    initial = learn_background_templates(
        batches(), rank=6, source_bank=bank, max_peaks=8, min_projection=cut
    )
    modes = dict(initial=initial)
    diagnostics = {}
    for key, steps in dict(frozen=(), **cadence.SCHEDULES).items():
        active = []
        modes[key] = learn_background_templates(
            cleaned(batches(), z, initial, steps, cut, active), rank=6
        )
        diagnostics[key] = dict(
            mean_active=float(np.mean(active)),
            any_on_blank=float(np.mean(np.asarray(active)[population == 0] > 0)),
        )
        print("trained", key, flush=True)
    # A last-pass sky fit alone cannot change the stars already subtracted.
    u, v = (modes[k].reshape(-1, 6) for k in ("frozen", "last"))
    torch.testing.assert_close(u @ u.T, v @ v.T, atol=1e-10, rtol=0)
    return modes, dict(
        training_counts=np.bincount(population).tolist(),
        activation=diagnostics,
        projection_cut=cut,
    )


def evaluate(rng, count, modes, signal):
    rows = {k: [] for k in modes}
    for _ in range(count):
        index = int(rng.integers(1, len(study.BANK))) if signal else 0
        base = study.observe(
            rng.uniform(-np.pi, np.pi, len(study.PATTERN)),
            rng.uniform(18.0, 48.0),
            rng.normal(0, study.NOISE, (len(study.VISITS), *study.GRID.shape[:2])),
            index,
        )["constant"]
        for key, basis in modes.items():
            exposures = [
                replace(e, background_templates=t)
                for e, t in zip(base, basis, strict=True)
            ]
            score, at = study.search(exposures)
            if not signal:
                rows[key].append(score)
                continue
            fit = profile_crowded_field(
                exposures, torch.from_numpy(study.BANK[[0, index]])
            )
            rows[key].append(
                (
                    score,
                    np.array_equal(at, study.BANK[index]),
                    float(fit.flux[1]) / study.FAINT - 1,
                )
            )
    return rows


def run(seed=871609, training=2048, count=512):
    rng, blank, calibrate, null, test = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)
    ]
    modes, info = train(rng, blank, training)
    thresholds = {
        k: study.threshold(v, 0.05)
        for k, v in evaluate(calibrate, count, modes, False).items()
    }
    print("calibrated", flush=True)
    held = evaluate(null, count, modes, False)
    print("null", flush=True)
    rows = evaluate(test, count, modes, True)
    scores = {}
    for key, values in rows.items():
        q, located, err = np.asarray(values).T
        yes = q > thresholds[key]
        scores[key] = dict(
            cut=thresholds[key],
            false=int((np.asarray(held[key]) > thresholds[key]).sum()),
            correct=int((yes & (located == 1)).sum()),
            wrong_location=int((yes & (located == 0)).sum()),
            bias=float(err.mean()),
            rms=float(np.sqrt(np.mean(err**2))),
        )
        for ref in ("initial", "every", "frozen"):
            baseline = np.asarray(rows[ref])[:, 2]
            # Paired first-order SE for a difference of RMS values.
            rms = np.sqrt(np.mean(err**2))
            ctrl = np.sqrt(np.mean(baseline**2))
            influence = err**2 / (2 * rms) - baseline**2 / (2 * ctrl)
            scores[key]["minus_" + ref] = dict(
                rms=float(rms - ctrl), se=float(influence.std(ddof=1) / np.sqrt(count))
            )
    return dict(
        seed=seed, per_split=count, schedules=cadence.SCHEDULES, **info, scores=scores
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
                Path(old.__file__),
                Path(cadence.__file__),
                Path(study.__file__),
                root / "map/operators/background.py",
                root / "map/operators/stellar_photometry.py",
                root / "catalogs/crowded.py",
            )
        },
        **run(),
    )
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
