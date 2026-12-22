"""Transfer the residual-subtraction background experiment to the installed subject."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from benchmarks import bench_psf_structured_sky as study
from torchsky.catalogs import profile_crowded_field
from torchsky.map.operators.background import learn_background_templates
from torchsky_harness.subject import identify_subject, sha256


def bank():
    centers = study.GRID.reshape(-1, 1, 1, 2)
    return torch.from_numpy(
        np.stack(
            [
                study.point(study.GRID - dither, centers, sigma)
                for sigma, dither in study.VISITS
            ],
            axis=1,
        )
    )


def patches(rng, counts):
    """Random subpixel stars, not constrained to lie on the search grid."""
    count = len(counts)
    maximum = int(counts.max())
    coords = rng.uniform(-8.0, 8.0, (count, maximum, 1, 1, 2))
    flux = rng.uniform(1500.0, 12500.0, (count, maximum, 1, 1))
    flux *= (np.arange(maximum)[None, :] < counts[:, None])[..., None, None]
    noise = rng.normal(
        0, study.NOISE, (len(study.VISITS), count, *study.GRID.shape[:2])
    )
    phases = rng.uniform(-np.pi, np.pi, (count, 1, 1, len(study.PATTERN)))
    amplitudes = rng.uniform(18.0, 48.0, (count, 1, 1))
    visits = []
    for j, (sigma, dither) in enumerate(study.VISITS):
        xy = study.GRID - dither
        signal = (study.point(xy, coords, sigma) * flux).sum(1)
        visits.append(signal + noise[j] + amplitudes * study.diffuse(xy, phases, sigma))
    return torch.from_numpy(np.stack(visits, axis=1))


def parity(templates):
    # Replay the calibration draws of the frozen NumPy experiment. Compare
    # projectors because sign and column order need not agree.
    rows = patches(
        np.random.default_rng(np.random.SeedSequence(76131).spawn(1)[0]),
        np.full(4096, 2),
    )
    reference = study.learn_templates()["residual_pca"].reshape(-1, 6)
    actual = learn_background_templates(
        rows.split(127), rank=6, source_bank=templates, max_peaks=2
    ).reshape(-1, 6)
    error = torch.linalg.matrix_norm(actual @ actual.mT - reference @ reference.mT)
    torch.testing.assert_close(
        actual @ actual.mT, reference @ reference.mT, atol=1e-10, rtol=0
    )
    return float(error)


def flux_trial(seed=913572, count=256):
    train, blank, calibrate, null, test = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)
    ]
    templates = bank()
    # Calibrate the first peak on independent star-free structured patches.
    # A cutoff on subsequent projections is a heuristic tested below.
    empty = patches(blank, np.zeros(512, dtype=int))
    columns = (templates - templates.mean((2, 3), keepdim=True)).flatten(1)
    columns /= columns.norm(dim=1, keepdim=True)
    peak_cut = study.threshold((empty.flatten(1) @ columns.T).amax(1).numpy(), 0.05)
    counts = train.integers(0, 6, size=4096)
    batches = patches(train, counts).split(128)
    modes = {
        "image": learn_background_templates(batches, rank=6),
        "two_subtractions": learn_background_templates(
            batches, rank=6, source_bank=templates, max_peaks=2
        ),
        "adaptive": learn_background_templates(
            batches, rank=6, source_bank=templates, max_peaks=8, min_projection=peak_cut
        ),
    }

    def evaluate(rng, signal):
        rows = {k: [] for k in modes}
        for _ in range(count):
            index = int(rng.integers(1, len(study.BANK))) if signal else 0
            base = study.observe(
                rng.uniform(-np.pi, np.pi, len(study.PATTERN)),
                rng.uniform(18.0, 48.0),
                rng.normal(0, study.NOISE, (len(study.VISITS), *study.GRID.shape[:2])),
                index,
            )["constant"]
            for method, basis in modes.items():
                exposures = [
                    replace(e, background_templates=t)
                    for e, t in zip(base, basis, strict=True)
                ]
                score, at = study.search(exposures)
                if not signal:
                    rows[method].append(score)
                    continue
                fit = profile_crowded_field(
                    exposures, torch.from_numpy(study.BANK[[0, index]])
                )
                rows[method].append(
                    (
                        score,
                        np.array_equal(at, study.BANK[index]),
                        float(fit.flux[1]) / study.FAINT - 1,
                    )
                )
        return rows

    thresholds = {
        k: study.threshold(v, 0.05) for k, v in evaluate(calibrate, False).items()
    }
    held = evaluate(null, False)
    scores = {}
    for k, rows in evaluate(test, True).items():
        q, located, errors = np.asarray(rows).T
        detected = q > thresholds[k]
        scores[k] = dict(
            cut=thresholds[k],
            correct=int((detected & (located == 1)).sum()),
            wrong_location=int((detected & (located == 0)).sum()),
            false=int((np.asarray(held[k]) > thresholds[k]).sum()),
            bias=float(errors.mean()),
            rms=float(np.mean(errors**2) ** 0.5),
        )
    return dict(
        seed=seed,
        training_counts=np.bincount(counts).tolist(),
        per_split=count,
        peak_cut=peak_cut,
        parity_projector_frobenius=parity(templates),
        scores=scores,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    subject = identify_subject()
    source = Path(subject["import_path"]).parent
    report = dict(
        subject=subject,
        script_sha256=sha256(Path(__file__)),
        fixture_sha256=sha256(Path(study.__file__)),
        background_sha256=sha256(source / "map/operators/background.py"),
        crowded_sha256=sha256(source / "catalogs/crowded.py"),
        **flux_trial(),
    )
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
