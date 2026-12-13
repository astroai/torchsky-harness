"""Verify native covariance factors and transfer a sky calibration to blind search."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from benchmarks import bench_psf_unresolved as study
from benchmarks import bench_psf_unresolved_galaxies as galaxy
from torchsky.catalogs import profile_crowded_field
from torchsky_harness.subject import identify_subject, sha256


def structure(rng, n):
    """Replay the two unmodelled modes in the archived galaxy fixture."""
    phase = rng.uniform(-np.pi, np.pi, (n, 2))
    extra = []
    for cam in study.CAMERAS:
        x, y = np.moveaxis(study.PIXELS - cam.shift, -1, 0)
        extra.append(
            25 * np.cos(2 * np.pi * (x / 6 + y / 12) + phase[:, 0, None, None])
            + 12 * np.sin(2 * np.pi * (y / 5 - x / 20) + phase[:, 1, None, None])
        )
    return np.stack(extra, axis=1)


def mix(training, power, alpha):
    """Empirical stacks include detector noise. Split that contribution once."""
    if not 0 <= alpha < 1 or len(training) < 2:
        raise ValueError(
            "mixture requires a positive independent variance and calibration stacks"
        )
    options = {}
    if alpha > 0:
        columns = (training - training.mean(0)) * np.sqrt(alpha / (len(training) - 1))
        options["covariance_factors"] = [
            torch.from_numpy(np.moveaxis(v, 0, -1).copy())
            for v in np.moveaxis(columns, 1, 0)
        ]
    if power > 0:
        options.update(
            unresolved_xy=study.CELLS,
            unresolved_variance=torch.full_like(study.CELLS[:, 0], (1 - alpha) * power),
        )
    return 1 - alpha, options


def replay(reference):
    a, b, c, d = [
        np.random.default_rng(s)
        for s in np.random.SeedSequence(reference["seed"]).spawn(4)
    ]
    responses, _ = study.calibrate_psfs(a)
    ops = responses["wings"]
    power = study.estimate(
        list(study.simulate(b, reference["population_calibration"], False)), ops
    )["power"]
    if power != reference["power"]:
        raise ValueError("changed population power")
    n = reference["training"] + reference["validation"] + reference["count"]
    fields = np.array(
        [
            [stamp.data.numpy() for stamp in frames]
            for frames, _ in study.simulate(c, n, False)
        ]
    )
    pixels = fields + structure(d, n)
    training = pixels[: reference["training"]]
    mixtures = reference["mixtures"]["extra_structure"]
    models = {
        "independent": mix(training, 0, 0),
        "shared": mix(training, power, 0),
        "empirical": mix(training, 0, mixtures["empirical"]["alpha"]),
        "hybrid": mix(training, power, mixtures["hybrid"]["alpha"]),
    }
    scale, options = models["hybrid"]
    max_error = {}
    for name, widths in galaxy.SHAPES.items():
        template = galaxy.model(widths, 32, ops)
        truth = galaxy.model(widths, 40)
        measured = []
        for patch in pixels[-reference["count"] :]:
            frames = [
                study.NativePixelStamp(
                    torch.from_numpy(p),
                    torch.full(p.shape, scale * study.NOISE**2, dtype=torch.float64),
                    torch.from_numpy(study.PIXELS),
                )
                for p in patch + galaxy.FLUX * truth
            ]
            obs = [
                replace(e, background_templates=torch.from_numpy(g[..., None]))
                for e, g in zip(study.bind(frames, ops), template, strict=True)
            ]
            measured.append(
                float(
                    profile_crowded_field(
                        obs, study.CELLS[:0], **options
                    ).background_coefficients[0]
                )
            )
        saved = np.array(reference["draws"]["extra_structure"][name]["hybrid"])
        np.testing.assert_allclose(measured, saved, rtol=1e-9, atol=1e-8)
        max_error[name] = float(np.max(np.abs(saved - measured)))
        print("replayed", name, max_error[name], flush=True)
    return ops, models, max_error


def run(reference, seed=87931, count=128):
    ops, models, error = replay(reference)

    def evaluate(seeds, signal):
        gen, pattern = [np.random.default_rng(s) for s in seeds.spawn(2)]
        rows = {key: [] for key in models}
        for (frames, position), background in zip(
            study.simulate(gen, count, signal), structure(pattern, count), strict=True
        ):
            for key, (scale, options) in models.items():
                exposures = [
                    replace(
                        f,
                        data=f.data + torch.from_numpy(add),
                        variance=f.variance * scale,
                    )
                    for f, add in zip(frames, background, strict=True)
                ]
                rows[key].append(study.measure(exposures, position, ops, options))
        print("injections" if signal else "target free", count, flush=True)
        return rows

    calibrate, null, signal = np.random.SeedSequence(seed).spawn(3)
    a = evaluate(calibrate, False)
    b = evaluate(null, False)
    c = evaluate(signal, True)
    return dict(
        seed=seed,
        per_split=count,
        galaxy_max_error=error,
        draws=dict(calibration=a, null=b, signal=c),
        scores={k: study.summarize(a[k], b[k], c[k]) for k in models},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--galaxies", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reference = json.loads(args.galaxies.read_text())
    if reference["script_sha256"] != sha256(Path(galaxy.__file__)):
        raise ValueError("changed galaxy experiment")
    subject = identify_subject()
    root = Path(subject["import_path"]).parent
    report = dict(
        subject=subject,
        script_sha256=sha256(Path(__file__)),
        parent_sha256=sha256(args.galaxies),
        inputs={
            p.name: sha256(p)
            for p in (
                Path(study.__file__),
                Path(study.sbf.__file__),
                root / "catalogs/crowded.py",
                root / "map/operators/epsf.py",
            )
        },
        **run(reference),
    )
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
