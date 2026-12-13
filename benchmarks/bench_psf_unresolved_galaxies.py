"""Isolate galaxy flux errors from PSF wings and unresolved sky correlations."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag, helmert
import torch

from benchmarks import bench_psf_unresolved as study
from torchsky.catalogs import profile_crowded_field
from torchsky_harness.subject import identify_subject, sha256

FLUX = 1600.0
SHAPES = {"compact": (0.55, 0.38), "resolved": (1.25, 0.92)}
CENTER = np.array([0.21, -0.38])
LEVELS = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0)


def quadrature(widths, n):
    """Normalized elliptical Gaussian in the sky frame."""
    points, weights = np.polynomial.hermite.hermgauss(n)
    xy = np.stack(np.meshgrid(points, points), -1).reshape(-1, 2)
    rot = np.array([[0.8, 0.6], [-0.6, 0.8]])
    return CENTER + (xy * np.sqrt(2) * widths) @ rot, np.outer(
        weights, weights
    ).ravel() / np.pi


def model(widths, n, ops=None):
    loc, w = quadrature(widths, n)
    frames = []
    for j, cam in enumerate(study.CAMERAS):
        offset = study.PIXELS[..., None, :] - (loc + cam.shift)
        if ops is None:
            response = study.sbf._render(offset, cam)
        else:
            response = ops[j](torch.from_numpy(offset)).numpy()
        frames.append(response @ w)
    return np.stack(frames)


def covariance(ops, power):
    rows = []
    for cam, op in zip(study.CAMERAS, ops, strict=True):
        delta = (
            torch.from_numpy(study.PIXELS.reshape(-1, 1, 2) - cam.shift) - study.CELLS
        )
        rows.append(op(delta).numpy())
    h = np.vstack(rows)
    signal = power * h @ h.T
    noise = np.eye(len(h)) * study.NOISE**2
    total = signal + noise
    return dict(
        independent=noise,
        diagonal=np.diag(np.diag(total)),
        separate=block_diag(total[:81, :81], total[81:, 81:]),
        shared=total,
    )


def empirical_mix(empirical, anchor, validation):
    # Select on held-out sky likelihood, in a space without additive levels.
    losses = []
    for alpha in LEVELS:
        candidate = (1 - alpha) * anchor + alpha * empirical
        lower = np.linalg.cholesky(candidate)
        whitened = np.linalg.solve(lower, validation.T)
        losses.append(
            float(
                np.log(np.diag(lower)).sum()
                + 0.5 * np.mean(np.sum(whitened**2, axis=0))
            )
        )
    alpha = LEVELS[int(np.argmin(losses))]
    return (1 - alpha) * anchor + alpha * empirical, dict(alpha=alpha, losses=losses)


def design_fit(profile, cov):
    weighted = np.linalg.solve(cov, profile)
    info = profile @ weighted
    return weighted / info, float(info**-0.5)


def diagnostics(flux, sigma):
    err = np.asarray(flux) - FLUX
    return dict(
        rms=float(np.sqrt(np.mean(err**2)) / FLUX),
        bias=float(err.mean() / FLUX),
        sigma=sigma,
        coverage_95=float((np.abs(err) < 1.959963984540054 * sigma).mean()),
        pull_rms=float(np.sqrt(np.mean((err / sigma) ** 2))),
    )


def native(frames, data, template, ops, power):
    exposures = []
    for j, e in enumerate(study.bind(frames, ops)):
        exposures.append(
            replace(
                e,
                stamp=replace(e.stamp, data=torch.from_numpy(data[j])),
                background_templates=torch.from_numpy(template[j, ..., None]),
            )
        )
    fit = profile_crowded_field(
        exposures,
        study.CELLS[:0],
        unresolved_xy=study.CELLS,
        unresolved_variance=torch.full_like(study.CELLS[:, 0], power),
    )
    return float(fit.background_coefficients[0])


def run(seed=789341, count=192):
    psf, pop, sky, structured = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)
    ]
    responses, details = study.calibrate_psfs(psf)
    ops = responses["wings"]
    power = study.estimate(list(study.simulate(pop, 24, False)), ops)["power"]
    h = block_diag(helmert(81), helmert(81))
    matrices = {k: h @ v @ h.T for k, v in covariance(ops, power).items()}
    training, validation = 240, 80
    n = training + validation + count
    frames = [row for row, _ in study.simulate(sky, n, False)]
    fields = np.array([[stamp.data.numpy() for stamp in f] for f in frames])
    phase = structured.uniform(-np.pi, np.pi, (n, 2))
    extra = []
    for cam in study.CAMERAS:
        reference = study.PIXELS - cam.shift
        x, y = np.moveaxis(reference, -1, 0)
        extra.append(
            25 * np.cos(2 * np.pi * (x / 6 + y / 12) + phase[:, 0, None, None])
            + 12 * np.sin(2 * np.pi * (y / 5 - x / 20) + phase[:, 1, None, None])
        )
    extra = np.stack(extra, axis=1)
    scores, draws, models = {}, {}, {}
    convergence = {}
    print("calibrated", power, flush=True)
    for case, pixels in (("population", fields), ("extra_structure", fields + extra)):
        contrasts = pixels.reshape(n, -1) @ h.T
        empirical = np.cov(contrasts[:training], rowvar=False)
        test = contrasts[training : training + validation]
        selected = dict(matrices)
        models[case] = {}
        for key, anchor in (("empirical", "independent"), ("hybrid", "shared")):
            selected[key], models[case][key] = empirical_mix(
                empirical, matrices[anchor], test
            )
        scores[case], draws[case] = {}, {}
        for name, widths in SHAPES.items():
            truth = model(widths, 40)
            prediction = model(widths, 32, ops)
            core = model(widths, 32, responses["core"])
            convergence[name] = float(np.max(abs(truth - model(widths, 56))))
            if convergence[name] > 1e-8:
                raise ValueError("insufficient quadrature on galaxy")
            data = pixels[-count:] + FLUX * truth
            science = data.reshape(count, -1) @ h.T
            scores[case][name] = {}
            draws[case][name] = {}
            for method, cov in dict(
                **selected, core_only=matrices["independent"]
            ).items():
                template = core if method == "core_only" else prediction
                row, sigma = design_fit(h @ template.ravel(), cov)
                flux = science @ row
                if method == "shared":
                    production = np.array(
                        [
                            native(f, d, prediction, ops, power)
                            for f, d in zip(frames[-count:], data, strict=True)
                        ]
                    )
                    np.testing.assert_allclose(production, flux, rtol=1e-9, atol=1e-8)
                    flux = production
                scores[case][name][method] = diagnostics(flux, sigma)
                draws[case][name][method] = flux.tolist()
            print(case, name, flush=True)
    return dict(
        seed=seed,
        count=count,
        training=training,
        validation=validation,
        population_calibration=24,
        power=power,
        psfs=details,
        flux=FLUX,
        shapes=SHAPES,
        grid=LEVELS,
        mixtures=models,
        quadrature_max_difference=convergence,
        scores=scores,
        draws=draws,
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
                Path(study.__file__),
                Path(study.sbf.__file__),
                root / "catalogs/crowded.py",
                root / "map/operators/epsf.py",
            )
        },
        **run(),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
