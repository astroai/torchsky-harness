"""Test structured emission, positive-source searches and nonlinear coupling."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import ndtr
import torch

from torchsky.catalogs import (
    CrowdedFieldExposure,
    fit_crowded_field,
    profile_crowded_field,
)
from torchsky.map.operators.brighter_fatter import (
    BrighterFatterCalibration,
    ccd_brighter_fatter,
)
from torchsky.map.operators.detector_response import finite_source_pixel_response
from torchsky.map.operators.epsf import GaussianPixelResponse, NativePixelStamp
from torchsky_harness.subject import identify_subject, sha256


# The truth renderer uses analytic Gaussian integrals, independent of the
# fitted native response. Coordinates are detector pixels, flux in electrons.
AXIS = np.arange(-8.0, 9.0)
GRID = np.stack(np.meshgrid(AXIS, AXIS), axis=-1)
VISITS = ((0.85, (0.33, -0.21)), (1.7, (-0.29, 0.42)))
BANK = np.asarray(
    [(0.0, 0.0)]
    + [
        (float(x), float(y))
        for x in range(-5, 6)
        for y in range(-5, 6)
        if 9 <= x * x + y * y <= 25
    ]
)
MODES = ("constant", "unblurred", "rendered")
NOISE = 24.0
FAINT = 570.0
PRIMARY = 15000.0
PATTERN = np.array([[1 / 11, 1 / 15], [1 / 5, -1 / 13], [0, 1 / 6]])


def point(xy, center, sigma):
    u = xy - center
    return (ndtr((u + 0.5) / sigma) - ndtr((u - 0.5) / sigma)).prod(axis=-1)


def diffuse(xy, phase, sigma):
    # A sum of plane waves observed after a Gaussian blur and square-pixel
    # integration. sigma=0 gives only the pixel average. No finite tile edges.
    k = 2 * np.pi * PATTERN
    transfer = np.exp(-0.5 * sigma**2 * (k**2).sum(1)) * np.sinc(PATTERN).prod(1)
    return np.cos(xy @ k.T + phase) @ (transfer * [1.0, 0.85, 0.55])


def observe(phase, amplitude, noise, index):
    """Inject before any sky estimation. Return only native inputs to the fit."""
    scenes = {key: [] for key in MODES}
    for i, (sigma, dither) in enumerate(VISITS):
        xy = GRID - dither
        emission = diffuse(xy, phase, sigma)
        data = (
            450.0
            + i * 120.0
            + amplitude * emission
            + PRIMARY * point(xy, BANK[0], sigma)
            + noise[i]
        )
        if index:
            data += FAINT * point(xy, BANK[index], sigma)
        native = torch.from_numpy(data)
        stamp = NativePixelStamp(
            native, torch.full_like(native, NOISE**2), torch.from_numpy(GRID)
        )
        for key, template in (
            ("constant", None),
            ("unblurred", diffuse(xy, phase, 0.0)),
            ("rendered", emission),
        ):
            scenes[key].append(
                CrowdedFieldExposure(
                    stamp,
                    GaussianPixelResponse(native.new_tensor(sigma)),
                    lambda at, offset=native.new_tensor(dither): at + offset,
                    background_templates=None
                    if template is None
                    else torch.from_numpy(template[..., None]),
                )
            )
    return scenes


def search(exposures):
    """Record the best second-source gain. The first peak must be the primary."""
    fit = fit_crowded_field(
        exposures,
        torch.from_numpy(BANK),
        max_sources=2,
        min_delta_chi2=torch.finfo(torch.float64).eps,
        max_trial_seeds=1,
        max_refinement_steps=0,
        candidate_batch_size=len(BANK),
    )
    if not len(fit.flux) or not bool((fit.positions_xy[0] == 0).all()):
        raise ValueError("primary failed the frozen search design")
    if len(fit.flux) == 1:
        return 0.0, None
    return float(fit.accepted_delta_chi2[1]), fit.positions_xy[1].numpy()


def threshold(null, rate):
    """Rank cutoff on independent, exchangeable null maxima. Use a strict > test."""
    rank = math.ceil((len(null) + 1) * (1 - rate))
    if not 1 <= rank <= len(null) or not np.isfinite(null).all():
        raise ValueError("insufficient or invalid null sample")
    return float(np.sort(null)[rank - 1])


def remove_peaks(stack):
    """Two greedy matched-filter subtractions for training, without a catalogue.

    The calibration fixture has two stars. The coarse search may also pick
    diffuse peaks or part of the first source again. Never use the simulator
    positions or fluxes to clean up these errors.
    """
    centers = GRID.reshape(-1, 1, 1, 2)
    bank = []
    for sigma, dither in VISITS:
        p = point(GRID - dither, centers, sigma)
        p -= p.mean(axis=(1, 2), keepdims=True)
        bank.append(p.reshape(len(centers), -1))
    columns = np.concatenate(bank, axis=1)
    columns /= np.linalg.norm(columns, axis=1, keepdims=True)
    residual = stack.copy()
    for _ in range(2):
        scores = residual @ columns.T
        peak = scores.argmax(axis=1)
        residual -= np.maximum(0, scores.max(axis=1, keepdims=True)) * columns[peak]
    return residual


def learn_templates(count=4096, rank=6, seed=76131):
    """Learn native visit stacks from noisy patches and a foreground-only control.

    Independence implies C_images = C_stars + C_diffuse + C_noise. Compare
    leading image eigenvectors with leading eigenvectors after subtracting
    the covariance of independently simulated foregrounds with noise.
    """
    left, right = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)
    ]

    def samples(rng, include_diffuse):
        # Training patches have two random stars. Neither their positions
        # nor their fluxes are passed to the eigensolver.
        coords = rng.uniform(-8.0, 8.0, (count, 2, 1, 1, 2))
        flux = rng.uniform(1500.0, 12500.0, (count, 2, 1, 1))
        noise = rng.normal(0.0, NOISE, (len(VISITS), count, *GRID.shape[:2]))
        phases = rng.uniform(-np.pi, np.pi, (count, 1, 1, len(PATTERN)))
        amplitudes = rng.uniform(18.0, 48.0, (count, 1, 1))
        stack = []
        for j, (sigma, dither) in enumerate(VISITS):
            xy = GRID - dither
            image = (point(xy, coords, sigma) * flux).sum(1) + noise[j]
            if include_diffuse:
                image += amplitudes * diffuse(xy, phases, sigma)
            image -= image.mean((1, 2), keepdims=True)
            stack.append(image.reshape(count, -1))
        return np.concatenate(stack, axis=1)

    pixels = samples(left, True)
    images = np.cov(pixels, rowvar=False)
    controls = np.cov(samples(right, False), rowvar=False)
    residuals = np.cov(remove_peaks(pixels), rowvar=False)
    learned = {}
    for method, matrix in (
        ("image_pca", images),
        ("foreground_corrected", images - controls),
        ("residual_pca", residuals),
    ):
        values, vectors = np.linalg.eigh(matrix)
        if not 0 < rank <= len(values) or values[-rank] <= 0:
            raise ValueError("insufficient positive sky modes")
        learned[method] = torch.from_numpy(vectors[:, -rank:].copy()).reshape(
            len(VISITS), *GRID.shape[:2], rank
        )
    return learned


def trial(seed=237981, count=512, rate=0.05):
    from dataclasses import replace

    training = dict(seed=76131, count=4096, rank=6)
    learned = learn_templates(**training)
    arms = (*MODES, *learned)
    calibration, null, signals = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)
    ]

    def sample(rng, signal):
        index = int(rng.integers(1, len(BANK))) if signal else 0
        scenes = observe(
            rng.uniform(-np.pi, np.pi, len(PATTERN)),
            rng.uniform(18.0, 48.0),
            rng.normal(0.0, NOISE, (2, len(AXIS), len(AXIS))),
            index,
        )
        for method, modes in learned.items():
            scenes[method] = [
                replace(e, background_templates=mode)
                for e, mode in zip(scenes["constant"], modes, strict=True)
            ]
        return index, scenes

    def blanks(rng):
        scores = {key: [] for key in arms}
        for _ in range(count):
            _, scenes = sample(rng, False)
            for arm, exposures in scenes.items():
                scores[arm].append(search(exposures)[0])
        return {k: np.array(v) for k, v in scores.items()}

    cuts = {key: threshold(values, rate) for key, values in blanks(calibration).items()}
    held = blanks(null)
    detected = {key: [] for key in arms}
    for _ in range(count):
        index, scenes = sample(signals, True)
        for key, exposures in scenes.items():
            q, at = search(exposures)
            fit = profile_crowded_field(exposures, torch.from_numpy(BANK[[0, index]]))
            located = at is not None and np.array_equal(at, BANK[index])
            detected[key].append((q, located, float(fit.flux[1]) / FAINT - 1))
    scores = {}
    for key, rows in detected.items():
        q, hit, error = np.asarray(rows).T
        passed = q > cuts[key]
        scores[key] = dict(
            threshold=cuts[key],
            null_exceedances=int((held[key] > cuts[key]).sum()),
            null_exceedances_at_rendered_cut=int((held[key] > cuts["rendered"]).sum()),
            correct_detections=int((passed & (hit == 1)).sum()),
            wrong_locations=int((passed & (hit == 0)).sum()),
            forced_bias=float(error.mean()),
            forced_rms=float(np.sqrt(np.mean(error**2))),
        )
    return dict(
        seed=seed,
        per_split=count,
        nominal_false_alarm=rate,
        trials=len(BANK) - 1,
        training=training,
        truth="Known PSF widths. Known diffuse shape only for unblurred and rendered. Unknown amplitude and offsets. Gaussian fixed noise. All test sources on bank. Two visits. No optimizer refinement.",
        scores=scores,
    )


def coupling():
    """Compare a finite source in the full scene with the same source in darkness."""
    p = torch.from_numpy(point(GRID, [0.23, -0.16], 1.1))
    flux = 30000.0
    alpha = 2e-6
    offset = 75.0

    def quadratic(x):
        # Exact E[Q + a Q^2] for an input Poisson variate of mean x.
        return offset + x + alpha * (x * x + x)

    def transfer(x, steps):
        cal = BrighterFatterCalibration(2e-6, 2e-6)
        return ccd_brighter_fatter(
            x.expand(steps, *x.shape), 1.0 / steps, cal
        ).collected_electrons

    rows = {}
    sky = torch.tensor([0.0, 100.0, 1000.0, 5000.0], dtype=p.dtype)[
        :, None, None
    ].expand(-1, *p.shape)
    for name, forward in (
        ("affine", lambda x: offset + 1.2 * x),
        ("quadratic", quadratic),
        ("brighter_fatter_64", lambda x: transfer(x, 64)),
        ("brighter_fatter_128", lambda x: transfer(x, 128)),
        ("brighter_fatter_256", lambda x: transfer(x, 256)),
    ):
        response = finite_source_pixel_response(forward, sky, p.expand_as(sky), flux)
        # Give the isolated template the true flux for its self-nonlinearity.
        isolated = response[0]
        delta = response - isolated
        rows[name] = dict(
            relative_response_l2=(
                delta.flatten(1).norm(dim=1) / isolated.norm()
            ).tolist(),
            mass_difference=delta.sum((-2, -1)).tolist(),
            isolated_amplitude_error=(
                (delta * isolated).sum((-2, -1)) / isolated.square().sum()
            ).tolist(),
        )
    return dict(
        sky_electrons_per_pixel=sky[:, 0, 0].tolist(),
        source_electrons=flux,
        model="Uncalibrated examples. Quadratic read coefficient and CCD edge coupling both 2e-6 per electron. CCD evolution is deterministic mean-field. Uniform weight, perfect baseline removal.",
        scores=rows,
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
        source_sha256={
            f: sha256(source / f)
            for f in (
                "catalogs/crowded.py",
                "map/operators/epsf.py",
                "map/operators/detector_response.py",
                "map/operators/brighter_fatter.py",
            )
        },
        coupling=coupling(),
        structured=trial(),
    )
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
