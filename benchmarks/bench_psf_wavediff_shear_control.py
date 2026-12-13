"""Diagnose shear bias with a Gaussian forward fit through sampled native ePSFs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import galsim
import numpy as np
from scipy.fft import fftfreq, fftshift, ifftshift, irfft2, rfft2, rfftfreq
from scipy.optimize import least_squares

from benchmarks.bench_psf_wavediff import _sha, galaxy_rings
from benchmarks.bench_psf_weak_lensing import (
    NOISE_LEVELS,
    RESPONSIVITY,
    SHEARS,
    _measure_shear,
)


class NativeGaussianModel:
    """Convolve an elliptical Gaussian with an interpolated finite native ePSF."""

    def __init__(self, psf, grid_size=64):
        self.grid_size = grid_size
        size = len(psf)
        if psf.shape != (size, size) or size % 2 != 1 or size > grid_size:
            raise ValueError("expected an odd square PSF within the Fourier grid")
        first = grid_size // 2 - size // 2
        self.stamp = (slice(first, first + size),) * 2
        padded = np.zeros((grid_size, grid_size))
        padded[self.stamp] = psf
        self.otf = rfft2(ifftshift(padded))
        self.kx = rfftfreq(grid_size)[None, :]
        self.ky = fftfreq(grid_size)[:, None]

    def render(self, parameters, offset_xy=None):
        log_x, yx, log_y = parameters
        x = np.exp(log_x)
        y = np.exp(log_y)
        covariance_power = (x * self.kx + yx * self.ky) ** 2 + (y * self.ky) ** 2
        transfer = np.exp(-2 * np.pi**2 * covariance_power)
        if offset_xy is not None:
            dx, dy = offset_xy
            transfer = transfer * np.exp(-2j * np.pi * (dx * self.kx + dy * self.ky))
        return fftshift(irfft2(self.otf * transfer, s=(self.grid_size,) * 2))[
            self.stamp
        ]

    def fit(self, stamp):
        centered = stamp - stamp.mean()

        def residual(parameters):
            template = self.render(parameters)
            template -= template.mean()
            flux = max(0, np.vdot(centered, template) / np.vdot(template, template))
            return (flux * template - centered).ravel()

        result = least_squares(
            residual,
            [np.log(1.8), 0.0, np.log(1.8)],
            bounds=(
                [np.log(0.55), -5.0, np.log(0.55)],
                [np.log(6.0), 5.0, np.log(6.0)],
            ),
        )
        if not result.success or np.any(result.active_mask):
            raise RuntimeError(
                f"Gaussian shape fit failed or reached a bound: {result.message}"
            )
        log_x, yx, log_y = result.x
        xx, yy = np.exp(2 * log_x), yx**2 + np.exp(2 * log_y)
        return np.array([xx - yy, 2 * np.exp(log_x) * yx]) / (xx + yy)


def _gaussian_shear(observed, psfs, grid_size=64):
    recovered = np.empty(observed.shape[:3] + (2,))
    for ring, psf in enumerate(psfs):
        model = NativeGaussianModel(psf, grid_size)
        for noise in range(observed.shape[0]):
            for shear in range(observed.shape[2]):
                shapes = [model.fit(stamp) for stamp in observed[noise, ring, shear]]
                recovered[noise, ring, shear] = np.mean(shapes, axis=0) / RESPONSIVITY
    return recovered


def _bias(estimated):
    design = np.column_stack((np.ones(len(SHEARS)), SHEARS))
    rows = {}
    for label, axis_values in zip(NOISE_LEVELS, estimated, strict=True):
        coefficients = np.linalg.lstsq(design, axis_values.mean(axis=0), rcond=None)[0]
        rows[label] = {
            "multiplicative_bias": (np.diag(coefficients[1:]) - 1).tolist(),
            "additive_bias": coefficients[0].tolist(),
            "shear_response": coefficients[1:].T.tolist(),
        }
    return rows


def _paired_multiplicative_bias(estimated, oracle):
    """Return estimator differences conditioned on the same independent rings."""
    design = np.column_stack((np.ones(len(SHEARS)), SHEARS))
    slope = np.linalg.pinv(design)[1:]
    difference = np.einsum("is,nrsi->nri", slope, estimated - oracle)
    paired = {}
    for label, rings in zip(NOISE_LEVELS, difference, strict=True):
        mean = rings.mean(axis=0)
        error = (
            1.96 * rings.std(axis=0, ddof=1) / np.sqrt(len(rings))
            if len(rings) > 1
            else None
        )
        paired[label] = {
            "difference": mean.tolist(),
            "paired_ring_95": np.column_stack((mean - error, mean + error)).tolist()
            if error is not None
            else None,
        }
    return paired


def run(directory, output, rings):
    input_file = directory / "input.npz"
    truth_file = directory / "truth.npy"
    protocol = json.loads((directory / "protocol.json").read_text())
    input_digest = _sha(input_file)
    if (
        input_digest != protocol["input_sha256"]
        or _sha(truth_file) != protocol["truth_sha256"]
    ):
        raise ValueError("frozen fixture failed its digest check")
    truth = np.load(truth_file, allow_pickle=False)
    if not 1 <= rings <= len(truth):
        raise ValueError("rings must be within the fixture's held support")
    indices = np.linspace(0, len(truth) - 1, rings).round().astype(int)
    with np.load(input_file, allow_pickle=False) as frozen:
        observed = galaxy_rings(dict(frozen))[:, indices]
    arms = {"oracle": truth[indices]}
    for name in ("wavediff", "torchsky", "torchsky_wavefront"):
        path = directory / f"{name}.npy"
        if not path.is_file():
            continue
        metadata = json.loads(path.with_suffix(".json").read_text())
        if metadata["input_sha256"] != input_digest or metadata[
            "predictions_sha256"
        ] != _sha(path):
            raise ValueError(f"{name} predictions do not match the fixture")
        arms[name] = np.load(path, allow_pickle=False)[indices]
    estimates = {
        name: {
            "regauss": _measure_shear(galsim, observed, psfs),
            "gaussian_forward_fit": _gaussian_shear(observed, psfs),
        }
        for name, psfs in arms.items()
    }
    result = {
        "source_sha256": _sha(Path(__file__)),
        "input_sha256": input_digest,
        "fixture_seed": protocol["rng_seed"],
        "galsim": galsim.__version__,
        "held_ring_indices": indices.tolist(),
        "profile": "elliptical Gaussian with fixed centroid and profiled flux and background",
        "convolution": "64-pixel padded Fourier interpolation of a finite native ePSF",
        "metrics": {
            name: {estimator: _bias(values) for estimator, values in methods.items()}
            for name, methods in estimates.items()
        },
        "multiplicative_bias_relative_to_exact_psf": {
            name: {
                estimator: _paired_multiplicative_bias(
                    values, estimates["oracle"][estimator]
                )
                for estimator, values in methods.items()
            }
            for name, methods in estimates.items()
            if name != "oracle"
        },
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rings", type=int, default=12)
    args = parser.parse_args()
    run(args.work, args.out, args.rings)


if __name__ == "__main__":
    main()
