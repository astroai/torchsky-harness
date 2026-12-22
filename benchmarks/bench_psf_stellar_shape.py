"""Known-flux check of the noise cost of extra freedom in stellar photometry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr
import torch
from torchsky.map.operators.stellar_photometry import (
    fit_stellar_fluxes,
    stellar_shape_modes,
)

from torchsky_harness.subject import identify_subject, sha256


def pixels(center, sigma):
    """Exact rectangular Gaussian integrals with flux defined inside the stamp."""
    edge = np.arange(-10.5, 11.5)
    cdf = ndtr((edge - center[..., None]) / sigma[..., None])
    x, y = np.diff(cdf, axis=2).transpose(1, 0, 2)
    values = x[:, None, :] * y[:, :, None]
    return values / values.sum((1, 2), keepdims=True)


def trial(seed=92716, count=512):
    rng = np.random.default_rng(seed)
    center = rng.uniform(-0.5, 0.5, (count, 2))
    sigma = rng.uniform(1.45, 2.1, (count, 2))
    p = pixels(center, sigma)
    sign = rng.choice([-1.0, 1.0], size=(count, 2))
    offset = 0.1 * sign
    width = sigma * (1 + 0.05 * rng.choice([-1.0, 1.0], size=(count, 2)))
    # A neighboring source is deliberately absent from the fitted scene.
    cases = dict(
        exact=p,
        offset_and_width=pixels(center + offset, width),
        neighbor=p + 0.2 * pixels(center + sign * np.array([4.0, 3.0]), sigma),
    )
    profile = torch.from_numpy(p)
    modes = stellar_shape_modes(profile)
    y, x = np.mgrid[-10:11, -10:11]
    basis = np.stack([np.ones_like(x), x, y], -1)
    sky = 400.0
    read = 5.0
    axis = np.arange(-23, 24)
    outer_inertia = (
        47 * np.square(axis).sum() - 21 * np.square(np.arange(-10, 11)).sum()
    )
    cov = np.diag(
        (sky + read**2) / np.array([47**2 - 21**2, outer_inertia, outer_inertia])
    )
    prior = torch.from_numpy(cov).expand(count, -1, -1)
    estimates = {}
    for total in (5000, 500000):
        by_case = {}
        for label, truth in cases.items():
            mean = sky + total * truth
            random_plane = rng.multivariate_normal(np.zeros(3), cov, size=count)
            observed = (
                rng.poisson(mean)
                - sky
                + rng.normal(0, read, mean.shape)
                + np.einsum("ijk,nk->nij", basis, random_plane)
            )
            # Expected variance of the nominal isolated source. This is a
            # controlled experiment at known input brightness. No observed
            # residuals or true companion flux enter either set of weights.
            weight = torch.from_numpy(1 / (sky + read**2 + total * p))
            fits = {}
            for name, perturbations in (("fixed", None), ("shift_shape", modes)):
                result = fit_stellar_fluxes(
                    torch.from_numpy(observed),
                    profile,
                    inverse_variance=weight,
                    sky_covariance=prior,
                    profile_modes=perturbations,
                )
                diff = result.flux.numpy() - total
                fits[name] = dict(
                    rms_fraction=float(np.sqrt(np.mean(diff**2)) / total),
                    mean_bias_fraction=float(np.mean(diff) / total),
                    median_abs_fraction=float(np.median(abs(diff)) / total),
                    formal_sigma_fraction=float(
                        np.sqrt(np.mean(result.flux_variance.numpy())) / total
                    ),
                    rms_standardized=float(
                        np.sqrt(np.mean(diff**2 / result.flux_variance.numpy()))
                    ),
                )
            by_case[label] = fits
        estimates[str(total)] = by_case
    return dict(
        seed=seed,
        stars_per_case=count,
        sky_electrons=sky,
        read_sigma_electrons=read,
        pixel_sigma_range=[1.45, 2.1],
        stamp_width=21,
        weights="nominal isolated flux and profile plus sky and read variance",
        cases={
            "exact": "Same integrated pixel profile.",
            "offset_and_width": "Independent signs for 0.1 pixel per axis and 5% changes in both Gaussian widths.",
            "neighbor": "Additional 20% flux in an unmodeled star 5 pixels away.",
        },
        estimates=estimates,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    subject = identify_subject()
    source = Path(subject["import_path"]).parent / "map/operators/stellar_photometry.py"
    report = dict(
        subject=subject,
        script_sha256=sha256(Path(__file__)),
        stellar_photometry_sha256=sha256(source),
        **trial(),
    )
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
