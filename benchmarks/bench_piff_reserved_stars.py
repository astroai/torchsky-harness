"""Compare installed Piff and torchsky on held-out synthetic star shapes.

Both methods fit the same monochromatic, noiseless, unit-flux stamps on a
single detector. A separate quadrature of a continuous elliptical Gaussian
sets native-pixel truth. Reserve stars at different field positions and dither
phases. The measured quantities are native-pixel stellar shape moments.

Run ``python -m benchmarks.bench_piff_reserved_stars --out /tmp/piff.json``
from the harness under an installed subject and Piff 1.7.0. For an isolated
peer, create a venv with ``pixi run -e test -- python -m venv
--system-site-packages /tmp/torchsky-piff`` and install ``Piff==1.7.0``
with its pip. Invoke that venv's Python from the same Pixi environment.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

PIFF_VERSION = "1.7.0"
CASE = "synthetic-piff-reserved-star-shapes-v1"
SIZE = 17
FIELD_SIZE = 96


@dataclass(frozen=True)
class StarStamps:
    center_xy: np.ndarray
    pixel_xy: np.ndarray
    images: np.ndarray


def _fixture() -> tuple[StarStamps, StarStamps]:
    nodes, weights = np.polynomial.legendre.leggauss(12)
    offsets = np.stack(np.meshgrid(nodes, nodes), axis=-1).reshape(-1, 2) / 2
    measures = np.outer(weights, weights).ravel() / 4
    axis = np.arange(SIZE) - SIZE // 2
    grid = np.stack(np.meshgrid(axis, axis), axis=-1)

    def sample(locations, phases):
        center = (np.asarray(locations)[:, None, :] + phases).reshape(-1, 2)
        anchor = np.rint(center).astype(int)
        pixels = anchor[:, None, None, :] + grid
        x, y = (2 * center / FIELD_SIZE - 1).T
        sigma = 0.95 + 0.12 * x - 0.1 * y
        g1 = 0.11 + 0.08 * x + 0.06 * y
        g2 = -0.07 + 0.075 * x - 0.055 * y
        maps = np.stack((1 + g1, g2, g2, 1 - g1), -1).reshape(-1, 2, 2)
        maps *= (sigma / np.sqrt(1 - g1**2 - g2**2))[:, None, None]
        covariance = maps @ maps.swapaxes(-1, -2)
        delta = pixels[..., None, :] - center[:, None, None, None, :] + offsets
        exponents = np.einsum(
            "n...i,nij,n...j->n...", delta, np.linalg.inv(covariance), delta
        )
        norm = 2 * np.pi * np.sqrt(np.linalg.det(covariance))
        images = (np.exp(-0.5 * exponents) @ measures) / norm[:, None, None]
        return StarStamps(center, pixels, images)

    train = sample(
        [(x, y) for y in (14, 48, 82) for x in (14, 48, 82)],
        [(-0.32, -0.15), (0.25, -0.34), (0.16, 0.27), (-0.24, 0.39)],
    )
    reserved = sample(
        [(27, 31), (32, 62), (62, 27), (67, 67), (48, 28), (73, 40)],
        [(-0.07, 0.41), (0.35, 0.07)],
    )
    return train, reserved


def _fit_piff(train, reserved, piff, galsim):
    def make_stars(stamps, data):
        stars = []
        for center, pixels, image in zip(
            stamps.center_xy, stamps.pixel_xy, data, strict=True
        ):
            x0, y0 = pixels[0, 0]
            stamp = galsim.ImageD(image.copy(), xmin=int(x0), ymin=int(y0), scale=1)
            star_data = piff.StarData(
                stamp, galsim.PositionD(*center), properties={"chipnum": 0}
            )
            stars.append(piff.Star(star_data, piff.StarFit(None)))
        return stars

    model = piff.SimplePSF(
        piff.Gaussian(centered=True, include_pixel=True),
        piff.Polynomial(order=1),
        max_iter=12,
    )
    model.fit(make_stars(train, train.images), {0: galsim.PixelScale(1)})
    accepted = sum(not star.is_flagged and not star.is_reserve for star in model.stars)
    if accepted != len(train.images):
        raise RuntimeError(
            f"Piff accepted {accepted} of {len(train.images)} training stars"
        )
    blank = make_stars(reserved, np.zeros_like(reserved.images))
    templates = model.interpolateStarList(blank)
    return np.stack([model.drawStar(template).image.array for template in templates])


def _fit_torchsky(train, reserved):
    import torch
    from torchsky.map.operators.epsf import BilinearSplinePixelResponse

    position = torch.from_numpy(train.center_xy)[:, None, None, :]
    pixels = torch.from_numpy(train.pixel_xy).double()
    images = torch.from_numpy(train.images)
    axis = torch.arange(-9, 10, dtype=torch.float64) / 2
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    logits = (-0.5 * (xx.square() + yy.square())).flatten().repeat(2, 2, 1)
    logits.requires_grad_()
    optimizer = torch.optim.LBFGS(
        [logits],
        max_iter=130,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-12,
        tolerance_change=1e-14,
    )

    def response():
        masses = logits.softmax(-1).reshape(2, 2, 19, 19)
        return BilinearSplinePixelResponse(
            masses, 2, logits.new_zeros(2), logits.new_full((2,), FIELD_SIZE)
        )

    def closure():
        optimizer.zero_grad()
        model = response().pixel_fractions(pixels, position)
        flux = (model * images).sum((-2, -1)) / model.square().sum((-2, -1))
        loss = (flux[:, None, None] * model - images).square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        return (
            response()
            .pixel_fractions(
                torch.from_numpy(reserved.pixel_xy).double(),
                torch.from_numpy(reserved.center_xy)[:, None, None, :],
            )
            .numpy()
        )


def _shapes(stamps, images):
    """Return unweighted native-pixel trace T and distortion e1/e2."""
    mass = images / images.sum(axis=(-2, -1), keepdims=True)
    local = stamps.pixel_xy - stamps.center_xy[:, None, None, :]
    centroid = np.einsum("nyx,nyxi->ni", mass, local)
    centered = local - centroid[:, None, None, :]
    q = np.einsum("nyx,nyxi,nyxj->nij", mass, centered, centered)
    size = q[:, 0, 0] + q[:, 1, 1]
    return np.column_stack(
        (size, (q[:, 0, 0] - q[:, 1, 1]) / size, 2 * q[:, 0, 1] / size)
    )


def run_case():
    import galsim
    import piff
    from torchsky_harness.subject import identify_subject

    if piff.__version__ != PIFF_VERSION:
        raise RuntimeError(f"expected Piff {PIFF_VERSION}, found {piff.__version__}")
    train, reserved = _fixture()
    sha = hashlib.sha256()
    for stamps in (train, reserved):
        for value in (stamps.center_xy, stamps.pixel_xy, stamps.images):
            sha.update(value.astype("<f8").tobytes())
    truth = _shapes(reserved, reserved.images)
    piff_predictions = _fit_piff(train, reserved, piff, galsim)
    torchsky_predictions = _fit_torchsky(train, reserved)
    results = {}
    for method, predicted in (
        ("piff", piff_predictions),
        ("torchsky", torchsky_predictions),
    ):
        shapes = _shapes(reserved, predicted)
        residual = shapes - truth
        residual[:, 0] /= truth[:, 0]
        results[method] = {
            "shape_T_e1_e2": shapes.tolist(),
            "rms_fractional_T_delta_e1_delta_e2": np.sqrt(
                np.mean(residual**2, axis=0)
            ).tolist(),
        }
    return {
        "case": CASE,
        "models": {
            "piff": "Pixel-integrated Gaussian with first-order parameter interpolation and fitted fluxes/centroids.",
            "torchsky": "Bilinearly mixed positive spline masses with supplied centroids and profiled fluxes.",
        },
        "piff": {
            "version": piff.__version__,
            "import_path": piff.__file__,
            "galsim_version": galsim.__version__,
        },
        "torchsky": identify_subject(),
        "fixture_sha256": sha.hexdigest(),
        "train_centers_xy": train.center_xy.tolist(),
        "reserved_centers_xy": reserved.center_xy.tolist(),
        "truth_T_e1_e2": truth.tolist(),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(run_case(), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
