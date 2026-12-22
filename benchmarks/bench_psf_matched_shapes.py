"""Compare five fitted PSFs on matched native detector stamps and held-out stars.

Use pinned Piff 1.7.0 with the Pixi harness's installed torchsky. The fixtures
use a spatially varying elliptical Gaussian and a separate, asymmetric wing
mixture. Calibrate on 36 stamps per fixture and reserve 12 stamps at disjoint
positions and dither phases. The analytic densities are integrated with
independent Gauss–Legendre quadrature. This is a noiseless, monochromatic
simulation of one detector in pixel coordinates.

Run ``python -m benchmarks.bench_psf_matched_shapes --out /tmp/psf.json`` in
the isolated Piff environment described by ``bench_piff_reserved_stars``.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.bench_piff_reserved_stars import (
    FIELD_SIZE,
    PIFF_VERSION,
    StarStamps,
    _fit_torchsky as _fit_bilinear_spline,
    _fixture as _gaussian_fixture,
)

CASE = "synthetic-matched-psf-shapes-v1"
APERTURE_RADII_PIX = (1.5, 3.0, 5.5)
NEURAL_STEPS = 240
NEURAL_SEED = 469
GALAXY_SIGMA_PIX = 2.1
METHODS = {
    "piff_gaussian": "Piff Gaussian with first-order parameter interpolation.",
    "piff_pixelgrid": "Piff PixelGrid, 19 knots at 0.5-pixel pitch, Lanczos(3), first-order basis interpolation.",
    "torchsky_affine_gaussian": "Unit Gaussian transformed by first-order scale and reduced-shear fields via torchsky's affine pixel integral.",
    "torchsky_bilinear_spline": "Fixed 2x2 detector field grid of positive 19x19 spline masses at 0.5-pixel pitch.",
    "torchsky_neural": "Detector-coordinate network emitting positive 19x19 spline masses; 240 Adam steps from the model initialization.",
}


def _gaussian_covariance(sigma, g1, g2):
    transform = np.stack((1 + g1, g2, g2, 1 - g1), -1).reshape(-1, 2, 2)
    transform *= np.asarray(sigma / np.sqrt(1 - g1 * g1 - g2 * g2)).reshape(-1, 1, 1)
    return transform @ transform.swapaxes(-1, -2)


def _components(stamps, fixture):
    """Return independent continuous means, covariance and relative flux."""
    x, y = (2 * stamps.center_xy / FIELD_SIZE - 1).T
    covariance = _gaussian_covariance(
        0.95 + 0.12 * x - 0.1 * y,
        0.11 + 0.08 * x + 0.06 * y,
        -0.07 + 0.075 * x - 0.055 * y,
    )
    if fixture == "gaussian":
        return np.zeros((len(x), 1, 2)), covariance[:, None], np.ones((len(x), 1))
    if fixture != "asymmetric_wings":
        raise ValueError(f"unknown truth fixture {fixture}")
    fraction = 0.10 + 0.06 * x - 0.04 * y
    displacement = np.column_stack((1.8 + 0.55 * x, -1.0 + 0.45 * y))
    # Move both components so the total continuous photocentre is the supplied astrometry.
    means = np.stack(
        (-fraction[:, None] * displacement, (1 - fraction[:, None]) * displacement),
        axis=1,
    )
    wings = _gaussian_covariance(1.65 + 0.12 * y, 0.14 + 0.06 * x, 0.1 - 0.09 * y)
    return (
        means,
        np.stack((covariance, wings), axis=1),
        np.column_stack((1 - fraction, fraction)),
    )


def _integrate(stamps, means, covariances, fractions):
    """Independent quadrature of an elliptical Gaussian mixture in unit pixels."""
    nodes, weights = np.polynomial.legendre.leggauss(14)
    offsets = np.stack(np.meshgrid(nodes, nodes), axis=-1).reshape(-1, 2) / 2
    measures = np.outer(weights, weights).ravel() / 4
    delta = stamps.pixel_xy - stamps.center_xy[:, None, None, :]
    output = np.zeros(delta.shape[:-1])
    for mean, cov, fraction in zip(
        means.swapaxes(0, 1), covariances.swapaxes(0, 1), fractions.T, strict=True
    ):
        position = delta[..., None, :] + offsets - mean[:, None, None, None, :]
        r2 = np.einsum("n...i,nij,n...j->n...", position, np.linalg.inv(cov), position)
        scale = fraction / (2 * np.pi * np.sqrt(np.linalg.det(cov)))
        output += (np.exp(-0.5 * r2) @ measures) * scale[:, None, None]
    return output


def _fixture(fixture):
    return tuple(
        replace(stamps, images=_integrate(stamps, *_components(stamps, fixture)))
        for stamps in _gaussian_fixture()
    )


def _fit_piff(
    train,
    reserved,
    family,
    piff,
    galsim,
    *,
    pitch=0.5,
    knots=19,
    order=1,
    trust_pos=True,
):
    def make_stars(stamps, data):
        stars = []
        for center, pixels, image in zip(
            stamps.center_xy, stamps.pixel_xy, data, strict=True
        ):
            x0, y0 = pixels[0, 0]
            stamp = galsim.ImageD(image.copy(), xmin=int(x0), ymin=int(y0), scale=1)
            star_data = piff.StarData(
                stamp,
                galsim.PositionD(*center),
                properties={"chipnum": 0, "trust_pos": trust_pos},
            )
            stars.append(piff.Star(star_data, piff.StarFit(None)))
        return stars

    if family == "gaussian":
        profile = piff.Gaussian(centered=True, include_pixel=True)
        interpolation = piff.Polynomial(order=order)
    elif family == "pixelgrid":
        profile = piff.PixelGrid(
            scale=pitch, size=knots, interp=galsim.Lanczos(3), centered=True
        )
        interpolation = piff.BasisPolynomial(order=order, solver="cpp")
    else:
        raise ValueError(f"unknown Piff model {family}")
    model = piff.SimplePSF(profile, interpolation, max_iter=15)
    model.fit(make_stars(train, train.images), {0: galsim.PixelScale(1)})
    accepted = sum(not item.is_flagged and not item.is_reserve for item in model.stars)
    if accepted != len(train.images):
        raise RuntimeError(
            f"Piff {family} accepted {accepted} of {len(train.images)} standards"
        )
    templates = model.interpolateStarList(
        make_stars(reserved, np.zeros_like(reserved.images))
    )
    return np.stack([model.drawStar(template).image.array for template in templates])


def _profile_flux(prediction, images):
    return (prediction * images).sum((-2, -1), keepdim=True) / prediction.square().sum(
        (-2, -1), keepdim=True
    )


def _fit_affine_gaussian(train, reserved):
    from scipy.optimize import least_squares
    import torch
    from torchsky.map.operators.affine_psf import affine_gaussian_mixture_pixel_integral

    def prepare(stamps):
        center = torch.from_numpy(stamps.center_xy)
        field = torch.cat(
            (torch.ones_like(center[:, :1]), 2 * center / FIELD_SIZE - 1), dim=1
        )
        offsets = torch.from_numpy(stamps.pixel_xy) - center[:, None, None, :]
        return field, offsets

    train_design, train_offsets = prepare(train)
    observed = torch.from_numpy(train.images)
    weights = observed.new_ones(1)
    means = observed.new_zeros((1, 2))
    cov = torch.eye(2, dtype=observed.dtype)[None]

    def predict(params, design, offsets):
        sigma, g1, g2 = (design @ torch.from_numpy(params.reshape(3, 3))).unbind(-1)
        shear = torch.stack((1 + g1, g2, g2, 1 - g1), -1).reshape(-1, 2, 2)
        transform = (
            shear * (sigma / (1 - g1.square() - g2.square()).sqrt())[:, None, None]
        )
        return affine_gaussian_mixture_pixel_integral(
            offsets, transform[:, None, None], weights, means, cov
        )

    def residual(params):
        prediction = predict(params, train_design, train_offsets)
        return (
            (prediction * _profile_flux(prediction, observed) - observed)
            .numpy()
            .ravel()
        )

    initial = np.array([1.0, 0, 0, 0, 0, 0, 0, 0, 0])
    lower = np.array([0.55, -0.26, -0.26, -0.25, -0.15, -0.15, -0.25, -0.15, -0.15])
    upper = np.array([1.8, 0.26, 0.26, 0.25, 0.15, 0.15, 0.25, 0.15, 0.15])
    fit = least_squares(
        residual, initial, bounds=(lower, upper), ftol=1e-11, gtol=1e-11, xtol=1e-11
    )
    if not fit.success:
        raise RuntimeError(f"affine Gaussian calibration failed: {fit.message}")
    return predict(fit.x, *prepare(reserved)).numpy()


def _fit_neural(train, reserved):
    import torch
    from torchsky.map.operators.empirical_psf import EmpiricalNeuralPSF

    def prepare(stamps):
        return torch.from_numpy(stamps.pixel_xy).double(), torch.from_numpy(
            stamps.center_xy
        )[:, None, None, :]

    bounds = torch.tensor([[0, 0], [FIELD_SIZE, FIELD_SIZE]], dtype=torch.float64)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(NEURAL_SEED)
        model = EmpiricalNeuralPSF(
            knot_shape=(19, 19),
            oversampling=2,
            hidden_features=24,
            detector_bounds_xy=bounds,
        ).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    train_coordinates = prepare(train)
    observed = torch.from_numpy(train.images)
    history = []
    for _ in range(NEURAL_STEPS):
        prediction = model.pixel_fractions(*train_coordinates)
        loss = (
            (prediction * _profile_flux(prediction, observed) - observed)
            .square()
            .mean()
        )
        history.append(float(loss.detach()))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        prediction = model.pixel_fractions(*prepare(reserved)).numpy()
    optimization = {
        "steps": NEURAL_STEPS,
        "seed": NEURAL_SEED,
        "first_step_loss": history[0],
        "last_step_loss": history[-1],
    }
    return prediction, optimization


def _fit_warped_template(train, reserved):
    import torch
    from torchsky.map.operators.affine_psf import affine_gaussian_mixture_pixel_integral

    def prepare(stamps):
        center = torch.from_numpy(stamps.center_xy)
        design = torch.cat(
            (torch.ones_like(center[:, :1]), 2 * center / FIELD_SIZE - 1), dim=1
        )
        offsets = torch.from_numpy(stamps.pixel_xy) - center[:, None, None, :]
        return design, offsets

    observed = torch.from_numpy(train.images)
    train_input = prepare(train)
    field = observed.new_zeros((3, 3), requires_grad=True)
    logits = observed.new_tensor([0.82, 0.09, 0.09]).log().requires_grad_()
    offsets = observed.new_tensor([[0.8, 0.15], [-0.23, -0.75]]).requires_grad_()
    widths = observed.new_zeros(2, requires_grad=True)
    covariance = torch.eye(2, dtype=observed.dtype)
    optimizer = torch.optim.LBFGS(
        [field, logits, offsets, widths],
        max_iter=100,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-11,
        tolerance_change=1e-14,
    )

    def predict(design, xy):
        scale, g1, g2 = (design @ field).unbind(-1)
        sigma = 0.5 + scale.sigmoid()
        g1, g2 = 0.38 * g1.tanh(), 0.38 * g2.tanh()
        shear = torch.stack((1 + g1, g2, g2, 1 - g1), -1).unflatten(-1, (2, 2))
        warp = shear * (sigma / (1 - g1.square() - g2.square()).sqrt())[:, None, None]
        weights = logits.softmax(0)
        means = torch.cat((offsets.new_zeros((1, 2)), 3 * offsets.tanh()))
        means = means - weights @ means
        template_widths = torch.cat(
            (widths.new_ones(1), 0.65 + 2.65 * widths.sigmoid())
        )
        return affine_gaussian_mixture_pixel_integral(
            xy,
            warp[:, None, None],
            weights,
            means,
            template_widths.square()[:, None, None] * covariance,
        )

    def loss():
        prediction = predict(*train_input)
        return (
            (prediction * _profile_flux(prediction, observed) - observed).square()
        ).mean()

    def closure():
        optimizer.zero_grad()
        value = loss()
        value.backward()
        return value

    initial = float(loss().detach())
    optimizer.step(closure)
    with torch.no_grad():
        final_loss = float(loss())
        if not np.isfinite(final_loss) or final_loss > initial:
            raise RuntimeError(
                "shared template calibration did not improve on its initial state"
            )
        prediction = predict(*prepare(reserved)).numpy()
        return prediction, {
            "max_steps": 100,
            "initial_mean_square": initial,
            "final_mean_square": final_loss,
            "template_weights": logits.softmax(0).tolist(),
        }


def _measure(stamps, images):
    if images.shape != stamps.images.shape or not np.isfinite(images).all():
        raise ValueError("invalid predicted native pixels")
    retained = images.sum((-2, -1), keepdims=True)
    if (retained <= 0).any():
        raise ValueError("a measured stamp has no positive net flux")
    mass = images / retained
    local = stamps.pixel_xy - stamps.center_xy[:, None, None, :]
    centroid = np.einsum("nyx,nyxi->ni", mass, local)
    centered = local - centroid[:, None, None, :]
    q = np.einsum("nyx,nyxi,nyxj->nij", mass, centered, centered)
    size = q[:, 0, 0] + q[:, 1, 1]
    if (size <= 0).any():
        raise ValueError("a measured stamp has nonpositive second-moment trace")
    x, y = centered[..., 0], centered[..., 1]
    fourth = np.stack(
        [(mass * x ** (4 - k) * y**k).sum((-2, -1)) / size**2 for k in range(5)], axis=1
    )
    r2 = (local * local).sum(-1)
    aperture = np.stack(
        [(images * (r2 <= radius**2)).sum((-2, -1)) for radius in APERTURE_RADII_PIX],
        axis=1,
    )
    return {
        "size_pix2": size,
        "distortion_e1_e2": np.column_stack(
            ((q[:, 0, 0] - q[:, 1, 1]) / size, 2 * q[:, 0, 1] / size)
        ),
        "centroid_dx_dy_pix": centroid,
        "aperture_energy": aperture,
        "fourth_xxxx_xxxy_xxyy_xyyy_yyyy_over_T2": fourth,
    }


def _score(stamps, prediction, truth):
    measured = _measure(stamps, prediction)
    errors = {key: measured[key] - truth[key] for key in truth}
    errors["fractional_size"] = errors.pop("size_pix2") / truth["size_pix2"]
    return {
        "metrics_by_star": {key: value.tolist() for key, value in measured.items()},
        "rms_errors": {
            key: np.sqrt(np.mean(value * value, axis=0)).tolist()
            for key, value in errors.items()
        },
        "rms_pixel_error": float(np.sqrt(np.mean((prediction - stamps.images) ** 2))),
        "minimum_predicted_pixel": float(prediction.min()),
    }


def _galaxy_data(stamps, fixture):
    """Convolve the continuous truth density with four known sheared galaxies."""
    indices = np.array([0, 3, 6, 9])
    galaxies = StarStamps(
        stamps.center_xy[indices], stamps.pixel_xy[indices], stamps.images[indices]
    )
    applied = np.array([[-0.055, 0.025], [0.04, 0.06], [0.03, -0.05], [-0.045, -0.04]])
    galaxy_cov = _gaussian_covariance(GALAXY_SIGMA_PIX, *applied.T)
    means, psf_cov, fractions = _components(galaxies, fixture)
    truth = _integrate(galaxies, means, psf_cov + galaxy_cov[:, None], fractions)
    return indices, applied, truth


def _fit_galaxy_shears(psf_stamps, observed):
    """Fit one fixed model through discretely sampled PSFs with profiled fluxes."""
    from scipy.optimize import least_squares
    from scipy.signal import fftconvolve

    axis = np.arange(observed.shape[-1]) - observed.shape[-1] // 2
    xy = np.stack(np.meshgrid(axis, axis), axis=-1)
    recovered = []
    for psf, image in zip(psf_stamps, observed, strict=True):

        def residual(shear):
            inv_cov = np.linalg.inv(_gaussian_covariance(GALAXY_SIGMA_PIX, *shear))[0]
            radius2 = np.einsum("...i,ij,...j->...", xy, inv_cov, xy)
            density = np.exp(-0.5 * radius2)
            model = fftconvolve(psf, density / density.sum(), mode="same")
            flux = np.sum(model * image) / np.sum(model * model)
            return (flux * model - image).ravel()

        fit = least_squares(residual, np.zeros(2), bounds=(-0.25, 0.25), gtol=1e-12)
        if not fit.success or fit.active_mask.any():
            raise RuntimeError(
                f"galaxy shear fit did not find an interior solution: {fit.message}"
            )
        recovered.append(fit.x)
    return np.stack(recovered)


def _score_galaxies(psf_stamps, data):
    indices, applied, observed = data
    recovered = _fit_galaxy_shears(psf_stamps[indices], observed)
    return {
        "recovered_g1_g2": recovered.tolist(),
        "rms_delta_g1_g2": np.sqrt(
            np.mean((recovered - applied) ** 2, axis=0)
        ).tolist(),
    }


def _digest(*stamps):
    digest = hashlib.sha256()
    for batch in stamps:
        for array in (batch.center_xy, batch.pixel_xy, batch.images):
            digest.update(array.astype("<f8").tobytes())
    return digest.hexdigest()


def run_case(*, warped_template=False):
    import galsim
    import piff
    from torchsky_harness.subject import identify_subject

    if piff.__version__ != PIFF_VERSION:
        raise RuntimeError(f"expected Piff {PIFF_VERSION}, found {piff.__version__}")
    result = {}
    descriptions = METHODS.copy()
    if warped_template:
        descriptions["torchsky_warped_template"] = (
            "A shared learned, photocentre-constrained three-component template "
            "deformed by a field-dependent width and shear; profiled fluxes."
        )
    for name in ("gaussian", "asymmetric_wings"):
        train, reserved = _fixture(name)
        truth = _measure(reserved, reserved.images)
        galaxy_data = _galaxy_data(reserved, name)
        methods = {
            "piff_gaussian": lambda: _fit_piff(
                train, reserved, "gaussian", piff, galsim
            ),
            "piff_pixelgrid": lambda: _fit_piff(
                train, reserved, "pixelgrid", piff, galsim
            ),
            "torchsky_affine_gaussian": lambda: _fit_affine_gaussian(train, reserved),
            "torchsky_bilinear_spline": lambda: _fit_bilinear_spline(train, reserved),
            "torchsky_neural": lambda: _fit_neural(train, reserved),
        }
        if warped_template:
            methods["torchsky_warped_template"] = lambda: _fit_warped_template(
                train, reserved
            )
        fits = {}
        for method, fit in methods.items():
            start = perf_counter()
            prediction = fit()
            elapsed = perf_counter() - start
            optimization = None
            if method in ("torchsky_neural", "torchsky_warped_template"):
                prediction, optimization = prediction
            fits[method] = {
                **_score(reserved, prediction, truth),
                "known_galaxy_shear": _score_galaxies(prediction, galaxy_data),
                "fit_and_predict_seconds": elapsed,
            }
            if optimization is not None:
                fits[method]["optimization"] = optimization
        result[name] = {
            "fixture_sha256": _digest(train, reserved),
            "train_centers_xy_pix": train.center_xy.tolist(),
            "reserved_centers_xy_pix": reserved.center_xy.tolist(),
            "truth_by_star": {key: value.tolist() for key, value in truth.items()},
            "galaxies": {
                "reserved_indices": galaxy_data[0].tolist(),
                "applied_g1_g2": galaxy_data[1].tolist(),
                "oracle_psf": _score_galaxies(reserved.images, galaxy_data),
            },
            "fits": fits,
        }
    return {
        "case": CASE,
        "models": descriptions,
        "aperture_radii_pix": APERTURE_RADII_PIX,
        "galaxy_fit": {
            "sigma_pix": GALAXY_SIGMA_PIX,
            "common_estimator": "Fit reduced shear and profile flux with pixel-lattice convolution. Galaxy size, centroid, and Gaussian morphology are supplied.",
            "independent_truth": "Continuous convolution of Gaussian galaxy and fixture PSF, then quadrature over native pixels. The oracle fit uses the truth point-source stamps in the same pixel-lattice estimator.",
        },
        "piff": {
            "version": piff.__version__,
            "import_path": piff.__file__,
            "galsim_version": galsim.__version__,
        },
        "torchsky": identify_subject(),
        "fixtures": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--warped-template", action="store_true")
    args = parser.parse_args()
    result = json.dumps(
        run_case(warped_template=args.warped_template), indent=2, allow_nan=False
    )
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(result + "\n")


if __name__ == "__main__":
    main()
