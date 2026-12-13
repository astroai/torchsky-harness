"""Compare shutter- and field-dependent curved trails with actual TRIPPy."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
import torch
from torchsky.map.operators.epsf import IntegratedPixelResponse
from torchsky_harness.subject import identify_subject

from .bench_psf_trippy import (
    ALPHA,
    BETA,
    SHAPE,
    import_trippy,
    quadrature,
    trippy_template,
    write_json,
)


@dataclass(frozen=True)
class Trail:
    name: str
    velocity: tuple[float, float]
    acceleration: tuple[float, float] = (0, 0)
    shutter_slope: float = 0.0  # shutter rate 1 + 2 * shutter_slope * time
    log_alpha_gradient: float = 0.0  # per detector pixel in x

    def displacement(self, time):
        return (
            time[:, None] * self.velocity + 0.5 * time[:, None] ** 2 * self.acceleration
        )


CASES = (
    Trail("stationary", (0, 0)),
    Trail("straight", (6.0, -3.0)),
    Trail("ramped_shutter", (14.0, 3.0), shutter_slope=0.8),
    Trail("curved", (13.0, 0.0), (-4.0, 42.0)),
    Trail("curved_spatial_and_shutter", (16.0, -3.0), (6.0, 44.0), 0.8, 0.045),
)
SEED = 20261205
INCIDENT_E = 36000.0
BACKGROUND_E = 18.0
NATIVE_TIME_ORDER = 48
NATIVE_PIXEL_ORDER = 6
XY = np.indices(SHAPE, dtype=float)[::-1].transpose(1, 2, 0).copy()
REFERENCE_X = (SHAPE[1] - 1) / 2


def _alpha(x, gradient):
    return ALPHA * np.exp(gradient * (x - REFERENCE_X))


def reference_pixel_image(case, midpoint, *, time_order=80, pixel_order=14):
    """Independent NumPy integration with a denser time and pixel rule."""
    time, measure = quadrature(time_order)
    px, area = quadrature(pixel_order)
    offsets = XY[:, :, None, None, :] - midpoint
    dx = offsets[..., 0] + px[:, None]
    dy = offsets[..., 1] + px[None, :]
    result = np.zeros(SHAPE)
    for (x, y), weight in zip(
        case.displacement(time),
        measure * (1 + 2 * case.shutter_slope * time),
        strict=True,
    ):
        alpha2 = _alpha(midpoint[0] + x, case.log_alpha_gradient) ** 2
        z = ((dx - x) ** 2 + (dy - y) ** 2) / alpha2
        result += (weight * (BETA - 1) / (np.pi * alpha2)) * (
            ((1 + z) ** -BETA @ area) @ area
        )
    return result


class MoffatField:
    def __init__(self, log_alpha_gradient):
        px, area = quadrature(NATIVE_PIXEL_ORDER)
        self.offset = torch.from_numpy(np.stack(np.meshgrid(px, px), -1).reshape(-1, 2))
        self.weights = torch.from_numpy(np.outer(area, area).ravel())
        self.gradient = log_alpha_gradient

    def pixel_fractions(self, detector_xy, source_xy):
        alpha2 = ALPHA**2 * torch.exp(
            2 * self.gradient * (source_xy[..., 0] - REFERENCE_X)
        )
        delta = (detector_xy - source_xy).unsqueeze(-2) + self.offset
        z = delta.square().sum(-1) / alpha2[..., None]
        return ((1 + z).pow(-BETA) @ self.weights) * ((BETA - 1) / (torch.pi * alpha2))


def native_template(case, *, time_order=NATIVE_TIME_ORDER):
    time, measure = quadrature(time_order)
    response = MoffatField(case.log_alpha_gradient)
    integrated = IntegratedPixelResponse(
        (response,) * len(time),
        torch.from_numpy(case.displacement(time)),
        torch.from_numpy(measure * (1 + 2 * case.shutter_slope * time)),
    )
    pixels = torch.from_numpy(XY)

    def template(midpoint):
        return integrated.pixel_fractions(pixels, torch.from_numpy(midpoint)).numpy()

    return template


def straight_surrogate(case):
    """Fit a line to the supplied trajectory with the supplied shutter weights."""
    time, measure = quadrature(8)
    weights = measure * (1 + 2 * case.shutter_slope * time)
    displacement = case.displacement(time)
    mean_shift = weights @ displacement
    tc = time - weights @ time
    slope = (weights * tc) @ displacement / (weights @ tc**2)
    return mean_shift, slope


def profile_fit(image, template, approximate_center):
    centered_image = image - image.mean()

    def fit(position):
        response = template(position)
        centered = response - response.mean()
        flux = max(0.0, float((centered * centered_image).sum() / (centered**2).sum()))
        return flux, float(((centered_image - flux * centered) ** 2).sum())

    fit_result = minimize(
        lambda shift: fit(approximate_center + shift)[1],
        np.zeros(2),
        method="Powell",
        bounds=[(-0.9, 0.9)] * 2,
        options={"xtol": 2e-5, "ftol": 1e-9},
    )
    if not fit_result.success:
        raise RuntimeError(f"profiled fit failed: {fit_result.message}")
    position = approximate_center + fit_result.x
    flux, _ = fit(position)
    return flux, position


def run_case(out):
    trippy, version, compatibility = import_trippy()
    rng = np.random.default_rng(SEED)
    reports = []
    for i, case in enumerate(CASES):
        center = np.array([24.24 + 0.07 * i, 23.82 - 0.08 * i])
        approximate = center + [0.19, -0.23]
        expected = reference_pixel_image(case, center)
        truth_noiseless = BACKGROUND_E + INCIDENT_E * expected
        images = {
            "noiseless": truth_noiseless,
            "poisson": rng.poisson(truth_noiseless).astype(float),
        }
        native = native_template(case)
        offset, velocity = straight_surrogate(case)

        def peer(midpoint):
            location = midpoint + offset
            return trippy_template(
                trippy,
                location,
                velocity,
                alpha=_alpha(location[0], case.log_alpha_gradient),
            )[0]

        generator_check = reference_pixel_image(
            case, center, time_order=104, pixel_order=16
        )
        rows = {}
        for tool, model in (("torchsky", native), ("trippy", peer)):
            errors = {}
            for noise, image in images.items():
                flux, position = profile_fit(image, model, approximate)
                errors[noise] = {
                    "flux_e": flux,
                    "midpoint_xy_px": position.tolist(),
                    "fractional_flux_error": flux / INCIDENT_E - 1,
                    "midpoint_error_px": float(np.linalg.norm(position - center)),
                }
            rows[tool] = {
                "max_abs_pixel_fraction_error": float(
                    np.abs(model(center) - expected).max()
                ),
                "estimates": errors,
            }
        reports.append(
            {
                "case": case.name,
                "midpoint_xy_px": center.tolist(),
                "velocity_px_per_s": case.velocity,
                "acceleration_px_per_s2": case.acceleration,
                "shutter_slope": case.shutter_slope,
                "log_alpha_gradient_per_px": case.log_alpha_gradient,
                "captured_incident_fraction": float(expected.sum()),
                "reference_convergence_max_abs": float(
                    np.abs(expected - generator_check).max()
                ),
                "input_sha256": {
                    name: hashlib.sha256(image.astype("<f8").tobytes()).hexdigest()
                    for name, image in images.items()
                },
                "results": rows,
            }
        )
    out.mkdir(parents=True, exist_ok=False)
    write_json(
        out / "score.json",
        {
            "subject": identify_subject(),
            "trippy_version": version,
            "trippy_compatibility": compatibility,
            "seed": SEED,
            "incident_electrons": INCIDENT_E,
            "background_electrons_per_pixel": BACKGROUND_E,
            "native_quadrature": {
                "time_order": NATIVE_TIME_ORDER,
                "pixel_order_per_axis": NATIVE_PIXEL_ORDER,
            },
            "scope": "Synthetic one-second exposures with a supplied relative trajectory, shutter and Moffat field law. Both arms profile amplitude and background and fit the unknown midpoint on the same native pixels. TRIPPy receives the shutter-weighted straight trajectory and PSF width at its center.",
            "cases": reports,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run_case(parser.parse_args().out)
