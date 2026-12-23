"""Independent Gaussian optical and sky injection truth in native pixels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import ndtr


@dataclass(frozen=True)
class GaussianComponent:
    """Intrinsic reference-plane Gaussian, or a point when both widths vanish."""

    center_xy: tuple[float, float]
    flux: float
    sigma_xy: tuple[float, float] = (0.0, 0.0)
    angle_radians: float = 0.0


@dataclass(frozen=True)
class GaussianMixturePSF:
    """Detector-axis Gaussian optical terms with optional subpixel offsets."""

    weights: tuple[float, ...]
    sigmas_xy: tuple[tuple[float, float], ...]
    offsets_xy: tuple[tuple[float, float], ...] | None = None


def _pixel_fraction(pixel, positions, scale):
    delta = -np.abs(pixel[:, None, :] - positions[None, :, :])
    upper = ndtr((delta + 0.5) / scale)
    lower = ndtr((delta - 0.5) / scale)
    return np.prod(upper - lower, axis=-1)


def render_components(components, operator, detector_xy, psf, *, order=64):
    """Render incident flux through an independent Gaussian ePSF.

    Incident reference-plane integrals use tensor-product Gauss-Hermite.
    Each detector pixel is integrated analytically as a unit box using
    Gaussian CDF differences. Rows follow component order and retain
    masking and finite-image flux losses.
    """
    weight, width = (
        np.asarray(psf.weights, dtype=float),
        np.asarray(psf.sigmas_xy, dtype=float),
    )
    offsets = (
        np.zeros_like(width)
        if psf.offsets_xy is None
        else np.asarray(psf.offsets_xy, dtype=float)
    )
    if (
        weight.ndim != 1
        or width.shape != (len(weight), 2)
        or offsets.shape != width.shape
        or not np.isfinite(weight).all()
        or not np.isfinite(width).all()
        or not np.isfinite(offsets).all()
        or np.any(weight < 0)
        or np.any(width <= 0)
        or not np.isclose(weight.sum(), 1.0, atol=1e-12, rtol=0)
    ):
        raise ValueError(
            "expected normalized nonnegative PSF masses and positive widths"
        )
    gain = float(operator.throughput)
    if not np.isfinite(gain) or gain <= 0 or order < 2:
        raise ValueError("invalid exposure gain or integration order")
    detector_xy = np.asarray(detector_xy, dtype=float)
    if (
        detector_xy.ndim != 2
        or detector_xy.shape[1] != 2
        or not np.isfinite(detector_xy).all()
    ):
        raise ValueError("expected finite detector pixel centers (N, 2)")
    nodes, masses = hermgauss(order)
    quadrature_xy = np.stack(np.meshgrid(nodes, nodes, indexing="ij"), axis=-1).reshape(
        -1, 2
    )
    quadrature_mass = np.outer(masses, masses).reshape(-1) / np.pi
    results = []
    for c in components:
        ref = np.asarray(c.center_xy, dtype=float)
        sigmas = np.asarray(c.sigma_xy, dtype=float)
        if (
            ref.shape != (2,)
            or sigmas.shape != (2,)
            or not np.isfinite(ref).all()
            or not np.isfinite(sigmas).all()
            or not np.isfinite(c.angle_radians)
            or not np.isfinite(c.flux)
            or c.flux < 0
        ):
            raise ValueError("invalid sky Gaussian")
        if np.all(sigmas == 0):
            incident = ref[None]
            flux_weights = np.ones(1)
        else:
            if np.any(sigmas <= 0):
                raise ValueError("an extended Gaussian needs two positive widths")
            s, q = np.sin(c.angle_radians), np.cos(c.angle_radians)
            rotation = np.array([[q, -s], [s, q]])
            incident = ref + ((np.sqrt(2) * quadrature_xy * sigmas) @ rotation.T)
            flux_weights = quadrature_mass
        positions = np.asarray(operator.forward_xy(incident), dtype=float)
        if positions.shape != incident.shape or not np.isfinite(positions).all():
            raise ValueError("invalid reference-to-detector map")
        image = np.zeros(len(detector_xy))
        for start in range(0, len(positions), 768):
            selected = slice(start, start + 768)
            part = positions[selected]
            mass = flux_weights[selected]
            for fraction, scale, offset in zip(weight, width, offsets, strict=True):
                image += fraction * (
                    _pixel_fraction(detector_xy, part + offset, scale) @ mass
                )
        results.append(gain * c.flux * image)
    return np.asarray(results).reshape(len(results), len(detector_xy))
