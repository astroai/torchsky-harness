"""Independent analytical controls for the real-image injection lane."""

from dataclasses import dataclass

import numpy as np
import pytest
from astropy.wcs import WCS
from scipy.special import erf

from benchmarks import _shared_sky_injection_truth as renderer
from benchmarks import bench_shared_sky_injections as bench
from benchmarks.bench_shared_sky_representations import grid


@dataclass
class DiagonalDetector:
    throughput: float = 0.82

    @staticmethod
    def forward_xy(xy):
        return xy * np.array([1.12, 0.91]) + [0.15, -0.22]


def test_gaussian_quadrature_matches_closed_form_pixel_convolution():
    axis = np.arange(-12, 13)
    pixel = np.stack(np.meshgrid(axis, axis, indexing="ij"), -1).reshape(-1, 2)
    operator = DiagonalDetector()
    psf = renderer.GaussianMixturePSF(
        (0.8, 0.2), ((0.58, 0.71), (1.42, 1.33)), ((0.03, -0.02), (-0.12, 0.08))
    )
    sources = (
        renderer.GaussianComponent((0.29, -0.32), 3.8),
        renderer.GaussianComponent((-0.55, 0.73), 7.3, (0.88, 1.34)),
    )
    actual = renderer.render_components(sources, operator, pixel, psf, order=72)
    reference = []
    for source in sources:
        image = np.zeros(len(pixel))
        for fraction, blur, shift in zip(
            psf.weights, psf.sigmas_xy, psf.offsets_xy, strict=True
        ):
            offset = pixel - operator.forward_xy(np.array([source.center_xy])) - shift
            width = np.hypot(blur, np.array(source.sigma_xy) * [1.12, 0.91])
            box = 0.5 * (
                erf((offset + 0.5) / (np.sqrt(2) * width))
                - erf((offset - 0.5) / (np.sqrt(2) * width))
            )
            image += fraction * box.prod(1)
        reference.append(image * source.flux * operator.throughput)
    np.testing.assert_allclose(actual, reference, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        actual.sum(1),
        np.array([p.flux for p in sources]) * operator.throughput,
        atol=1e-8,
    )
    subset = np.abs(pixel[:, 0]) < 2
    cropped = renderer.render_components(
        sources, operator, pixel[subset], psf, order=72
    )
    np.testing.assert_allclose(cropped, actual[:, subset], atol=1e-13, rtol=0)
    assert np.all(cropped.sum(1) < actual.sum(1))


def test_compensated_diffuse_score_removes_a_plane_and_true_stellar_signal():
    coords, area = grid(128)
    scale = 3.0
    center = np.array([16.0, 21.0])
    physical = center + coords.numpy() * scale
    settings = {
        "primary_flux_in_training_err": 100,
        "companion_to_primary": 0.3,
        "compact_sigma_reference_pixels": 0.40,
        "diffuse_flux_in_training_err": 110,
        "truth_core_sigma_detector_xy": [0.53, 0.61],
        "truth_wing_sigma_detector_xy": [1.40, 1.58],
        "truth_stress_wing_sigma_detector_xy": [2.0, 2.3],
        "truth_nominal_wing_fraction": 0.075,
        "truth_stress_wing_fraction": 0.22,
    }
    injections = bench.cases(center, 0.01, settings)
    flux = {
        label: bench.incident_density(case[0], physical, area * scale**2)
        for label, case in injections.items()
    }
    w = bench.diffuse_weight(physical, np.array(injections["diffuse"][0][0].center_xy))
    np.testing.assert_allclose(
        np.column_stack((np.ones(len(physical)), physical)).T @ w, 0, atol=1e-10
    )
    flux["diffuse"] += 0.17 - physical @ [0.38, -0.21]
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [20, 20]
    wcs.wcs.crval = [250, -30]
    wcs.wcs.cdelt = [-1.7e-5, 1.7e-5]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    result = bench.score_contrasts(physical, area, scale, center, injections, flux, wcs)
    assert result["diffuse_throughput"] == pytest.approx(1.0, abs=5e-10)
    assert result["stellar_false_diffuse_over_diffuse_truth"] == 0
    assert result["wing_change_false_diffuse_over_diffuse_truth"] == 0
    assert result["compact_windows"]["pair"]["separation_vector_error_norm_mas"] == 0
