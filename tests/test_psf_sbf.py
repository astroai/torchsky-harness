"""SBF fixture and scoring regressions independent of the fitted models."""

from dataclasses import replace

import numpy as np
import pytest

from benchmarks import bench_psf_sbf as sbf


def test_halo_generator_conserves_aperture_loss_on_finite_window():
    camera = replace(sbf.CAMERAS[0], halo_fraction=1.0)
    pixels = sbf._pixels(7)
    halo = sbf._render(pixels, camera)
    width = 7.5
    expected = 2 / np.pi * np.arcsin(width**2 / (width**2 + camera.halo_scale**2))
    assert 0 < expected < 1
    assert halo.sum() == pytest.approx(expected, abs=1e-13)
    assert np.all(halo > 0)


def test_likelihood_summary_keeps_boundaries_and_amplitude_units():
    # A quadratic has a known continuous minimum between adjacent grid points.
    interior = (sbf.TRIALS - 19.3).square()
    lower = (sbf.TRIALS + 1).square()
    upper = (sbf.TRIALS - 115).square()
    result = sbf._summary([interior, lower, upper])
    assert result["field_flux"] == pytest.approx([19.3, 0, 100])
    assert result["boundary_count"] == 2
    assert result["grid_likelihood_ratio_95_coverage"] == pytest.approx(1 / 3)
    assert result["pooled_flux"] == pytest.approx((19.3 - 1 + 115) / 3)


def test_aperture_ablation_preserves_all_shared_native_measurements():
    rng = np.random.default_rng(921)
    camera = sbf.CAMERAS[1]
    stamp, _ = sbf._calibration(camera, rng)
    wide = sbf._extend_calibration(camera, stamp, rng)
    for field in ("pixel_xy", "data", "variance", "mask"):
        np.testing.assert_array_equal(
            getattr(wide, field)[28:69, 28:69], getattr(stamp, field)
        )
