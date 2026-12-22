"""Numerical checks for the composed native observation operator."""

from types import SimpleNamespace

import numpy as np
import torch
from astropy.wcs import WCS
from torchsky.map.operators.epsf import SplinePixelResponse

from benchmarks import _shared_sky_native_operator as native
from benchmarks import bench_shared_sky_47tuc as pilot
from benchmarks import refine_shared_sky_native_operator as refine
from benchmarks.bench_shared_sky_representations import tensor


def test_composed_operator_round_trips_and_matches_point_response():
    ref = WCS(naxis=2)
    ref.wcs.crpix = [10, 12]
    ref.wcs.crval = [6.0, -71.0]
    ref.wcs.cdelt = [-0.00002, 0.00002]
    ref.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    target = ref.deepcopy()
    target.wcs.crpix += [4.0, -3.0]
    psf = SplinePixelResponse(
        tensor([[0.1, 0.05, 0.1], [0.0, 0.4, 0.2], [0.05, 0.1, 0.0]]), 2, True
    )
    correct = native.NativeExposure(
        SimpleNamespace(wcs=ref),
        SimpleNamespace(wcs=target),
        psf,
        np.array([0.1, -0.3]),
        np.array([[0.002, -0.001], [0.001, -0.002]]),
        1.19,
        -0.2,
    )
    reference_points = np.array([[14.31, 19.45], [19.17, 18.22]])
    nominal = reference_points + [4, -3]
    expected = nominal + correct.shift + (nominal - native.ORIGIN) @ correct.linear.T
    np.testing.assert_allclose(
        correct.forward_xy(reference_points), expected, atol=1e-7
    )
    np.testing.assert_allclose(
        correct.inverse_xy(expected), reference_points, atol=1e-7
    )
    xx, yy = np.meshgrid(np.arange(9, 32), np.arange(9, 32), indexing="xy")
    pixels = np.column_stack((xx.ravel(), yy.ravel()))
    result = correct.quadrature_matrix(pixels, reference_points, area=0.22)
    direct = pilot.exact_matrix(
        psf, tensor(pixels), tensor(correct.forward_xy(reference_points)), 0.22 * 1.19
    )
    torch.testing.assert_close(result, direct, rtol=0, atol=5e-16)
    torch.testing.assert_close(result.sum(0), tensor([0.22 * 1.19] * 2))


def test_affine_correction_recovers_a_preexisting_wcs_residual_with_outliers():
    rng = np.random.default_rng(194)
    nominal = rng.uniform(100, 1950, size=(80, 2))
    shift = np.array([-0.10, 0.21])
    linear = np.array([[1.6e-4, -1e-4], [2.1e-4, -2e-4]])
    ideal = nominal + shift + (nominal - native.ORIGIN) @ linear.T
    seen = ideal + rng.normal(0, 0.003, size=ideal.shape)
    seen[:16] += rng.normal(0.75, 0.1, size=(16, 2))
    fitted_shift, fitted_linear = native.fit_geometry(nominal, seen, affine=True)
    median_shift, zero = native.fit_geometry(nominal, seen, affine=False)
    error = np.linalg.norm(
        ideal - (nominal + fitted_shift + (nominal - native.ORIGIN) @ fitted_linear.T),
        axis=1,
    )
    translation = np.linalg.norm(
        ideal - (nominal + median_shift + (nominal - native.ORIGIN) @ zero.T), axis=1
    )
    assert np.median(error) < 0.008
    assert np.median(error) < 0.1 * np.median(translation)


def test_calibration_support_keeps_reference_pairs_independent():
    wcs = WCS(naxis=2)
    pixels = np.ones((256, 256))
    missing = pixels.copy()
    missing[113, 112] = 0
    unusable = pixels.copy()
    unusable[112, 112] = 0
    frames = [SimpleNamespace(wcs=wcs, weight=w) for w in (pixels, missing, unusable)]
    peaks = np.array([[112, 112], [220, 220]])
    centers = np.array([[219, 224]])
    xy, support = native._pairwise_support(
        frames, centers, peaks, {"calibration_guard_pixels": 32}
    )
    np.testing.assert_array_equal(xy[:, 1, :], peaks)
    np.testing.assert_array_equal(support, [[True, True, False], [False, False, False]])


def test_refinement_selection_uses_grid_disagreement_with_stable_patch_ids():
    def scored(gaussian, neural):
        return {
            "status": "scored",
            "arms": {
                label: {"held": {"2": {"quadrature_rms_over_err": q}}}
                for label, q in (("gaussian", gaussian), ("neural", neural))
            },
        }

    rows = [
        scored(0.01, 0.4),
        {"status": "insufficient_live_pixels"},
        scored(1.2, 3.6),
        scored(2.0, 0.1),
    ]
    selected, total = refine.select_patches(rows, threshold=1.0, limit=1)
    assert selected == [(3.6, 2)]
    assert total == 2
