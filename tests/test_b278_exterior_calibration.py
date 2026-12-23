import json
from types import SimpleNamespace

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS

from benchmarks._b278_exterior_calibration import (
    _select_registration,
    _tile_keys,
    calibrate_exterior,
    stellar_response,
)
from benchmarks.audit_b278_native_information import sky_in_frame


def test_detectors_integrate_full_mass_at_subpixel_centers():
    x, y = np.meshgrid(np.arange(-20, 21), np.arange(-20, 21))
    xy = np.column_stack((x.ravel(), y.ravel()))
    for center in ([-0.4, 0.2], [0.5, -0.5]):
        response = stellar_response(xy, center, [0.7, 1.6], [3.4, 4.8], 0.12)
        assert np.all(response >= 0)
        np.testing.assert_allclose(response.sum(), 1, atol=5e-6)


def test_exterior_fit_recovers_axis_widths_and_relative_map():
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [100.5, 100.5]
    wcs.wcs.crval = [30, -20]
    wcs.wcs.cdelt = [-0.36 / 3600, 0.36 / 3600]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    tangent = SkyCoord(30, -20, unit="deg").skyoffset_frame()
    x, y = np.meshgrid(np.arange(200), np.arange(200))
    native = np.column_stack((x.ravel(), y.ravel()))
    axis = np.arange(-27.5, 28, 7)
    u, v = np.meshgrid(axis, axis)
    sky = np.column_stack((u.ravel(), v.ravel()))
    sky = sky[np.max(abs(sky), axis=1) > 14]
    sky = np.vstack((sky, [[0, 0]]))
    rng = np.random.default_rng(183)
    fractions = 0.08
    extra = 1.25 / 0.36
    frames = []
    widths = [[1.16, 0.91], [1.26, 1.03]]
    residual = np.array([0.19, -0.14])
    for i, core in enumerate(widths):
        frame = SimpleNamespace(
            name=f"w{i + 1}",
            camera="w",
            wcs=wcs,
            correction=np.zeros(2),
            live=np.ones(x.shape, dtype=bool),
        )
        centers = sky_in_frame(frame, sky + i * residual, tangent)
        background = 20 + 0.01 * x - 0.015 * y
        frame.image = background + rng.normal(scale=0.9, size=x.shape)
        flux = rng.uniform(3200, 5200, len(centers))
        # This central object must not affect the training PSF.
        flux[-1] = 50000
        for j, (center, value) in enumerate(zip(centers, flux, strict=True)):
            if j == len(centers) - 1:
                local_core = [2.4, 2.1]
            else:
                local_core = core
            response = stellar_response(
                native, center, local_core, np.hypot(local_core, extra), fractions
            )
            frame.image += value * response.reshape(x.shape)
        frame.peaks = centers + rng.uniform(-0.2, 0.2, size=centers.shape)
        frames.append(frame)

    result = calibrate_exterior(
        frames,
        tangent,
        {
            "scene": {"fit_fwhm_arcsec": [0.75, 0.9], "fit_wing_fraction": fractions},
            "exterior_calibration": {
                "exterior_arcsec": 13,
                "outer_arcsec": 32,
                "tile_arcsec": 10,
            },
        },
    )
    json.dumps(result, allow_nan=False)
    for frame, width in zip(frames, widths, strict=True):
        report = result["frames"][frame.name]
        np.testing.assert_allclose(report["core_sigma_xy_pixel"], width, atol=0.015)
        np.testing.assert_array_equal(frame.correction, 0)
        profile = report["stellar_profiles"]
        assert profile["held"] > 7
        assert (
            profile["held_calibrated_core_rms_over_background"]["median"]
            < profile["held_prior_core_rms_over_background"]["median"]
        )
    np.testing.assert_array_equal(
        result["frames"]["w1"]["registration_coefficients"], 0
    )
    corrected = result["frames"]["w2"]
    np.testing.assert_allclose(
        corrected["registration_coefficients"][0], residual, atol=0.01
    )
    assert (
        corrected["registration"]["held_calibrated_psf_and_map_radius_arcsec"]["p90"]
        < 0.01
    )


def test_affine_selection_checks_spatial_training_prediction_and_leverage():
    axis = np.array([-75, -45, -15, 15, 45, 75], dtype=float)
    u, v = np.meshgrid(axis, axis)
    sky = np.column_stack((u.ravel(), v.ravel()))
    sky = sky[np.max(abs(sky), axis=1) > 37]
    tiles = _tile_keys(sky, 30)
    training = tiles.sum(axis=1) % 2 == 0
    coefficients = np.array([[0.1, -0.06], [0.002, 0.001], [0.001, 0.003]])
    displacement = coefficients[0] + sky @ coefficients[1:]
    settings = {"exterior_arcsec": 37}
    mode, fitted, selection = _select_registration(
        sky, displacement, tiles, training, settings
    )
    assert mode == "affine"
    assert selection["affine"]["p90"] < selection["translation"]["p90"]
    np.testing.assert_allclose(fitted, coefficients, atol=1e-12)

    mode, fitted, selection = _select_registration(
        sky, displacement, tiles, training & (sky[:, 0] > 0), settings
    )
    assert mode == "translation"
    assert selection is None
    np.testing.assert_array_equal(fitted[1:], 0)
