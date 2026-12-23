"""Verify the pixel and CCD exclusions independently of the archived files."""

import numpy as np
import pytest
import torch

from benchmarks import bench_psf_decam_wing_transfer as study


def fixture():
    x, y = study.GRID.mT
    p = torch.exp(-(x.square() + y.square()) / 7)
    p = (p / p.sum()).reshape(1, 21, 21).repeat(4, 1, 1)
    flux = torch.tensor([85, 125, 300, 250], dtype=torch.float64)
    stamps = flux[:, None] * p.flatten(1) + 2 + 0.1 * x + 0.03 * y
    return stamps, torch.ones_like(stamps), p, flux


def test_held_wings_do_not_change_fitted_background_or_flux():
    data, weight, profiles, flux = fixture()
    original = data.clone()
    data[:, study.TEST] += 37
    expected, amplitude = study.fit_wings(data, weight, profiles, plane=True)
    torch.testing.assert_close(expected, original)
    torch.testing.assert_close(amplitude, flux)
    missed = data - expected
    result = study.metrics(missed, weight, amplitude)
    np.testing.assert_allclose(result[:, 0], 37.0)
    np.testing.assert_allclose(
        result[:, 1], 37.0 * int(study.TEST.sum()) / flux.numpy()
    )


def test_leave_out_whole_detector_and_handle_bad_pixels():
    data, weight, profiles, flux = fixture()
    chips = np.array([1, 1, 2, 2])
    error = flux[:, None] * study.TEST[None] * 0.003
    error[:2] *= 3
    masked = torch.nonzero(study.TEST)[0, 0]
    weight[:, masked] = 0
    error[:, masked] = torch.nan
    predicted = study.leave_chip_out(error, weight, flux, chips)
    torch.testing.assert_close(predicted[:2], flux[:2, None] * study.TEST[None] * 0.003)
    torch.testing.assert_close(predicted[2:], flux[2:, None] * study.TEST[None] * 0.009)
    assert np.isfinite(study.metrics(error, weight, flux)).all()
    with pytest.raises(ValueError, match="two distinct"):
        study.leave_chip_out(error, weight, flux, np.ones(4))
    weight[:, study.TRAIN] = 0
    with pytest.raises(ValueError, match="singular"):
        study.fit_wings(data, weight, profiles, plane=False)
