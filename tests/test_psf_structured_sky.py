"""Independent controls for background propagation and positive searches."""

import numpy as np
import pytest
import torch

from benchmarks import bench_psf_structured_sky as study
from torchsky.catalogs import profile_crowded_field


def test_detector_interaction_matches_quadratic_and_conserves_charge():
    report = study.coupling()
    sky = np.asarray(report["sky_electrons_per_pixel"])
    rows = report["scores"]
    np.testing.assert_allclose(rows["affine"]["relative_response_l2"], 0, atol=1e-14)
    # E[D(S+B)]-E[D(B)]-E[D(S)]+E[D(0)] = 2 alpha S B.
    p = study.point(study.GRID, [0.23, -0.16], 1.1)
    np.testing.assert_allclose(
        rows["quadratic"]["mass_difference"], 2 * 2e-6 * sky * p.sum(), atol=1e-14
    )
    coarse, mid, fine = [rows[f"brighter_fatter_{steps}"] for steps in (64, 128, 256)]
    np.testing.assert_allclose(fine["mass_difference"], 0, atol=1e-12)
    assert fine["relative_response_l2"][-1] > 0
    a, b, c = (
        np.asarray(row["isolated_amplitude_error"]) for row in (coarse, mid, fine)
    )
    assert np.all(np.abs(c[1:] - b[1:]) < np.abs(b[1:] - a[1:]))


def test_native_search_recovers_a_pair_and_profiles_sky_under_null():
    index = 9
    noise = np.zeros((len(study.VISITS), len(study.AXIS), len(study.AXIS)))
    scenes = study.observe(np.array([0.15, -0.5, 1.2]), 37.0, noise, index)
    at = torch.from_numpy(study.BANK[[0, index]])
    fit = profile_crowded_field(scenes["rendered"], at)
    np.testing.assert_allclose(fit.flux, [study.PRIMARY, study.FAINT], rtol=1e-11)
    np.testing.assert_allclose(fit.background_coefficients, [37.0], rtol=1e-11)
    null = profile_crowded_field(scenes["rendered"], at[:1])
    statistic, xy = study.search(scenes["rendered"])
    np.testing.assert_array_equal(xy, study.BANK[index])
    assert statistic == pytest.approx(float(null.chi2 - fit.chi2), rel=1e-10)
    assert profile_crowded_field(scenes["unblurred"], at).chi2 > 1


def test_calibration_threshold_is_an_order_statistic_over_field_maxima():
    assert study.threshold(np.arange(99)[::-1], 0.05) == 94.0
    with pytest.raises(ValueError):
        study.threshold(np.arange(4), 0.05)


def test_learned_sky_is_shared_across_visits_and_has_no_offset_mode():
    modes = study.learn_templates(count=40, rank=3, seed=957)
    assert set(modes) == {"image_pca", "foreground_corrected", "residual_pca"}
    for value in modes.values():
        assert value.shape == (2, 17, 17, 3)
        torch.testing.assert_close(
            value.mean((1, 2)), torch.zeros(2, 3, dtype=value.dtype), rtol=0, atol=1e-12
        )
        design = value.reshape(-1, 3)
        torch.testing.assert_close(design.mT @ design, torch.eye(3, dtype=value.dtype))


def test_bright_peak_subtraction_uses_no_held_star_information():
    stack = []
    for sigma, dither in study.VISITS:
        values = study.point(study.GRID - dither, [-2.0, 3.0], sigma)
        stack.append((values - values.mean()).ravel())
    signal = np.concatenate(stack)[None, :]
    zero = np.zeros_like(signal)
    batch = np.concatenate([signal, zero])
    np.testing.assert_allclose(study.remove_peaks(batch), 0, atol=1e-14)
    np.testing.assert_array_equal(batch[0], signal[0])


def test_normalizing_a_sky_pedestal_into_the_psf_changes_flux_at_zero_residual():
    # Constant flux fraction per pixel before normalizing a finite stamp.
    axis = torch.arange(-10, 11, dtype=torch.float64)
    x, y = torch.meshgrid(axis, axis, indexing="xy")
    pos = torch.stack((x, y), dim=-1)
    source = torch.zeros((1, 2), dtype=x.dtype)
    core = study.GaussianPixelResponse(x.new_tensor(1.3))
    mass = core(pos).sum()
    pedestal = 1e-5
    f, b = 15000.0, 480.0
    stamp = study.NativePixelStamp(b + f * core(pos) / mass, torch.ones_like(x), pos)

    def contaminated(offset):
        return (core(offset) / mass + pedestal) / (1 + x.numel() * pedestal)

    result = profile_crowded_field(
        [study.CrowdedFieldExposure(stamp, contaminated)], source
    )
    assert result.chi2 < 1e-18
    assert result.flux.item() / f - 1 == pytest.approx(0.00441)
    assert result.background.item() == pytest.approx(b - f * pedestal)
