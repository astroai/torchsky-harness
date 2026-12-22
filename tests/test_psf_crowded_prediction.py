"""Held-pixel separation and false-source calibration for the crowded rounds."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from scipy.special import ndtr

from benchmarks import bench_psf_crowded_confirmation as discovery
from benchmarks import bench_psf_crowded_prediction as prediction


def test_joint_neighbours_predict_core_without_fitting_held_photons():
    grid = prediction.wir.GRID.numpy()
    phase = np.array([[0.13, 0.24], [-0.47, 0.06], [0.39, -0.19]])
    positions = np.array([[0.2, -0.1], [1.74, 0.67], [7.7, 0.22]])
    shift = grid[None, None] - (positions[None] + phase[:, None])[:, :, None, None]
    sigma = np.array([1.05, 0.86])
    response = (ndtr((shift + 0.5) / sigma) - ndtr((shift - 0.5) / sigma)).prod(-1)
    profiles = torch.from_numpy(response.reshape(3, 3, -1).transpose(0, 2, 1).copy())
    flux = profiles.new_tensor([1700, 380, 8000])
    plane = profiles.new_tensor(
        [[23.0, 0.5, 0.3], [27.0, -0.3, 0.4], [22.0, 0.73, -0.15]]
    )
    pixels = profiles @ flux + plane @ prediction.PLANE.mT
    precision = torch.ones_like(pixels)
    precision[:, 112] = 0
    result = prediction.linear_prediction(profiles, pixels, precision)
    primary = prediction.linear_prediction(profiles[:, :, :1], pixels, precision)
    assert result["rms_sigma"] < 1e-10
    assert result["primary_flux"] == pytest.approx(1700)
    assert primary["rms_sigma"] > 1
    changed = pixels.clone()
    changed[-1, prediction.CORE] += 9
    blind = prediction.linear_prediction(profiles, changed, precision)
    assert result["primary_flux"] == blind["primary_flux"]
    assert blind["rms_sigma"] == pytest.approx(9.0)


def test_confirmation_threshold_uses_finite_sample_order_statistic():
    assert discovery.upper_order_statistic(list(range(32)), 0.05) == 31
    assert discovery.upper_order_statistic(list(range(32)), 0.10) == 29
    with pytest.raises(ValueError, match="insufficient independent null"):
        discovery.upper_order_statistic(list(range(8)), 0.05)


def test_prediction_pixels_do_not_change_discovery_or_confirmation():
    cfg = prediction.config()["synthetic"]
    axis = torch.linspace(-3.5, 3.5, 13, dtype=discovery.GRID.dtype)
    bank = torch.cartesian_prod(axis, axis)
    scene = discovery.simulate(1.65, 8, 20261214)
    held = scene.exposures[-1]
    corrupted = replace(
        held, stamp=replace(held.stamp, data=held.stamp.data.flip(0) * 10)
    )
    replacement = replace(scene, exposures=(*scene.exposures[:-1], corrupted))
    first = discovery.propose(scene, cfg, bank)
    second = discovery.propose(replacement, cfg, bank)
    assert len(first[0]) > 0
    torch.testing.assert_close(first[0], second[0], rtol=0, atol=1e-10)
    torch.testing.assert_close(first[1], second[1], rtol=0, atol=1e-9)


def test_confirmation_profiles_same_primary_nuisance_under_both_models():
    from benchmarks import bench_psf_confirmation_centroid as centroid

    scene = discovery.simulate(1.65, 28, 49244)
    exposure = discovery.trim(scene.exposures, (2,))
    centers = scene.positions.clone()
    centers[0] += centers.new_tensor([0.31, -0.21])
    limit = 0.5

    both = centroid.with_primary_fit(exposure, centers, 0, limit)
    primary = centroid.with_primary_fit(exposure, centers[:1], 0, limit)
    assert torch.all((both.positions_xy[0] - centers[0]).abs() <= limit)
    torch.testing.assert_close(both.positions_xy[1], centers[1])
    assert both.chi2 <= primary.chi2 + 1e-9

    fixed = centers.new_zeros(2)
    result = centroid.confirmation_gains(scene, centers, fixed, limit)
    assert result[0] == fixed[0]
    assert both.flux[1] > 0
    torch.testing.assert_close(result[1], primary.chi2 - both.chi2)


def test_merge_control_rejects_bright_source_split_on_development_null():
    from benchmarks import bench_psf_confirmation_merge as merge

    scene = discovery.simulate("constant", 18, 20262221)
    # The two previous discovery proposals fit a single injected source.
    candidate = scene.positions.new_tensor(
        [
            [0.3793324228533549, 0.09005223811421154],
            [-0.3155227128106743, 0.45290993745267044],
        ]
    )
    result = merge.hypotheses(scene, candidate, 0.5)
    assert result.failure is None
    assert result.anchor_gain > 135
    assert result.companion_gain < 10
    matched = discovery.match_positions(scene.positions, result.accept(10))
    assert matched == {0: 0}


def test_merge_calibration_keeps_both_paths_that_can_admit_a_false_source():
    from benchmarks import bench_psf_confirmation_merge as merge

    single = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    pair = torch.cat((single, single.new_tensor([[0.3, 0.0]])))
    result = merge.Hypotheses(single, pair, 100.0, 25.0)
    assert result.largest_false_gain(single) == 25.0
    assert result.largest_false_gain(single[:0]) == 100.0
    assert len(result.accept(25.0)) == 1
    assert len(result.accept(24.9)) == 2
    assert len(result.accept(100.0)) == 0
