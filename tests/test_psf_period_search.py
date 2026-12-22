from dataclasses import replace

import numpy as np
import pytest

from benchmarks.bench_psf_period_search import (
    FREQUENCIES,
    TRAIN_DAYS,
    fixture,
    refit,
    scan,
)


@pytest.mark.parametrize("variable", [0, 1, None])
@pytest.mark.parametrize("off_grid", [False, True])
def test_noiseless_period_selection_and_joint_prediction(variable, off_grid):
    scene, truth = fixture(3, 1.65, variable, off_grid, noisy=False)
    precise = tuple(
        replace(v, stamp=replace(v.stamp, variance=v.stamp.variance / 100))
        for v in scene.training
    )
    frequency, active, _, refined = scan(precise, scene.positions)
    np.testing.assert_array_equal(active, [variable == 0, variable == 1])
    if variable is not None:
        if not off_grid:
            assert frequency[variable] == truth
        assert refined[variable] == pytest.approx(truth, rel=0, abs=3e-8)
    fit = refit(precise, scene.positions, refined, active)
    np.testing.assert_allclose(fit.held_flux, scene.held_truth, atol=1e-3, rtol=0)
    reversed_fit = refit(precise, scene.positions.flip(0), refined[::-1], active[::-1])
    np.testing.assert_allclose(reversed_fit.held_flux[:, ::-1], fit.held_flux)
    np.testing.assert_allclose(reversed_fit.held_sigma[:, ::-1], fit.held_sigma)


def test_faint_secondary_below_detection_limit_even_at_its_mean_image():
    scene, _ = fixture(3, 1.65, 1, False, noisy=False)
    _, active, _, _ = scan(scene.training, scene.positions)
    assert not active.any()


def test_period_score_equals_pixel_gls_with_one_free_neighbour_per_visit():
    scene, _ = fixture(11, 0.95, 1, True)
    _, _, gains, _ = scan(scene.training, scene.positions)
    # Test the bright star. The injected off-grid companion has independent
    # flux columns at every visit, as does the background.
    templates, values, visit_ids = [], [], []
    count = len(TRAIN_DAYS)
    for i, exposure in enumerate(scene.training):
        stamp = exposure.stamp
        xy = stamp.pixel_xy.flatten(0, 1)[:, None, :]
        unit = exposure.response(
            xy - exposure.reference_to_detector(scene.positions)
        ).numpy()
        scale = stamp.variance.flatten().sqrt().numpy()
        visits = np.broadcast_to(np.eye(count)[i], (len(xy), count))
        templates.append(
            np.column_stack((unit[:, 0], unit[:, 1:] * visits, visits)) / scale[:, None]
        )
        values.append(stamp.data.flatten().numpy() / scale)
        visit_ids.append(np.full(len(xy), i))
    matrix = np.concatenate(templates)
    data = np.concatenate(values)
    days = TRAIN_DAYS[np.concatenate(visit_ids)]

    def loss(columns):
        residual = data - columns @ np.linalg.lstsq(columns, data, rcond=None)[0]
        return residual @ residual

    null = loss(matrix)
    for index in (0, 33, 60):
        angle = 2 * np.pi * FREQUENCIES[index] * days
        columns = matrix[:, :1] * np.column_stack((np.sin(angle), np.cos(angle)))
        expected = null - loss(np.column_stack((matrix, columns)))
        assert gains[0, index] == pytest.approx(expected, abs=1e-9, rel=0)

    with pytest.raises(ValueError, match="training cadence"):
        scan(scene.training[:-1], scene.positions)
