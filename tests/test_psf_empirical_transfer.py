"""Protocol and nuisance-profile checks for the empirical transfer benchmark."""

import numpy as np
import torch

from benchmarks.bench_psf_empirical_transfer import (
    CALIBRATION_LIMIT,
    DETECTOR_SEEDS,
    RESERVED_LIMIT,
    TARGET_CAL_SEEDS,
    TARGET_RESERVED_SEEDS,
    _profile,
    _stamps,
)


def test_target_reserved_positions_and_phases_are_disjoint_reproducible_draws():
    calibration = _stamps(
        DETECTOR_SEEDS[-1], *TARGET_CAL_SEEDS, CALIBRATION_LIMIT, role="calibration"
    )
    reserved = _stamps(
        DETECTOR_SEEDS[-1], *TARGET_RESERVED_SEEDS, RESERVED_LIMIT, role="reserved"
    )
    repeated = _stamps(
        DETECTOR_SEEDS[-1], *TARGET_RESERVED_SEEDS, RESERVED_LIMIT, role="reserved"
    )
    assert {tuple(row) for row in np.floor(calibration.center)}.isdisjoint(
        {tuple(row) for row in np.floor(reserved.center)}
    )
    assert calibration.phase.max() < reserved.phase.min()
    assert np.max(np.abs(reserved.hint - reserved.center)) < 0.2
    assert not np.array_equal(reserved.hint, reserved.center)
    np.testing.assert_array_equal(reserved.image, repeated.image)
    assert np.min(reserved.truth) >= 0
    assert np.max(reserved.truth.sum(axis=1)) <= 1.0
    assert np.min(reserved.truth.sum(axis=1)) > 0.99


def test_flux_background_profile_recovers_both_nuisance_parameters():
    template = torch.tensor([[0.01, 0.40, 0.29, 0.13]])
    image = 125.0 * template + 3.25
    flux, sky, prediction = _profile(template, image)
    torch.testing.assert_close(flux, torch.tensor([[125.0]]))
    torch.testing.assert_close(sky, torch.tensor([[3.25]]))
    torch.testing.assert_close(prediction, image)
