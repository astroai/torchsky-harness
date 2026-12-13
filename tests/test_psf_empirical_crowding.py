"""Check catalogue scoring and source-free rendering in the crowding panel."""

from dataclasses import replace

import numpy as np
import torch
from torchsky.map.operators.empirical_psf import EmpiricalNeuralPSF

from benchmarks.bench_psf_empirical_crowding import (
    BACKGROUNDS,
    SCENES,
    _recover,
    _score_catalogue,
    _simulate,
)


def test_scoring_leaves_distant_detections_and_unrecovered_truth_unmatched():
    scored = _score_catalogue(
        np.array([[2.0, 3.0], [3.5, 3.0]]),
        np.array([100.0, 50.0]),
        np.array([[2.0, 3.25], [7.0, 7.0]], dtype=np.float32),
        np.array([125.0, 10.0]),
    )
    assert scored == {
        "matches": [
            {
                "truth_index": 0,
                "detection_index": 0,
                "centroid_error_pixels": 0.25,
                "fractional_flux_error": 0.25,
            }
        ],
        "unmatched_detections": 1,
        "unmatched_truth": 1,
    }


def test_pixel_search_and_heldout_prediction_allow_a_blank_catalogue():
    blank = SCENES[-1]
    stamps, positions, flux, truth = _simulate(blank)
    assert positions.shape == (0, 2)
    assert len(flux) == 0
    np.testing.assert_array_equal(truth, np.zeros_like(truth))
    stamps = [
        replace(stamp, data=torch.full_like(stamp.data, background))
        for stamp, background in zip(stamps, BACKGROUNDS, strict=True)
    ]
    response = EmpiricalNeuralPSF(condition_features=1, knot_shape=(5, 5))
    fit, prediction = _recover(stamps, blank, response)
    assert fit.positions_xy.shape == (0, 2)
    np.testing.assert_array_equal(prediction, truth)
