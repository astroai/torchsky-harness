"""Small exact controls for the B278 profiled design diagnostics."""

import json

import numpy as np
import pytest

from benchmarks._b278_profile_rank import profile_rank


def test_identity_with_duplicate_column_has_a_science_null():
    identity = np.eye(3)
    science = np.column_stack((identity, identity[:, 1]))
    result = profile_rank(science, np.empty((3, 0)), ["x", "y", "z", "y_copy"])

    assert result["rank"] == 3
    assert result["nuisance_rank"] == 0
    np.testing.assert_allclose(
        result["projected_singular_values"], [np.sqrt(2), 1, 1, 0]
    )
    np.testing.assert_allclose(
        result["unprojected_singular_values"], [np.sqrt(2), 1, 1, 0]
    )
    null = np.asarray(result["right_null_basis"])
    np.testing.assert_allclose(science @ null.T, 0, atol=1e-15)
    np.testing.assert_allclose(np.abs(null[0]), [0, 1 / np.sqrt(2), 0, 1 / np.sqrt(2)])
    assert result["sigma_by_label"] == {"x": 1, "y": None, "z": 1, "y_copy": None}


def test_profiled_rank_uses_unprojected_scale_and_retained_nuisance_span():
    science = np.array([[4.0, 0], [1e-17, 0], [0, 2]])
    nuisance = np.array([[1.0, 2], [0, 0], [0, 0]])
    result = profile_rank(science, nuisance, ["absorbed", "identified"])

    assert result["n_rows"] == 3
    assert result["science_labels"] == ["absorbed", "identified"]
    assert result["rank"] == result["nuisance_rank"] == 1
    assert result["absolute_tolerance"] == 12 * np.finfo(np.float64).eps
    assert result["projected_singular_values"] == pytest.approx([2, 1e-17], abs=1e-18)
    assert result["sigma_by_label"] == {"absorbed": None, "identified": 0.5}
    assert result["projected_norm_fraction_by_label"] == pytest.approx(
        {"absorbed": 2.5e-18, "identified": 1}, abs=1e-19
    )
    assert result["relative_null_projection_by_label"] == {
        "absorbed": 1,
        "identified": 0,
    }
    null = np.asarray(result["right_null_basis"])
    compensation = np.asarray(result["null_nuisance_compensation"])
    np.testing.assert_allclose(
        science @ null.T + nuisance @ compensation.T, 0, atol=1e-15
    )
    np.testing.assert_allclose(compensation, -null[:, :1] * np.array([0.8, 1.6]))


def test_wide_design_reports_every_null_direction_and_serializes_to_json():
    science = np.array([[2.0, 0, 0, 0], [0, 3, 3, 0]])
    labels = ["known", "mixed_a", "mixed_b", "missing"]
    result = profile_rank(science, np.empty((2, 0)), labels)

    assert result["rank"] == 2
    np.testing.assert_allclose(
        result["projected_singular_values"], [3 * np.sqrt(2), 2, 0, 0]
    )
    null = np.asarray(result["right_null_basis"])
    assert null.shape == (2, 4)
    np.testing.assert_allclose(science @ null.T, 0, atol=1e-15)
    np.testing.assert_allclose(null @ null.T, np.eye(2), atol=1e-15)
    assert result["sigma_by_label"] == dict(
        zip(labels, [0.5, None, None, None], strict=True)
    )
    assert result["projected_norm_fraction_by_label"]["missing"] is None
    assert result["relative_null_projection_by_label"] == pytest.approx(
        dict(zip(labels, [0, 1 / np.sqrt(2), 1 / np.sqrt(2), 1], strict=True))
    )
    assert json.loads(json.dumps(result, allow_nan=False)) == result
