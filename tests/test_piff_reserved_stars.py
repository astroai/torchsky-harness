"""Contracts for the optional Piff reserved-star comparison."""

import numpy as np
import pytest

from benchmarks.bench_piff_reserved_stars import (
    CASE,
    PIFF_VERSION,
    _fixture,
    _shapes,
    run_case,
)


def test_fixture_has_disjoint_field_positions_and_phase_sets():
    train, reserved = _fixture()
    assert train.images.shape == (36, 17, 17)
    assert reserved.images.shape == (12, 17, 17)
    for transform in (np.rint, lambda xy: np.round(xy - np.rint(xy), 3)):
        a = set(map(tuple, transform(train.center_xy)))
        b = set(map(tuple, transform(reserved.center_xy)))
        assert a.isdisjoint(b)
    assert (reserved.center_xy > train.center_xy.min(axis=0)).all()
    assert (reserved.center_xy < train.center_xy.max(axis=0)).all()
    np.testing.assert_allclose(reserved.images.sum(axis=(1, 2)), 1.0, atol=1e-9, rtol=0)
    shapes = _shapes(reserved, reserved.images)
    assert (shapes[:, 1] > 0).all()
    assert (shapes[:, 2] < 0).all()
    assert (np.ptp(shapes, axis=0) > 0.04).all()


@pytest.mark.integration
def test_pinned_piff_and_torchsky_fit_reserved_native_shapes():
    pytest.importorskip("piff", reason="run under the isolated Piff environment")
    result = run_case()
    assert result["case"] == CASE
    assert result["piff"]["version"] == PIFF_VERSION
    assert len(result["reserved_centers_xy"]) == 12
    assert result["torchsky"]["package_content_sha256"]
    for method, maximum in (("piff", 2e-3), ("torchsky", 4e-2)):
        rms = result["results"][method]["rms_fractional_T_delta_e1_delta_e2"]
        assert len(rms) == 3
        assert np.all(np.asarray(rms) < maximum)
