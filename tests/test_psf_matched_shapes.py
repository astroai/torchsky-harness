"""Independent checks of the matched PSF fixtures and installed comparators."""

import numpy as np
import pytest

from benchmarks.bench_psf_matched_shapes import (
    METHODS,
    _components,
    _fixture,
    _galaxy_data,
    _measure,
    _score_galaxies,
    run_case,
)
from benchmarks.bench_piff_reserved_stars import _fixture as _legacy_gaussian


def test_native_truth_has_shared_geometry_and_asymmetric_centered_wings():
    gaussian_train, gaussian_reserved = _fixture("gaussian")
    wings_train, wings_reserved = _fixture("asymmetric_wings")
    for gaussian, wings, legacy in zip(
        (gaussian_train, gaussian_reserved),
        (wings_train, wings_reserved),
        _legacy_gaussian(),
        strict=True,
    ):
        np.testing.assert_array_equal(gaussian.center_xy, wings.center_xy)
        np.testing.assert_array_equal(gaussian.pixel_xy, wings.pixel_xy)
        np.testing.assert_allclose(gaussian.images, legacy.images, atol=1e-14)
        means, _, mass = _components(wings, "asymmetric_wings")
        np.testing.assert_allclose(np.einsum("nk,nki->ni", mass, means), 0, atol=1e-15)
        assert (
            _measure(wings, wings.images)["aperture_energy"][:, 1]
            < _measure(gaussian, gaussian.images)["aperture_energy"][:, 1]
        ).all()
    assert set(map(tuple, np.rint(gaussian_train.center_xy))).isdisjoint(
        set(map(tuple, np.rint(gaussian_reserved.center_xy)))
    )
    assert len(wings_reserved.images) == 12


@pytest.mark.parametrize("fixture", ["gaussian", "asymmetric_wings"])
def test_common_known_galaxy_forward_fit_checks_oracle_sampling_floor(fixture):
    _, reserved = _fixture(fixture)
    data = _galaxy_data(reserved, fixture)
    score = _score_galaxies(reserved.images, data)
    assert len(score["recovered_g1_g2"]) == 4
    assert np.max(score["rms_delta_g1_g2"]) < 3e-3


@pytest.mark.integration
def test_all_installed_models_train_and_return_reserved_predictions():
    pytest.importorskip("piff")
    pytest.importorskip("torchsky.map.operators.affine_psf")
    pytest.importorskip("torchsky.map.operators.empirical_psf")
    result = run_case()
    assert result["piff"]["version"] == "1.7.0"
    assert result["torchsky"]["package_content_sha256"]
    for name, fixture in result["fixtures"].items():
        assert set(fixture["fits"]) == set(METHODS)
        for fit in fixture["fits"].values():
            assert 0 < fit["rms_pixel_error"] < 0.02
            assert len(fit["metrics_by_star"]["aperture_energy"]) == 12
            assert np.isfinite(fit["known_galaxy_shear"]["rms_delta_g1_g2"]).all()
        neural = fixture["fits"]["torchsky_neural"]["optimization"]
        assert neural["steps"] > 0
        assert neural["last_step_loss"] < 0.02 * neural["first_step_loss"]
        if name == "gaussian":
            assert fixture["fits"]["torchsky_affine_gaussian"]["rms_pixel_error"] < 1e-6
