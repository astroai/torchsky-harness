"""Independent truth and scope checks for the single-band measurement track."""

import json

import numpy as np
import pytest

from benchmarks.bench_psf_galaxies import (
    GRID,
    SEED,
    SIZE,
    _field,
    _galaxy_fit,
    _photocentres,
    _psf_diagnostics,
    _scene,
    score,
)


def test_gaussian_flux_size_shape_and_centroid_against_point_samples():
    # A delta response reduces the continuous convolution to point evaluation.
    covariance = np.array([[4.8, -0.7], [-0.7, 3.2]])
    offsets = GRID - np.array([0.31, -0.23])
    power = np.einsum("...i,ij,...j->...", offsets, np.linalg.inv(covariance), offsets)
    flux = 53531.0
    image = 97.2 + flux * np.exp(-0.5 * power) / (
        2 * np.pi * np.sqrt(np.linalg.det(covariance))
    )
    psf = np.zeros((SIZE, SIZE))
    psf[SIZE // 2, SIZE // 2] = 1.0
    expected = dict(
        flux=flux,
        east_mas=62.0,
        north_mas=-46.0,
        half_light_radius_arcsec=0.2
        * np.sqrt(2 * np.log(2))
        * np.linalg.det(covariance) ** 0.25,
        e1=0.2,
        e2=-0.175,
    )
    assert _galaxy_fit(image, psf) == pytest.approx(expected, rel=1e-6)
    # A change of PSF origin shifts the model origin in the opposite direction.
    shifted = np.roll(psf, 1, axis=1)
    raw = _galaxy_fit(image, shifted)
    shifts, diag = _psf_diagnostics(shifted[None], psf[None])
    assert diag["first_moment_rms_mas"] == pytest.approx(200.0)
    (corrected,) = _photocentres([raw], shifts)
    assert corrected["origin_east_mas"] == pytest.approx(-138.0)
    assert corrected["east_mas"] == pytest.approx(62.0)
    assert raw["east_mas"] == corrected["origin_east_mas"]
    with pytest.raises(ValueError, match="invalid PSF"):
        _galaxy_fit(image, -psf)


def test_training_and_evaluation_have_disjoint_pixels_and_unknown_phases():
    calibration, science, anchors, truth = _scene(SEED)
    assert calibration.shape == science.shape == (640, 640)
    assert len(anchors) == len(truth) == 81
    assert {row["stratum"] for row in truth} == {"compact", "resolved"}
    assert all(0 < abs(row["east_mas"]) < 100 for row in truth)
    stars = _field(np.arange(32, 640, 64))
    assert np.max(abs(stars[:, None] - anchors[None, :]), axis=2).min() >= SIZE
    assert np.all(calibration[stars[:, 1], stars[:, 0]] > 1000)
    assert np.all(science[anchors[:, 1], anchors[:, 0]] > 150)


def test_score_rejects_changed_native_pipeline_inputs(tmp_path):
    (tmp_path / "setup.json").write_text(json.dumps({"seeds": [1]}))
    work = tmp_path / "1"
    work.mkdir()
    (work / "galaxies.fits").write_bytes(b"different")
    (work / "block.json").write_text(
        json.dumps(
            {
                "record": {"seed": 1, "input_sha256": {"galaxies.fits": "0" * 64}},
                "results": {},
            }
        )
    )
    with pytest.raises(ValueError, match="inputs differ"):
        score(tmp_path, tmp_path / "out", sourcextractor="unavailable")
