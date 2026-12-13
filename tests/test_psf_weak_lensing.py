"""Contracts for matched colour-dependent PSF shear and reserved-star evidence."""

import json

import numpy as np
import pytest
from scipy.special import ndtr

from benchmarks.bench_psf_weak_lensing import (
    GALSIM_VERSION,
    NOISE_LEVELS,
    PIFF_VERSION,
    RHO_BINS_PIX,
    SEED,
    SHEARS,
    Locations,
    _fixture,
    _measure_shear,
    _pixel_integrals,
    _point_images,
    _rho_statistics,
    run_case,
)
from benchmarks.score_psf_campaign import INVENTORY, score_campaign


def test_pixel_integration_matches_independent_separable_reference():
    phase = Locations(np.array([[37.31, 62.21]]), np.array([0.2]))
    offsets = phase.offsets
    sigma = np.array([0.92, 1.37])
    cov = np.diag(sigma**2)[None]
    expected = np.prod(
        ndtr((offsets + 0.5) / sigma) - ndtr((offsets - 0.5) / sigma), axis=-1
    )
    np.testing.assert_allclose(_pixel_integrals(offsets, cov), expected, atol=2e-13)
    np.testing.assert_allclose(_pixel_integrals(offsets, cov).sum(), 1, atol=5e-15)


def test_fixture_freezes_stars_and_matches_noisy_shear_rings():
    train, stars, reserve, galaxies, observed = _fixture(8, SEED)
    assert len(train.xy) == 108
    assert len(reserve.xy) == 36
    assert stars.shape == _point_images(train).shape
    assert set(map(tuple, train.anchors)).isdisjoint(map(tuple, reserve.anchors))
    assert set(map(tuple, train.anchors)).isdisjoint(map(tuple, galaxies.anchors))
    np.testing.assert_allclose(_point_images(reserve).sum(axis=(1, 2)), 1, atol=2e-13)
    noise = observed[1] - observed[0]
    np.testing.assert_allclose(
        noise, np.repeat(noise[:, :1], len(SHEARS), axis=1), rtol=0, atol=1e-14
    )
    assert 0.9 < noise.std() / NOISE_LEVELS["sky_noise"] < 1.1
    assert (galaxies.colour[:4] < 0.5).all() and (galaxies.colour[4:] > 0.5).all()


def test_rho_statistics_are_pair_weighted_and_exclude_self_pairs():
    _, _, reserve, _, _ = _fixture(8, SEED)
    e = np.full(36, 3 + 4j)
    de = np.full(36, 0.1 - 0.2j)
    e_dt = np.full(36, -0.3 - 0.4j)
    rho, counts = _rho_statistics(reserve.xy, e, de, e_dt)
    assert rho.shape == (5, len(RHO_BINS_PIX) - 1)
    assert counts.sum() == 36 * 35 // 2
    assert (counts > 0).all()
    expected = np.array([0.05, -0.5, 0.25, 0.05, -2.5])
    np.testing.assert_allclose(rho, np.broadcast_to(expected[:, None], rho.shape))


def test_galsim_oracle_recovers_both_shear_components_and_detects_colour_mismatch():
    galsim = pytest.importorskip("galsim")
    _, _, _, galaxies, observed = _fixture(8, SEED)
    exact = _measure_shear(galsim, observed, _point_images(galaxies))
    fixed = Locations(galaxies.xy, np.full(len(galaxies.xy), 0.5))
    wrong_colour = _measure_shear(galsim, observed, _point_images(fixed))
    for sample in (slice(4), slice(4, None)):
        np.testing.assert_allclose(exact[0, sample].mean(axis=0), SHEARS, atol=8e-4)
        assert np.linalg.norm(wrong_colour[0, sample, 0].mean(axis=0)) > 0.01


@pytest.mark.integration
def test_installed_models_produce_complete_campaign_tracks(tmp_path):
    pytest.importorskip("piff", minversion=PIFF_VERSION)
    pytest.importorskip("galsim", minversion=GALSIM_VERSION)
    pytest.importorskip("torchsky.map.operators.empirical_psf")
    out = tmp_path / "experiment"
    run_case(out, rings=8, seed=SEED)
    report = score_campaign(INVENTORY, out / "runs.json", "weak_lensing", "piff")
    assert report["all_selected_scored"]
    shear, reserved = (item["result"] for item in report["comparisons"])
    assert shear["overall"]["rows"] == 2 * 8 * len(SHEARS)
    assert shear["overall"]["independent_blocks"] == 8
    assert all(
        metric["paired_cluster_jackknife_95"] is not None
        for metric in shear["overall"]["metrics"].values()
    )
    assert reserved["channels"]["rho_statistics"]["sample_count"] == 25
    provenance = json.loads((out / "provenance.json").read_text())
    assert provenance["piff_fit"]["accepted_training_stars"] == 108
    assert (
        provenance["torchsky_fit"]["last_step_mse"]
        < 0.01 * provenance["torchsky_fit"]["first_step_mse"]
    )
