"""Guard the learned background experiments against hidden target leakage."""

import gzip
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from benchmarks import bench_psf_decam_learned_background as real
from benchmarks import bench_psf_learned_background as simulation
from torchsky_harness.subject import sha256

ROOT = Path(__file__).resolve().parents[1] / "benchmarks/scorecards"
REPORT = ROOT / "20261212_psf_residual_learning"


def test_real_calibration_excludes_held_and_masked_data():
    rng = np.random.default_rng(334)
    stars = dict(
        mesh=rng.normal(size=(5, 21, 21)),
        weight=np.ones((5, 21, 21)),
        held=np.array([True, False, True, False, False]),
    )
    profiles = rng.random(stars["mesh"].shape)
    stars["weight"][4, 0, 0] = 0.0
    original = real.residuals(stars, profiles)
    assert original.shape == (2, 1, 21, 21)
    for source in (profiles, stars["mesh"]):
        source[[0, 2, 4]] = np.nan
    torch.testing.assert_close(real.residuals(stars, profiles), original)


def test_synthetic_blank_is_not_a_required_star():
    blank = simulation.patches(np.random.default_rng(2), np.zeros(4, dtype=int))
    assert blank.shape == (4, 2, 17, 17)
    assert torch.isfinite(blank).all()
    bank = simulation.bank()
    assert bank.shape == (289, 2, 17, 17)
    assert (bank >= 0).all()


def test_real_scores_match_saved_pairs_and_frozen_parent():
    path = REPORT / "decam"
    report = json.loads((path / "scores.json").read_text())
    assert report["matched_sha256"] == sha256(path / "matched.json.gz")
    rows = json.loads(gzip.decompress((path / "matched.json.gz").read_bytes()))
    parent = ROOT / "20261211_decam_r_repeat/sky/supplement"
    assert report["parent_sha256"] == sha256(parent / "scores.json")
    control = json.loads(gzip.decompress((parent / "matched.json.gz").read_bytes()))
    assert len(report["training"]) == 122
    assert sum(report["training"].values()) == report["training_count"]
    for key in ("first", "second"):
        assert rows[key] == control[key]
        assert len({r[0] for r in rows[key]}) == 61
    for mode, methods in rows["flux"].items():
        for arm, counts in methods.items():
            flux = np.asarray(counts)
            assert flux.shape == (301, 2)
            if mode in ("mesh", "local_level"):
                np.testing.assert_allclose(
                    flux,
                    control["flux"]["shift_shape"][mode][arm],
                    atol=1e-9,
                    rtol=1e-9,
                )
            score = report["scores"][mode][arm]
            if (flux <= 0).any():
                assert score["rms_mag"] is None
                assert score["nonpositive_pairs"] == int((flux <= 0).any(axis=1).sum())
                continue
            diff = -2.5 * np.log10(flux[:, 1] / flux[:, 0])
            assert score["rms_mag"] == pytest.approx(
                np.mean((diff - np.median(diff)) ** 2) ** 0.5, abs=1e-12
            )


def test_noise_penalty_matches_full_inverse_and_no_sky_source_leak():
    rng = np.random.default_rng(37)
    a = rng.normal(size=(3, 23, 6))
    weights = rng.uniform(0.1, 4, size=(3, 23))
    weights[:, 0] = 0.0
    coeff, noise = real.flux_weights(torch.from_numpy(a), torch.from_numpy(weights))
    for design, w, row, response in zip(
        a, weights, coeff.numpy(), noise.numpy(), strict=True
    ):
        expected = np.linalg.inv(design.T @ (w[:, None] * design))[0]
        np.testing.assert_allclose(row, expected @ design.T * w, atol=1e-13)
        np.testing.assert_allclose(row @ design, np.eye(6)[0], atol=1e-13)
        assert (response @ response) == pytest.approx(expected[0])


def test_training_and_detection_have_separate_counts():
    report = json.loads((REPORT / "synthetic.json").read_text())
    assert (
        sum(report["training_counts"]) == 4096 and len(report["training_counts"]) == 6
    )
    assert report["parity_projector_frobenius"] < 1e-10
    for scores in report["scores"].values():
        assert 0 <= scores["correct"] + scores["wrong_location"] <= report["per_split"]
        assert 0 <= scores["false"] <= report["per_split"]
        assert np.isfinite(scores["rms"]) and scores["rms"] >= abs(scores["bias"])
