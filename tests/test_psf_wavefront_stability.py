"""Check that changing the optimizer seed preserves the scored fixture."""

import json

import numpy as np
import pytest

from benchmarks.bench_psf_wavediff import Q, SIZE, _sha, _write
from benchmarks.bench_psf_wavefront_stability import run


def test_replay_uses_frozen_pixels_and_reports_seed(tmp_path, monkeypatch):
    pytest.importorskip("galsim")
    from benchmarks import _psf_wavefront_fit

    coordinate = np.arange(SIZE) - SIZE // 2
    truth = np.exp(-(coordinate[:, None] ** 2 + coordinate**2) / 8)[None, ...]
    truth /= truth.sum()
    train = truth + 1e-5
    archive = tmp_path / "input.npz"
    reference = tmp_path / "truth.npy"
    np.savez(archive, train=train, positions=np.zeros((2, 2)), fixture_seed=73)
    np.save(reference, truth, allow_pickle=False)
    _write(
        tmp_path / "protocol.json",
        {
            "rng_seed": 73,
            "train": 1,
            "reserved": 1,
            "input_sha256": _sha(archive),
            "truth_sha256": _sha(reference),
            "training_noise_per_normalized_pixel": 1e-5,
        },
    )

    def fit(inputs, steps, *, pixel_samples, stamp_size, seed, residual, polish_steps):
        np.testing.assert_array_equal(inputs["train"], train)
        assert (steps, pixel_samples, stamp_size, seed, residual, polish_steps) == (
            3,
            Q,
            SIZE,
            55,
            True,
            1,
        )
        return truth.copy(), {"calibration_mse_after_polish": 1e-10}

    monkeypatch.setattr(_psf_wavefront_fit, "fit_wavefront", fit)
    output = tmp_path / "trial"
    run(tmp_path, output, optimizer_seed=55, steps=3, polish_steps=1)
    score = json.loads((output / "score.json").read_text())
    assert score["optimizer_seed"] == 55
    assert score["protocol"]["rng_seed"] == 73
    assert score["calibration_mse_over_noise_variance"] == pytest.approx(1)
    assert all(metric == 0 for metric in score["metrics"].values())
    assert score["predictions_sha256"] == _sha(output / "predictions.npy")

    np.save(reference, truth * 0.9, allow_pickle=False)
    with pytest.raises(ValueError, match="does not match the frozen fixture protocol"):
        run(tmp_path, tmp_path / "invalid", optimizer_seed=55, steps=3, polish_steps=1)
