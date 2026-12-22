"""Contracts for the shared broadband PSF renderer and simulation splits."""

import numpy as np
import torch

from benchmarks.bench_psf_broadband_empirical import (
    DETECTOR_SEEDS,
    FIT_ORDER,
    HELDOUT_BAND,
    SEED,
    TRAIN_BANDS,
    TRUTH_ORDER,
    _integrated,
    _model,
    _photon_weights,
    _pixel_truth,
    _stamps,
)


def test_photon_quadrature_normalizes_weights_and_resolves_colour():
    wave, weights = _photon_weights(FIT_ORDER, HELDOUT_BAND, [-4.0, 4.0], 0.5)
    fine_wave, fine_weights = _photon_weights(
        TRUTH_ORDER, HELDOUT_BAND, [-4.0, 4.0], 0.5
    )
    np.testing.assert_allclose(weights.sum(axis=0), 1)
    mean = wave @ weights
    np.testing.assert_allclose(mean, fine_wave @ fine_weights, atol=0.02, rtol=0)
    assert mean[1] - mean[0] > 30
    assert HELDOUT_BAND not in TRAIN_BANDS


def test_quadrature_pixel_error_is_small_for_all_passbands():
    centers = np.array([[20.22, 35.42], [43.42, 43.19]])
    axis = np.arange(-4, 5)
    offsets = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    pixels = np.rint(centers)[:, None] + offsets

    def integrate(order, band):
        waves, weights = _photon_weights(order, band, [-4.0, 4.0], 0.5)
        return sum(
            weight[:, None]
            * _pixel_truth(DETECTOR_SEEDS[-1], centers, pixels, np.full(2, wave))
            for wave, weight in zip(waves, weights, strict=True)
        )

    for band in (*TRAIN_BANDS, HELDOUT_BAND):
        np.testing.assert_allclose(
            integrate(FIT_ORDER, band), integrate(TRUTH_ORDER, band), atol=2e-5, rtol=0
        )


def test_vectorized_render_matches_explicit_band_sum_and_wave_free_control():
    model = _model(SEED)
    centers = torch.tensor([[[20.1, 24.3]], [[36.2, 39.6]]])
    pixels = centers.round() + torch.tensor([[[0.0, 0.0], [1.0, 0.0]]])
    wave = torch.tensor([-0.5, 0.1, 0.9])
    weights = torch.tensor([[0.15, 0.4], [0.6, 0.2], [0.25, 0.4]])
    with torch.no_grad():
        model.output_layer.weight.normal_(
            0, 0.05, generator=torch.Generator().manual_seed(SEED)
        )
    expected = sum(
        model(pixels, centers, condition=node[None]) * weight[:, None]
        for node, weight in zip(wave, weights, strict=True)
    )
    torch.testing.assert_close(
        _integrated(model, pixels, centers, wave, weights, True), expected
    )
    control = _integrated(model, pixels, centers, wave, weights, False)
    torch.testing.assert_close(
        control, model(pixels, centers, condition=wave.new_zeros(1))
    )


def test_reserved_stamps_have_disjoint_phases_and_field_positions():
    train = _stamps(np.random.default_rng(SEED), training=True)
    reserved = _stamps(np.random.default_rng(SEED + 1), training=False)
    train_xy, reserved_xy = train[1], reserved[1]
    assert set(map(tuple, np.rint(train_xy))).isdisjoint(
        map(tuple, np.rint(reserved_xy))
    )
    assert (train_xy - np.rint(train_xy) > 0).all()
    assert (reserved_xy - np.rint(reserved_xy) < 0).all()
