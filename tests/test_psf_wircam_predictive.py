"""Counterexamples for held pixel prediction and the WIRCam transfer metrics."""

import numpy as np
import pytest
import torch

from benchmarks import bench_psf_wircam_predictive as estimator
from benchmarks import bench_psf_wircam_stars as stars


def test_split_map_cannot_observe_predicted_pixels(monkeypatch):
    w = estimator.w
    y, x = np.indices((18, 18)) * w.CELL
    mask = (y // w.CELL + x // w.CELL) % 2 == 0
    for name, val in [("Y", y), ("X", x), ("HELD", mask)]:
        monkeypatch.setattr(w, name, val)
    rng = np.random.default_rng(210)
    raw = rng.normal(size=(15, *mask.shape))
    splits = raw[10:, None] + rng.normal(size=(5, 2, *mask.shape))
    offsets = np.tile(
        [[0, 0], [100, -296], [296, 100], [-99, 295], [-294, -100]], (3, 1)
    )
    ref, gain = estimator.models(raw, splits, offsets)
    # A change to held odd pixels also affects the full median there.
    raw[10:, mask] += rng.normal(0, 500, size=(5, int(mask.sum())))
    splits[:, 1, mask] += rng.normal(0, 500, size=(5, int(mask.sum())))
    other, new_gain = estimator.models(raw, splits, offsets)
    np.testing.assert_allclose(gain, new_gain, atol=1e-12)
    for key in ("held", "from_even"):
        np.testing.assert_allclose(ref[key], other[key], atol=1e-10)
    assert not np.array_equal(ref["from_odd"], other["from_odd"])


def test_native_parity_follows_shift_in_both_axes(monkeypatch):
    w = stars.w
    monkeypatch.setattr(w, "SIDE", 128)
    axis = np.arange(-32, 160, w.CELL)
    y, x = np.meshgrid(axis, axis, indexing="ij")
    monkeypatch.setattr(w, "AXIS", axis)
    monkeypatch.setattr(w, "Y", y)
    offset = np.array([3, -6])
    select, _ = w.footprints(offset)
    target = ((x + y) // w.CELL) % 2 == 0
    even, odd = (stars.pixel_holes(offset, k) for k in range(2))
    assert not (even & odd).any()
    for i, mask in enumerate((even, odd)):
        cells = estimator.split_cells(mask.astype(float), np.ones_like(mask), offset)
        np.testing.assert_array_equal(cells[i][select], target[select])
        assert not cells[1 - i][select].any()


def test_centering_flux_and_invalid_star_contract():
    psf = np.exp(-stars.R2 / 2.0)
    psf = psf / psf.sum()
    xy = np.array([[0.16, -0.22], [-0.24, 0.11], [0.0, 0.0]])
    # Render directly in numpy instead of using the interpolator from the fit.
    images = np.stack(
        [np.exp(-((stars.X - x) ** 2 + (stars.Y - y) ** 2) / 2) for x, y in xy]
    )
    data = 510.0 + images / images.sum((1, 2), keepdims=True) * 3600.0
    live = np.ones_like(data, dtype=bool)
    live[-1, stars.R, stars.R] = False
    fit = stars.batch_fit(
        data,
        live,
        np.zeros_like(xy),
        np.ones((len(xy), 4, 2)) * 12,
        torch.tensor(psf),
        18.0,
    )
    for rows in fit.values():
        assert np.isnan(rows[-1]).all()
        np.testing.assert_allclose(rows[:2, 1:], xy[:2], atol=0.06)
        np.testing.assert_allclose(rows[:2, 0], 3600, rtol=0.035)


def test_registration_is_frozen_outside_calibrators():
    rng = np.random.default_rng(30)
    points = rng.uniform(330, 1630, (300, 2))
    cal = np.arange(300) % 2 == 0
    changes = stars.polynomial(points) @ rng.normal(size=(6, 2)) + rng.normal(
        0, 1.0e-5, size=(300, 2)
    )
    predicted = stars.transform(points, changes, cal)
    np.testing.assert_allclose(predicted, changes, atol=6e-5)
    changes[~cal] += 1000
    np.testing.assert_allclose(predicted, stars.transform(points, changes, cal))
    with pytest.raises(ValueError, match="too few"):
        stars.transform(points, changes, np.zeros_like(cal))


def test_pairwise_units_and_catalogue_intersection():
    values = np.array([[[0.0, 0.0, 0.0]], [[np.log(10) * 0.1, 0.3, -0.4]]])
    np.testing.assert_allclose(stars.differences(values)[0, 0], [250.0, 0.5])
    rng = np.random.default_rng(22)
    xy = rng.uniform(330, 1630, (140, 2))
    cal = np.arange(140) < 70
    signals = rng.normal(size=(5, 140, 3))
    signals[:, :, 0] = np.exp(signals[:, :, 0])
    other = signals.copy()
    other[-1, -1] = np.nan
    diag, common = stars.summarize(
        {"a": signals, "b": other}, xy, cal, np.full(140, 8), np.full(140, 5)
    )
    assert diag["retained"] == {"a": 70, "b": 69}
    assert common["all"]["a"].shape == (69, 10, 2)
    np.testing.assert_allclose(common["close"]["b"], common["all"]["a"])


def test_alternating_stellar_tiles_recover_phase_without_target_fluxes():
    from benchmarks import bench_psf_wircam_selfcal as calibration

    rng = np.random.default_rng(817)
    xy = rng.uniform(340, 1600, (300, 2))
    predicted = xy[None] + rng.uniform(-0.5, 0.5, (5, len(xy), 2))
    matrix = calibration.design(xy, predicted, True)
    train = np.arange(len(xy)) % 2 == 0
    # Independent construction in detector coordinates plus an arbitrary
    # common log-flux per source. Correct only the instrumental component.
    artifact = 0.03 * np.cos(2 * np.pi * predicted[:, :, 1]) + 0.04 * np.sin(
        2 * np.pi * predicted[:, :, 0]
    )
    measured = artifact + rng.normal(5, 1, len(xy))[None]
    change = calibration.correction(measured, matrix, train)
    np.testing.assert_allclose(change, artifact, atol=1.0e-10)
    measured[:, ~train] += rng.normal(0, 500, (5, (~train).sum()))
    second = calibration.correction(measured, matrix, train)
    np.testing.assert_allclose(second, change, atol=1.0e-12)
    with pytest.raises(ValueError, match="rank-deficient"):
        calibration.correction(
            measured,
            calibration.design(xy, np.broadcast_to(xy, (5, *xy.shape)).copy(), True),
            train,
        )


def test_diffuse_probe_is_sky_fixed_with_no_detector_wrap(monkeypatch):
    from benchmarks import bench_psf_wircam_faint as faint

    monkeypatch.setattr(faint.w, "SIDE", 550)
    ref = faint.signal([0, 0])
    moved = faint.signal([7, -5])
    np.testing.assert_array_equal(ref[:-7, 5:], moved[7:, :-5])
    assert ref[208, 129] == 40
    assert ref[208 + 54, 129 + 72] == pytest.approx(40 * np.exp(-0.5))
    assert ref[208 + 24, 129 - 18] == pytest.approx(40 * np.exp(-0.5))
    assert ref[-1, -1] == 0


def test_spatial_interpolation_preserves_planes_and_pixel_origins():
    from benchmarks import bench_psf_wircam_selfcal as calibration

    w = stars.w
    offset = np.array([-71, 43])
    center = (w.CELL - 1) / 2
    field = 1.5 + 2 * (w.Y + center) - 3 * (w.X + center)
    xy = np.array([[714.1, 768.9], [877.9, 822.4]])
    native = calibration.interpolate(field, xy, offset)
    row = np.rint(xy[:, 1])[:, None, None] + stars.Y - offset[0]
    col = np.rint(xy[:, 0])[:, None, None] + stars.X - offset[1]
    np.testing.assert_allclose(native, 1.5 + 2 * row - 3 * col)


def test_block_effects_pair_by_position_before_averaging():
    from benchmarks import bench_psf_wircam_selfcal as calibration

    tiles = np.array([[2, 3], [2, 4], [2, 3], [2, 4]])
    base = np.ones((4, 10, 2))
    new = base.copy()
    new[0::2, :, 0] += 0.2
    new[1::2, :, 1] -= 0.1
    effects = calibration.tile_deltas(
        {"raw_refined_phase": base, "casu_refined_phase": new}, tiles
    )
    assert effects["xy"] == [[2, 3], [2, 4]]
    out = effects["minus_raw_refined_phase"]
    np.testing.assert_allclose(out["casu_refined_phase"], [[0.2, 0], [0, -0.1]])
    assert not np.any(out["raw_refined_phase"])
