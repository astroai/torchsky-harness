"""Guard primary support, native profile conventions and paired shape replay."""

import gzip
import json

import numpy as np
import pytest

from benchmarks import bench_psf_decam_shape_modes as modes
from benchmarks import diagnose_psf_decam_repeats as growth


def test_growth_preserves_aperture_center_and_locked_outlier():
    yy, xx = np.mgrid[-10:11, -10:11]
    amplitude = np.array(
        [[100.0, 90.0], [130.0, 130.0], [150.0, 300.0], [110.0, 108.0]]
    )
    pixels = np.broadcast_to(amplitude[..., None, None], (4, 2, 21, 21)).copy()
    pixels[..., 10, 10] += 2
    for width in (3, 5, 15, 21):
        np.testing.assert_array_equal(
            growth.aperture(pixels, width), amplitude * width**2 + 2
        )
    with pytest.raises(ValueError, match="odd width"):
        growth.aperture(pixels, 4)
    total = pixels.sum((-2, -1))
    # PSF's worst repeat is deliberately a different row.
    flux = {"stamp_sum": total, "psfex": total.copy()}
    flux["psfex"][0, 1] *= 10
    chips = np.array([[1, 2], [1, 1], [3, 1], [2, 3]])
    result = growth.diagnose({"plane": pixels, "mesh": pixels + xx + yy}, flux, chips)
    assert result["largest_aperture_pair_index"] == 2
    assert result["methods"]["psfex"]["omit_largest_aperture_pair"]["rms_mag"] > 1
    with pytest.raises(AssertionError):
        growth.diagnose({"plane": pixels + 1}, flux, chips)
    with pytest.raises(ValueError, match="positive"):
        growth.delta(np.zeros((2, 2)))


def test_measure_uses_all_peers_and_recovers_flux_under_small_true_offsets():
    # Independent smooth profile evaluation at two translated centroids.
    y, x = np.mgrid[-10:11, -10:11]

    def psf(offset):
        p = np.exp(-0.5 * ((x - offset) ** 2 / 2.8 + (y + offset) ** 2 / 3.4))
        return p / p.sum()

    truth = np.array([4000.0, 6000.0])
    clean = np.stack([psf(0.06), psf(-0.09)]) * truth[:, None, None]
    pixels = np.concatenate([clean, np.full((1, 21, 21), np.nan)])
    rows = dict(
        held=np.array([True, True, False]),
        plane=pixels,
        weight=np.broadcast_to((1 + 0.03 * x)[None], pixels.shape).copy(),
        sky_covariance=np.tile(np.diag([0.01, 0.0001, 0.0001]), (3, 1, 1)),
    )
    templates = {
        name: np.stack([psf(0), psf(0)]) * (i + 1)
        for i, name in enumerate(modes.repeat.pilot.ARMS)
    }
    flux, variance = modes.measure(rows, templates)
    for name in modes.repeat.pilot.ARMS:
        error = {
            method: np.linalg.norm(values[name] - truth)
            for method, values in flux.items()
        }
        assert error["shift_shape"] < error["fixed"]
        np.testing.assert_allclose(flux["shift_shape"][name], truth, rtol=2e-4)
    assert (variance["shift_shape"] > variance["fixed"]).all()


def test_comparison_fails_on_changed_fixed_flux_or_row_order(tmp_path, monkeypatch):
    visits = modes.repeat.VISITS
    groups = {(v, 2): dict(held=np.array([True, True])) for v in visits}
    ids = np.array([[2, 7], [2, 4]])
    pairs = dict(first=ids, second=ids)
    monkeypatch.setattr(
        modes.repeat, "match", lambda groups: (pairs, (np.arange(2), np.arange(2)))
    )
    data = {
        k: {name: np.array([50.0, 110.0]) for name in modes.repeat.ALL} for k in groups
    }
    reference = {name: [[50.0, 50.0], [110.0, 110.0]] for name in modes.repeat.ALL}
    archive = dict(
        first=ids.tolist(), second=ids.tolist(), flux={"gaussian": reference}
    )

    def save():
        (tmp_path / "matched.json.gz").write_bytes(
            gzip.compress(json.dumps(archive).encode())
        )

    save()
    (tmp_path / "scores.json").write_text("{}")

    def compare():
        return modes.compare(
            groups,
            {"fixed": data, "shift_shape": data},
            tmp_path,
            tmp_path / "result.gz",
        )

    assert compare()["pairs"] == 2
    archive["second"].reverse()
    save()
    with pytest.raises(AssertionError):
        compare()
    archive["second"].reverse()
    reference["psfex"][0][0] += 1
    save()
    with pytest.raises(AssertionError):
        compare()


def test_injection_probability_and_catalog_free_flux_conventions():
    from benchmarks.bench_psf_stellar_discovery import discover
    from benchmarks.bench_psf_stellar_shape import pixels

    xy = np.array([[0.1, -0.2], [4.3, 3.1]])
    widths = np.array([1.65, 1.52])
    prob = pixels(xy, np.tile(widths, (2, 1)))
    np.testing.assert_allclose(prob.sum((1, 2)), [1.0, 1.0], rtol=1e-12)
    rng = np.random.default_rng(71)
    data = 400 + 100000 * prob[0] + 20000 * prob[1] + rng.normal(0, 2, size=(21, 21))
    # Pass neither catalogue positions nor a variance map made from the truth.
    found, counts = discover(data, widths, np.full_like(data, 425.0), 3)
    assert len(counts) == 2
    np.testing.assert_allclose(found, xy, atol=0.02)
    np.testing.assert_allclose(counts, [100000.0, 20000.0], rtol=0.01)


def test_no_spurious_success_for_an_empty_discovery():
    from benchmarks.bench_psf_stellar_discovery import score

    empty = (np.zeros((2, 2)), 100.0, np.empty((0, 2)), np.empty(0))
    result = score([empty])
    assert result["missing_primary"] == 1
    assert result["primary_rms_fraction"] is None
    assert result["companion_within_one_pixel"] == 0
