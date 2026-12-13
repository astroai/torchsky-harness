"""Real multiband PSF comparison guardrails."""

import numpy as np
import pytest
import torch

from benchmarks._psf_decam_model import _coherent_cost, fit_joint
from benchmarks import bench_psf_decam_multiband as experiment


def _stars():
    rng = np.random.default_rng(4753)
    xy = rng.uniform([32.0, 32.0], [2000.0, 3900.0], (13, 2))
    r = experiment.GRID - (xy - np.rint(xy))[:, None, None, :]
    model = np.exp(-np.sum(r * r, -1) / 4)
    return dict(
        held=np.arange(len(xy)) % 3 == 0,
        plane=model * 1000.0,
        xy=xy,
        weight=np.ones_like(model),
        sky_covariance=np.broadcast_to(np.diag([0.5, 0.001, 0.001]), (len(xy), 3, 3)),
    )


@pytest.mark.parametrize("coherent", [False, True])
def test_joint_fit_cannot_read_reserved_pixels_or_weights(coherent):
    groups = {(975918, 2): _stars(), (975928, 62): _stars()}

    def run():
        return fit_joint(
            groups,
            field="plane",
            grid=experiment.GRID,
            visits=experiment.VISITS,
            detectors=experiment.CHIPS,
            device="cpu",
            epochs=3,
            batch_size=6,
            coherent=coherent,
        )

    predicted, summary = run()
    assert summary["held"] == 10 and summary["training"] == 16
    for values in groups.values():
        for key in ("weight", "plane"):
            values[key][values["held"]] = np.nan
    again, _ = run()
    for key, value in predicted.items():
        assert value.shape == (5, 21, 21)
        np.testing.assert_array_equal(again[key], value)
        assert np.isfinite(value).all() and (value >= 0).all()


def test_coherent_cost_uses_unit_noise_block_sums():
    residuals = torch.zeros(2, 6, 6, dtype=torch.float64)
    residuals[0, :3, 3:] = 0.5
    residuals[1, 3:, :3] = 2.0
    # A 3x3 average has standard deviation 1/3. The second sum is
    # in the linear part of the Huber loss with threshold 3.
    np.testing.assert_allclose(
        _coherent_cost(residuals), [9 * 1.5**2 / 2, 9 * 3 * (6 - 1.5)]
    )
    with pytest.raises(ValueError, match="complete"):
        _coherent_cost(residuals[:, :, :-1])


def test_flux_with_correlated_sky_matches_dense_pixel_covariance():
    rows = {name: array[:1] for name, array in _stars().items()}
    grid = experiment.GRID.reshape(-1, 2)
    basis = np.column_stack([np.ones(len(grid)), grid])
    factor = np.array([[0.8, 0, 0], [0.02, 0.03, 0], [-0.01, 0.01, 0.04]])
    prior = factor @ factor.T
    rows["sky_covariance"] = prior[None]
    kernel = rows["plane"].copy()
    profile = kernel.ravel() / kernel.sum()
    counts = 7000 * profile + basis @ [1, 0.2, -0.4]
    variance = 2 + (grid[:, 1] + 10) / 4
    rows["weight"] = (1 / variance).reshape(kernel.shape)
    rows["plane"] = counts.reshape(kernel.shape)
    amplitudes, _ = experiment._measure(rows, kernel)
    covariance = np.diag(variance) + basis @ prior @ basis.T
    matched = np.linalg.solve(covariance, profile)
    np.testing.assert_allclose(
        amplitudes, (matched @ counts) / (matched @ profile), rtol=1e-12
    )


def test_flux_rms_and_repeats_use_identical_sky_positions():
    rows = _stars()
    expected = rows["plane"][rows["held"]]
    amplitudes, score = experiment._measure(rows, expected)
    assert score["aperture_fractional_rms"] < 1e-12
    np.testing.assert_allclose(amplitudes, expected.sum((1, 2)))
    first, second = (975928, 1), (1179801, 62)
    rows["world"] = np.column_stack(
        (270 + np.arange(len(rows["xy"])) * 0.001, np.zeros(len(rows["xy"])))
    )
    other = {k: v[::-1] for k, v in rows.items()}
    groups = {first: rows, second: other}
    values = {
        first: {k: amplitudes for k in experiment.ARMS},
        second: {k: 2 * amplitudes[::-1] for k in experiment.ARMS},
    }
    stats = experiment._repeat(groups, values)
    assert stats["pairs"] == 5
    for metric in stats["methods"].values():
        assert metric["rms_mag"] == pytest.approx(0, abs=1e-11)
        assert metric["median_offset_mag"] == pytest.approx(-2.5 * np.log10(2))
    assert experiment._check_split(groups) > 1
    other["held"] = ~other["held"]
    with pytest.raises(ValueError, match="collision"):
        experiment._check_split(groups)


def test_focal_plane_gates_on_missing_and_failed_detectors():
    assert (
        len(experiment.CHIPS) == 61
        and 61 not in experiment.CHIPS
        and 62 in experiment.CHIPS
    )
    records = {
        (v, c): dict(
            metrics={arm: {"aperture_fractional_rms": 0.1} for arm in experiment.ARMS},
            held=10,
        )
        for v in experiment.VISITS
        for c in experiment.CHIPS
    }
    complete = experiment._aggregate(records)
    assert complete["complete"] and complete["overall"]["paired"] == 305
    del records[(975918, 62)]
    del records[(1179801, 3)]["metrics"]["piff"]
    partial = experiment._aggregate(records)
    assert not partial["complete"]
    assert partial["missing"] == [(975918, 62), (1179801, 3)]
    assert partial["by_band"]["r"]["expected"] == 122
    assert partial["by_band"]["r"]["paired"] == 121


def test_source_extractor_and_real_psf_fitters_on_noisy_grid(tmp_path):
    import shutil
    from astropy.wcs import WCS

    pytest.importorskip("piff")
    extractor = shutil.which("source-extractor")
    psfex = shutil.which("psfex")
    if not extractor or not psfex:
        pytest.skip("requires Source Extractor and PSFEx")
    rng = np.random.default_rng(2083)
    data = rng.normal(100, 3, (768, 768)).astype("f4")
    weight = np.full_like(data, 1 / 9)
    image = torch.from_numpy(data)
    for y in range(30, 740, 60):
        for x in range(30, 740, 60):
            delta = experiment.GRID - rng.uniform(-0.45, 0.45, 2)
            signal = rng.uniform(1000, 3000) * np.exp(
                -np.sum(delta**2, axis=-1) / (2 * (1.3 + 0.2 * x / 768) ** 2)
            )
            image[y - 10 : y + 11, x - 10 : x + 11] += torch.from_numpy(signal)
    wcs = WCS(
        dict(
            CTYPE1="RA---TAN",
            CTYPE2="DEC--TAN",
            CDELT1=0.263 / 3600,
            CDELT2=0.263 / 3600,
            CRPIX1=384.0,
            CRPIX2=384.0,
            CRVAL1=270.89,
            CRVAL2=-29.53,
        )
    )
    cat, stars, info = experiment._stars(tmp_path, data, weight, wcs, extractor)
    assert info["median_sky_pixels"] > 100
    predictions, meta = experiment._psfex(cat, stars, tmp_path, psfex)
    assert meta["training_rows"] == int((~stars["held"]).sum())
    for model in (predictions, experiment._piff(stars)):
        _, metrics = experiment._measure(stars, model)
        assert metrics["relative_pixel_rms"] < 0.08
