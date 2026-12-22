"""Isolation, identifiability and independent controls for the residual sky study."""

import gzip
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from benchmarks.bench_psf_decam_residual_sky import calibrate, pool
from benchmarks.bench_psf_shared_background import (
    experiment,
    learn_wings,
    locate_companion,
)
from benchmarks.bench_psf_stellar_shape import pixels
from torchsky_harness.subject import sha256


def test_shared_calibration_matches_full_pixel_solve_and_ignores_held():
    rng = np.random.default_rng(410)
    keys = [(i, j) for i in (0, 1) for j in (0, 1, 2)]
    n = 441
    design = np.zeros((len(keys) * n, len(keys) + 4))
    data, root, measures = [], [], {}
    selectors = []
    for k, (visit, chip) in enumerate(keys):
        cube = rng.random((2, 21, 21))
        p = cube[0].ravel() / cube[0].sum()
        selector = np.array([visit == 0, visit == 1, chip == 1, chip == 2], float)
        selectors.append(selector)
        rows = slice(k * n, (k + 1) * n)
        design[rows, k] = p
        design[rows, len(keys) :] = selector
        stars = dict(
            held=np.array([False, True]),
            mesh=rng.normal(size=cube.shape),
            weight=rng.uniform(0.1, 1 + k, cube.shape),
        )
        data.extend(stars["mesh"][0].ravel())
        root.extend(np.sqrt(stars["weight"][0].ravel()))
        result = calibrate(stars, cube, False)
        stars["mesh"][1] = stars["weight"][1] = cube[1] = np.nan
        assert result == calibrate(stars, cube, False)
        measures[visit, chip] = result
    beta = np.linalg.lstsq(
        design * np.asarray(root)[:, None], np.multiply(data, root), rcond=None
    )[0]
    fit = pool(measures)
    np.testing.assert_allclose(
        [fit[k]["visit_plus_detector"] for k in keys],
        np.array(selectors) @ beta[-4:],
        atol=1e-11,
    )
    with pytest.raises(ValueError, match="unconnected"):
        pool({(0, 0): (1, 1), (1, 1): (2, 1)})
    with pytest.raises(ValueError, match="invalid"):
        pool({(0, 0): (1, 0)})


def test_joint_fit_removes_sky_bias_left_by_a_single_residual_pass():
    visit = torch.tensor([0, 0, 1, 1])
    chip = torch.tensor([0, 1, 0, 1])
    scene = (
        torch.tensor([1.0, 2.0, 4.0, 2.0, 1.0], dtype=torch.float64)
        .expand(4, -1)
        .unsqueeze(-1)
    )
    sky = (5 + 2 * visit + chip).to(scene)
    flux = (10 + visit - chip).to(scene)
    data = sky[:, None] + flux[:, None] * scene[..., 0]
    result = experiment(data, scene, torch.ones_like(data), visit, chip)
    for policy in ("visit_plus_detector", "detector_visit", "per_patch"):
        fitted, background = result[policy]
        torch.testing.assert_close(fitted, flux)
        torch.testing.assert_close(background, sky)
    assert (result["single_residual_pass"][1] < sky).all()


def test_forced_search_and_profiled_wings_have_independent_noiseless_targets():
    center = np.array([[0.1, 0.2], [-0.3, 0.4]])
    sigma = np.array([[1.6, 1.2], [1.2, 1.4]])
    offset = np.array([-4.5, 3.25])

    def psf(scale):
        return torch.from_numpy(
            np.stack(
                [
                    pixels(x, sigma * scale).reshape(2, -1)
                    for x in (center, center + offset)
                ],
                axis=2,
            )
        )

    core = psf(1.0)
    flux = torch.tensor([20500.0, 4500.0], dtype=core.dtype)
    primary = core[..., 0].numpy()
    found = locate_companion((core @ flux + 19).numpy(), center, sigma, primary)
    np.testing.assert_allclose(found, np.tile(offset, (2, 1)))
    signal = (0.89 * core + 0.11 * psf(2.6)) @ flux + 19
    params, background, _ = learn_wings(
        signal, core, torch.ones_like(signal), torch.ones_like(core[..., :1]), psf
    )
    np.testing.assert_allclose(params, [0.11, 2.6], atol=1e-7)
    np.testing.assert_allclose(background, [19.0], atol=1e-7)


def test_sky_coverage_supplement_preserves_calibration_and_independent_pairs():
    root = (
        Path(__file__).resolve().parents[1]
        / "benchmarks/scorecards/20261211_decam_r_repeat/sky"
    )

    def load(directory, n, ccds):
        scores = json.loads((directory / "scores.json").read_text())
        path = directory / "matched.json.gz"
        assert scores["matched_sha256"] == sha256(path)
        rows = json.loads(gzip.decompress(path.read_bytes()))
        pairs = [
            tuple(x + y) for x, y in zip(rows["first"], rows["second"], strict=True)
        ]
        assert len(set(pairs)) == len(pairs) == scores["pairs"] == n
        for visit in ("first", "second"):
            assert len({row[0] for row in rows[visit]}) == ccds
        fluxes = {}
        for fit, policies in rows["flux"].items():
            for policy, profiles in policies.items():
                for profile, flux in profiles.items():
                    values = np.asarray(flux)
                    assert values.shape == (n, 2) and (values > 0).all()
                    d = -2.5 * np.log10(values[:, 1] / values[:, 0])
                    rms = np.sqrt(np.mean((d - np.median(d)) ** 2))
                    reported = scores["fits"][fit]["scores"][policy][profile]["rms_mag"]
                    assert rms == pytest.approx(reported, abs=1e-13)
                    fluxes[fit, policy, profile] = values
        return scores, pairs, fluxes

    primary, keys, original = load(root, 296, 57)
    expanded, extra, full = load(root / "supplement", 301, 61)
    assert len(full) == len(original) == 48
    for name in primary["fits"]:
        assert (
            primary["fits"][name]["corrections"]
            == expanded["fits"][name]["corrections"]
        )
    indices = [extra.index(pair) for pair in keys]
    for method, flux in original.items():
        np.testing.assert_array_equal(full[method][indices], flux)
