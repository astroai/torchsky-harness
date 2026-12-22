"""Full-plane repeat identity, sky and coverage tests."""

import gzip
import json

import numpy as np
import pytest

from benchmarks import bench_psf_decam_repeats as repeat


def _sample():
    world = np.array([[359.99999, 0], [54.0, -3.0], [74.0, 2.0], [88.0, -5.0]])
    stars = {}
    for visit in repeat.VISITS:
        second = visit == repeat.VISITS[1]
        for chip in (1, 62):
            i = 2 if (chip == 1) == second else 0
            pos = world[i : i + 2].copy()
            if second:
                pos[:, 0] = (pos[:, 0] + 0.15 / 3600) % 360
                pos = pos[::-1]
            stars[visit, chip] = dict(
                held=np.array([True, True, False]),
                world=np.vstack([pos, [0.0, 70.0]]),
                number=np.array([7, 9, 11]),
            )
    return stars


def test_repeat_identifies_crossings_over_ra_zero_and_ccd_changes():
    stars = _sample()
    pairs, indices = repeat.match(stars)
    assert len(pairs["first"]) == 4
    assert (pairs["first"][:, 0] != pairs["second"][:, 0]).all()
    assert (pairs["first"][:, 1] != pairs["second"][:, 1]).all()
    assert max(pairs["separation_arcsec"]) == pytest.approx(0.15, abs=1e-8)
    amplitudes = {}
    for key, flux in zip(stars, ([1, 2], [3, 4], [8, 6], [4, 2]), strict=True):
        amplitudes[key] = {name: np.asarray(flux, dtype=float) for name in repeat.ALL}
    aligned = repeat._matched_fluxes(amplitudes, indices)
    for values in aligned.values():
        np.testing.assert_array_equal(values[:, 1], values[:, 0] * 2)
    result = repeat.score_pairs(pairs, aligned)
    for values in result["methods"].values():
        assert values["rms_mag"] == pytest.approx(0)
        assert values["median_offset_mag"] == pytest.approx(-2.5 * np.log10(2))
        assert values["by_ccd"]["first"]["represented"] == 2
    aligned["torchsky_mesh"][1, 1] *= 10
    scored = repeat.score_pairs(pairs, aligned)
    assert scored["methods"]["torchsky_mesh"]["rms_mag"] == pytest.approx(1.25)
    assert scored["minus_psfex"]["torchsky_mesh"]["jackknife_se_mag"] > 0
    aligned["piff"][1, 1] = np.nan
    with pytest.raises(ValueError, match="invalid matched"):
        repeat.score_pairs(pairs, aligned)


def test_repeat_requires_mutual_nearest_within_radius():
    stars = _sample()
    # Two rows claim one star. The closer ID must be unique.
    first = stars[repeat.VISITS[0], 1]
    first["world"][1] = [0, 0]
    pairs, _ = repeat.match(stars)
    assert len(pairs["first"]) == 3
    assert list(pairs["first"][0]) == [1, 9]
    first["world"][0, 0] -= 1 / 3600
    first["world"][1, 0] += 1 / 3600
    pairs, _ = repeat.match(stars)
    assert len(pairs["first"]) == 2


def test_repeat_pipeline_keeps_auditable_pairs_and_rejects_incomplete_plane(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(repeat.pilot, "CHIPS", (1, 62))
    groups = _sample()
    profiles, reports = {}, {}
    grid = repeat.pilot.GRID
    native = np.exp(-np.square(grid).sum(-1) / 3)
    native /= native.sum()
    for key, rows in groups.items():
        pixels = np.stack([native, native, native])
        rows.update(
            plane=pixels * (1000 if key[0] == repeat.VISITS[0] else 2000),
            weight=np.ones_like(pixels),
            sky_covariance=np.broadcast_to(
                np.diag([0.5, 0.01, 0.02]), (3, 3, 3)
            ).copy(),
        )
        profiles[key] = {name: pixels[:2] for name in repeat.pilot.ARMS}
        reports[key] = {"failures": {}}
    result = repeat.evaluate(groups, profiles, reports, tmp_path)
    assert result["coverage"]["complete"]
    assert result["matched"]["changed_ccd"] == 4
    assert result["matched"]["all_ccds_represented"]
    path = tmp_path / "matched.json.gz"
    assert repeat.sha256(path) == result["matched"]["matched_sha256"]
    raw = json.loads(gzip.decompress(path.read_bytes()))
    for fit in ("gaussian", "huber"):
        np.testing.assert_allclose(raw["flux"][fit]["piff"], [[1000, 2000]] * 4)
        assert result["scores"][fit]["methods"]["psfex"]["rms_mag"] < 1e-11
    key = (repeat.VISITS[0], 62)
    reports[key]["failures"]["piff"] = "no model"
    incomplete = repeat.evaluate(groups, profiles, reports, tmp_path)
    assert not incomplete["coverage"]["complete"]
    assert incomplete["coverage"]["jointly_scored"] == 3
    assert not incomplete["matched"]["all_ccds_represented"]
    del reports[key]
    with pytest.raises(ValueError, match="missing CCD report"):
        repeat._coverage(groups, reports)


def test_appending_supplementary_positions_leaves_primary_calibration_unchanged():
    """Additional evaluation rows may only affect the extra predictions."""
    groups = _sample()
    for key, rows in groups.items():
        xy = np.asarray([[610.0, 710.0], [840.0, 935.0], [192.1, 934.2]])
        grid = repeat.pilot.GRID
        pixels = np.exp(-np.square(grid).sum(-1) / 4)
        pixels = np.stack([pixels, pixels, pixels])
        rows.update(xy=xy, plane=pixels * 1000, weight=np.ones_like(pixels))

    def train():
        return repeat.fit_joint(
            groups,
            field="plane",
            grid=repeat.pilot.GRID,
            visits=repeat.pilot.VISITS,
            detectors=repeat.pilot.CHIPS,
            device="cpu",
            epochs=3,
            batch_size=2,
        )

    baseline, before = train()
    key = repeat.VISITS[0], 1
    groups[key] = {
        name: np.concatenate((data, data[:1])) for name, data in groups[key].items()
    }
    groups[key]["xy"][-1] = [1111.1, 1653.3]
    groups[key]["plane"][-1] = np.nan
    groups[key]["weight"][-1] = np.nan
    expanded, after = train()
    assert (
        after["training"] == before["training"] and after["held"] == before["held"] + 1
    )
    assert after["final_epoch_loss"] == before["final_epoch_loss"]
    for group, original in baseline.items():
        np.testing.assert_allclose(
            expanded[group][: len(original)], original, atol=1e-7, rtol=1e-6
        )
