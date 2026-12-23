"""Contracts for the WIRCam differential background experiment."""

import csv
from collections import Counter, defaultdict

import numpy as np
import pytest
import torch

from benchmarks import bench_psf_wircam_bulge as wb


def test_phase_shift_sign_and_pedestal():
    rng = np.random.default_rng(24)
    raw = rng.normal(30000, 120, size=(128, 128)).astype("f4")
    good = np.ones_like(raw, dtype=bool)
    shifted = np.roll(raw, (-17, 5), axis=(0, 1)) + 1250
    assert wb.shift(wb.spectrum(raw, good), wb.spectrum(shifted, good)) == (-17, 5)
    with pytest.raises(ValueError, match="nonconstant"):
        wb.spectrum(np.zeros_like(raw), good)


def test_require_distinct_and_repeated_dithers():
    offsets = np.tile(
        [[0, 0], [100, -296], [296, 100], [-99, 295], [-294, -100]], (3, 1)
    )
    wb.validate_offsets(offsets)
    offsets[14, 1] -= 3
    with pytest.raises(ValueError, match="unregistered"):
        wb.validate_offsets(offsets)
    with pytest.raises(ValueError, match="duplicate"):
        wb.validate_offsets(np.zeros_like(offsets))


@pytest.fixture
def grid(monkeypatch):
    side, cell = 128, 8
    axis = np.arange(-16, side + 16, cell)
    y, x = np.meshgrid(axis, axis, indexing="ij")
    for name, value in dict(
        SIDE=side, CELL=cell, AXIS=axis, Y=y, X=x, HELD=((y + x) // cell) % 2 == 0
    ).items():
        monkeypatch.setattr(wb, name, value)
    return y, x


def test_grid_overlap_and_mask_do_not_wrap(grid):
    y, x = grid
    a, b = np.indices((wb.SIDE, wb.SIDE))
    data = 3 * a + b
    valid = np.ones_like(data, dtype=bool)
    valid[:8, :8] = False
    original = wb.summarize(data, valid, (0, 0))
    assert np.isnan(original[(x == 0) & (y == 0)]).all()
    assert np.isnan(original[(x < 0) | (y < 0)]).all()
    aligned = wb.summarize(3 * (a - 5) + (b + 3), valid, (5, -3))
    keep = np.isfinite(original) & np.isfinite(aligned) & (x > 8)
    assert keep.sum() > 100
    np.testing.assert_array_equal(original[keep], aligned[keep])
    assert np.isnan(aligned[(x == 0) | (y == 120)]).all()


def test_cellwise_leakage_equals_native_projection(grid):
    rng = np.random.default_rng(104)
    offset = (-5, 4)
    signal = rng.random((wb.SIDE, wb.SIDE))
    valid = signal > 0.21
    delta = rng.normal(size=wb.Y.shape)
    select, window = wb.footprints(offset)
    pixels = np.zeros_like(signal)
    pixels[window] = delta[select].repeat(wb.CELL, axis=0).repeat(wb.CELL, axis=1)
    native, norm = wb.moments(pixels, {"test": signal}, valid, offset)["test"]
    assert norm > 0
    assert native == pytest.approx(
        (wb.signal_weights(signal, valid, offset) * delta).sum()
    )


def test_joint_sky_recovery_ignores_held_data_and_shared_scene(grid):
    offsets = np.array([[0, 0], [0, 12], [-9, 4]])
    visit, _ = wb.modes(offsets, degree=2, detector_order=2)
    coeff = torch.arange(visit.shape[-1], dtype=torch.float64) - 4
    data = visit @ coeff
    scene = 100 * (torch.arange(len(data))[:, None] % 17).double()
    scene[wb.HELD.ravel()] = float("nan")
    dirty = data + scene
    dirty[::11, 0] = float("nan")
    dirty[wb.HELD.ravel()] = torch.tensor([1e7, -1e6, 1e5], dtype=torch.float64)
    torch.testing.assert_close(wb.fit(dirty, visit), coeff, atol=1e-10, rtol=1e-10)


def test_dither_template_rejects_constants_and_requires_two_passes():
    mode = torch.arange(-2, 3, dtype=torch.float64).repeat(2)
    donor = torch.outer(torch.arange(-4, 5, dtype=torch.float64), mode)
    frame_level = torch.arange(10, dtype=torch.float64) * 120.0
    result = wb.repeat_template(donor + frame_level + 531.0)
    torch.testing.assert_close(result, donor[:, :5])
    donor[2, 6] = float("nan")
    assert wb.repeat_template(donor)[2, 1] == 0
    empty = torch.full_like(donor, float("nan"))
    assert torch.equal(wb.repeat_template(empty), torch.zeros_like(result))


@pytest.mark.parametrize("protect", [False, True])
def test_local_refit_is_blind_to_held_values_and_common_light(grid, protect):
    y, x = grid
    scene = np.sin(y * x / 300.0) * 100
    cells = scene + (1 + y - x * 0.5) * np.arange(-2, 3)[:, None, None]
    expected = cells - scene
    cells[:, wb.HELD] = np.arange(5)[:, None] * 1e5
    correction = wb.local_adjustment(cells, np.zeros_like(cells), protect=protect)
    interior = wb.HELD & (x > 24) & (y > 24) & (x < 100) & (y < 100)
    np.testing.assert_allclose(
        correction[:, interior], expected[:, interior], atol=1e-10
    )
    assert np.all(correction[:, ~wb.HELD] == 0)


def test_missing_overlap_fails_closed_and_pair_offsets_cancel(grid):
    values = np.ones((5, *wb.Y.shape)) * np.arange(5)[:, None, None]
    values[:, ~wb.HELD] = np.arange(5)[:, None] ** 4
    assert np.array_equal(wb.differences(values), np.zeros(10 * wb.HELD.sum()))
    values[0] = np.nan
    with pytest.raises(ValueError, match="empty dither"):
        wb.differences(values)


def test_vista_metadata_snapshot_has_complete_templates():
    groups = defaultdict(list)
    with (wb.MANIFEST.parent / "psf_vircam_b278_20261213.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len({r["dp_id"] for r in rows}) == 1140
    for row in rows:
        assert row["target"] == "B278" and row["dp_id"].startswith("VCAM.")
        groups[row["filter_path"], row["tpl_start"]].append(int(row["tpl_expno"]))
        assert int(row["tpl_nexp"]) == 12
    assert Counter(k[0] for k in groups) == {"Ks": 87, "Y": 2, "Z": 2, "J": 2, "H": 2}
    assert all(sorted(v) == list(range(1, 13)) for v in groups.values())
    counts = Counter()
    with (
        wb.MANIFEST.parent / "psf_ultravista_central_counts_20261213.csv"
    ).open() as stream:
        for row in csv.DictReader(stream):
            counts[row["filter_path"]] += int(row["n"])
    assert counts == {"H": 36077, "Ks": 33403, "J": 16469, "Y": 8931, "NB118": 5558}


def test_later_pass_cannot_recycle_development_exposures():
    cells = np.arange(len(wb.IDS))
    controls = cells[wb.TRAIN :]
    products = {
        "offset": cells,
        "base": cells,
        "injected": cells,
        "sextractor_donor": cells[: wb.TRAIN],
        "photutils_perturbed": cells[: wb.TRAIN],
        "photutils": controls,
        "stars": controls,
    }
    first = wb.window(products, 0)
    last = wb.window(products, wb.N_TEST)
    for key in ("base", "injected", "offset"):
        np.testing.assert_array_equal(last[key][:10], first[key][:10])
        assert not set(last[key][10:]).intersection(first[key][10:])
        np.testing.assert_array_equal(last[key][10:], np.arange(15, 20))
    np.testing.assert_array_equal(last["photutils_perturbed"], np.arange(10))
    np.testing.assert_array_equal(last["stars"], np.arange(15, 20))
    with pytest.raises(ValueError, match="incomplete"):
        wb.window({"base": cells[:-1]}, wb.N_TEST)
