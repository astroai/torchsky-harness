"""Controlled checks for the empirically calibrated WIRCam comparisons."""

import numpy as np
import pytest
import torch
import torchfits

from benchmarks import bench_psf_wircam_nebuliser as casu
from benchmarks import bench_psf_wircam_guard as guard
from benchmarks import bench_psf_seed_budget as search


def test_nebuliser_masks_before_the_process_and_validates_background(monkeypatch):
    image = np.full((72, 76), 89, dtype=np.float32)
    image[1, 3] = np.nan
    live = np.isfinite(image)
    bad = False

    def fake(command, *, cwd, check):
        assert check and command[0] == "nebuliser"
        assert command[4:6] == ["65", "33"]
        assert "--takeout_sky" in command
        received = torchfits.read(str(cwd / command[1]))
        confidence = torchfits.read(str(cwd / command[2]))
        assert torch.equal(confidence, torch.as_tensor(live, dtype=torch.int16) * 100)
        assert received[1, 3] == 0 and (received[live] == 89).all()
        torchfits.write(
            str(cwd / "output.fits"), received - 17, header={"NEBULSED": True}
        )
        torchfits.write(
            str(cwd / "background.fits"), torch.full_like(received, 18 if bad else 17)
        )

    monkeypatch.setattr(casu.subprocess, "run", fake)
    assert np.all(casu.nebuliser(image, live, "nebuliser") == 17)
    bad = True
    with pytest.raises(ValueError, match="output does not match"):
        casu.nebuliser(image, live, "nebuliser")
    with pytest.raises(ValueError, match="boolean mask"):
        casu.nebuliser(image, live.astype(float), "nebuliser")


def test_casu_repeat_and_transient_use_different_calibration(monkeypatch):
    w = casu.w
    monkeypatch.setattr(w, "HELD", np.ones((3, 3), dtype=bool))
    monkeypatch.setattr(w, "Y", np.zeros((3, 3)))
    shifted = np.zeros((10, 3, 3))
    shifted[::5, 0, 0] = 5
    cells = np.zeros((5, 3, 3))
    wgt = cells.copy()
    wgt[0, 0, 0] = 1
    products = {
        "offset": np.tile(
            [[0, 0], [100, -296], [296, 100], [-99, 295], [-294, -100]], (3, 1)
        ),
        "casu_donor": np.zeros_like(shifted),
        "casu_perturbed": shifted,
        "casu": cells,
        "unsubtracted": cells,
        "stars": wgt,
        "diffuse": wgt,
        "casu_stars": np.tile([0.0, 2.0], (5, 1)),
        "casu_diffuse": np.tile([0.0, 2.0], (5, 1)),
    }
    diff, transfer = casu.evaluate(products)
    assert not diff["casu_repeat"].any()
    assert np.array_equal(transfer["casu_repeat"]["stars"], [4, 10])
    assert np.array_equal(transfer["casu_repeat"]["single_stars"], [0, 10])
    products["casu"] = cells.copy()
    products["casu"][1, 2, 2] = np.nan
    with pytest.raises(ValueError, match="inconsistent support"):
        casu.evaluate(products)


def test_visit_outlier_does_not_set_shared_level():
    values = torch.zeros(40, 5, dtype=torch.float64)
    values[0, 3] = 200
    values[1, :4] = torch.nan
    values[2, :] = torch.nan
    delta, weight = guard.contrasts(values)
    assert weight[0, 3] == 0 and (delta[0, :3] == 0).all()
    assert (weight[1:3] == 0).all()
    assert (weight[3:] == 1).all()
    shift = torch.arange(len(values), dtype=torch.float64)[:, None]
    translated, new_weight = guard.contrasts(values + shift)
    torch.testing.assert_close(translated[weight > 0], delta[weight > 0])
    torch.testing.assert_close(weight, new_weight)


def test_guard_excludes_measurement_and_nearby_fit_cells(monkeypatch):
    y, x = np.indices((19, 19))
    hold = (x + y) % 2 == 0
    monkeypatch.setattr(guard.w, "Y", y)
    monkeypatch.setattr(guard.w, "HELD", hold)
    measured = torch.from_numpy((y + 3 * x - 5.0).reshape(-1, 1))
    weight = torch.from_numpy((~hold).astype(float).reshape(-1, 1))
    target = 9 * 19 + 9
    measured[target - 1] += 55
    measured[target] = 1e8
    predicted = guard.local(measured, weight, 2)
    assert float(predicted[target]) == pytest.approx(31)
    assert not predicted[~hold.ravel()].any()


def test_adaptive_weight_uses_neighbour_consensus_without_the_target(monkeypatch):
    y, x = np.indices((11, 11))
    held = (x + y) % 2 == 0
    monkeypatch.setattr(guard.w, "Y", y)
    monkeypatch.setattr(guard.w, "HELD", held)
    values = torch.zeros((y.size, 5), dtype=torch.float64)
    neighbours = (np.abs(x - 5) + np.abs(y - 5) == 1).ravel()
    values[neighbours, 2] = 100
    weight = guard.adaptive_weight(values)
    np.testing.assert_array_equal(weight[:, 5, 5], [0, 0, 1, 0, 0])
    values[held.ravel(), 1] = 1e8
    np.testing.assert_array_equal(guard.adaptive_weight(values), weight)
    values[neighbours, 2] = torch.nan
    values[5 * 11 + 4, 2] = 100
    assert not guard.adaptive_weight(values)[:, 5, 5].any()


def test_common_match_error_and_unmatched_counts_are_separate():
    star = {"held_flux_rmse": 0.1, "offset_px": 0.03}
    row = dict(
        index=1,
        separation_px=1.0,
        width_factor=1.0,
        refinement=0,
        chi2=9,
        errors={"0": star},
        xy=[[0.0, 0.0]],
        unmatched=0,
    )
    new = dict(
        row,
        errors={"0": star, "1": dict(star, offset_px=0.33)},
        xy=[[0.0, 0.0], [1.0, 1.0]],
        chi2=6,
    )
    compared = search.compare([row], [new])
    assert compared["changed_catalogues"] == 1 and compared["common_stars"] == 1
    assert compared["after"]["companion"] == 1
    assert compared["after"]["offset_px"] == 0.03
    with pytest.raises(ValueError, match="designs differ"):
        search.compare([row], [dict(new, width_factor=1.1)])


def test_scene_contrasts_ignore_frame_constants_and_have_zero_visit_mean():
    donor = torch.arange(7, dtype=torch.float64)[:, None].expand(7, 10).clone()
    donor[0] = torch.nan
    basis = guard.scene_contrasts(donor)
    assert torch.isfinite(basis).all() and not basis[0].any()
    assert basis.shape == (7, 5, 4)
    assert not basis.sum(1).any()
    assert int(torch.linalg.matrix_rank(basis.flatten(0, 1))) == 4
    drift = torch.arange(10, dtype=torch.float64)[None, :] * 100
    torch.testing.assert_close(guard.scene_contrasts(donor + drift), basis)
