"""Checks for a locked third instrument, analytic pixel integration and blind transfer."""

import numpy as np
import pytest
import torch

from benchmarks import bench_psf_nircam_camera_holdout as target


def data(n=14):
    rng = np.random.default_rng(32)
    phase = rng.uniform(-0.47, 0.47, (n, 1, 2))
    p = np.exp(-target.wir.R2 / 1.7)
    p = torch.tensor(p / p.sum())
    psf = target.wir.translated(p, torch.tensor(phase[:, 0])).numpy()
    return dict(
        y=psf[:, None] * 1234.0 + 17.0,
        weight=rng.uniform(0.2, 1.0, (n, 1, 15, 15)),
        phase=phase,
    ), p


def test_lock_and_parent_checksum(monkeypatch, tmp_path):
    cfg, params = target.locked()
    assert cfg["evaluation"] == "00004"
    assert set(params) == {"decam", "wircam", "pooled"}
    shadow = tmp_path / "changed.json"
    shadow.write_text("{}")
    monkeypatch.setattr(target, "PARENT", shadow)
    with pytest.raises(ValueError, match="source_scores"):
        target.locked()


def test_exclude_old_footprint_and_shifted_edges():
    cfg, _ = target.locked()
    xy = np.full((4, 3, 2), 1210.0)
    xy[1, 1] = [336.0, 940.0]
    xy[2, 2] = [11.0, 5.0]
    xy[3, 0] = [424.0, 1150.0]
    np.testing.assert_array_equal(
        target.footprint(xy, cfg), [True, False, False, False]
    )


def test_bicubic_controls_match_original_renderer():
    cfg, foreign = target.locked()
    step = cfg["shift_derivative_step"]
    batch, p = data()
    v = target.measure(batch, p, foreign, step)
    reference = target.cross.measure(
        dict(batch, template=np.tile(p.numpy(), (14, 1, 1, 1))), foreign, step
    )
    for key, result in v.items():
        np.testing.assert_allclose(result, reference[key], atol=2e-10, rtol=1e-10)


def test_integral_at_edges_and_shift_against_autograd():
    mass = torch.zeros((25, 25), dtype=torch.float64)
    mass[12, 12] = 0.75
    mass[12, 14] = 0.25
    response = target.SplinePixelResponse(mass, 2, center_on_mass=True)
    phase = torch.tensor(
        [[-0.49, 0.34], [0.47, -0.29], [0.1, 0.04]],
        dtype=torch.float64,
        requires_grad=True,
    )
    a, m = target.linearize(response, phase, 1e-5)
    torch.testing.assert_close(a[:, :, 0].sum(1), torch.ones_like(phase[:, 0]))
    torch.testing.assert_close(
        target.cross.PLANE.T @ m[:, :, 0],
        torch.zeros_like(m[:, :3, 0]),
        atol=2e-12,
        rtol=0,
    )
    theta = phase.new_tensor([0.1, 0.05, -0.02, -0.03, -0.02])
    probe = torch.cos(torch.arange(225, dtype=phase.dtype))
    expected = torch.autograd.grad(
        ((a[:, :, 0] + m[:, :, 0] @ theta) * probe).sum(), phase
    )[0]
    measured = (a[:, :, 1:3] + m[:, :, 1:] @ theta).mT @ probe
    torch.testing.assert_close(measured, expected, atol=3e-7, rtol=1e-6)


def test_truncated_spline_keeps_lost_flux():
    mass = torch.zeros((41, 41), dtype=torch.float64)
    mass[20, 20] = 0.8
    mass[20, 40] = 0.2
    response = target.SplinePixelResponse(mass, 2)
    a, _ = target.linearize(response, torch.zeros(1, 2, dtype=torch.float64), 0.001)
    assert float(a[0, :, 0].sum()) == pytest.approx(0.8)


def test_spline_learning_and_frozen_correction_contract():
    cfg, foreign = target.locked()
    batch, _ = data(24)
    response, history = target.spline(batch, dict(cfg["pixel_spline"], steps=6))
    assert history["final"] < history["initial"]
    assert float(response.mass_yx.sum()) == pytest.approx(1.0)
    assert response.mass_yx.min() >= 0
    before = {k: v.clone() for k, v in foreign.items()}
    params = target.calibrate(batch, response, foreign, 0.001)
    assert set(params) == set(cfg["arms"])
    for k, v in before.items():
        torch.testing.assert_close(params[k], v)
        torch.testing.assert_close(params["adapt_" + k][2:], v[2:])


class Translation:
    def __init__(self, offset):
        self.offset = np.asarray(offset)

    def all_pix2world(self, p, origin):
        return p - self.offset

    def all_world2pix(self, p, origin):
        return p + self.offset


def test_score_native_shifts_before_wcs_and_intersect_support():
    offset = [14.0, -7.0]
    xy = np.tile([[0.0, 0.0], offset], (8, 1, 1))
    batch = dict(chip=np.tile(np.arange(1, 5), 2), xy=xy)
    same = np.zeros((8, 2, 4))
    same[:, 0, 1] = 30.0
    same[:, 1, 1] = 60.0
    changed = same.copy()
    changed[2, 1, 1] = -2.0
    changed[5, 1, 2] = 1.3
    changed[:, 1, 0] = 0.2
    rows = target.sky_scores(
        batch,
        dict(same=same, changed=changed),
        (Translation([0.0, 0.0]), Translation(offset)),
    )
    assert rows["same"]["retained"] == 8
    assert rows["same"]["positive"]["stars"] == 7
    assert rows["same"]["positive"]["pixels"]["median"] == 0
    assert rows["changed"]["quality"]["stars"] == 6
    assert rows["changed"]["quality"]["mmag"]["p90"] == 0
    assert rows["changed"]["positive"]["pixels"]["p90"] > 0
    assert rows["changed"]["last_pixel"]["median"] == 0.2


def test_no_held_light_or_quality_leaks_into_training(tmp_path, monkeypatch):
    cfg, _ = target.locked()
    cfg = dict(
        cfg,
        min_templates=1,
        correction_budget=1,
        exclude_previous_pilot_xyxy_each=[[0, 0, 0, 0]] * 3,
    )
    points = np.array([[50.0, 50.0], [210.0, 182.0], [45.0, 201.0], [214.0, 57.0]])
    monkeypatch.setattr(target.wir, "detect", lambda *_: (points, np.full(4, 20.0)))
    images = np.random.default_rng(872).uniform(size=(3, 256, 256))
    weights = np.ones_like(images)

    def read(path, record):
        i = ["00001", "00002", "00004"].index(path.name.split("_")[2])
        return images[i], weights[i], Translation([0.0, 0.0])

    monkeypatch.setattr(target, "read", read)
    old = target.load(tmp_path, cfg)
    images[2, :, :] = 1e6
    weights[2, 201, 45] = 0
    new = target.load(tmp_path, cfg)
    assert len(old[2]["xy"]) == 2 and len(new[2]["xy"]) == 1
    for role in (0, 1):
        for k in old[role]:
            np.testing.assert_array_equal(old[role][k], new[role][k])


def test_spatial_resampling_preserves_pairs_and_recomputes_medians():
    from benchmarks.audit_psf_nircam_camera_holdout import spatial

    # Constant offsets in the two arms cancel after centering each resample.
    x = np.arange(60.0, dtype=float).reshape(20, 3)
    tiles = np.arange(20) // 4
    out = spatial({"a": x, "b": x + [2, 1, 3]}, tiles, [("a", "b")], 20)
    assert out["occupied"] == 5
    for value in out["contrasts"]["a_minus_b"].values():
        np.testing.assert_allclose(value, 0, atol=1e-12)
    with pytest.raises(ValueError, match="occupied"):
        spatial({"a": x, "b": x}, tiles * 0, [("a", "b")], 20)
