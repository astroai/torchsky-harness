"""Guards for reciprocal camera transfer, scale invariance and native centroids."""

import numpy as np
import pytest
import torch

from benchmarks import bench_psf_cross_camera as b


def example(n=20):
    xy = b.wir.GRID
    p = torch.exp(-((xy[..., 0] - 0.09) ** 2 + (xy[..., 1] * 0.8) ** 2) / 2.5).expand(
        n, -1, -1
    )
    phase = torch.tensor(np.random.default_rng(14).uniform(-0.45, 0.45, (n, 2)))
    return p, phase


def test_independent_modes_and_axes():
    p, phase = example()
    a, m = b.render(p, phase)
    torch.testing.assert_close(
        b.PLANE.T @ m, torch.zeros_like(m[:, :3]), rtol=0, atol=2e-14
    )
    torch.testing.assert_close(a[:, :, 0].sum(1), torch.ones_like(phase[:, 0]))
    # Under a reflection, the odd derivative and the sine must both flip.
    _, reflected = b.render(p.flip(-1), phase * torch.tensor([-1.0, 1.0]))
    torch.testing.assert_close(
        reflected, m.unflatten(1, (15, 15)).flip(2).flatten(1, 2)
    )
    _, swap = b.render(p.mT, phase.flip(1))
    torch.testing.assert_close(
        swap, m.unflatten(1, (15, 15)).transpose(1, 2).flatten(1, 2)
    )


def test_complete_shift_jacobian_against_autograd():
    p, phase = example(5)
    phase.requires_grad_()
    a, m = b.render(p, phase)
    theta = p.new_tensor([0.12, 0.06, -0.03, -0.03, -0.02])
    sample = torch.sin(torch.arange(m.shape[1], dtype=p.dtype))
    exact = torch.autograd.grad(((a[:, :, 0] + m @ theta) * sample).sum(), phase)[0]
    a, d = b.astrometric_design(p, phase.detach(), step=1e-5)
    measured = (a[:, :, 1:3] + d[:, :, 1:] @ theta).mT @ sample
    torch.testing.assert_close(measured, exact, rtol=2e-7, atol=2e-9)


@pytest.mark.parametrize("step", [None, 0.001])
def test_recover_known_correction_with_nuisance_and_mask(step):
    p, phase = example()
    a, m = b.astrometric_design(p, phase, step=step)
    theta = p.new_tensor([0.04, 0.01, -0.008, 0.002, -0.003])
    signal = a.clone()
    signal[:, :, : m.shape[2]] += m @ theta
    local = p.new_tensor([2000.0, 40.0, -60.0, 12.0, 0.13, -0.73])
    y = signal @ local
    weight = torch.ones_like(y)
    weight[:, :21] = 0
    batch = {
        k: v.reshape(10, 2, *v.shape[1:]).numpy()
        for k, v in dict(y=y, template=p, phase=phase, weight=weight).items()
    }
    block = b.compress(batch, step).flatten(0, 1)
    direct = torch.cat((a, m.flatten(2), y[..., None]), 2)
    root = (weight / (weight * y.square()).sum(1, keepdim=True)).sqrt()
    direct = direct * root[..., None]
    torch.testing.assert_close(block.mT @ block, direct.mT @ direct)
    for frozen in (None, theta):
        torch.testing.assert_close(b.fit(block, frozen), theta, rtol=1e-6, atol=1e-8)
    fit = b.measure(batch, {"exact": theta}, step)["exact"]
    np.testing.assert_allclose(
        fit, np.broadcast_to([0, 2000, 0.02, -0.03], fit.shape), atol=1e-9
    )


def test_native_overlap_exclusion_applies_to_every_visit():
    xy = np.array(
        [
            [[0, 0], [20, 20]],
            [[50, 50], [34, 34]],
            [[51, 51], [40, 40]],
            [[42, 46], [79, 81]],
            [[100, 100], [100, 100]],
            [[70, 90], [23, 23]],
        ]
    )
    test = np.arange(6) == 0
    learn = np.isin(np.arange(6), [1, 2, 3])
    base, use = b.partition(xy, ~(test | learn), learn, test)
    assert not use[1] and use.sum() == 1
    np.testing.assert_array_equal(base, [False, False, False, False, True, False])
    with pytest.raises(ValueError, match="overlapping"):
        b.partition(xy, test, learn, test)


def test_common_measurements_and_zero_points():
    v = np.zeros((4, 2, 4))
    v[:, 0, 1] = 2000
    v[:, 1, 1] = 3000
    v[:, 1, 2] = 0.35
    v[2, 1, 3] = 0.1
    v[3, 1, 1] = 0
    result = b.summarize(
        {"chip": np.array([1, 1, 2, 2])}, {"base": v, "other": np.abs(v) + 0.001}
    )
    assert result["base"]["retained"] == 3
    assert result["other"]["retained"] == 4
    assert result["other"]["stars"] == 3
    assert result["base"]["mmag"]["p90"] == 0
    assert result["base"]["pixels"]["p90"] == pytest.approx(0.08)


def test_one_bad_centroid_does_not_hide_detector():
    v = np.ones((3, 2, 4))
    v[:, :, 2:] = 0
    changed = v.copy()
    changed[2, 1, 2] = 1.01
    out = b.summarize({"chip": np.array([1, 1, 13])}, {"base": v, "shifted": changed})
    for row in out.values():
        assert row["positive"]["stars"] == 3
        assert row["stars"] == 2
        assert row["missing_quality_chips"] == [13]
        chip = row["detectors"]["13"]
        assert chip["positive"]["stars"] == 1
        assert chip["quality"] == {"stars": 0}
    assert out["base"]["retained"] == 3 and out["shifted"]["retained"] == 2


def test_foreign_fit_is_independent_of_target_camera_and_visit_count(monkeypatch):
    # Provide labelled QR blocks to audit routing independently of the numerical fit.
    monkeypatch.setattr(b, "BUDGETS", (2,))

    def inspect(block, frozen=None):
        out = (block.square().sum(0)).diagonal().clone()
        if frozen is not None:
            out[2:] = frozen[2:]
        return out

    monkeypatch.setattr(b, "fit", inspect)

    def run(n):
        return b.learn(
            {
                "decam": torch.eye(5).expand(3, 2, -1, -1),
                "wircam": torch.eye(5).expand(4, 5, -1, -1) * n,
            }
        )

    a = run(3)
    other = run(4)
    torch.testing.assert_close(a["wircam"]["foreign"], other["wircam"]["foreign"])
    torch.testing.assert_close(a["decam"]["local"], a["wircam"]["foreign"])
    torch.testing.assert_close(a["decam"]["pooled"], torch.full((5,), 10.0))
    torch.testing.assert_close(a["wircam"]["pooled_2"], torch.full((5,), 10.0))
    torch.testing.assert_close(
        a["wircam"]["adapt_2"], torch.tensor([9.0, 9.0, 1.0, 1.0, 1.0])
    )
    torch.testing.assert_close(
        a["decam"]["adapt"], torch.tensor([1.0, 1.0, 9.0, 9.0, 9.0])
    )


def test_sample_sweep_qr_predictions_match_direct_held_pixels():
    from benchmarks import bench_psf_cross_camera_samples as sweep

    p, phase = example(8)
    a, m = b.astrometric_design(p, phase, step=0.001)
    theta = p.new_tensor([0.1, 0.041, -0.023, -0.025, -0.024])
    a[:, :, :3] += m @ theta
    y = a @ p.new_tensor([3000.0, 55.0, -25.0, 19.0, 0.5, 0.2]) + torch.cos(
        b.PLANE[:, 1]
    )
    w = torch.linspace(0.25, 1.8, y.numel(), dtype=p.dtype).reshape(y.shape)
    w[0, 50:55] = 0
    sample = {
        name: value.unflatten(0, (4, 2)).numpy()
        for name, value in dict(y=y, weight=w, template=p, phase=phase).items()
    }
    block = b.compress(sample, 0.001)
    v = sweep.stellar(block, theta)
    direct = b.measure(sample, {"corrected": theta}, 0.001)["corrected"][:, :, 1:]
    np.testing.assert_allclose(v, direct, rtol=1.0e-11, atol=1.0e-11)
    sample["chip"] = np.array([1, 1, 2, 2])
    rows = sweep.score(sample, block, {"corrected": theta})["rows"]
    assert rows["corrected"]["accepted"] == 4
    assert rows["corrected"]["quality"]["pixels"]["median"] == pytest.approx(
        b.wir.metrics(b.paired(np.pad(direct, ((0, 0), (0, 0), (1, 0)))))["pixels"][
            "median"
        ]
    )
