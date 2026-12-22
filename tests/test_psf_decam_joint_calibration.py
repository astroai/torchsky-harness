import numpy as np
import pytest
import torch

from benchmarks import bench_psf_decam_joint_calibration as joint


def fixture():
    x, y = joint.GRID.T
    sig = torch.linspace(1.1, 1.65, 16, dtype=x.dtype).reshape(8, 2, 1)
    p = torch.exp(-0.5 * (x * x + y * y) / sig.square())
    p = p / p.sum(-1, keepdim=True)
    coeff = p.new_tensor([[0.05, 0.06, 0.02, 0.07], [0.04, 0.03, -0.01, 0.03]])
    true_p = joint.apply(p, coeff)
    flux = (1000 + torch.arange(8, dtype=x.dtype)[:, None] * 130) * p.new_tensor(
        [1.0, 0.81]
    )
    data = flux[..., None] * true_p + (2 + 0.05 * x + 0.07 * y)
    weight = (1 + 0.08 * x).expand_as(data)
    return p, coeff, flux, data, weight


@pytest.mark.parametrize("linked", [False, True])
def test_shared_shape_and_sky_recovery(linked):
    p, coeff, flux, y, w = fixture()
    correction, history = joint.calibrate(y, w, p, 0.81, plane=True, linked=linked)
    torch.testing.assert_close(correction, coeff, atol=1e-6, rtol=0)
    assert (history.diff() < 0).all()
    fitted = joint.apply(p, correction)
    found = joint.fluxes(y, w, fitted, True)
    torch.testing.assert_close(found, flux, rtol=1e-6, atol=0)
    assert joint.ring_prediction(y, w, fitted, found, 0.81, True).max() < 1e-5


def test_score_uses_the_other_visit_flux_and_no_target_ring_photometry():
    p, coeff, flux, y, w = fixture()
    fitted = joint.apply(p, coeff)
    flux[:, 0] *= 2
    ring = joint.ring_prediction(y, w, fitted, flux, 0.81, True)
    assert ring[:, 0].max() < 1e-10 and ring[:, 1].min() > 0
    # The target sky fit is unchanged even when its ring is contaminated.
    y[:, 0, joint.TEST] += 1
    new = joint.ring_prediction(y, w, fitted, flux, 0.81, True)
    torch.testing.assert_close(new[:, 0], w[:, 0, joint.TEST].mean(1).sqrt())
    torch.testing.assert_close(new[:, 1], ring[:, 1])


def test_detector_assignment_and_fold_leakage():
    p, _, _, y, w = fixture()
    chips = np.repeat(np.arange(1, 9)[:, None], 2, axis=1)
    fold = joint.split(chips)
    f, r, _, log = joint.evaluate_arm(y, w, p, fold, plane=True, linked=True)
    # Changing only one test CCD cannot change the correction applied to
    # that group. Its other held detector has exactly the same predictions.
    y[0] *= 1.2
    changed, new, _, other = joint.evaluate_arm(y, w, p, fold, plane=True, linked=True)
    assert log[fold[0]] == other[fold[0]]
    np.testing.assert_allclose(changed[0], f[0] * 1.2)
    np.testing.assert_array_equal(f[4], changed[4])
    np.testing.assert_array_equal(r[4], new[4])
    with pytest.raises(ValueError, match="same CCD"):
        joint.split(chips + np.array([0, 1]))
    with pytest.raises(ValueError, match="empty detector"):
        joint.split(chips[:2])


def test_absolute_flux_scale_and_held_zero_point():
    _, _, f, _, _ = fixture()
    chips = np.repeat(np.arange(1, 9)[:, None], 2, axis=1)
    fixed = joint.summary(f.numpy(), np.zeros_like(f.numpy()), np.ones(8), chips)
    assert fixed["rms_mmag"] == pytest.approx(-2500 * np.log10(0.81))
    assert fixed["conventional"]["rms_mag"] < 1e-12
    exact = joint.summary(f.numpy(), np.zeros_like(f.numpy()), np.full(8, 0.81), chips)
    assert exact["rms_mmag"] < 1e-10
