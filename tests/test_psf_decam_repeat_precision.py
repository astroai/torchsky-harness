import numpy as np
import pytest
from scipy.special import ndtri
import torch

from benchmarks import bench_psf_decam_repeat_precision as fitter


def data():
    rnd = np.random.default_rng(23122)
    shape = (11, 2, 12)
    y = rnd.normal(size=shape) * 4
    w = rnd.uniform(0.1, 3, size=shape)
    a = rnd.normal(size=(*shape, 3))
    return map(torch.from_numpy, (y, w, a))


def test_leverage_adjusted_residuals_against_explicit_delete_one_pixel():
    y, w, a = data()
    expected = np.empty(y.shape)
    for i in range(len(y)):
        for j in range(2):
            root = w[i, j].numpy() ** 0.5
            design = a[i, j].numpy() * root[:, None]
            image = y[i, j].numpy() * root
            for k in range(len(image)):
                # Compare to the predictive error with no training contribution
                # from the target pixel, including uncertainty of its prediction.
                keep = np.arange(len(image)) != k
                m = design[keep]
                c = np.linalg.lstsq(m, image[keep], rcond=None)[0]
                var = 1 + design[k] @ np.linalg.inv(m.T @ m) @ design[k]
                expected[i, j, k] = abs(image[k] - design[k] @ c) / np.sqrt(var)
    ref = np.maximum(1, np.median(expected, axis=0) / ndtri(0.75))
    np.testing.assert_allclose(fitter.estimate_scale(y, w, a), ref, rtol=1e-12)


def test_scales_are_local_to_visits_and_reject_saturated_leverage():
    y, w, a = data()
    scale = fitter.estimate_scale(y, w, a)
    y[:, 0] *= 1.3
    torch.testing.assert_close(fitter.estimate_scale(y, w, a)[1], scale[1])
    with pytest.raises(ValueError, match="unit leverage"):
        fitter.estimate_scale(y[..., :3], w[..., :3], a[:, :, :3])
    with pytest.raises(ValueError, match="weights"):
        fitter.estimate_scale(y, -w, a)
    with pytest.raises(ValueError, match="rank-deficient"):
        fitter.estimate_scale(y, w, a * 0)


@pytest.mark.parametrize("arm", fitter.ARMS)
def test_weighted_flux_uses_only_one_visit(arm):
    y, w, a = data()
    scale = fitter.estimate_scale(y, w, a)
    f = fitter.measure(y, w, a, scale, arm)
    y[:, 0] += a[:, 0, :, 0] * 13
    moved = fitter.measure(y, w, a, scale, arm)
    np.testing.assert_allclose(moved[:, 0] - f[:, 0], 13, atol=1e-11)
    np.testing.assert_allclose(moved[:, 1], f[:, 1], atol=1e-11)


@pytest.mark.parametrize("plane", [False, True])
def test_triangular_reduction_preserves_native_fit_and_objective(plane):
    x, y = fitter.joint.GRID.T
    width = torch.linspace(1.1, 1.55, 70, dtype=x.dtype).reshape(-1, 2, 1)
    p = torch.exp(-0.5 * (x.square() + y.square()) / width.square())
    p = p / p.sum(-1, keepdim=True)
    star = 1000 * p * p.new_tensor([1, 0.78])[None, :, None]
    # Unmodelled perturbation retains nonzero orthogonal residual power.
    image = (
        star
        + 0.03 * torch.cos(x)[None, None, :]
        + 0.05 * torch.sin(2 * y)[None, None, :]
    )
    w = (1 + 0.06 * x).expand_as(image)
    direct, history = fitter.joint.calibrate(
        image, w, p, 0.78, plane=plane, linked=True
    )
    compact = fitter.fit_repeats(image, w, p, 0.78, plane=plane)
    np.testing.assert_allclose(compact["coefficients"], direct, atol=1e-9)
    np.testing.assert_allclose(
        np.array(compact["loss"])[[0, -1]], history[[0, -1]], rtol=1e-10
    )


def test_paired_resampling_recomputes_zero_points_and_preserves_pairing():
    from benchmarks.audit_psf_decam_joint import paired

    rng = np.random.default_rng(1918)
    detectors = np.repeat([1, 2, 3, 4], [2, 6, 4, 3])
    base = rng.normal(size=len(detectors))
    fits = {
        name: base + index
        for index, name in enumerate(
            (
                "unit_huber",
                "piff",
                "psfex",
                "torchsky_mesh",
                "trained_mesh",
                "trained_plane",
                "unit_huber/learned",
                "unit_huber/student",
            )
        )
    }
    table = paired(fits, detectors, draws=40)
    for row in table.values():
        for entry in row.values():
            np.testing.assert_allclose(
                [entry["value"], *entry["interval95"]], 0, atol=1e-12
            )


def test_incomplete_pairing_fails_before_resampling():
    from benchmarks.audit_psf_decam_joint import paired

    with pytest.raises(ValueError, match="incomplete"):
        paired({"fit": np.array([1, np.nan])}, np.array([1, 2]))
