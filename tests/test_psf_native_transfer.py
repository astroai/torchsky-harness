import numpy as np
import torch

from benchmarks.bench_psf_m92_wings import LibraryResponse, _response_tables
from benchmarks.bench_psf_native_transfer import (
    Design,
    _bounded_weights,
    _evaluate,
    _own_training_pixels,
    correction_modes,
    fit_flux,
    learn,
)
from torchsky.map.operators.epsf import NativePixelStamp


def test_correction_keeps_aperture_and_centroid_for_each_subpixel_phase():
    axis = torch.arange(-24, 25, dtype=torch.float64)
    r2 = axis[:, None].square() + axis.square()
    table = (1 + r2).pow(-2).expand(5, 5, 7, 7, 49, 49)
    baseline = LibraryResponse(_response_tables(table)[0])
    grid = torch.cartesian_prod(axis, axis) + 700
    sources = axis.new_tensor([[700.30, 700.16], [700.12, 699.57]])
    base, modes = correction_modes(baseline, grid, sources)
    anchor = (sources + 0.5).floor()
    selected = (grid[:, None] - anchor).square().sum(-1) <= 100
    changed = base * (1 + 0.2 * modes[..., 3] - 0.3 * modes[..., 6])
    assert changed.min() >= 0
    torch.testing.assert_close(
        (changed * selected).sum(0), torch.ones(2, dtype=axis.dtype)
    )
    flux_difference = (changed - base) * selected
    moment = (flux_difference[..., None] * (grid[:, None] - sources)).sum(0)
    torch.testing.assert_close(moment, torch.zeros_like(moment), atol=1e-12, rtol=0)
    assert torch.equal(changed[~selected], base[~selected])


def test_native_pixels_have_one_training_owner():
    axis = torch.arange(5, dtype=torch.float64)
    xy = torch.cartesian_prod(axis, axis).reshape(5, 5, 2)
    data = torch.ones((5, 5), dtype=axis.dtype)
    mask = torch.ones((5, 5), dtype=torch.bool)
    mask[-1, -1] = False
    used = torch.zeros(2048**2, dtype=torch.bool)
    stamp = NativePixelStamp(data, data, xy, mask)
    a = _own_training_pixels(stamp, used)
    b = _own_training_pixels(NativePixelStamp(data, data, xy + 2), used)
    assert int(a.valid_mask.sum()) == 24
    assert int(b.valid_mask.sum()) == 17


def test_active_flux_correction_budget_uses_quadratic_geometry():
    # The unconstrained (1, 1) would have been scaled to (0.25, 0.25).
    # At (0.5, 0) the active gradient is -50 and no inactive gradient
    # can overcome its magnitude, giving the analytic constrained optimum.
    gram = np.diag([100.0, 1.0])
    target = np.array([100.0, 1.0])
    answer = _bounded_weights(gram, target, np.zeros(2))
    np.testing.assert_allclose(answer, [0.5, 0.0], atol=1e-8)


def test_learning_recovers_a_shared_perturbation_and_reuses_frozen_scene_for_scoring():
    rng = np.random.default_rng(271)
    grid = np.array([(x, y) for x in range(-9, 10) for y in range(-9, 10)])
    true_weight = np.array([0.10, -0.14])
    groups = []
    for i in range(3):
        visits = []
        for j in range(3):
            raw = rng.uniform(0, 0.1, (len(grid), 2))
            eps = rng.uniform(-0.5, 0.5, (*raw.shape, 2))
            flux = np.array([4.0 + i, 5.0 - i])
            model = raw * (1 + eps @ true_weight)
            visits.append(
                Design(
                    raw,
                    eps,
                    None,
                    model @ flux + 1.1 + j,
                    np.full(len(grid), 1e-7),
                    grid,
                    np.zeros(2),
                )
            )
        groups.append(visits)
    coeff, trace = learn([g[:2] for g in groups], 2, rounds=12)
    assert all(b < a for a, b in zip(trace, trace[1:]))
    np.testing.assert_allclose(coeff, true_weight, atol=1e-5, rtol=0)
    planted_flux, _ = fit_flux(groups[0][:2], coeff)
    np.testing.assert_allclose(planted_flux, [4.0, 5.0], atol=1e-5)
    assert _evaluate(groups, (2,), coeff)["2"]["pooled"]["whitened_rms"] < 1e-3
