"""Check the coupled stellar likelihood against known operators and gradients."""

from dataclasses import replace

import numpy as np
import torch
from torchsky.map.operators.epsf import SplinePixelResponse

from benchmarks import _joint_stellar_native_calibration as joint
from benchmarks import _shared_sky_native_operator as native
from benchmarks import bench_psf_47tuc_holdout as tuc
from benchmarks import bench_psf_renderer_cross as crossed
from benchmarks.bench_shared_sky_representations import tensor


def test_factored_stamp_response_matches_core_and_both_gradients():
    masses = tensor(
        [[0.01, 0.04, 0.05], [0.11, 0.40, 0.25], [0.01, 0.03, 0.10]]
    ).requires_grad_()
    phases = tensor([[0.13, 0.38], [-0.32, 0.4]]).requires_grad_()
    axis = tuc.wir.GRID[0, :, 0]
    factored = joint.stamp_fractions(masses, 2, phases, axis)
    direct = SplinePixelResponse(masses, 2, True)(
        tuc.wir.GRID[None] - phases[:, None, None, :]
    ).flatten(1)
    torch.testing.assert_close(factored, direct, rtol=0, atol=2e-16)
    weight = torch.sin(torch.arange(direct.numel(), dtype=direct.dtype)).reshape_as(
        direct
    )
    fast = torch.autograd.grad((factored * weight).sum(), (masses, phases))
    oracle = torch.autograd.grad((direct * weight).sum(), (masses, phases))
    for actual, expected in zip(fast, oracle, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=2e-15)
    torch.testing.assert_close(factored.sum(1), masses.sum().expand(2))


def test_joint_fit_recovers_shape_and_geometry_with_one_reference():
    rng = np.random.default_rng(623)
    n = 24
    geometry = tensor(rng.uniform(110, 1900, (n, 2)))
    flux = tensor(rng.uniform(9, 15, n))
    axis = tensor([-1.5, -1, -0.5, 0, 0.5, 1, 1.5])

    def psf(xwidth, ywidth):
        mass = (
            -0.5
            * ((axis / xwidth).square()[None, :] + (axis / ywidth).square()[:, None])
        ).exp()
        return SplinePixelResponse(mass / mass.sum(), 2, True)

    reference = native.NativeExposure(
        None, None, psf(0.62, 0.58), np.zeros(2), np.zeros((2, 2)), 1.0, 0.0
    )
    target = replace(
        reference, psf=psf(0.81, 0.54), shift=np.array([0.17, -0.22]), throughput=1.07
    )
    shifted = geometry + tensor([18.31, -32.61])
    ids = torch.arange(n)
    groups = []
    plane = crossed.cross.PLANE.expand(n, -1, -1)
    root = 0.08 * tensor(rng.uniform(0.8, 1.2, (n, plane.shape[1])))
    weighted_q, _ = torch.linalg.qr(plane * root[..., None], mode="reduced")
    background = (plane @ tensor(rng.normal(0, 0.2, (n, 3, 1)))).squeeze(-1)
    for op, nominal in zip((reference, target), (geometry, shifted), strict=True):
        centers = nominal.round()
        phase = nominal + tensor(op.shift) - centers
        frac = op.psf(tuc.wir.GRID[None] - phase[:, None, None, :]).flatten(1)
        y = (op.throughput * flux[:, None] * frac + background) * root
        group = joint.StampSet(
            ids,
            nominal,
            torch.eye(2, dtype=flux.dtype).expand(n, -1, -1),
            centers,
            y,
            root,
            weighted_q,
        )
        groups.append(group)
        residual = joint.profiled_residual(op.throughput * flux[:, None] * frac, group)
        assert float(residual.norm()) < 1e-12

    start = replace(target, psf=reference.psf, shift=np.zeros(2), throughput=1.0)
    settings = joint.JointSettings(steps=160, psf_penalty=1e-5, geometry_penalty=1e-6)
    fitted, info = joint.fit_joint([reference, start], groups, flux, False, settings)
    assert info["final"]["data"] < info["initial"]["data"] / 50
    np.testing.assert_allclose(fitted[0].shift, 0)
    np.testing.assert_allclose(fitted[1].shift, target.shift, atol=0.02)
    np.testing.assert_allclose(fitted[1].throughput, target.throughput, atol=0.02)
    width = axis.square() @ fitted[1].psf.mass_yx.sum(0)
    oracle = axis.square() @ target.psf.mass_yx.sum(0)
    assert abs(float(width - oracle)) < 0.07
