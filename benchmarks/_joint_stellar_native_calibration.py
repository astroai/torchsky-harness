"""Profiled native stellar likelihood for a jointly fitted exposure operator."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import Tensor, nn
from torchsky.map.operators.epsf import SplinePixelResponse

from benchmarks import _shared_sky_native_operator as native
from benchmarks import bench_psf_47tuc_holdout as tuc
from benchmarks import bench_psf_renderer_cross as crossed
from benchmarks import bench_shared_sky_47tuc as pilot
from benchmarks.bench_shared_sky_representations import tensor


@dataclass(frozen=True)
class JointSettings:
    steps: int = 110
    robust_scale: float = 0.20
    psf_penalty: float = 0.025
    geometry_penalty: float = 0.001
    source_radius: float = 0.35
    geometry_step: float = 0.5
    log_flux_step: float = 0.50
    log_gain_step: float = 0.15
    wcs_step: float = 0.1


@dataclass(frozen=True)
class StampSet:
    ids: Tensor
    nominal: Tensor
    jacobian: Tensor
    centers: Tensor
    weighted_data: Tensor
    root: Tensor
    weighted_plane_q: Tensor


def make_stamps(operator, stamps, ids, reference, settings):
    y, root, _ = crossed.prior.rows(
        pilot.star_batch(operator.frame, stamps), slice(None)
    )
    design = crossed.cross.PLANE.expand(len(y), -1, -1) * root[..., None]
    q, r = torch.linalg.qr(design, mode="reduced")
    if not bool((r.diagonal(dim1=1, dim2=2).abs().amin(1) > 1e-9).all()):
        raise ValueError("rank-deficient weighted stellar background plane")

    def wcs(xy):
        return pilot.project(operator.reference.wcs, operator.frame.wcs, xy)

    nominal = wcs(reference)
    h = settings.wcs_step
    jac = np.stack(
        [
            (wcs(reference + step) - wcs(reference - step)) / (2 * h)
            for step in np.eye(2) * h
        ],
        axis=-1,
    )
    offsets = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]]) * settings.source_radius
    linear_error = max(
        float(np.abs(wcs(reference + d) - nominal - jac @ d).max()) for d in offsets
    )
    if linear_error > 1e-4:
        raise ValueError(f"local WCS linearization error {linear_error:g} pixels")
    result = StampSet(
        torch.as_tensor(ids, dtype=torch.long),
        tensor(nominal),
        tensor(jac),
        tensor(np.rint(stamps)),
        y * root,
        root,
        q,
    )
    return result, linear_error


def stamp_fractions(mass, oversampling, phases, axis):
    """Analytic unit-pixel integral of a centered separable triangular spline."""
    ny, nx = mass.shape
    axes = [
        torch.arange(n, dtype=mass.dtype, device=mass.device) - (n - 1) / 2
        for n in (nx, ny)
    ]
    knots = [
        k - (m @ k) / mass.sum()
        for k, m in zip(axes, (mass.sum(0), mass.sum(1)), strict=True)
    ]
    intervals = []
    for phase, knot in zip(phases.T, knots, strict=True):
        center = oversampling * (axis[None, :, None] - phase[:, None, None]) - knot
        intervals.append(
            native._tent_cdf(center + oversampling / 2)
            - native._tent_cdf(center - oversampling / 2)
        )
    gx, gy = intervals
    return ((gy @ mass) @ gx.transpose(1, 2)).flatten(1)


def profiled_residual(prediction, stamps):
    residual = prediction * stamps.root - stamps.weighted_data
    q = stamps.weighted_plane_q
    column = residual[..., None]
    return (column - q @ (q.transpose(1, 2) @ column)).squeeze(-1)


class JointCalibration(nn.Module):
    """One likelihood for PSF, relative geometry/gain, and shared reference stars."""

    def __init__(self, operators, reference_flux, affine, settings):
        super().__init__()
        n = len(operators)
        self.initial = operators
        self.settings = settings
        self.affine = affine
        self.masses = torch.stack([op.psf.mass_yx for op in operators])
        # A finite floor makes initially zero target knots learnable.
        positive = self.masses[1:].clamp_min(1e-12)
        self.target_masses = positive / positive.sum((1, 2), keepdim=True)
        self.log_mass = nn.Parameter(torch.zeros_like(self.target_masses))
        self.registration = nn.Parameter(
            tensor(np.zeros((n - 1, 2, 3 if affine else 1)))
        )
        self.log_gain = nn.Parameter(tensor(np.zeros(n - 1)))
        self.source_delta = nn.Parameter(tensor(np.zeros((len(reference_flux), 2))))
        self.source_log_flux = nn.Parameter(tensor(np.zeros(len(reference_flux))))
        self.source_flux = tensor(reference_flux)
        self.base_shift = tensor(np.stack([op.shift for op in operators]))
        self.base_linear = tensor(np.stack([op.linear for op in operators]))
        self.base_gain = tensor([op.throughput for op in operators])
        self.axis = tuc.wir.GRID[0, :, 0]
        self.oversampling = operators[0].psf.oversampling

    def components(self):
        settings = self.settings
        mass_logits = self.target_masses.log() + 4 * self.log_mass
        masses = torch.cat(
            (self.masses[:1], mass_logits.flatten(1).softmax(1).reshape_as(mass_logits))
        )
        geometry = settings.geometry_step * self.registration.tanh()
        shifts = torch.cat(
            (self.base_shift[:1], self.base_shift[1:] + geometry[:, :, 0])
        )
        linear = self.base_linear
        if self.affine:
            linear = torch.cat(
                (linear[:1], linear[1:] + geometry[:, :, 1:] / native.ORIGIN)
            )
        gains = torch.cat(
            (
                self.base_gain[:1],
                self.base_gain[1:]
                * (settings.log_gain_step * self.log_gain.tanh()).exp(),
            )
        )
        return masses, shifts, linear, gains, geometry

    def objective(self, stamps):
        masses, shifts, linear, gains, geometry = self.components()
        settings = self.settings
        source_delta = settings.source_radius * self.source_delta.tanh()
        flux = (
            self.source_flux
            * (settings.log_flux_step * self.source_log_flux.tanh()).exp()
        )
        loss = []
        for i, batch in enumerate(stamps):
            nominal = batch.nominal + (
                batch.jacobian @ source_delta[batch.ids, :, None]
            ).squeeze(-1)
            pos = nominal + shifts[i] + (nominal - native.ORIGIN) @ linear[i].T
            shape = stamp_fractions(
                masses[i], self.oversampling, pos - batch.centers, self.axis
            )
            prediction = (gains[i] * flux[batch.ids])[:, None] * shape
            energy = profiled_residual(prediction, batch).square().sum(1)
            scale2 = settings.robust_scale**2
            loss.append(2 * scale2 * (torch.sqrt(1 + energy / scale2) - 1))
        psf_distance = (
            (masses[1:].sqrt() - self.target_masses.sqrt()).square().sum((1, 2)).mean()
        )
        penalty = (
            settings.psf_penalty * psf_distance
            + settings.geometry_penalty * geometry.square().mean()
        )
        return torch.cat(loss).mean(), penalty

    def calibrated(self):
        with torch.no_grad():
            masses, shifts, linear, gains, _ = self.components()
            return [
                replace(
                    op,
                    psf=SplinePixelResponse(
                        masses[i], self.oversampling, center_on_mass=True
                    ),
                    shift=shifts[i].numpy(),
                    linear=linear[i].numpy(),
                    throughput=float(gains[i]),
                )
                for i, op in enumerate(self.initial)
            ]


def fit_joint(operators, stamps, flux, affine, settings):
    model = JointCalibration(operators, flux, affine, settings)
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        max_iter=settings.steps,
        history_size=20,
        line_search_fn="strong_wolfe",
        tolerance_grad=3e-8,
        tolerance_change=5e-11,
    )
    calls = 0

    def closure():
        nonlocal calls
        optimizer.zero_grad()
        data, penalty = model.objective(stamps)
        loss = data + penalty
        if not bool(torch.isfinite(loss)):
            raise ValueError("nonfinite joint operator objective")
        loss.backward()
        calls += 1
        return loss

    def state():
        with torch.no_grad():
            data, penalty = model.objective(stamps)
        return {
            "data": float(data),
            "penalty": float(penalty),
            "total": float(data + penalty),
        }

    initial = state()
    optimizer.step(closure)
    final = state()
    if final["total"] > initial["total"] + 1e-10:
        raise ValueError("joint operator optimization increased its objective")
    return model.calibrated(), {"initial": initial, "final": final, "calls": calls}
