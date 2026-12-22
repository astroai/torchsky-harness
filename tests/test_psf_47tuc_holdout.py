"""Verify the frozen sample split and independent masked-crowding controls."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from scipy.optimize import minimize
from scipy.special import ndtr
from torchsky.catalogs import CrowdedFieldExposure, profile_crowded_field
from torchsky.map.operators.epsf import GaussianPixelResponse, NativePixelStamp

from benchmarks import bench_psf_47tuc_holdout as holdout

SUPPORT = {"wing_minimum_core_fraction": 0.5, "saturation_bit": 2}


def test_half_masked_control_labels_saturation_without_restoring_pixels():
    weight = np.ones((4, 15, 15))
    dq = np.zeros_like(weight, dtype=np.uint32)
    weight[1:, 7, 7] = 0
    dq[1, 7, 7] = 4
    dq[2, 7, 7] = 2 | 1
    dq[3, 7, 7] = 2
    weight[3, 4:11, 4:11] = 0
    strict, strict_wings = holdout.supports(weight, dq, SUPPORT)
    masked, masked_wings = holdout.supports(
        weight, dq, {**SUPPORT, "core_policy": "half_masked"}
    )
    np.testing.assert_array_equal(strict, [True, False, False, False])
    np.testing.assert_array_equal(strict_wings, [False, False, True, False])
    np.testing.assert_array_equal(masked, [True, True, False, False])
    np.testing.assert_array_equal(masked_wings, [False, False, True, False])
    assert weight[2, 7, 7] == 0


def test_heldout_pixels_and_masks_cannot_change_training(monkeypatch):
    class IdentityWCS:
        def all_pix2world(self, xy, origin):
            return xy

        def all_world2pix(self, xy, origin):
            return xy

    side = 128
    x, y = np.meshgrid(np.arange(16, side, 32), np.arange(16, side, 32))
    peaks = np.column_stack([x.ravel(), y.ravel()])
    monkeypatch.setattr(holdout.wir.w, "SIDE", side)
    monkeypatch.setattr(
        holdout.wir, "detect", lambda *_: (peaks, np.full(len(peaks), 30.0))
    )
    config = {
        **SUPPORT,
        "seed": 4,
        "tile": 32,
        "threshold": 6,
        "template_threshold": 15,
        "template_cap": 4,
        "min_templates": 2,
        "correction_budget": 3,
        "nearby_reference_peak_pixels": 5,
    }
    image = np.zeros((side, side))
    frame = holdout.Frame(
        image, np.ones_like(image), np.zeros_like(image, dtype=np.uint32), IdentityWCS()
    )
    base, cal, held, original = holdout.select([frame, frame, frame], config)
    weight = frame.weight.copy()
    weight[16, 48] = 0
    target = replace(frame, image=np.ones_like(image), weight=weight)
    next_base, next_cal, next_held, changed = holdout.select(
        [frame, frame, target], config
    )
    for before, after in ((base, next_base), (cal, next_cal)):
        for key in before:
            np.testing.assert_array_equal(before[key], after[key])
    assert original["templates"] == changed["templates"]
    assert original["correction"] == changed["correction"]
    assert len(next_held["xy"]) == len(held["xy"]) - 1


def test_one_common_star_does_not_report_zero_repeatability():
    class IdentityWCS:
        def all_pix2world(self, xy, origin):
            return xy

        def all_world2pix(self, xy, origin):
            return xy

    batch = {"xy": np.zeros((1, 2, 2)), "chip": np.ones(1, dtype=int)}
    values = np.ones((1, 2, 4))
    statuses = np.zeros((1, 2), dtype=int)
    measured = {"iterative/integrated/base": (values, statuses)}
    group = holdout.stratum(
        batch, measured, [IdentityWCS()] * 2, np.ones(1, dtype=bool)
    )
    metric = group["arms"]["iterative/integrated/base"]["common"]
    assert metric["stars"] == 1 and "mmag" not in metric and "pixels" not in metric


@pytest.mark.parametrize("separation", [1.45, 7.7])
def test_joint_neighbour_and_residual_sky_recover_saturation_masked_injection(
    separation,
):
    grid = holdout.wir.GRID
    positions = grid.new_tensor([[0.07, -0.11], [0.07 + separation, 0.17]])
    flux = grid.new_tensor([1550.0, 420.0])
    sky_offsets = grid.new_tensor([32.0, 34.0, 29.0])
    sky_slopes = grid.new_tensor([[0.5, -0.8], [-0.8, 0.25], [0.38, 0.63]])
    dithers = grid.new_tensor([[0.13, 0.27], [-0.43, 0.11], [0.37, -0.27]])
    widths = grid.new_tensor([[0.71, 0.82], [0.79, 0.71], [0.76, 0.86]])
    exposures = []
    for index, (shift, width) in enumerate(zip(dithers, widths, strict=True)):
        # Independent native integral for an asymmetric, centroid-neutral wing.
        offsets = grid.new_tensor([[0.0, 0.0], [0.52, -0.27], [-0.26, 0.135]])
        mixture = grid.new_tensor([0.82, 0.06, 0.12])
        sigmas = grid.new_tensor([1.0, 1.8, 2.2])[:, None] * width
        delta = -np.abs(
            (
                grid[None, None]
                - (positions + shift)[:, None, None, None]
                - offsets[None, :, None, None]
            ).numpy()
        )
        scale = sigmas.numpy()[None, :, None, None]
        psf = (ndtr((delta + 0.5) / scale) - ndtr((delta - 0.5) / scale)).prod(-1)
        signal = torch.from_numpy(
            np.einsum("s,c,schw->hw", flux.numpy(), mixture.numpy(), psf)
        )
        valid = signal < 175
        image = torch.where(
            valid, signal + sky_offsets[index] + grid @ sky_slopes[index], float("nan")
        )
        assert not bool(valid.all())

        components = tuple(
            (f, offset, GaussianPixelResponse(sigma))
            for f, offset, sigma in zip(mixture, offsets, sigmas, strict=True)
        )

        def response(xy, components=components):
            return sum(
                f * component(xy - offset) for f, offset, component in components
            )

        background = grid.new_zeros((*grid.shape[:2], 2 * len(dithers)))
        background[..., 2 * index : 2 * index + 2] = grid
        stamp = NativePixelStamp(image, torch.ones_like(image), grid, valid)
        exposures.append(
            CrowdedFieldExposure(
                stamp,
                response,
                lambda xy, shift=shift: xy + shift,
                background_templates=background,
            )
        )

    # Refine using the production profile primitive. The bad-core values and
    # the manually integrated source truth never enter the fitted columns.
    initial = positions + positions.new_tensor([[0.17, -0.10], [-0.11, 0.07]])

    def objective(x):
        xy = torch.from_numpy(x).reshape(-1, 2).requires_grad_()
        loss = profile_crowded_field(exposures, xy).chi2
        (gradient,) = torch.autograd.grad(loss, xy)
        return loss.item(), gradient.detach().numpy().ravel()

    optimum = minimize(objective, initial.numpy().ravel(), jac=True, method="BFGS")
    joint = profile_crowded_field(exposures, torch.from_numpy(optimum.x).reshape(-1, 2))
    isolated = profile_crowded_field(exposures, positions[:1])
    primary_only = (isolated.flux[0] / flux[0] - 1).item()
    print(
        "separation, primary-only relative bias, joint relative bias",
        separation,
        primary_only,
        (joint.flux / flux - 1).tolist(),
    )
    torch.testing.assert_close(joint.positions_xy, positions, atol=3e-6, rtol=0)
    torch.testing.assert_close(joint.flux, flux, atol=8e-4, rtol=0)
    torch.testing.assert_close(joint.background, sky_offsets, atol=2e-6, rtol=0)
    torch.testing.assert_close(
        joint.background_coefficients, sky_slopes.flatten(), atol=2e-6, rtol=0
    )
    assert joint.chi2 < 1e-6
    assert isolated.chi2 > 100
