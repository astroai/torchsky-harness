from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
import torch

from benchmarks import _psf_visit_injections as injections
from benchmarks.bench_psf_m92_wings import LibraryResponse
from benchmarks.bench_psf_native_transfer import _design, _optical_columns, fit_flux
from torchsky.map.operators.epsf import NativePixelStamp


def test_held_patches_cover_every_separation_and_contrast():
    pairs = [injections._pair_parameters(i) for i in range(24)]
    strata = Counter((separation, contrast) for separation, contrast, _ in pairs)
    assert len(strata) == 9
    assert sorted(strata.values()) == [2, 2, 2, 3, 3, 3, 3, 3, 3]
    assert Counter(flux for _, _, flux in pairs) == {20.0: 8, 35.0: 8, 60.0: 8}


@pytest.mark.parametrize("axis", [0, 1])
def test_two_state_jitter_preserves_flux_and_centroid_without_wraparound(axis):
    model = np.zeros((4, 6))
    model[0, 0] = 0.4
    model[2, 4] = 0.6
    shifted, sampling = injections.jittered_reference((model, 4), axis)
    expected = np.zeros((6, 8))
    for position in ((0, 0), (2, 4)):
        center = np.array(position) + 1
        offset = np.eye(2, dtype=int)[axis]
        expected[tuple(center - offset)] += model[position] / 2
        expected[tuple(center + offset)] += model[position] / 2
    np.testing.assert_array_equal(shifted, expected)
    assert sampling == 4
    assert shifted.sum() == pytest.approx(model.sum())
    np.testing.assert_allclose(
        np.einsum("ij,kij->k", shifted, np.indices(shifted.shape) - 1),
        np.einsum("ij,kij->k", model, np.indices(model.shape)),
    )


def test_known_aperture_pair_is_recovered_on_matched_pixel_masks(monkeypatch):
    axis = torch.arange(-16, 17, dtype=torch.float64)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    origin = axis.new_tensor([112, 786])
    pixels = torch.stack((xx, yy), dim=-1) + origin
    scene = axis.new_tensor([[-3.56, -4.06], [4.2, 2.1]])
    rotation = axis.new_tensor([[0, -1], [1, 0]])

    def transform(local):
        return local @ rotation + origin

    # Use a positive, broad optical fixture with measurable wings through
    # the largest core cut. Give the test fitter the same response so its
    # stock nonnegative solve has an exact answer for this fixture.
    over = (np.arange(144) - 71.5) / 4
    r2 = over[:, None] ** 2 + over**2
    optics = (np.exp(-r2 / 12) + 0.6 * np.exp(-r2 / 4), 4)
    column = torch.arange(-24, 25, dtype=axis.dtype)
    nominal = (-((column[:, None].square() + column.square()) / 12)).exp()
    response = LibraryResponse(nominal.expand(5, 5, 7, 7, 49, 49))
    nuisance = _optical_columns(
        *optics, pixels.reshape(-1, 2).numpy(), transform(scene).numpy()
    )
    data = 1.2 + torch.from_numpy((nuisance @ [7.0, 19.0]).reshape(33, 33))
    variance = 0.01 + 0.0001 * (xx.square() + yy.square())
    valid = torch.ones_like(data, dtype=torch.bool)
    valid[3, 5] = False
    data[3, 5] = float("nan")
    stamp = NativePixelStamp(data, variance, pixels, valid)

    def exact_design(stamp, transform, locations, library):
        design = _design(stamp, transform, locations, library, optics)
        return replace(design, baseline=design.optics, optics=None)

    calls = []

    def trace_fit(designs, coeff):
        calls.append(designs[0])
        return fit_flux(designs, coeff)

    monkeypatch.setattr(injections, "_design", exact_design)
    monkeypatch.setattr(injections, "fit_flux", trace_fit)
    result = injections.score_injections(
        stamp,
        transform,
        scene,
        response,
        optics,
        {"fixed": np.empty(0)},
        0,
        injection_index=0,
    )

    assert result["protocol"]["primary_core_mask_radii_pixel"] == [0, 1.5, 2.5, 3.5]
    assert result["protocol"]["pair_native_separation_pixel"] == pytest.approx(1.2)
    assert len(calls) == 8
    assert len(result["rows"]) == 16
    native_xy = pixels.numpy()
    for mask_index, radius in enumerate(injections.MASK_RADII):
        block = result["rows"][4 * mask_index : 4 * (mask_index + 1)]
        assert [r["source_role"] for r in block] == [
            "primary",
            "companion",
            "unchanged_scene",
            "unchanged_scene",
        ]
        assert [r["was_injected"] for r in block] == [True, True, False, False]
        assert block[0]["local_xy"] == pytest.approx([-3.56, -2.81])
        assert all(row["primary_core_mask_radius_pixel"] == radius for row in block)
        np.testing.assert_allclose(
            [row["control_flux_ujy"] for row in block], [0, 0, 7, 19], atol=1e-9
        )
        np.testing.assert_allclose(
            [row["expected_delta_flux_ujy"] for row in block], [20, 1.6, 0, 0]
        )
        np.testing.assert_allclose(
            [row["paired_flux_error_ujy"] for row in block], 0, atol=1e-9
        )

        control, treated = calls[2 * mask_index : 2 * (mask_index + 1)]
        distance2 = np.square(native_xy - block[0]["native_xy_zero_based"]).sum(-1)
        keep = valid.numpy() & (distance2 > radius**2)
        np.testing.assert_array_equal(control.xy, native_xy[keep])
        np.testing.assert_array_equal(control.target, data.numpy()[keep])
        np.testing.assert_array_equal(control.pixel_var, variance.numpy()[keep])
        assert control.xy is treated.xy
        assert control.pixel_var is treated.pixel_var
        assert control.baseline is treated.baseline
        assert block[0]["retained_pixels"] == int(keep.sum())

    # The integrated added signal is one fixed stamp; larger masks merely
    # select a subset of the same treatment used in the unmasked comparison.
    full_delta = calls[1].target - calls[0].target
    for control, treated in zip(calls[2::2], calls[3::2], strict=True):
        kept = np.square(calls[0].xy[:, None] - control.xy).sum(-1).min(1) == 0
        np.testing.assert_array_equal(treated.target - control.target, full_delta[kept])
