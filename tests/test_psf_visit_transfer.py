import numpy as np
import pytest
import torch

from benchmarks import bench_psf_visit_transfer as visit
from benchmarks.bench_psf_native_transfer import Design, learn
from benchmarks.bench_psf_visit_transfer import (
    alignment_patch,
    calibrate_alignment,
    calibrated,
    split_indices,
    summarize_injections,
)
from torchsky.map.operators.epsf import GaussianPixelResponse, NativePixelStamp


def test_guide_pixel_alignment_recovers_shared_shift_and_gain():
    axis = torch.arange(-8, 9, dtype=torch.float64)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    xy = torch.stack((xx, yy), -1)
    shift = xy.new_tensor([0.28, -0.42])
    gaussian = GaussianPixelResponse(xy.new_tensor(0.81))

    class Response:
        def pixel_fractions(self, pixels, sources):
            return gaussian(pixels - sources)

    rows = []
    for source, scale, sky in (([2.5, -1.6], 15.0, 1.7), ([-1.4, 1.9], 11.0, 2.2)):
        locations = xy.new_tensor([source])
        data = 1.13 * scale * gaussian(xy - locations[0] - shift) + sky
        stamp = NativePixelStamp(data, torch.full_like(data, 0.01**2), xy)
        rows.append(alignment_patch(stamp, lambda x: x, locations, np.array([scale])))
    fit = calibrate_alignment(rows, Response())
    np.testing.assert_allclose(fit["shift_xy_px"], shift.numpy(), atol=1e-5)
    assert abs(fit["gain"] - 1.13) < 1e-6
    assert fit["chi2"] < 1e-5
    scaled, transform = calibrated(stamp, lambda x: x, fit)
    torch.testing.assert_close(
        transform(locations), locations + shift, atol=1e-5, rtol=0
    )
    torch.testing.assert_close(
        scaled.variance, stamp.variance / 1.13**2, rtol=1e-6, atol=0
    )


def test_guide_split_and_empty_data_keep_feasible_prior():
    guide, evaluation = split_indices(36)
    assert (len(guide), len(evaluation)) == (12, 24)
    assert not set(guide) & set(evaluation)
    assert set(guide + evaluation) == set(range(36))
    weights, trace = learn([], 2, prior=[0.14, -0.25])
    np.testing.assert_array_equal(weights, [0.14, -0.25])
    assert trace == [0.0]


def test_injection_summary_uses_the_control_at_the_same_mask_and_patch():
    def row(model, index, error):
        return {
            "model": model,
            "patch_index": index,
            "was_injected": True,
            "source_role": "companion",
            "primary_core_mask_radius_pixel": 3.5,
            "paired_fractional_error": error,
        }

    data = [
        row("library", 2, -0.3),
        row("library", 5, 0.1),
        row("transfer", 2, 0.05),
        row("transfer", 5, -0.2),
    ]
    _, transfer = summarize_injections([{"rows": data}])
    assert transfer["median_absolute_fractional_error"] == pytest.approx(0.125)
    assert transfer["median_paired_absolute_error_change"] == pytest.approx(-0.075)
    assert transfer["patches_improved_over_library"] == 1
    with pytest.raises(ValueError, match="identical patch membership"):
        summarize_injections([{"rows": data[:-1]}])


def test_guide_selector_guards_raw_error_and_typical_patch():
    def patches(chi2, raw):
        return {
            i: {"chi2": value, "ss_ujy2": square, "pixels": 10}
            for i, (value, square) in enumerate(zip(chi2, raw, strict=True))
        }

    baseline = patches([100, 10, 10], [5, 5, 5])
    choice, details = visit._select_guide_candidate(
        {
            "library": baseline,
            "bright_patch_only": patches([1, 11, 11], [4, 4, 4]),
            "raw_regression": patches([1, 2, 2], [6, 6, 6]),
            "mild": patches([90, 9, 9], [4, 4, 4]),
        }
    )
    assert choice == "mild"
    assert not details["bright_patch_only"]["eligible"]
    assert not details["raw_regression"]["eligible"]
    assert (
        visit._select_guide_candidate({"library": baseline, "tie": baseline})[0]
        == "library"
    )


def test_companion_selection_guards_every_mask_and_truth():
    def case(jitter):
        return [
            {
                "rows": [
                    {
                        "model": model,
                        "patch_index": patch,
                        "primary_core_mask_radius_pixel": mask,
                        "source_role": "companion",
                        "was_injected": True,
                        "paired_fractional_error": error,
                    }
                    for mask in (0, 3.5)
                    for patch in range(3)
                    for model, error in (
                        ("library", 0.3),
                        ("balanced", 0.25),
                        ("one_bad_stratum", 0.31 if jitter and mask == 3.5 else 0.1),
                    )
                ]
            }
        ]

    result = visit._select_companion_candidate(
        {"nominal": case(False), "jitter": case(True)}
    )
    assert result["selected"] == "balanced"
    assert not result["candidates"]["one_bad_stratum"]["eligible"]
    assert len(result["candidates"]["balanced"]["strata"]) == 4


def test_guide_folds_exclude_validation_from_shape_and_registration(monkeypatch):
    guides = [0, 3, 6, 9, 12, 15]
    inputs = {i: (i,) for i in guides}
    validations = []

    monkeypatch.setattr(visit, "calibrate_alignment", lambda rows, library: rows)

    def design(held, scenes, library, alignment, patch, *, score_only=False):
        assert (patch not in alignment) == score_only
        if score_only:
            validations.append(patch)
        return patch

    def fit(train, width, **kwargs):
        assert all(group[0] == group[1] for group in train)
        assert len(train) == 4
        return np.zeros(width), []

    monkeypatch.setattr(visit, "_guide_design", design)
    monkeypatch.setattr(visit, "learn", fit)
    monkeypatch.setattr(visit, "fit_flux", lambda designs, weights: (designs[0], 0.0))

    def score(design, weights, flux):
        assert design == flux
        return {"pixels": 1, "ss_ujy2": 0.0, "chi2": 0.0}

    monkeypatch.setattr(visit, "_held_score", score)
    result = visit._cross_validate_guides(
        guides, None, inputs, None, None, np.zeros(30), {i: i for i in guides}
    )
    assert sorted(validations) == guides
    assert result["selected"] == "library"
    assert len(result["candidates"]) == 13


def test_fitted_guide_prediction_accepts_a_reproducible_shape_change(monkeypatch):
    xx, yy = np.meshgrid(np.arange(-9, 10), np.arange(-9, 10))
    xy = np.stack((xx.ravel(), yy.ravel()), axis=1)
    radius2 = np.square(xy).sum(axis=1)
    nominal = np.exp(-radius2 / 8)
    nominal /= nominal.sum()
    core = np.exp(-radius2 / 2)
    pattern = core - nominal @ core
    modes = np.zeros((len(xy), 1, 30))
    modes[:, 0, 0] = pattern
    guides = list(range(6))
    observed = {}
    for i in guides:
        # A known core-to-halo change preserves flux and is present across
        # guide patches with differing brightness and additive backgrounds.
        signal = (20 + 5 * i) * nominal * (1 + 0.2 * pattern)
        observed[i] = Design(
            nominal[:, None],
            modes,
            None,
            signal + i,
            np.full(len(xy), 1e-6),
            xy,
            np.zeros(2),
        )
    monkeypatch.setattr(visit, "calibrate_alignment", lambda rows, library: rows)
    monkeypatch.setattr(
        visit, "_guide_design", lambda held, scenes, library, fit, i, **kw: observed[i]
    )
    result = visit._cross_validate_guides(
        guides,
        None,
        {i: [stamp] * 2 for i, stamp in observed.items()},
        None,
        None,
        np.zeros(30),
        {i: i for i in guides},
    )
    selected = result["candidates"][result["selected"]]
    assert result["selected"].endswith("_1")
    assert (
        selected["whitened_rms"]
        < 0.01 * result["candidates"]["library"]["whitened_rms"]
    )
