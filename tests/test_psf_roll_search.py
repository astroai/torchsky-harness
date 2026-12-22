import numpy as np
import pytest
from scipy.special import ndtr

import benchmarks._psf_roll_search as roll_search
from benchmarks._psf_blind_search import build_bank, search_path
from benchmarks._psf_roll_search import candidate_path, ranked_path, select_scene

SHAPE = (11, 15)
DITHERS = np.array([[0, 0], [0.59, 0.19], [-0.28, 0.61], [0.13, -0.61]])
SIGMA = np.array([0.8, 1.04])
LOBE_X = 1.25
LOBE_FRACTION = 0.4
SKY = 32.0
NOISE = 5.0


def _integral(offsets, sigma):
    return (ndtr((offsets + 0.5) / sigma) - ndtr((offsets - 0.5) / sigma)).prod(axis=-1)


def _profile(offsets):
    return (1 - LOBE_FRACTION) * _integral(offsets, SIGMA) + LOBE_FRACTION * _integral(
        offsets - [LOBE_X, 0], SIGMA
    )


def _profile_at_quarter_turn(offsets):
    return _profile(np.stack((offsets[..., 1], -offsets[..., 0]), axis=-1))


def _native(stars, dither, *, quarter_turn=False):
    """Integrate each component on the detector axes at its known image position."""
    image = np.full(SHAPE, SKY)
    widths = SIGMA[::-1] if quarter_turn else SIGMA
    lobe = [0, LOBE_X] if quarter_turn else [LOBE_X, 0]
    for x, y, flux in stars:
        for weight, offset in ((1 - LOBE_FRACTION, [0, 0]), (LOBE_FRACTION, lobe)):
            center = np.array([x, y]) + dither + offset
            x_edge = ndtr((np.arange(SHAPE[1] + 1) - 0.5 - center[0]) / widths[0])
            y_edge = ndtr((np.arange(SHAPE[0] + 1) - 0.5 - center[1]) / widths[1])
            image += flux * weight * np.outer(np.diff(y_edge), np.diff(x_edge))
    return image


def test_no_roll_ranking_matches_frozen_search_bit_for_bit():
    stars = [(1.2, 8.7, 1320), (9.5, 5.2, 590), (11.9, 4.3, 176)]
    pixels = np.array([_native(stars, offset) for offset in DITHERS])
    pixels += np.random.default_rng(315).normal(0, NOISE, pixels.shape)
    bank = build_bank(_profile, DITHERS[:3], SHAPE)
    baseline = search_path(pixels, DITHERS, _profile, bank, NOISE)
    candidates = candidate_path(pixels[:3], DITHERS[:3], _profile, bank, NOISE)
    reference = ranked_path(candidates, pixels[3], DITHERS[3], _profile, SHAPE, NOISE)
    assert len(candidates) > 1
    assert baseline == reference
    assert select_scene(baseline, 8) == select_scene(reference, 8)
    assert all("selection_chi2" not in scene for scene in candidates)


def test_rotated_asymmetric_selection_ranks_the_matching_catalog():
    exact = (5.31, 6.15, 1400)
    lobe_displacement = LOBE_FRACTION * LOBE_X
    biased = (exact[0] - lobe_displacement, exact[1] + lobe_displacement, exact[2])
    candidates = [
        {
            "sources": [dict(zip(("x_px", "y_px", "flux"), star, strict=True))],
            "background": SKY,
        }
        for star in (exact, biased)
    ]
    pixels = _native([exact], DITHERS[3], quarter_turn=True)
    actual = ranked_path(
        candidates, pixels, DITHERS[3], _profile_at_quarter_turn, SHAPE, NOISE
    )
    mismatched = ranked_path(candidates, pixels, DITHERS[3], _profile, SHAPE, NOISE)
    assert select_scene(actual, 8)["sources"] == candidates[0]["sources"]
    assert select_scene(actual, 8)["selection_chi2"] < 1e-22
    assert select_scene(mismatched, 8)["sources"] == candidates[1]["sources"]


def test_selection_arms_reuse_the_training_fits_and_reject_extra_training_images(
    monkeypatch,
):
    stars = [(7.26, 5.37, 1090)]
    training = np.array([_native(stars, offset) for offset in DITHERS[:3]])
    bank = build_bank(_profile, DITHERS[:3], SHAPE)
    candidates = candidate_path(training, DITHERS[:3], _profile, bank, NOISE)
    extended = np.concatenate((training, _native(stars, DITHERS[3])[None]))
    with pytest.raises(ValueError, match="exactly three training"):
        candidate_path(extended, DITHERS, _profile, bank, NOISE)

    def forbidden(*args, **kwargs):
        pytest.fail("selection called the training fit")

    monkeypatch.setattr(roll_search, "search_path", forbidden)
    fixed = ranked_path(candidates, extended[3], DITHERS[3], _profile, SHAPE, NOISE)
    turned_pixels = _native(stars, DITHERS[3], quarter_turn=True) + 20
    turned = ranked_path(
        candidates, turned_pixels, DITHERS[3], _profile_at_quarter_turn, SHAPE, NOISE
    )
    for training_scene, fixed_scene, turned_scene in zip(
        candidates, fixed, turned, strict=True
    ):
        assert fixed_scene is not training_scene
        assert turned_scene is not training_scene
        assert {key: fixed_scene[key] for key in training_scene} == training_scene
        assert {key: turned_scene[key] for key in training_scene} == training_scene
        assert fixed_scene["selection_chi2"] != turned_scene["selection_chi2"]
        assert "selection_chi2" not in training_scene
