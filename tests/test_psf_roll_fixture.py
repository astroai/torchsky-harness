import json
from collections import Counter

import numpy as np
import pytest

from benchmarks import _psf_blind_fixture as blind
from benchmarks._psf_roll_fixture import (
    DITHERS,
    N_FIELDS,
    NOISE,
    ROLLS_DEG,
    SEED,
    SIZE,
    STRATA,
    _native_exposure,
    fixture_protocol,
    rotated_response,
    simulate,
    true_response,
)


@pytest.fixture(scope="module")
def development():
    return [simulate("development", index) for index in range(N_FIELDS["development"])]


@pytest.mark.parametrize(
    "roll, native_x, native_y, x_at_sky, y_at_sky",
    (
        (90, 15.11, 14.03, lambda x, y: y, lambda x, y: SIZE - 1 - x),
        (-90, 4.89, 5.97, lambda x, y: SIZE - 1 - y, lambda x, y: x),
    ),
)
def test_signed_native_geometry_for_an_off_center_asymmetric_psf(
    roll, native_x, native_y, x_at_sky, y_at_sky
):
    y, x = np.indices((SIZE, SIZE))
    center = np.array([[6.25, 14.5]])
    dither = np.array([-0.28, 0.61])
    fluxes = np.array([1100.0])
    background = 27.0
    sky_noise = (2.0 * x - y) / 3
    native, _ = _native_exposure(
        center,
        fluxes,
        dither,
        background,
        sky_noise,
        blind._asymmetric_response,
        roll // 90,
    )
    expected_detector = blind._asymmetric_response(
        np.stack((x - native_x, y - native_y), axis=-1)
    )
    sky_frame = native[y_at_sky(x, y), x_at_sky(x, y)]
    expected_sky = fluxes[0] * expected_detector[y_at_sky(x, y), x_at_sky(x, y)]
    np.testing.assert_allclose(
        sky_frame, background + sky_noise + expected_sky, atol=2e-12
    )
    sky_offsets = np.stack((x, y), axis=-1) - center[0] - dither
    response = rotated_response(blind._asymmetric_response, roll)(sky_offsets)
    np.testing.assert_allclose(response * fluxes[0], expected_sky, atol=2e-12)
    wrong_sign = rotated_response(blind._asymmetric_response, -roll)(sky_offsets)
    assert np.max(np.abs(response - wrong_sign)) > 0.02


def test_full_plane_asymmetric_psf_retains_flux_and_photocenter_after_roll():
    axis = np.arange(-16.0, 16.25, 0.25)
    offsets = np.stack(np.meshgrid(axis, axis), axis=-1)
    for angle in (-90, 90):
        mass = rotated_response(blind._asymmetric_response, angle)(offsets) / 16
        assert mass.sum() == pytest.approx(1.0, abs=1e-11)
        np.testing.assert_allclose(
            np.einsum("ij,ijk->k", mass, offsets), 0, rtol=0, atol=1e-11
        )
    assert rotated_response(true_response, 0) is true_response
    with pytest.raises(ValueError, match="multiples of 90"):
        rotated_response(true_response, 45)


@pytest.mark.parametrize("x_weight,y_weight", [(0.125, 0.125), (0.1875, 0.0625)])
@pytest.mark.parametrize("turns", [0, 1])
def test_when_native_pixels_distinguish_detector_blur_from_sky_blur(
    turns, x_weight, y_weight
):
    centers = np.array([[9.25, 8.75], [10.5, 9.125]])
    fluxes = np.array([900.0, 300.0])
    offsets = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])
    weights = np.array([0.5, x_weight, x_weight, y_weight, y_weight])
    assert weights.sum() == 1
    noise = np.zeros((SIZE, SIZE))

    def detector_profile(xy):
        return sum(
            weight * true_response(xy - offset)
            for weight, offset in zip(weights, offsets, strict=True)
        )

    # A point calibrator distinguishes the two PSFs even at fixed roll.
    origin = np.zeros((1, 2))
    assert detector_profile(origin).item() < true_response(origin).item()
    detector_blur, _ = _native_exposure(
        centers, fluxes, DITHERS[1], 0, noise, detector_profile, turns
    )
    sky_blur, _ = _native_exposure(
        (centers[:, None] + offsets).reshape(-1, 2),
        (fluxes[:, None] * weights).ravel(),
        DITHERS[1],
        0,
        noise,
        true_response,
        turns,
    )
    equal_pixels = np.allclose(detector_blur, sky_blur, rtol=0, atol=1e-10)
    assert equal_pixels == (turns == 0 or x_weight == y_weight)


def test_development_balances_psf_states_by_stratum_and_footprint(development):
    counts = Counter(truth["stratum"] for _, truth in development)
    assert counts == dict.fromkeys(STRATA, 6)
    assert len({truth["block"] for _, truth in development}) == N_FIELDS["development"]
    counts_by_cell = Counter(
        (truth["stratum"], truth["placement"], truth["psf_state"])
        for _, truth in development
    )
    mixed = set(STRATA) - {"asymmetric_single", "single", "blank"}
    for stratum in mixed:
        for placement in ("edge", "corner", "interior"):
            assert counts_by_cell[stratum, placement, "ordinary"] == 1
            assert counts_by_cell[stratum, placement, "asymmetric"] == 1
    layouts = Counter(
        len(truth["sources"])
        for _, truth in development
        if truth["stratum"] == "three_or_more"
    )
    assert layouts == {3: 3, 4: 3}
    for _, truth in development:
        if truth["stratum"] == "single":
            assert truth["psf_state"] == "ordinary"
        if truth["stratum"] == "asymmetric_single":
            assert truth["psf_state"] == "asymmetric"
        if truth["stratum"] == "blank":
            assert truth["psf_state"] == "none"
    assert set(SEED.values()).isdisjoint(blind.SEED.values())


def test_arms_pair_training_pixels_and_record_real_crop_loss(development):
    saw_orientation_dependent_crop = False
    for frames, truth in development:
        sources = truth["sources"]
        captured = truth["captured_flux_fractions_by_arm"]
        loss = truth["crop_loss_electrons_by_arm"]
        assert frames.keys() == ROLLS_DEG.keys()
        for arm, images in frames.items():
            assert images.shape == (5, SIZE, SIZE)
            assert images.dtype == np.float64
            assert np.isfinite(images).all()
            fractions = np.array(captured[arm])
            assert fractions.shape == (5, len(sources))
            assert np.logical_and(fractions > 0, fractions <= 1 + 1e-12).all()
            full_fluxes = np.array([source["flux"] for source in sources])
            np.testing.assert_allclose(
                loss[arm], (1 - fractions) @ full_fluxes, atol=1e-10
            )
        np.testing.assert_array_equal(frames["fixed"][:3], frames["roll90"][:3])
        np.testing.assert_array_equal(captured["fixed"][:3], captured["roll90"][:3])
        if not sources:
            np.testing.assert_array_equal(frames["fixed"], frames["roll90"])
            continue
        if truth["placement"] in ("edge", "corner"):
            crop_change = np.asarray(loss["fixed"]) - np.asarray(loss["roll90"])
            saw_orientation_dependent_crop |= bool(np.max(np.abs(crop_change[3:])) > 1)
    assert saw_orientation_dependent_crop
    protocol = json.loads(json.dumps(fixture_protocol()))
    exposures = protocol["exposures"]
    assert {key: list(value) for key, value in ROLLS_DEG.items()} == exposures[
        "roll_deg_by_arm"
    ]
    assert exposures["common_training_frames"] == [0, 1, 2]
    assert exposures["selection_frame"] == 3
    assert exposures["held_out_frame"] == 4
    assert protocol["fields_per_partition"] == {"development": 48, "evaluation": 64}


def test_both_arms_replay_the_same_sky_noise_for_an_edge_binary(development):
    index, (frames, truth) = next(
        (index, field)
        for index, field in enumerate(development)
        if field[1]["stratum"] == "close_faint"
        and field[1]["psf_state"] == "asymmetric"
        and field[1]["placement"] == "edge"
    )
    y, x = np.indices((SIZE, SIZE))
    sky_xy = np.stack((x, y), axis=-1)
    noise_rng = np.random.default_rng(
        np.random.SeedSequence([SEED["development"], 2, index])
    )
    noise = noise_rng.normal(0, NOISE, (5, SIZE, SIZE))
    sky_predictions = {}
    for arm, angles in ROLLS_DEG.items():
        prediction = np.full((5, SIZE, SIZE), truth["background"])
        for frame, (angle, dither) in enumerate(zip(angles, DITHERS, strict=True)):
            profile = rotated_response(blind._asymmetric_response, angle)
            for source in truth["sources"]:
                center = np.array([source["x_px"], source["y_px"]])
                prediction[frame] += source["flux"] * profile(sky_xy - center - dither)
        sky_predictions[arm] = prediction
        np.testing.assert_allclose(frames[arm] - prediction, noise, atol=1e-10)
    delta = sky_predictions["roll90"] - sky_predictions["fixed"]
    np.testing.assert_allclose(frames["roll90"] - frames["fixed"], delta, atol=1e-10)
    replay, replay_truth = simulate("development", index)
    assert truth == replay_truth
    for arm in ROLLS_DEG:
        np.testing.assert_array_equal(frames[arm], replay[arm])
