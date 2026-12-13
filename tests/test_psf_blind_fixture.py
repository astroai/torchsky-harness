from collections import Counter
import json

import numpy as np
import pytest

from benchmarks._psf_blind_fixture import (
    CALIBRATION_DIR,
    DITHERS,
    N_FIELDS,
    NOISE,
    RATIOS,
    SEED,
    SEPARATIONS,
    SIZE,
    STRATA,
    _asymmetric_response,
    fixture_protocol,
    profiles,
    simulate,
    true_response,
)


@pytest.fixture(scope="module")
def development():
    return [simulate("development", index) for index in range(N_FIELDS["development"])]


def test_development_has_unknown_counts_and_full_dither_coverage(development):
    sources_by_stratum = {
        "blank": (0,),
        "single": (1,),
        "asymmetric_single": (1,),
        "three_or_more": (3, 4),
    }
    assert Counter(truth["stratum"] for _, truth in development) == dict.fromkeys(
        STRATA, 4
    )
    assert len({truth["block"] for _, truth in development}) == len(development)
    assert {len(truth["sources"]) for _, truth in development} == {0, 1, 2, 3, 4}
    quadrants = set()
    for pixels, truth in development:
        assert pixels.shape == (len(DITHERS), SIZE, SIZE)
        assert pixels.dtype == np.float64
        assert np.isfinite(pixels).all()
        stratum = truth["stratum"]
        sources = truth["sources"]
        assert len(sources) in sources_by_stratum.get(stratum, (2,))
        if not sources:
            continue
        xy = np.array([[row["x_px"], row["y_px"]] for row in sources])
        quadrants.update(map(tuple, xy >= (SIZE - 1) / 2))
        shifted = xy[None, :] + DITHERS[:, None]
        border = np.minimum(shifted + 0.5, SIZE - 0.5 - shifted)
        assert (border >= 0.2 - 1e-12).all()
        near = border.min(axis=(0, 1)) <= 0.9 + 1e-12
        if truth["placement"] == "edge":
            assert near.any()
        if truth["placement"] == "corner":
            assert near.all()
        if truth["placement"] == "interior":
            assert (border >= 2.2 - 1e-12).all()
        if len(sources) == 2:
            separation_bin, ratio_bin = stratum.split("_")
            distance = np.linalg.norm(xy[1] - xy[0])
            ratio = sources[1]["flux"] / sources[0]["flux"]
            assert distance == pytest.approx(truth["separation_px"])
            assert ratio == pytest.approx(truth["flux_ratio"])
            lo, hi = SEPARATIONS[separation_bin]
            assert lo <= distance < hi
            lo, hi = RATIOS[ratio_bin]
            assert lo <= ratio < hi
    assert len(quadrants) == 4
    assert (
        json.loads(json.dumps(fixture_protocol()))["fields_per_partition"] == N_FIELDS
    )
    assert len(set(SEED.values())) == len(N_FIELDS)


def test_pixels_replay_from_components_and_independent_noise_draw(development):
    y, x = np.indices((SIZE, SIZE))
    grid = np.stack((x, y), axis=-1)
    sampled_strata = set()
    for index, (pixels, truth) in enumerate(development):
        stratum = truth["stratum"]
        if stratum in sampled_strata:
            continue
        sampled_strata.add(stratum)
        rng = np.random.default_rng(
            np.random.SeedSequence([SEED["development"], index, 1])
        )
        sky = rng.uniform(23.0, 37.0)
        noise = rng.normal(0.0, NOISE, pixels.shape)
        assert sky == truth["background"]
        prediction = np.full(pixels.shape, sky)
        for i, dither in enumerate(DITHERS):
            for source in truth["sources"]:
                center = np.array([source["x_px"], source["y_px"]])
                response = (
                    _asymmetric_response
                    if stratum == "asymmetric_single"
                    else true_response
                )
                prediction[i] += source["flux"] * response(grid - (center + dither))
        np.testing.assert_allclose(pixels - prediction, noise, rtol=1e-10, atol=1e-10)
        replay, replay_truth = simulate("development", index)
        np.testing.assert_array_equal(pixels, replay)
        assert truth == replay_truth
    assert sampled_strata == set(STRATA)


def test_asymmetric_single_has_unit_flux_and_zero_photocenter():
    step = 0.25
    axis = np.arange(-16, 16 + step, step)
    offsets = np.stack(np.meshgrid(axis, axis), axis=-1)
    response = _asymmetric_response(offsets) * step**2
    assert response.sum() == pytest.approx(1.0, abs=1e-11)
    np.testing.assert_allclose(
        np.einsum("ij,ijk->k", response, offsets), 0.0, rtol=0.0, atol=1e-11
    )
    point = np.array([2.0, -1.0])
    assert np.abs(_asymmetric_response(point) - _asymmetric_response(-point)) > 0.01
    assert true_response(point) == pytest.approx(true_response(-point))


def test_profiles_restore_actual_sampled_psf_and_wings():
    pytest.importorskip("photutils.psf")
    response = profiles()
    assert response.keys() == {"torchsky", "photutils_epsf"}
    epsf = json.loads((CALIBRATION_DIR / "photutils_epsf.json").read_text())["psf"]
    data = np.array(epsf["epsf_samples_per_unit_flux"])
    y, x = np.indices(data.shape)
    origin_x, origin_y = epsf["origin_xy_oversampled_px"]
    over_y, over_x = epsf["oversampling_yx"]
    offsets = np.stack(((x - origin_x) / over_x, (y - origin_y) / over_y), axis=-1)
    np.testing.assert_allclose(response["photutils_epsf"](offsets), data, atol=1e-12)
    assert response["photutils_epsf"](np.array([6.0, 0.0])) == 0
    assert response["torchsky"](np.array([6.0, 0.0])) > 0
