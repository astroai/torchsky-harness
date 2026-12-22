import numpy as np
import pytest
from scipy.special import ndtr

import benchmarks._psf_blind_search as search
from benchmarks._psf_blind_search import (
    MAX_SOURCES,
    TRAIN_DITHERS,
    build_bank,
    predict_scene,
    search_path,
    select_scene,
)

SHAPE = (19, 21)
DITHERS = np.array([[0, 0], [0.59, 0.19], [-0.28, 0.61], [0.13, -0.61], [-0.61, -0.24]])
NOISE = 4.0
PENALTY = 8.0
SKY = 31.0
SIGMA = np.array([0.78, 1.03])


def _profile(offset_xy):
    masses = ndtr((offset_xy + 0.5) / SIGMA) - ndtr((offset_xy - 0.5) / SIGMA)
    return np.prod(masses, axis=-1)


def _pixels(stars, seed, *, noise=NOISE):
    """Integrate a separable PSF independently on the two detector axes."""
    rng = np.random.default_rng(seed)
    native = rng.normal(SKY, noise, (len(DITHERS), *SHAPE))
    for image, (dx, dy) in zip(native, DITHERS, strict=True):
        for x, y, flux in stars:
            lo_x = (np.arange(SHAPE[1]) - x - dx - 0.5) / SIGMA[0]
            lo_y = (np.arange(SHAPE[0]) - y - dy - 0.5) / SIGMA[1]
            mass_x = ndtr(lo_x + 1 / SIGMA[0]) - ndtr(lo_x)
            mass_y = ndtr(lo_y + 1 / SIGMA[1]) - ndtr(lo_y)
            image += flux * np.outer(mass_y, mass_x)
    return native


@pytest.fixture(scope="module")
def bank():
    return build_bank(_profile, DITHERS[:TRAIN_DITHERS], SHAPE)


def _search(pixels, bank):
    return search_path(
        pixels[: TRAIN_DITHERS + 1], DITHERS[: TRAIN_DITHERS + 1], _profile, bank, NOISE
    )


def test_flat_and_noisy_blank_are_eligible_zero_source_scenes(bank):
    flat = _search(_pixels([], 123, noise=0), bank)
    assert len(flat) == 1
    assert flat[0]["sources"] == []
    assert flat[0]["background"] == SKY
    assert flat[0]["selection_chi2"] == 0
    path = _search(_pixels([], 23), bank)
    assert select_scene(path, PENALTY)["sources"] == []


def test_native_field_edges_and_three_sources_without_count_prior(bank):
    injected = [(0.04, 17.88, 2000), (19.96, 0.07, 1400), (4.73, 9.24, 150)]
    pixels = _pixels(injected, 24)
    path = _search(pixels, bank)
    counts = [len(scene["sources"]) for scene in path]
    assert counts == sorted(counts)
    assert counts[0] == 0
    assert set(counts) >= {0, 1, 2, 3}
    assert counts[-1] <= MAX_SOURCES
    selected = select_scene(path, PENALTY)
    assert len(selected["sources"]) == len(injected)
    for source, (x, y, flux) in zip(selected["sources"], injected, strict=True):
        assert [source["x_px"], source["y_px"]] == pytest.approx([x, y], abs=0.22)
        assert source["flux"] == pytest.approx(flux, rel=0.2)
        assert 0 <= source["x_px"] <= SHAPE[1] - 1
        assert 0 <= source["y_px"] <= SHAPE[0] - 1
    assert selected["background"] == pytest.approx(SKY, abs=0.6)
    prediction = predict_scene(selected, DITHERS[4:], _profile, SHAPE)[0]
    assert np.sqrt(np.mean(np.square(prediction - pixels[4]))) == pytest.approx(
        NOISE, rel=0.15
    )


def test_near_bright_neighbor_gets_split_and_lower_count_competitors(bank):
    injected = [(10.21, 11.16, 2350), (11.61, 11.80, 290)]
    path = _search(_pixels(injected, 25), bank)
    assert {scene["proposal"] for scene in path} >= {
        "blank",
        "add",
        "split",
        "merge",
        "remove",
    }
    selected = select_scene(path, PENALTY)
    assert len(selected["sources"]) == 2
    for source, (x, y, flux) in zip(selected["sources"], injected, strict=True):
        assert [source["x_px"], source["y_px"]] == pytest.approx([x, y], abs=0.23)
        assert source["flux"] == pytest.approx(flux, rel=0.35)
        assert source["flux_sigma"] > 0


def test_selection_image_never_changes_fits_or_training_candidates(bank):
    pixels = _pixels([(3.11, 15.86, 1200)], 26)
    first = _search(pixels, bank)
    modified = pixels.copy()
    modified[TRAIN_DITHERS] += 300
    modified[4] = np.nan
    second = _search(modified, bank)
    assert len(first) == len(second)
    for initial, restored in zip(first, second, strict=True):
        assert initial["selection_chi2"] != restored["selection_chi2"]
        assert {k: v for k, v in initial.items() if k != "selection_chi2"} == {
            k: v for k, v in restored.items() if k != "selection_chi2"
        }
        prediction = predict_scene(initial, DITHERS[3:4], _profile, SHAPE)[0]
        assert initial["selection_chi2"] == pytest.approx(
            np.sum(((prediction - pixels[3]) / NOISE) ** 2)
        )
    with pytest.raises(ValueError, match="three train dithers"):
        search_path(pixels, DITHERS, _profile, bank, NOISE)


def test_selection_penalty_and_exact_ties_prefer_fewer_sources():
    path = [
        {"selection_chi2": 100.0, "sources": []},
        {"selection_chi2": 92.0, "sources": [{}]},
    ]
    assert select_scene(path, 6) is path[1]
    assert select_scene(path, 8) is path[0]
    assert select_scene(path[::-1], 8) is path[0]


def test_capped_optimizer_result_reports_its_status(bank, monkeypatch):
    monkeypatch.setattr(search, "MAX_FIT_EVALUATIONS", 1)
    path = _search(_pixels([(9.28, 5.77, 1800)], 27), bank)
    assert path[0]["fit_status"] == "analytic"
    assert path[0]["fit_evaluations"] == 0
    assert any(
        scene["fit_status"] == "iteration_limit" and scene["fit_evaluations"] == 1
        for scene in path[1:]
    )


def test_rank_deficient_flux_covariance_reports_no_uncertainties():
    independent = np.random.default_rng(28).normal(size=(20, 3))
    jacobian = np.column_stack([independent, independent, np.ones(20)])
    fit = search._Fit(
        stars=np.array([[5, 5, 1200], [5, 5, 200]]),
        background=SKY,
        residual=np.zeros(20),
        jacobian=jacobian,
        active_bounds=np.zeros(7),
        proposal="split",
        status="converged",
        evaluations=1,
    )
    assert search._flux_uncertainties(fit) == [None, None]
