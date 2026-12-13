"""Check the native likelihood and the frozen video comparison controls."""

from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from torchsky_harness.subject import sha256

from benchmarks import bench_psf_video as video
from benchmarks.score_psf_campaign import read_json, score_campaign

ROOT = Path(__file__).resolve().parents[1]
CARD = ROOT / "benchmarks" / "scorecards" / "20261128_video"
INVENTORY = ROOT / "campaigns" / "continuous_sky" / "psf_comparisons.toml"


def test_native_response_matches_independent_simulator():
    displacement = np.column_stack(
        (
            np.linspace(-1.2, 1.2, video.N_FRAMES),
            np.linspace(0.4, -0.9, video.N_FRAMES),
        )
    )
    widths = np.linspace(0.56, 1.65, video.N_FRAMES)
    position = np.array([10.2, 12.3])
    raw = video._native_profiles(position[None], displacement, widths)
    expected = video._simulated_profile(position + displacement, widths)
    np.testing.assert_allclose(raw[0], expected.ravel(), atol=2e-16, rtol=1e-12)


def test_native_search_matches_dense_poisson_profile_likelihood():
    counts = np.array([0, 0, 1, 0, 2, 0, 0, 0, 0, 1, 0, 0])
    profiles = np.array(
        [
            [0, 0, 0.17, 0, 0.27, 0, 0, 0, 0, 0.1, 0, 0],
            [0.1, 0.2, 0, 0.12, 0, 0.1, 0, 0, 0, 0, 0.05, 0],
        ]
    )
    expected = []
    for profile in profiles:

        def nll(flux):
            rate = video.SKY + flux * profile
            return float(np.sum(rate - counts * np.log(rate)))

        fit = minimize_scalar(nll, bounds=(0, video.FLUX_BOUND), method="bounded")
        assert fit.success
        expected.append(max(nll(0) - fit.fun, 0))
    np.testing.assert_allclose(
        video._native_search(counts, profiles), expected, atol=1e-8
    )


def test_guide_displacement_and_likelihood_amplitude():
    displacement = np.tile([0.6, -0.3], (video.N_FRAMES, 1))
    widths = np.full(video.N_FRAMES, 1.0)
    guide = video.SKY + video.GUIDE_E * video._simulated_profile(
        video.GUIDE_CENTER + displacement, widths
    )
    estimated, seeing = video.guide_calibration(guide)
    np.testing.assert_allclose(estimated, displacement, atol=1e-5)
    np.testing.assert_allclose(seeing, widths, atol=1e-5)
    position = np.array([10.2, 12.3])
    amplitude = 0.175
    light_curve = 0.35 + amplitude * video.TIME_TEMPLATE
    counts = video.SKY + light_curve[:, None, None] * video._simulated_profile(
        position + displacement, widths
    )
    np.testing.assert_allclose(
        video._native_amplitude(counts, position, estimated, seeing),
        amplitude,
        atol=1e-5,
    )


def test_blank_threshold_caps_all_spurious_peaks_including_ties():
    candidates = [np.array([[7, 9, 1]]) for _ in range(38)]
    candidates.extend([np.array([[7, 9, 2], [11, 12, 2], [15, 15, 2]])] * 2)
    threshold = video._threshold(candidates)
    assert threshold > 2


def test_frozen_video_includes_disjoint_blanks_and_complete_paired_outputs():
    reference = read_json(CARD / "reference.json")
    execution = read_json(CARD / "execution.json")
    split = read_json(CARD / "split.json")
    for name in ("input", "split", "protocol"):
        assert reference[f"{name}_sha256"] == sha256(CARD / f"{name}.json")
    assert execution["reference_sha256"] == sha256(CARD / "reference.json")
    assert execution["benchmark_code_sha256"] == sha256(Path(video.__file__))

    dev = {field for rows in split["development"].values() for field in rows}
    evaluated = {field for rows in split["evaluation"].values() for field in rows}
    assert not dev & evaluated
    assert set(reference["rows"]) == evaluated
    for fields in split["evaluation"].values():
        rows = [reference["rows"][key] for key in fields]
        for flux in video.FLUX_LEVELS:
            blank, injected = sorted(
                (row for row in rows if row["target_e_per_frame"] == flux),
                key=lambda row: len(row["sources_xy_px"]),
            )
            assert blank["sources_xy_px"] == []
            assert blank["amplitude"] is None
            assert len(injected["sources_xy_px"]) == 1
            assert injected["amplitude"] > 0
    for tool, digest in execution["product_sha256"].items():
        assert digest == sha256(CARD / f"{tool}.json")
        audit = execution["development_blank_audit"][tool]
        assert audit["blank_fields"] == len(dev)
        assert audit["detections_in_blank_fields"] / len(dev) <= video.FP_LIMIT
        assert execution["evaluation_blank_audit"][tool]["blank_fields"] == 24
    assert execution["evaluation_accepted_electrons"]["lucky_imaging"][
        "frames_per_field"
    ] == int(video.LUCKY_FRACTION * video.N_FRAMES)

    report = score_campaign(INVENTORY, CARD / "runs.json", case=video.CASE)
    scored = {
        entry["tool"]: entry["result"]
        for entry in report["comparisons"]
        if entry["status"] == "scored"
    }
    assert set(scored) == set(video.METHODS[1:])
    for result in scored.values():
        assert result["subelectron_per_frame"]["rows"] == 2 * video.BLOCKS["evaluation"]
