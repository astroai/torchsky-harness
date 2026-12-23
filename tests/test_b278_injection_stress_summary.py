"""Regression checks for pairing and failure counts in the B278 stress summary."""

from copy import deepcopy
from itertools import product

import pytest

from benchmarks.summarize_b278_injection_stress import summarize


def injection(forced, aperture, w2_error, delta, pixels):
    return {
        "forced_flux_throughput": forced,
        "incident_aperture_throughput": aperture,
        "forced_flux_delta": delta,
        "held_budget": {"w2": {"pixels": pixels, "relative_l2_sum_vs_truth": w2_error}},
    }


@pytest.fixture
def scores():
    patches = []
    for index in range(3):
        pixels = 100 + index
        wircam = {
            "injections": {
                "blend": injection(
                    [1.1, 1.6, 0.5][index],
                    1.0,
                    0.5,
                    [[1, 0.68], [1, 0], [-1, 0.34]][index],
                    pixels,
                ),
                "diffuse": injection(
                    [-1e-12, 1e-10, 0.0][index], 0.8, 0.5, [0.0], pixels
                ),
            },
        }
        joint = deepcopy(wircam)
        joint["injections"]["blend"] = injection(
            [1.2, 1.8, 1.0][index],
            1.0 + 5e-11,
            [0.5, 0.2, 0.6][index],
            [1, 0.34],
            pixels,
        )
        prescribed = deepcopy(joint)
        prescribed["injections"]["blend"]["forced_flux_delta"] = [0.0, 0.0]
        cases = [
            {
                "factors": dict(zip(("psf", "color", "epoch"), values, strict=True)),
                "results": deepcopy(
                    {
                        "wircam": wircam,
                        "joint_static": joint,
                        "joint_prescribed": prescribed,
                    }
                ),
            }
            for values in product((False, True), repeat=3)
        ]
        patches.append(
            {
                "center_east_north_arcsec": [index, 0],
                "cases": list(reversed(cases)) if index == 0 else cases,
            }
        )
    return {"incident_flux": [1, 0.34, 0.5], "patches": patches}


def test_summary_pairs_errors_by_patch_and_keeps_failed_ratio_windows(scores):
    report = summarize(scores)
    assert report["patch_count"] == 3
    assert len(report["conditions"]) == 8
    assert [patch["w2_pixels"] for patch in report["patches"]] == [100, 101, 102]
    condition = report["conditions"][0]
    assert condition["factors"] == {"psf": False, "color": False, "epoch": False}
    wircam = condition["arms"]["wircam"]
    assert wircam["blend"]["forced_flux"] == pytest.approx(
        {
            "median_throughput": 1.1,
            "median_signed_fractional_error": 0.1,
            "median_absolute_fractional_error": 0.5,
        }
    )
    assert wircam["diffuse"]["zero_forced_increment_count"] == 2
    assert wircam["blend"]["forced_flux_ratio"] == pytest.approx(
        {
            "positive_window_patch_count": 1,
            "nonpositive_window_patch_count": 2,
            "median_ratio": 0.68,
            "median_signed_fractional_error": 1,
            "median_absolute_fractional_error": 1,
        }
    )
    empty_ratios = condition["arms"]["joint_prescribed"]["blend"]["forced_flux_ratio"]
    assert empty_ratios["nonpositive_window_patch_count"] == 3
    assert empty_ratios["median_ratio"] is None
    paired = condition["paired_vs_wircam"]["joint_static"]["blend"]
    assert paired["forced_flux_absolute_fractional_error"] == pytest.approx(
        {"wins": 1, "ties": 0, "losses": 2, "median_change": 0.1}
    )
    assert paired["incident_aperture_absolute_fractional_error"]["ties"] == 3
    assert paired["w2_relative_l2"] == {
        "wins": 1,
        "ties": 1,
        "losses": 1,
        "median_change": 0.0,
    }


def test_summary_rejects_unmatched_w2_counts_and_incomplete_factorial(scores):
    incomplete = deepcopy(scores)
    incomplete["patches"][0]["cases"].pop()
    with pytest.raises(ValueError, match="eight factorial conditions"):
        summarize(incomplete)

    case = scores["patches"][1]["cases"][0]
    case["results"]["joint_prescribed"]["injections"]["diffuse"]["held_budget"]["w2"][
        "pixels"
    ] -= 1
    with pytest.raises(ValueError, match="unmatched W2 pixel counts"):
        summarize(scores)
