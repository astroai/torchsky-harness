"""Check paired observing-arm products against the original frozen pixel fits."""

from pathlib import Path

import numpy as np
import pytest

from benchmarks import bench_psf_roll as run
from benchmarks.score_psf_campaign import read_json
from torchsky_harness.subject import sha256


CARD = Path(__file__).resolve().parents[1] / "benchmarks/scorecards/20261130_roll"


def test_roll_products_preserve_equal_training_and_declared_thresholds():
    dev = read_json(CARD / "development.json")
    protocol = read_json(CARD / "protocol.json")
    log = read_json(CARD / "execution.json")
    split = read_json(CARD / "split.json")
    assert sha256(CARD / "development.json") == protocol["development_sha256"]
    assert set(split["evaluation"]).isdisjoint(split["development"])
    assert len(split["evaluation"]) == protocol["fields"] == 64
    assert len(split["development"]) == 48
    expected = set(split["development"] + split["evaluation"])
    reported = read_json(CARD / "scores.json")
    references = {}
    for arm in run.ARMS:
        root = CARD / arm
        ref = read_json(root / "reference.json")
        references[arm] = ref["rows"]
        assert ref["protocol_sha256"] == sha256(CARD / "protocol.json")
        assert ref["split_sha256"] == sha256(CARD / "split.json")
        assert ref["input_sha256"] == sha256(root / "input.json")
        assert set(read_json(root / "input.json")["pixel_arrays"]) == expected
        assert list(ref["rows"]) == split["evaluation"]
        for model in run.MODELS:
            result = reported["methods"][model]
            checks = result["budget_checks"][arm]
            rates = checks["observed_false_sources_per_field"]
            assert (
                rates["all_fields"]
                == result["overall"]["metrics"]["false_sources_per_field"][arm]
            )
            for control in ("blank", "asymmetric_single"):
                assert (
                    rates[control]
                    == result["strata"][control]["metrics"]["false_sources_per_field"][
                        arm
                    ]
                )
            assert checks["all_observed_rates_within_budget"] == (
                max(rates.values()) <= protocol["false_sources_per_field_limit"]
            )
            product = read_json(root / f"{model}.json")
            assert sha256(root / f"{model}.json") == log["product_sha256"][arm][model]
            curves = dev["operating_points"][arm][model]["curve"]
            best = min(
                (r for r in curves if r["eligible"]),
                key=lambda r: (-r["matched_sources"], r["false_sources"], r["penalty"]),
            )
            assert (
                best["penalty"]
                == protocol["thresholds"][arm][model]
                == product["threshold"]
            )
            assert set(product["rows"]) == set(split["evaluation"])
            rescored = run.common_penalty_counts(
                log["common_penalty_catalogues"][arm][model], ref["rows"]
            )
            assert rescored == log["common_penalty_results"][arm][model]
    assert references["fixed"] == references["roll90"]
    assert {
        r["psf_state"]
        for r in references["fixed"].values()
        if r["stratum"] == "close_faint"
    } == {"ordinary", "asymmetric"}


def test_roll_saved_fifth_image_prediction_on_original_native_pixels():
    # Evaluate on original detector axes, with independent coordinate algebra
    # and image indexing, before comparing the stored sky-ordered pixel RMS.
    from benchmarks._psf_blind_rotated import rotated_profile

    prior = rotated_profile()
    fixture = run.fixture
    yy, xx = np.indices((fixture.SIZE, fixture.SIZE))
    xy = np.stack((xx, yy), axis=-1)
    center = (fixture.SIZE - 1) / 2
    # Cover a blank, a companion field and an asymmetric control.
    reference = read_json(CARD / "fixed/reference.json")["rows"]
    for kind in ("blank", "wide_faint", "asymmetric_single"):
        field, truth = next(
            (k, t) for k, t in reference.items() if t["stratum"] == kind
        )
        index = int(field.split("-")[-1])
        pixels, _ = fixture.simulate("evaluation", index)
        for arm in run.ARMS:
            fit = read_json(CARD / arm / "torchsky.json")["rows"][field]
            detector = np.full(xx.shape, fit["background"], dtype=float)
            for star in fit["sources"]:
                x, y = np.array([star["x_px"], star["y_px"]]) + fixture.DITHERS[4]
                native = (x, y) if arm == "fixed" else (y, 2 * center - x)
                detector += star["flux"] * prior(xy - native)
            if arm == "roll90":
                detector = detector[::-1, :].T
            assert np.sqrt(np.mean((pixels[arm][4] - detector) ** 2)) == pytest.approx(
                fit["fifth_dither_rms_e"]
            )
