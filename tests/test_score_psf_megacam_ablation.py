import json
import math

import pytest

from benchmarks.score_psf_megacam_ablation import (
    CCD_IDS,
    COMPANION_CHANNELS,
    SHAPE_FIELDS,
    main,
    score,
)

CONTRASTS = [("feature", "control", "treatment")]


def _report(exposure, control, treatment):
    counts = {ccd: 1 if i < 20 else 40 for i, ccd in enumerate(CCD_IDS)}
    arms = {"control": control, "treatment": treatment}
    return {
        "inputs": {"image_sha256": f"{exposure:064x}"},
        "shape_fields": SHAPE_FIELDS,
        "paired_measurable_support": {
            "star_count": sum(counts.values()),
            "excluded_ids": [],
            "by_ccd": counts,
            "metrics": {
                arm: {
                    "full_focal_plane_complete": True,
                    "by_ccd": {
                        ccd: {
                            "scored": counts[ccd],
                            "failed": [],
                            "rms": [float(value * scale) for scale in (1, 2, 3, 4)],
                        }
                        for ccd, value in zip(CCD_IDS, errors, strict=True)
                    },
                }
                for arm, errors in arms.items()
            },
        },
        "forced_companions": {
            "stars": sum(counts.values()),
            "by_ccd": counts.copy(),
            "full_focal_plane_complete": True,
            "minimum_aperture_snr": 100,
            "metrics": {
                arm: {
                    channel: {
                        "ccd_rms": {
                            ccd: value * j / 100
                            for ccd, value in zip(CCD_IDS, errors, strict=True)
                        },
                        "median_signed_error": 0.002,
                    }
                    for j, channel in enumerate(COMPANION_CHANNELS, start=1)
                }
                for arm, errors in arms.items()
            },
        },
    }


def _write(tmp_path, name, report):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    return name, path


@pytest.fixture
def reports(tmp_path):
    return [
        _write(tmp_path, "A", _report(1, [1] * 20 + [3] * 20, [1.5] * 40)),
        _write(tmp_path, "B", _report(2, [2] * 40, [3] * 40)),
        _write(tmp_path, "C", _report(3, [4] * 40, [2] * 40)),
    ]


def test_equal_ccd_equal_exposure_rms_and_paired_jackknife(reports):
    result = score(reports, CONTRASTS)
    assert result["coverage_complete"]
    shape = result["contrasts"]["feature"]["shape"][SHAPE_FIELDS[0]]
    assert shape["per_exposure"]["A"]["reference_rms"] == pytest.approx(math.sqrt(5))
    assert shape["per_exposure"]["B"]["delta_rms"] == pytest.approx(1)
    assert shape["per_exposure"]["C"]["delta_rms"] == pytest.approx(-2)
    assert shape["exposure_directions"]["treatment_lower_rms"] == 2
    expected_delta = math.sqrt(15.25 / 3) - math.sqrt(25 / 3)
    assert shape["pooled"]["delta_rms"] == pytest.approx(expected_delta)
    assert result["pooled_equal_exposure_rms"]["shape"][SHAPE_FIELDS[0]][
        "control"
    ] == pytest.approx(math.sqrt(25 / 3))
    expected_loo = [
        math.sqrt(13 / 2) - math.sqrt(20 / 2),
        math.sqrt(6.25 / 2) - math.sqrt(21 / 2),
        math.sqrt(11.25 / 2) - math.sqrt(9 / 2),
    ]
    expected_se = math.sqrt(
        (2 / 3) * sum((x - sum(expected_loo) / 3) ** 2 for x in expected_loo)
    )
    uncertainty = shape["uncertainty"]
    assert list(uncertainty["delete_one_block_delta_rms"].values()) == pytest.approx(
        expected_loo
    )
    assert uncertainty["jackknife_standard_error"] == pytest.approx(expected_se)
    for j, channel in enumerate(COMPANION_CHANNELS, start=1):
        measure = result["contrasts"]["feature"]["forced_companions"][channel]
        assert measure["pooled"]["delta_rms"] == pytest.approx(expected_delta * j / 100)


def test_delete_one_whole_block_and_keep_equal_exposure_weighting(reports):
    blocks = [("A", "night1"), ("B", "night1"), ("C", "night2")]
    result = score(reports, CONTRASTS, blocks=blocks)
    assert result["blocks_by_exposure"] == dict(blocks)
    shape = result["contrasts"]["feature"]["shape"][SHAPE_FIELDS[0]]
    assert shape["pooled"]["reference_rms"] == pytest.approx(math.sqrt(25 / 3))
    assert shape["uncertainty"]["delete_one_block_delta_rms"] == pytest.approx(
        {"night1": -2, "night2": math.sqrt(11.25 / 2) - math.sqrt(9 / 2)}
    )
    assert "jackknife_standard_error" not in shape["uncertainty"]
    with pytest.raises(ValueError, match="exactly one block"):
        score(reports, CONTRASTS, blocks=blocks[:-1])


def test_distinct_exposures_required_even_with_different_paths(reports, tmp_path):
    first_name, first_path = reports[0]
    with pytest.raises(ValueError, match="duplicate exposure ID"):
        score([reports[0], (first_name, reports[1][1])], CONTRASTS)
    duplicate = _write(tmp_path, "duplicate", json.loads(first_path.read_text()))
    with pytest.raises(ValueError, match="duplicate exposure image SHA-256"):
        score([reports[0], duplicate], CONTRASTS)


def test_incomplete_photometry_remains_visible_without_hiding_shape(tmp_path):
    report = _report(4, [0.03] * 40, [0.02] * 40)
    forced = report["forced_companions"]
    forced["metrics"]["control"]["x_1px"]["ccd_rms"].pop(CCD_IDS[-1])
    name, path = _write(tmp_path, "short", report)
    out = tmp_path / "score.json"
    assert (
        main(
            [
                "--report",
                f"{name}={path}",
                "--contrast",
                "feature=control:treatment",
                "--out",
                str(out),
            ]
        )
        == 1
    )
    result = json.loads(out.read_text())
    assert not result["coverage_complete"]
    contrast = result["contrasts"]["feature"]
    assert contrast["shape"][SHAPE_FIELDS[0]]["pooled"]["delta_rms"] == pytest.approx(
        -0.01
    )
    assert contrast["forced_companions"]["x_1px"]["pooled"] is None
    assert contrast["forced_companions"]["x_1px"]["missing_exposures"] == [name]
    assert contrast["forced_companions"]["y_1px"]["pooled"] is not None
    _, report_path = _write(tmp_path, "no_peer", report)
    missing = score([("exp", report_path)], CONTRASTS, required_methods=["peer"])
    assert (
        missing["exposures"]["exp"]["shape"]["method_issues"]["peer"]
        == "missing shape arm"
    )
    assert (
        missing["contrasts"]["feature"]["shape"][SHAPE_FIELDS[0]]["coverage"]
        == "pair_only"
    )


def test_equal_shape_counts_cannot_hide_different_star_ids(tmp_path):
    report = _report(5, [0.03] * 40, [0.02] * 40)
    shape = report["paired_measurable_support"]
    common = [
        {"id": f"{ccd}-{index}", "ccd": ccd}
        for ccd, count in shape["by_ccd"].items()
        for index in range(count)
    ]
    report["reserved_stars"] = common
    vectors = {row["id"]: [0.0] * 4 for row in common}
    shape["metrics"]["control"]["star_residuals"] = vectors.copy()
    vectors["different_star"] = vectors.pop(common[0]["id"])
    shape["metrics"]["treatment"]["star_residuals"] = vectors
    result = score([_write(tmp_path, "A", report)], CONTRASTS)
    assert not result["coverage_complete"]
    assert result["exposures"]["A"]["shape"]["method_issues"] == {
        "treatment": "shape support disagrees with common star IDs"
    }
    assert (
        result["contrasts"]["feature"]["shape"][SHAPE_FIELDS[0]]["coverage"]
        == "incomplete_pair"
    )


def test_enforces_declared_peers_and_consistent_ablation_protocol(tmp_path):
    first = _report(6, [0.03] * 40, [0.02] * 40)
    first["ablation"] = {
        "arms": {"control": {"wings": False}, "treatment": {"wings": True}},
        "peers": ["peer"],
    }
    path = _write(tmp_path, "first", first)
    result = score([path], CONTRASTS)
    assert result["methods"] == ["control", "peer", "treatment"]
    assert (
        result["exposures"]["first"]["shape"]["method_issues"]["peer"]
        == "missing shape arm"
    )
    changed = _report(7, [0.03] * 40, [0.02] * 40)
    changed["ablation"] = {"arms": first["ablation"]["arms"], "peers": []}
    second = _write(tmp_path, "second", changed)
    with pytest.raises(
        ValueError, match="ablation protocols disagree for exposures second"
    ):
        score([path, second], CONTRASTS)


def test_failed_peer_keeps_full_ccd_pair_but_fails_matrix_coverage(tmp_path):
    first = _report(8, [0.03] * 40, [0.02] * 40)
    second = _report(9, [0.04] * 40, [0.01] * 40)
    for section in ("paired_measurable_support", "forced_companions"):
        first[section]["metrics"]["peer"] = first[section]["metrics"]["control"]
    result = score(
        [_write(tmp_path, "A", first), _write(tmp_path, "B", second)],
        [*CONTRASTS, ("peer_comparison", "peer", "treatment")],
    )
    assert not result["coverage_complete"]
    feature = result["contrasts"]["feature"]["shape"][SHAPE_FIELDS[0]]
    assert feature["coverage"] == "pair_only"
    assert feature["per_exposure"]["A"]["coverage"] == "all_required_methods"
    assert feature["per_exposure"]["B"]["coverage"] == "pair_only"
    assert feature["pooled"]["delta_rms"] == pytest.approx(
        math.sqrt((0.02**2 + 0.01**2) / 2) - math.sqrt((0.03**2 + 0.04**2) / 2)
    )
    peer = result["contrasts"]["peer_comparison"]["shape"][SHAPE_FIELDS[0]]
    assert peer["coverage"] == "incomplete_pair"
    assert peer["missing_exposures"] == ["B"]
    assert peer["pooled"] is None
    assert result["pooled_equal_exposure_rms"]["shape"][SHAPE_FIELDS[0]]["peer"] is None
