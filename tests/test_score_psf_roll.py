import hashlib
import json

import pytest

from benchmarks.score_psf_roll import score_rolls


def _write(path, record):
    content = json.dumps(record).encode()
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def _star(x, flux):
    return {"x_px": x, "y_px": 4, "flux": flux}


@pytest.fixture
def study(tmp_path):
    # Reverse the faint and primary index in the first pair. Catalog ordering
    # must neither set the primary nor align detections between arms.
    primary, faint, bright = _star(4, 100), _star(5.1, 20), _star(8, 75)
    labels = {
        "blank": ("blank", []),
        "single": ("asymmetric_single", [primary]),
        "swap": ("close_faint", [faint, primary]),
        "loss": ("close_faint", [primary, faint]),
        "both": ("close_faint", [primary, faint]),
        "gain": ("wide_faint", [primary, faint]),
        "neither": ("wide_faint", [primary, faint]),
        "bright": ("wide_bright", [primary, bright]),
    }
    thresholds = {
        "fixed": {"torchsky": 16, "photutils_epsf": 24},
        "roll90": {"torchsky": 20, "photutils_epsf": 28},
    }
    shared = {"case": "crowded_field", "track": "blind_source_search"}
    protocol = {
        **shared,
        "phase": "eval",
        "fields": len(labels),
        "thresholds": thresholds,
    }
    frozen = _write(tmp_path / "protocol.json", protocol)
    reference_rows = {
        field: {"block": field, "stratum": stratum, "sources": truth}
        for field, (stratum, truth) in labels.items()
    }
    fixed = {
        "blank": [_star(1, 3)],
        "single": [primary, _star(9, 3)],
        "swap": [primary],
        "loss": [faint, primary],
        "both": [primary, faint],
        "gain": [primary],
        "neither": [],
        "bright": [primary, bright],
    }
    rolled = {
        "blank": [],
        "single": [primary],
        # This detection is inside both radii, and is closer to the fainter
        # truth. A count-only comparison misses the gain and the loss.
        "swap": [_star(4.6, 20)],
        "loss": [primary],
        "both": [faint, primary],
        "gain": [faint, primary],
        "neither": [],
        "bright": [primary, bright],
    }
    for arm, detections, tag in (("fixed", fixed, "a"), ("roll90", rolled, "b")):
        folder = tmp_path / arm
        folder.mkdir()
        common = {
            **shared,
            "arm": arm,
            "input_sha256": tag * 64,
            "split_sha256": "c" * 64,
            "protocol_sha256": frozen,
            "encircled_energy": {"radii_px": [1, 2], "values": [0.3, 0.7]},
        }
        _write(
            folder / "reference.json",
            {
                **common,
                "rows": reference_rows,
                "match_radius_px": 0.8,
                "false_sources_per_field_limit": 0.1,
                "thresholds": thresholds[arm],
            },
        )
        for tool in thresholds[arm]:
            catalog = fixed if tool == "photutils_epsf" else detections
            _write(
                folder / f"{tool}.json",
                {
                    **common,
                    "tool": tool,
                    "version": "1.0",
                    "source": f"/installed/{tool}",
                    "source_count_prior": "unknown",
                    "source_initialization": "pixels",
                    "threshold": thresholds[arm][tool],
                    "rows": {
                        field: {
                            "sources": [
                                {**source, "flux_sigma": None if field == "gain" else 5}
                                for source in sources
                            ],
                            "fifth_dither_rms_e": 7 if arm == "fixed" else 6,
                        }
                        for field, sources in catalog.items()
                    },
                },
            )
    return tmp_path


def test_paired_recovery_counts_source_identity_swaps_and_losses(study):
    result = score_rolls(study)
    assert result["fields"] == 8
    assert (
        result["arms"]["fixed"]["input_sha256"]
        != result["arms"]["roll90"]["input_sha256"]
    )
    scored = result["methods"]["torchsky"]
    primary = scored["primary_endpoint"]
    assert primary["truth_sources"] == primary["independent_blocks"] == 5
    assert primary["recovered"] == {"fixed": 2, "roll90": 3}
    assert (primary["gains"], primary["losses"]) == (2, 1)
    assert (primary["both_recovered"], primary["neither_recovered"]) == (1, 1)
    assert primary["difference"] == pytest.approx(0.2)
    assert primary["paired_cluster_jackknife_95"] == pytest.approx(
        [
            0.2 - 1.96 * (0.56**0.5) / 2,
            0.2 + 1.96 * (0.56**0.5) / 2,
        ]
    )
    assert primary["exact_paired_p"] == 1

    swap_gain = next(
        row for row in primary["discordances"] if row["field_id"] == "swap"
    )
    assert swap_gain["truth_index"] == 0
    assert swap_gain["nearest_detection"]["fixed"]["assigned_truth_index"] == 1
    assert swap_gain["nearest_detection"]["roll90"]["distance_px"] == pytest.approx(0.5)
    recovery = scored["overall"]["recovery"]
    assert recovery["pair_primary"]["losses"] == 1
    assert recovery["all"]["gains"] == recovery["all"]["losses"] == 2
    assert recovery["all"]["difference"] == 0
    assert recovery["all"]["exact_paired_p"] is None
    assert "more than one" in recovery["all"]["exact_paired_reason"]
    assert recovery["bright_pair_secondary"]["both_recovered"] == 1
    peer = result["methods"]["photutils_epsf"]["primary_endpoint"]
    assert peer["gains"] == peer["losses"] == 0
    assert peer["exact_paired_p"] == 1


def test_retains_control_fields_and_method_operating_points(study):
    scored = score_rolls(study)["methods"]["torchsky"]
    assert scored["operating_point"] == {
        "fixed": {
            "threshold": 16,
            "false_sources_per_field": 0.25,
            "false_source_point_estimate_within_budget": False,
        },
        "roll90": {
            "threshold": 20,
            "false_sources_per_field": 0,
            "false_source_point_estimate_within_budget": True,
        },
    }
    blank = scored["strata"]["blank"]
    assert blank["rows"] == 1
    assert blank["recovery"]["all"]["truth_sources"] == 0
    assert blank["recovery"]["all"]["recovered"] == {"fixed": 0, "roll90": 0}
    assert blank["recovery"]["all"]["completeness"] == {"fixed": None, "roll90": None}
    assert blank["recovery"]["all"]["exact_paired_p"] is None
    assert blank["metrics"]["false_sources_per_field"]["difference"] == -1
    assert (
        scored["strata"]["asymmetric_single"]["counts"]["difference"][
            "false_companions"
        ]
        == -1
    )
    assert scored["overall"]["metrics"]["mean_fifth_dither_rms_e"]["difference"] == -1
    assert scored["overall"]["counts"]["roll90"]["flux_covariance_exclusions"] == 2
    assert scored["overall"]["metrics"]["flux_68_interval_coverage"]["roll90"] == 1


def test_rejects_changed_truth_when_both_arms_are_valid_catalogs(study):
    path = study / "roll90" / "reference.json"
    reference = json.loads(path.read_bytes())
    reference["rows"]["gain"]["sources"][1]["flux"] += 1
    _write(path, reference)
    with pytest.raises(ValueError, match="same truth rows"):
        score_rolls(study)


def test_rejects_changed_protocol_after_evaluation(study):
    path = study / "protocol.json"
    protocol = json.loads(path.read_bytes())
    protocol["fields"] += 1
    _write(path, protocol)
    with pytest.raises(ValueError, match="shared frozen protocol"):
        score_rolls(study)
