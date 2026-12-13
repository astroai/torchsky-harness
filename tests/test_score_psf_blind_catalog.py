import json
import math

import pytest

from benchmarks.score_psf_blind_catalog import match_sources, score_catalogs


def star(x, y, flux, **kwargs):
    return {"x_px": x, "y_px": y, "flux": flux, **kwargs}


@pytest.fixture
def products():
    common = {
        "case": "crowded_field",
        "track": "blind_source_search",
        "input_sha256": "a" * 64,
        "split_sha256": "b" * 64,
        "protocol_sha256": "c" * 64,
    }
    pair_stratum = "sep_1_to_2_px_contrast_0.2_to_0.3"
    reference = {
        **common,
        "match_radius_px": 0.8,
        "false_sources_per_field_limit": 0.1,
        "thresholds": {"torchsky": 4, "specialist": 5},
        "rows": {
            field: {"block": field, "stratum": stratum, "sources": sources}
            for field, stratum, sources in (
                ("blank", "blank", []),
                ("single", "asymmetric_single", [star(5, 5, 100)]),
                ("pair", pair_stratum, [star(10, 5, 150), star(11.3, 5, 40)]),
            )
        },
        "encircled_energy": {"radii_px": [1, 2], "values": [0.3, 0.7]},
    }

    def product(tool, rows, energy):
        return {
            **common,
            "tool": tool,
            "version": "1.2",
            "source": f"/installed/{tool}",
            "source_count_prior": "unknown",
            "source_initialization": "pixels",
            "threshold": reference["thresholds"][tool],
            "rows": dict(
                zip(reference["rows"], ({"sources": r} for r in rows), strict=True)
            ),
            "encircled_energy": {"radii_px": [1, 2], "values": energy},
        }

    subject = product(
        "torchsky",
        (
            [star(4, 7, 6, flux_sigma=2)],
            [star(5.3, 5.4, 90, flux_sigma=8), star(8, 7, 4, flux_sigma=None)],
            [star(9.9, 5.2, 165, flux_sigma=15)],
        ),
        [0.4, 0.65],
    )
    peer = product(
        "specialist",
        (
            [],
            [star(5, 5, 100, flux_sigma=10)],
            [star(10, 5, 150, flux_sigma=15), star(11.3, 5, 40, flux_sigma=None)],
        ),
        [0.3, 0.71],
    )
    return reference, subject, peer


def score(tmp_path, products):
    paths = []
    for name, product in zip(("reference", "subject", "peer"), products, strict=True):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(product))
        paths.append(path)
    return score_catalogs(*paths, "specialist")


def test_matching_maximizes_cardinality_first_and_uses_euclidean_distance():
    t = [star(0, 0, 1), star(0.7, 0, 1)]
    d = [star(0.2, 0, 1), star(-0.6, 0, 1), star(2, 0, 1)]
    i, j = match_sources(t, d, 0.8)
    assert (i.tolist(), j.tolist()) == ([0, 1], [1, 0])

    # One assignment has separations 0 and 0.8 pixels. The other has two
    # separations of 0.45 pixels, a higher distance sum but lower squared sum.
    dx = (2 * 0.45**2 - 0.8**2) / (2 * 0.45)
    t = [star(0, 0, 1), star(0.45, 0, 1)]
    d = [star(0, 0, 1), star(dx, math.sqrt(0.45**2 - dx**2), 1)]
    i, j = match_sources(t, d, 0.81)
    assert (i.tolist(), j.tolist()) == ([0, 1], [0, 1])

    # Exercise the transposed assignment and exact matching radius.
    i, j = match_sources([star(1, 0, 1), star(3, 0, 1)], [star(0, 0, 1)], 1)
    assert (i.tolist(), j.tolist()) == ([0], [0])
    assert all(values.size == 0 for values in match_sources([], d, 0.8))
    assert all(values.size == 0 for values in match_sources(t, [], 0.8))


def test_scores_count_controls_and_retain_a_negative_discovery_result(
    tmp_path, products
):
    result = score(tmp_path, products)
    assert result["track"] == "blind_source_search"
    assert result["subject"]["source_count_prior"] == "unknown"
    assert result["comparator"]["threshold"] == 5
    assert len(result["reference"]["sha256"]) == 64
    overall = result["overall"]
    metrics = overall["metrics"]
    assert (
        overall["rows"]
        == overall["truth_sources"]
        == overall["independent_blocks"]
        == 3
    )
    assert overall["counts"]["torchsky"]["missed"] == 1
    assert overall["counts"]["torchsky"]["spurious"] == 2
    assert overall["counts"]["difference"]["spurious"] == 2
    assert overall["counts"]["torchsky"]["false_companions"] == 1
    assert overall["counts"]["torchsky"]["missed_fainter_pair_stars"] == 1
    assert overall["false_source_point_estimate_within_budget"] == {
        "torchsky": False,
        "peer": True,
    }
    assert metrics["completeness"]["torchsky"] == pytest.approx(2 / 3)
    fp = metrics["false_sources_per_field"]
    assert fp["difference"] == pytest.approx(2 / 3)
    assert fp["paired_cluster_jackknife_95"] == pytest.approx(
        [2 / 3 - 1.96 / 3, 2 / 3 + 1.96 / 3]
    )
    assert metrics["centroid_x_bias_px"]["torchsky"] == pytest.approx(0.1)
    assert metrics["centroid_y_bias_px"]["torchsky"] == pytest.approx(0.3)
    assert metrics["centroid_radial_mean_px"]["torchsky"] == pytest.approx(
        (0.5 + math.sqrt(0.05)) / 2
    )
    assert metrics["centroid_radial_rmse_px"]["torchsky"] == pytest.approx(
        math.sqrt(0.15)
    )
    assert metrics["flux_fractional_bias"]["torchsky"] == pytest.approx(0)
    assert metrics["flux_fractional_rmse"]["torchsky"] == pytest.approx(0.1)
    coverage = metrics["flux_68_interval_coverage"]
    assert coverage["denominator"]["torchsky"] == coverage["denominator"]["peer"] == 2
    assert coverage["torchsky"] == 0.5
    assert coverage["peer"] == 1
    assert overall["counts"]["peer"]["flux_covariance_exclusions"] == 1
    assert overall["counts"]["torchsky"]["flux_covariance_exclusions"] == 0

    strata = result["strata"]
    assert strata["blank"]["metrics"]["completeness"]["torchsky"] is None
    assert strata["blank"]["metrics"]["false_sources_per_field"]["torchsky"] == 1
    assert (
        strata["asymmetric_single"]["metrics"]["false_companions_per_single_field"][
            "torchsky"
        ]
        == 1
    )
    fainter = strata["sep_1_to_2_px_contrast_0.2_to_0.3"]["metrics"][
        "fainter_pair_star_completeness"
    ]
    assert fainter["difference"] == -1
    assert fainter["paired_cluster_jackknife_95"] is None
    energy = result["encircled_energy"]
    assert energy["radii_px"] == [1, 2]
    assert energy["residual_vs_reference"]["torchsky"] == pytest.approx([0.1, -0.05])
    assert energy["residual_vs_reference"]["peer"] == pytest.approx([0, 0.01])


def test_zero_detections_preserve_counts_and_metric_limits(tmp_path, products):
    reference, subject, peer = products
    reference["rows"]["pair"]["block"] = reference["rows"]["single"]["block"]
    for catalog in (subject, peer):
        for row in catalog["rows"].values():
            row["sources"] = []
    overall = score(tmp_path, products)["overall"]
    assert overall["independent_blocks"] == 2
    assert overall["counts"]["torchsky"]["missed"] == 3
    assert overall["counts"]["torchsky"]["spurious"] == 0
    assert overall["metrics"]["completeness"]["torchsky"] == 0
    assert overall["metrics"]["false_sources_per_field"]["denominator"]["torchsky"] == 3
    assert overall["metrics"]["centroid_x_bias_px"]["torchsky"] is None
    assert overall["metrics"]["flux_68_interval_coverage"]["unavailable_reason"]


@pytest.mark.parametrize(
    ("target", "key", "value", "message"),
    (
        (1, "threshold", 5, "frozen value"),
        (1, "source_count_prior", "two_per_field", "unknown source count"),
        (1, "source_initialization", "labels", "from pixels"),
        (2, "split_sha256", "c" * 64, "split_sha256 differs"),
        (2, "track", "zero_isolation", "track differs"),
        (2, "rows", {}, "complete blind set"),
        (
            2,
            "encircled_energy",
            {"radii_px": [1, 3], "values": [0.3, 0.7]},
            "radii differ",
        ),
    ),
)
def test_rejects_mismatched_frozen_products(
    tmp_path, products, target, key, value, message
):
    products[target][key] = value
    with pytest.raises(ValueError, match=message):
        score(tmp_path, products)


def test_rejects_invalid_source_records(tmp_path, products):
    fitted = products[1]["rows"]["single"]["sources"][0]
    fitted["flux_sigma"] = 0
    with pytest.raises(ValueError, match="flux_sigma must be positive or null"):
        score(tmp_path, products)
    del fitted["flux_sigma"]
    with pytest.raises(ValueError, match="explicit null"):
        score(tmp_path, products)
    fitted.update(flux_sigma=None, x_px=float("nan"))
    with pytest.raises(ValueError, match="x_px must be a finite number"):
        score(tmp_path, products)


def test_required_controls(tmp_path, products):
    reference = products[0]
    reference["rows"]["single"]["stratum"] = "unlabelled"
    with pytest.raises(ValueError, match="requires blank and asymmetric_single"):
        score(tmp_path, products)
    reference["rows"]["pair"]["stratum"] = "asymmetric_single"
    with pytest.raises(ValueError, match="exactly one truth source"):
        score(tmp_path, products)
