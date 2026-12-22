import copy
import json

import pytest

from benchmarks.score_psf_science import score_files


def payloads(case, truth, subject, peer_rows, **settings):
    common = dict(
        case=case,
        input_sha256="a" * 64,
        split_sha256="b" * 64,
        protocol_sha256="c" * 64,
    )
    reference = dict(
        common,
        rows={
            str(i): {"block": f"visit{i % 3}", "stratum": "blind", **t}
            for i, t in enumerate(truth)
        },
        **settings,
    )

    def product(name, rows):
        return dict(
            common,
            tool=name,
            version="v1.2",
            source=f"/installed/{name}",
            rows={str(i): p for i, p in enumerate(rows)},
        )

    return [reference, product("torchsky", subject), product("specialist", peer_rows)]


def score(tmp_path, data):
    paths = []
    for name, obj in zip(("ref", "subject", "peer"), data, strict=True):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(obj))
        paths.append(path)
    return score_files(*paths, "specialist")


def test_galaxy_flux_and_astrometry_use_independent_paired_endpoints(tmp_path):
    galaxy = dict(
        flux=100.0,
        east_mas=10.0,
        north_mas=-20.0,
        half_light_radius_arcsec=0.5,
        e1=0.2,
        e2=-0.1,
    )
    truth = [galaxy] * 4
    estimate = [
        dict(
            galaxy,
            flux=100 + sign * 5,
            east_mas=13.0,
            north_mas=-24.0,
            half_light_radius_arcsec=0.55,
            e1=0.23,
            e2=-0.14,
        )
        for sign in (1, -1, 1, -1)
    ]
    data = payloads("extragalactic", truth, estimate, truth)
    metrics = score(tmp_path, data)["overall"]["metrics"]
    for field, expected in {
        "flux_fractional_bias": 0.0,
        "flux_fractional_rmse": 0.05,
        "east_bias_mas": 3.0,
        "north_bias_mas": -4.0,
        "centroid_rmse_mas": 5.0,
        "half_light_radius_fractional_rmse": 0.1,
        "ellipticity_rmse": 0.05,
    }.items():
        assert metrics[field]["difference"] == pytest.approx(expected)
    data[1]["rows"].pop("0")
    with pytest.raises(ValueError, match="complete blind set"):
        score(tmp_path, data)


def test_sbf_flux_metrics_retain_negative_estimates_and_reject_zero_reference(tmp_path):
    truth = [{"fluctuation_flux": 10.0}] * 3
    fitted = [{"fluctuation_flux": value} for value in (-2, 12, 10)]
    data = payloads("surface_brightness_fluctuations", truth, fitted, truth)
    metrics = score(tmp_path, data)["overall"]["metrics"]
    assert metrics["fluctuation_flux_fractional_bias"]["difference"] == pytest.approx(
        -1 / 3
    )
    assert metrics["fluctuation_flux_fractional_rmse"]["difference"] == pytest.approx(
        (1.48 / 3) ** 0.5
    )
    data[0]["rows"]["0"]["fluctuation_flux"] = 0
    with pytest.raises(ValueError, match="positive"):
        score(tmp_path, data)


def test_shear_response_rank_and_cross_terms(tmp_path):
    truth = [
        {"g1": a, "g2": b}
        for a, b in [(-0.02, 0), (0, 0.02), (0.02, 0), (0, -0.02)] * 3
    ]
    measured = [
        {"g1": t["g1"] * 1.2 + t["g2"] * 0.7 + 0.002, "g2": t["g2"] * 0.8}
        for t in truth
    ]
    data = payloads("weak_lensing", truth, measured, truth)
    m = score(tmp_path, data)["overall"]["metrics"]
    assert m["m1"]["difference"] == pytest.approx(0.2)
    assert m["m2"]["torchsky"] == pytest.approx(-0.2)
    assert m["c1"]["torchsky"] == pytest.approx(0.002)
    assert m["g2_to_g1"]["torchsky"] == pytest.approx(0.7)
    assert m["m1"]["paired_cluster_jackknife_95"] == pytest.approx([0.2, 0.2])
    for row in data[0]["rows"].values():
        row["g2"] = row["g1"]
    with pytest.raises(ValueError, match="cannot identify"):
        score(tmp_path, data)


def test_crowded_no_isolation_subgroup(tmp_path):
    truth = {"flux_ratio": 0.2, "separation_px": 0.8, "x_px": 0.5, "y_px": 1}
    data = payloads(
        "crowded_field",
        [dict(truth, isolated_calibrators=n) for n in [0, 0, 2]],
        [dict(truth, flux_ratio=v) for v in [0.22, 0.24, 0.5]],
        [truth] * 3,
    )
    report = score(tmp_path, data)
    m = report["zero_isolated_calibrators"]["metrics"]
    assert m["flux_ratio_fractional_bias"]["difference"] == pytest.approx(0.15)
    assert report["zero_isolated_calibrators"]["rows"] == 2
    assert report["comparator"]["version"] == "v1.2"
    assert len(report["reference"]["sha256"]) == 64

    data[0]["track"] = "zero_isolation"
    with pytest.raises(ValueError, match="zero isolated calibrators"):
        score(tmp_path, data)
    data[0]["rows"]["2"]["isolated_calibrators"] = 0
    for product, mode in zip(data[1:], ("joint_field", "fixed_library"), strict=True):
        product.update(
            source_initialization="pixels",
            source_count_prior="unknown",
            psf_fit=mode,
            psf_prior="library-v1",
        )
    assert (
        score(tmp_path, data)["psf_calibration"]["specialist"]["psf_fit"]
        == "fixed_library"
    )
    data[1]["psf_fit"] = "fixed_library"
    with pytest.raises(ValueError, match="learned from the joint field"):
        score(tmp_path, data)
    data[1].update(psf_fit="joint_field", source_initialization="catalogue")
    with pytest.raises(ValueError, match="initialization from pixels"):
        score(tmp_path, data)
    data[1].update(
        source_initialization="pixels", source_count_prior="two_sources_per_field"
    )
    with pytest.raises(ValueError, match="source-count information"):
        score(tmp_path, data)


def test_ao_measurements(tmp_path):
    truth = dict(strehl=0.25, ee_core=0.2, ee_halo=0.7, flux=100)
    data = payloads(
        "adaptive_optics", [truth], [dict(truth, strehl=0.1, flux=80)], [truth]
    )
    m = score(tmp_path, data)["overall"]["metrics"]
    assert m["strehl_mean_abs_error"]["difference"] == pytest.approx(0.15)
    assert m["flux_fractional_bias"]["torchsky"] == pytest.approx(-0.2)


def test_trail_motion(tmp_path):
    truth = dict(flux=10, x_px=10, y_px=10, vx_px_s=0, vy_px_s=0)
    data = payloads(
        "trails", [truth], [dict(truth, x_px=7, y_px=6, vx_px_s=2)], [truth]
    )
    m = score(tmp_path, data)["overall"]["metrics"]
    assert m["centroid_rmse_px"]["difference"] == 5
    assert m["rate_rmse_px_s"]["difference"] == 2


@pytest.mark.parametrize("case", ["direct_imaging", "low_photon_video"])
def test_empty_fields_misses_duplicates_and_injected_variability(tmp_path, case):
    truth = [
        dict(sources_xy_px=[[0, 0], [1, 0]], amplitude=10, target_e_per_frame=0.1),
        dict(sources_xy_px=[], amplitude=None, target_e_per_frame=0.1),
    ]
    # Both sources can match the first detection, only the first source can
    # match the second. A greedy nearest assignment can lose a legitimate TP.
    ts = [
        dict(
            detections=[[0.4, 0, 2], [-0.6, 0, 2], [-0.61, 0, 3], [9, 9, -1]],
            amplitude=9,
        ),
        dict(detections=[]),
    ]
    peer = [dict(detections=[], amplitude=10), dict(detections=[[3, 3, 1]])]
    data = payloads(
        case,
        truth,
        ts,
        peer,
        match_radius_px=0.65,
        fp_per_field_limit=0.4,
        thresholds={"torchsky": 1, "specialist": 0},
    )
    data[0]["rows"]["1"]["stratum"] = "blank"
    report = score(tmp_path, data)
    metrics = report["overall"]["metrics"]
    assert metrics["completeness"]["difference"] == 1
    assert metrics["false_positives_per_field"]["torchsky"] == 0.5
    assert metrics["false_positives_per_field"]["peer"] == 0.5
    assert not report["overall"]["false_positive_budget_met"]["torchsky"]
    assert report["strata"]["blank"]["metrics"]["completeness"]["difference"] is None
    if case == "low_photon_video":
        assert metrics["amplitude_fractional_bias"]["difference"] == pytest.approx(-0.1)
        assert report["subelectron_per_frame"]["rows"] == 2
    for product in data:
        del product["rows"]["1"]
    with pytest.raises(ValueError, match="blank control"):
        score(tmp_path, data)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("tool", "torchsky"),
        ("input_sha256", "9" * 64),
        ("split_sha256", "9" * 64),
        ("protocol_sha256", "9" * 64),
        ("case", "trails"),
        ("version", ""),
        ("source", ""),
        ("rows", {}),
        ("rows", {"0": {"flux": 3}}),
    ],
)
def test_reject_invalid_paired_evidence(tmp_path, field, bad):
    row = dict(strehl=0.25, ee_core=0.2, ee_halo=0.7, flux=10)
    data = payloads("adaptive_optics", [row], [row], [row])
    data[2][field] = bad
    with pytest.raises(ValueError):
        score(tmp_path, data)


def test_reject_nonfinite_and_duplicate_json_keys(tmp_path):
    row = dict(strehl=0.25, ee_core=0.2, ee_halo=0.7, flux=10)
    bad = copy.copy(row)
    bad["flux"] = float("nan")
    data = payloads("adaptive_optics", [row], [bad], [row])
    with pytest.raises(ValueError, match="finite"):
        score(tmp_path, data)
    ref = tmp_path / "ref.json"
    ref.write_text('{"rows": {}, "rows": {}}')
    with pytest.raises(ValueError, match="duplicate"):
        score_files(
            ref, tmp_path / "subject.json", tmp_path / "peer.json", "specialist"
        )
