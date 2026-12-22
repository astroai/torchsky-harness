import json
from pathlib import Path
import sys

import numpy as np
import pytest

from benchmarks.run_psf_comparisons import run_recipe
from benchmarks.score_psf_campaign import (
    DIAGNOSTICS,
    load_inventory,
    main,
    score_campaign,
)
from torchsky_harness.subject import sha256


INVENTORY = (
    Path(__file__).resolve().parents[1]
    / "campaigns/continuous_sky/psf_comparisons.toml"
)


def dump(path, data):
    path.write_text(json.dumps(data))
    return path


def test_current_inventory_keeps_specialists_and_missing_science_visible():
    expected = {
        "weak_lensing": {
            "piff",
            "psfex",
            "mccd",
            "wavediff",
            "rca",
            "hsc_autoencoder_gp",
        },
        "extragalactic": {
            "sourcextractorpp",
            "piff",
            "psfex",
            "mccd",
            "wavediff",
            "astrophot",
        },
        "stellar_psf": {"astrophot", "autoprof", "hstpsf"},
        "galaxy_profiles": {"autoprof"},
        "psf_posterior": {"hstpsf"},
        "structured_background": {"astro_background_modeling"},
        "surface_brightness_fluctuations": {"fast_sbf"},
        "crowded_field": {
            "astrophot",
            "daophot",
            "dophot",
            "dolphot",
            "photutils_epsf",
            "shopt",
            "hst1pass",
            "scarlet",
            "magain",
            "crowded_dictionary",
            "empirical_epsf",
            "sourcextractorpp",
            "iraf_daophot",
            "piff",
            "psfex",
            "crowdsource",
        },
        "adaptive_optics": {"tiptorch", "prime", "veran"},
        "direct_imaging": {"paco", "pyklip"},
        "trails": {"trippy_tsf", "trippy_pill"},
        "low_photon_video": {
            "dancecam",
            "torchmfbd",
            "registered_stack",
            "lucky_imaging",
        },
        "optical_propagation": {
            "dlux",
            "torchoptics",
            "poppy",
            "stpsf",
            "tiny_tim",
            "amigo",
        },
        "chromatic_response": {"galsim", "chroma", "lambda_rca"},
        "atmospheric_field": {"psfent", "hcipy", "p3", "oopao"},
        "detector_response": {
            "galsim",
            "stpsf",
            "calacs_cte",
            "jwst_detector1",
            "pyxel",
        },
        "extended_wings": {"elderflower"},
        "radio_interferometry": {
            "casa",
            "wsclean",
            "ddfacet",
            "everybeam",
            "eidos",
            "codex_africanus",
            "rascil",
            "purify",
            "resolve",
            "wgridder",
            "polyclean",
        },
        "event_response": {"marx", "saotrace_chart", "sixte", "fermitools"},
        "microscopy_transfer": {
            "uipsf",
            "chromatix",
            "psf_generator",
            "neural_aberration_fields",
            "blind_neural_field",
            "lunar",
            "deepblur",
        },
    }
    matrix = load_inventory(INVENTORY)
    for case, tools in expected.items():
        assert tools <= {peer for family, peer in matrix if family == case}
    result = score_campaign(INVENTORY)
    measured = {
        (row["case"], row["tool"], row["track"])
        for row in result["comparisons"]
        if row["status"] == "scored"
    }
    assert {
        ("epsf_gaussian_contract", "photutils", "dithered_binary"),
        ("crowded_field", "photutils_epsf", "zero_isolation"),
        ("crowded_field", "photutils_epsf", "blind_source_search"),
        ("trails", "trippy_tsf", "injected_trails"),
        ("trails", "trippy_pill", "injected_trails"),
        ("low_photon_video", "lucky_imaging", "simulated_bursts"),
        ("low_photon_video", "registered_stack", "simulated_bursts"),
        ("optical_propagation", "poppy", "fraunhofer_common_grid"),
        ("optical_propagation", "poppy", "fresnel_common_grid"),
        ("chromatic_response", "galsim", "common_grid"),
    } <= measured
    assert result["counts"]["invalid"] == 0
    assert not result["all_selected_scored"]
    assert not result["all_required_scored"]
    assert result["counts"]["missing"] > 0
    extreme = score_campaign(INVENTORY, track="extreme_ao_stars")
    assert {row["tool"] for row in extreme["comparisons"]} == {"tiptorch", "prime"}


def test_native_crowded_search_peers_remain_required_and_distinct():
    report = score_campaign(INVENTORY, case="crowded_field")
    required = {
        (r["tool"], r["track"]) for r in report["comparisons"] if not r.get("optional")
    }
    for peer in ("daophot", "dophot", "dolphot", "crowdsource"):
        assert (peer, "blind_source_search") in required
    assert ("daophot", "forced_blends") in required
    assert ("dolphot", "forced_blends") in required
    assert ("iraf_daophot", "blind_source_search") not in required


def test_optional_iraf_tracks_remain_visible_without_blocking_coverage():
    report = score_campaign(INVENTORY, tool="iraf_daophot")
    assert report["counts"] == {"scored": 0, "missing": 2, "invalid": 0}
    assert all(row["optional"] for row in report["comparisons"])
    assert not report["all_selected_scored"]
    assert report["all_required_scored"]
    assert main(["--inventory", str(INVENTORY), "--tool", "iraf_daophot"]) == 0


def test_sourcextractor_has_distinct_galaxy_and_crowded_tracks():
    report = score_campaign(INVENTORY, tool="sourcextractorpp")
    actual = {
        (row["case"], row["track"], row["status"]) for row in report["comparisons"]
    }
    assert actual == {
        ("extragalactic", "single_band_galaxy_measurements", "scored"),
        ("extragalactic", "forced_galaxy_measurements", "missing"),
        ("extragalactic", "reserved_galaxy_diagnostics", "missing"),
        ("crowded_field", "blind_source_search", "missing"),
    }


def test_single_band_galaxies_do_not_close_multiband_or_mosaic_requirements():
    report = score_campaign(INVENTORY, case="extragalactic")
    measured = {
        (row["tool"], row["track"]): row["result"]
        for row in report["comparisons"]
        if row["status"] == "scored"
    }
    assert set(measured) == {
        (tool, "single_band_galaxy_measurements")
        for tool in ("psfex", "piff", "sourcextractorpp")
    }
    for result in measured.values():
        assert result["overall"]["rows"] == 324
        assert result["overall"]["independent_blocks"] == 4
        assert set(result["strata"]) == {"compact", "resolved"}
        assert result["overall"]["metrics"]["centroid_rmse_mas"][
            "paired_cluster_jackknife_95"
        ]
    assert report["counts"]["missing"] == 13


def test_poppy_optical_tracks_score_parity_and_fresnel_approximation_separately():
    report = score_campaign(INVENTORY, case="optical_propagation", tool="poppy")
    rows = {row["track"]: row for row in report["comparisons"]}
    measured = rows["fraunhofer_common_grid"]
    assert measured["status"] == "scored"
    channel = measured["result"]["channels"]["pixel_flux_fraction"]
    assert channel["sample_count"] == 4 * 64 * 64
    assert channel["max_absolute_difference"] <= 2e-12
    assert channel["torchsky_vs_reference"]["max_absolute_difference"] <= 2e-12
    assert channel["peer_vs_reference"]["max_absolute_difference"] <= 2e-12
    measured = rows["fresnel_common_grid"]
    assert measured["status"] == "scored"
    channel = measured["result"]["channels"]["pixel_flux_fraction"]
    assert channel["sample_count"] == 4 * 80 * 80
    assert channel["torchsky_vs_reference"]["max_absolute_difference"] < 2e-13
    assert channel["peer_vs_reference"]["rmse"] > 1e-5


def test_component_uses_common_coordinates_units_and_verified_array_contents(tmp_path):
    family, tool = "chromatic_response", "galsim"
    common = {
        "case": family,
        "track": "common_grid",
        "split_sha256": "a" * 64,
        "protocol_sha256": "b" * 64,
        "input_sha256": "c" * 64,
    }
    layout = {"unit": "electron", "grid_sha256": "d" * 64, "shape": [2]}
    name = "expected_electrons"
    dump(tmp_path / "ref.json", {**common, "channels": {name: layout}})
    for method, flux in (("torchsky", [3.0, 7.0]), (tool, [1.0, 9.0])):
        path = tmp_path / (method + ".npy")
        np.save(path, flux)
        dump(
            tmp_path / (method + ".json"),
            {
                **common,
                "tool": method,
                "version": "test",
                "source": "test fixture",
                "channels": {name: dict(layout, path=path.name, sha256=sha256(path))},
            },
        )
    batch = {
        "case": family,
        "track": "common_grid",
        "reference": "ref.json",
        "subject": "torchsky.json",
        "comparators": {tool: "galsim.json"},
    }
    runs = dump(tmp_path / "runs.json", {"batches": [batch]})
    report = score_campaign(INVENTORY, runs, case=family, tool=tool)
    assert report["all_selected_scored"]
    channel = report["comparisons"][0]["result"]["channels"][name]
    assert (channel["rmse"], channel["bias"]) == (2, 0)
    duplicate = dump(tmp_path / "dupes.json", {"batches": [batch, batch]})
    with pytest.raises(ValueError, match="duplicate comparison"):
        score_campaign(INVENTORY, duplicate, case=family, tool=tool)
    np.save(tmp_path / "galsim.npy", [3.0, 7.0])
    report = score_campaign(INVENTORY, runs, case=family, tool=tool)
    assert report["counts"]["invalid"] == 1
    assert "hash mismatch" in report["comparisons"][0]["reason"]


def test_diagnostic_requires_independent_truth(tmp_path):
    common = {
        "case": "weak_lensing",
        "input_sha256": "a" * 64,
        "protocol_sha256": "b" * 64,
        "split_sha256": "c" * 64,
    }
    track, names = DIAGNOSTICS["weak_lensing"]
    array = tmp_path / "values.npy"
    np.save(array, np.zeros(3))
    layout = {"unit": "dimensionless", "grid_sha256": "e" * 64, "shape": [3]}
    channel = dict(layout, path=array.name, sha256=sha256(array))
    ref = {
        **common,
        "track": track,
        "channels": {n: dict(layout, truth=channel) for n in names},
    }
    dump(tmp_path / "reference.json", ref)
    for method in ("torchsky", "piff"):
        dump(
            tmp_path / (method + ".json"),
            {
                **common,
                "tool": method,
                "version": "test",
                "source": "test fixture",
                "channels": dict.fromkeys(names, channel),
            },
        )
    runs = dump(
        tmp_path / "runs.json",
        {
            "batches": [
                {
                    "case": "weak_lensing",
                    "track": track,
                    "reference": "reference.json",
                    "subject": "torchsky.json",
                    "comparators": {"piff": "piff.json"},
                }
            ]
        },
    )

    def compute():
        result = score_campaign(INVENTORY, runs, "weak_lensing", "piff")
        return next(r for r in result["comparisons"] if r["track"] == track)

    row = compute()
    assert (
        row["result"]["channels"]["rho_statistics"]["torchsky_vs_reference"]["rmse"]
        == 0
    )
    del ref["channels"][names[0]]["truth"]
    dump(tmp_path / "reference.json", ref)
    assert compute()["status"] == "invalid"


def test_recipe_runs_separate_processes_and_scores_only_exported_products(tmp_path):
    controls = {
        k: dump(tmp_path / k, {"fixture": k}) for k in ("input", "split", "protocol")
    }
    dump(
        controls["protocol"],
        {"method_versions": {"torchsky": "test", "trippy_pill": "test"}},
    )
    hashes = {k + "_sha256": sha256(path) for k, path in controls.items()}
    truth = {"x_px": 1.0, "y_px": 0.0, "flux": 20.0, "vx_px_s": 0.0, "vy_px_s": -1.0}
    dump(
        tmp_path / "reference",
        {
            "case": "trails",
            "track": "injected_trails",
            **hashes,
            "rows": {"trail": {**truth, "block": "1", "stratum": "linear"}},
        },
    )
    # A subprocess fixture exercises the adapter protocol. It is never a peer result.
    script = tmp_path / "export.py"
    script.write_text(
        "import sys, json\nfrom pathlib import Path\n"
        "product = json.loads(sys.argv[1])\nPath(sys.argv[-1]).write_text(json.dumps(product))\n"
    )
    recipe = {
        "case": "trails",
        "track": "injected_trails",
        "reference": "reference",
        **{k: p.name for k, p in controls.items()},
        "methods": {},
    }
    for tool in ("torchsky", "trippy_pill"):
        product = {
            "case": "trails",
            "tool": tool,
            "version": "test",
            "source": str(script),
            **hashes,
            "rows": {"trail": truth},
        }
        recipe["methods"][tool] = [
            sys.executable,
            str(script),
            json.dumps(product),
            "{input}",
            "{split}",
            "{protocol}",
            "{product}",
        ]
    path = dump(tmp_path / "recipe.json", recipe)
    assert run_recipe(path, tmp_path / "pass", INVENTORY)
    recipe["methods"]["trippy_pill"][2] = recipe["methods"]["trippy_pill"][2].replace(
        '"version": "test"', '"version": "other"'
    )
    assert not run_recipe(dump(path, recipe), tmp_path / "unmatched_version", INVENTORY)
    error = json.loads((tmp_path / "unmatched_version/execution.json").read_text())
    assert (
        "different tool, version or case" in error["methods"]["trippy_pill"]["reason"]
    )
    recipe["methods"]["trippy_pill"][0] = str(tmp_path / "missing-executable")
    assert not run_recipe(dump(path, recipe), tmp_path / "fail", INVENTORY)
    assert (
        json.loads((tmp_path / "fail/execution.json").read_text())["methods"][
            "trippy_pill"
        ]["status"]
        == "failed"
    )


def test_low_photon_track_needs_scientific_targets_in_the_low_count_subset(tmp_path):
    case, tool, track = "low_photon_video", "dancecam", "simulated_bursts"
    common = dict(
        case=case,
        input_sha256="a" * 64,
        split_sha256="b" * 64,
        protocol_sha256="c" * 64,
    )
    reference = dict(
        **common,
        track=track,
        match_radius_px=1.0,
        fp_per_field_limit=1.0,
        thresholds={"torchsky": 1.0, tool: 1.0},
        rows={
            "signal": dict(
                block="one",
                stratum="bright",
                sources_xy_px=[[0, 0]],
                amplitude=2.0,
                target_e_per_frame=10.0,
            ),
            "empty": dict(
                block="two",
                stratum="faint",
                sources_xy_px=[],
                amplitude=None,
                target_e_per_frame=0.1,
            ),
        },
    )
    dump(tmp_path / "truth.json", reference)
    for method in ("torchsky", tool):
        dump(
            tmp_path / (method + ".json"),
            dict(
                **common,
                version="test",
                source="fixture",
                tool=method,
                rows={
                    "signal": dict(detections=[[0.0, 0.0, 2.0]], amplitude=2.0),
                    "empty": dict(detections=[]),
                },
            ),
        )
    index = dump(
        tmp_path / "index.json",
        {
            "batches": [
                dict(
                    case=case,
                    track=track,
                    reference="truth.json",
                    subject="torchsky.json",
                    comparators={tool: tool + ".json"},
                )
            ]
        },
    )
    result = score_campaign(INVENTORY, index, case, tool)
    assert result["counts"]["invalid"] == 1
    assert "subelectron-per-frame" in next(
        r["reason"] for r in result["comparisons"] if r["track"] == track
    )


@pytest.mark.parametrize(
    ("tool", "tracks"),
    [
        (
            "astrophot",
            {
                "single_band_galaxy_measurements",
                "forced_galaxy_measurements",
                "reserved_galaxy_diagnostics",
                "forced_blends",
                "native_calibration_stars",
                "acs_wfc_f814w",
            },
        ),
        ("autoprof", {"native_calibration_stars", "forced_isophotes"}),
        (
            "astro_background_modeling",
            {"fixed_map_injections", "refit_blended_injections"},
        ),
        (
            "hstpsf",
            {
                "acs_wfc_f814w",
                "acs_wfc_f814w_injections",
                "acs_wfc_f814w_withheld_pixels",
            },
        ),
    ],
)
def test_profile_and_posterior_comparisons_have_distinct_required_products(
    tmp_path, tool, tracks
):
    runs = dump(tmp_path / "empty.json", {"batches": []})
    report = score_campaign(INVENTORY, runs, tool=tool)
    assert {r["track"] for r in report["comparisons"]} == tracks
    assert report["counts"] == {"scored": 0, "missing": len(tracks), "invalid": 0}
    assert not report["all_required_scored"]


def test_posterior_uses_hidden_targets_and_scores_distributions(tmp_path):
    family = "psf_posterior"
    track = "acs_wfc_f814w_injections"
    name = "native_pixel_electrons"
    common = dict(
        case=family,
        track=track,
        split_sha256="a" * 64,
        input_sha256="b" * 64,
        protocol_sha256="c" * 64,
    )
    grid = dict(unit="electron", grid_sha256="d" * 64)

    def array(tool, values):
        path = tmp_path / f"{tool}.npy"
        np.save(path, values)
        return dict(**grid, path=path.name, sha256=sha256(path))

    target = np.array([1.0, 4.0, 2.0])
    samples = np.array(
        [[2.0, 0.0, 1.0, 1.0], [6.0, 4.0, 5.0, 3.0], [3.0, 6.0, 8.0, 4.0]]
    )
    layout = dict(
        **grid,
        shape=[3],
        draw_count=4,
        truth=array("hidden", target),
        strata=[
            dict(label="bright", pixel_count=2),
            dict(label="masked", pixel_count=1),
        ],
    )
    ref = dict(**common, channels={name: layout})
    runs = dump(
        tmp_path / "runs.json",
        dict(
            batches=[
                dict(
                    case=family,
                    track=track,
                    reference="ref.json",
                    subject="torchsky.json",
                    comparators={"hstpsf": "hstpsf.json"},
                )
            ]
        ),
    )

    def product(tool, values, *, forecast="draws", **changes):
        data = dict(
            **common,
            tool=tool,
            source="fixture",
            version="test",
            channels={name: dict(array(tool, values), format=forecast)},
        )
        dump(tmp_path / f"{tool}.json", {**data, **changes})

    def score():
        dump(tmp_path / "ref.json", ref)
        result = score_campaign(
            INVENTORY, runs, case=family, tool="hstpsf", track=track
        )
        return result["comparisons"][0]

    product("torchsky", samples)
    product("hstpsf", samples[:, ::-1])
    row = score()
    assert row["status"] == "scored"
    channel = row["result"]["channels"][name]
    actual = channel["torchsky_vs_reference"]
    assert actual == channel["peer_vs_reference"]
    # Independent quadratic pairwise energy formula for the empirical CRPS.
    expected = (
        np.abs(samples - target[:, None]).mean()
        - 0.5 * np.abs(samples[:, :, None] - samples[:, None, :]).mean()
    )
    assert actual["crps"] == pytest.approx(expected)
    assert actual["mean_rmse"] == pytest.approx(
        np.sqrt(np.mean((samples.mean(1) - target) ** 2))
    )
    assert actual["coverage_90"] == pytest.approx(2 / 3)
    assert actual["strata"]["masked"]["coverage_90"] == 0
    assert actual["strata"]["bright"]["mean_width_90"] == pytest.approx(2.2)
    for bad in (
        samples.mean(1),
        samples[:, :-1],
        samples.T,
        np.full_like(samples, np.nan),
    ):
        product("hstpsf", bad)
        assert score()["status"] == "invalid"
    product("hstpsf", samples, track="acs_wfc_f814w_withheld_pixels")
    assert score()["status"] == "invalid"
    product("hstpsf", samples)
    layout["unit"] = "adu"
    assert score()["status"] == "invalid"
    layout["unit"] = "electron"
    layout["strata"][0]["pixel_count"] = 1
    assert score()["status"] == "invalid"
    layout["strata"][0]["pixel_count"] = 2
    layout["torchsky_format"] = "mean_interval_90"
    predictions = np.array([[1, 0, 2], [3, 2, 3], [4, 3, 5]])
    product("torchsky", predictions)
    assert score()["status"] == "invalid"
    product("torchsky", predictions, forecast="mean_interval_90")
    channel = score()["result"]["channels"][name]
    direct = channel["torchsky_vs_reference"]
    assert direct["crps"] is None and direct["crps_unavailable"]
    assert direct["mean_rmse"] == pytest.approx(np.sqrt(5 / 3))
    assert direct["coverage_90"] == pytest.approx(1 / 3)
    assert direct["interval_score_90"] == pytest.approx((2 + 21 + 22) / 3)
    assert direct["strata"]["masked"]["interval_score_90"] == 22
    assert channel["peer_vs_reference"] == actual
    product("hstpsf", predictions, forecast="mean_interval_90")
    assert score()["status"] == "invalid"
    product("hstpsf", samples)
    for bad in (predictions[:, [0, 2, 1]], predictions[:, 0], samples):
        product("torchsky", bad, forecast="mean_interval_90")
        assert score()["status"] == "invalid"
    layout["torchsky_format"] = "other"
    assert score()["status"] == "invalid"
    del layout["torchsky_format"]
    product("torchsky", samples)
    del layout["truth"]
    assert score()["status"] == "invalid"


@pytest.mark.parametrize(
    "case,tool,track",
    [
        ("stellar_psf", "astrophot", "native_calibration_stars"),
        ("stellar_psf", "autoprof", "native_calibration_stars"),
        ("stellar_psf", "hstpsf", "acs_wfc_f814w"),
        ("galaxy_profiles", "autoprof", "forced_isophotes"),
        ("structured_background", "astro_background_modeling", "fixed_map_injections"),
        (
            "structured_background",
            "astro_background_modeling",
            "refit_blended_injections",
        ),
    ],
)
def test_profile_components_require_truth_on_the_correct_track(
    tmp_path, case, tool, track
):
    common = dict(
        case=case,
        track=track,
        split_sha256="a" * 64,
        protocol_sha256="b" * 64,
        input_sha256="c" * 64,
    )
    channels = load_inventory(INVENTORY)[case, tool]["channels"]
    layout = dict(shape=[2], unit="fixture", grid_sha256="e" * 64)

    def arrays(method, values):
        path = tmp_path / f"{method}.npy"
        np.save(path, values)
        return {
            name: dict(**layout, path=path.name, sha256=sha256(path))
            for name in channels
        }

    truth = arrays("truth", [0.2, 0.5])
    ref = {name: dict(**layout, truth=truth[name]) for name in channels}

    def product(method, values, product_track):
        dump(
            tmp_path / f"{method}.json",
            {
                **common,
                "track": product_track,
                "tool": method,
                "version": "test",
                "source": "fixture",
                "channels": arrays(method, values),
            },
        )

    product("torchsky", [0.2, 0.5], track)
    product(tool, [0.1, 0.4], track)
    runs = dump(
        tmp_path / "runs.json",
        {
            "batches": [
                dict(
                    case=case,
                    track=track,
                    reference="ref.json",
                    subject="torchsky.json",
                    comparators={tool: f"{tool}.json"},
                )
            ]
        },
    )

    def score():
        dump(tmp_path / "ref.json", dict(**common, channels=ref))
        return score_campaign(INVENTORY, runs, case=case, tool=tool, track=track)[
            "comparisons"
        ][0]

    for values in score()["result"]["channels"].values():
        assert values["peer_vs_reference"]["rmse"] == pytest.approx(0.1)
        assert values["torchsky_vs_reference"]["rmse"] == 0
    product(tool, [0.1, 0.4], "other")
    assert score()["status"] == "invalid"
    product(tool, [0.1, 0.4], track)
    del ref[channels[0]]["truth"]
    assert score()["status"] == "invalid"
