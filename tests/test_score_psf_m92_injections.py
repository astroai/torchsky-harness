import json

from benchmarks.score_psf_m92_injections import (
    _blind_rows,
    _forced_rows,
    _summary,
    score,
)


def _star(name, x):
    return {
        "source_id": name,
        "x_px": x,
        "y_px": 0,
        "component": "primary" if x == 0 else "companion",
        "boundary_case": True,
        "primary_core_mask_radius_pixel": 1.5,
        "total_flux_ujy": 12.0,
        "aperture10_flux_ujy_by_dither": [10.0, 10.0],
    }


def _row(x, flux=10):
    return {"x_px": x, "y_px": 0, "flux_ujy": flux}


def test_control_coincidences_and_unmatched_new_sources_remain_visible():
    truth = [_star("existing", 0), _star("new", 2)]
    score = _blind_rows(
        truth, [_row(0.1)], [_row(0.2), _row(2.1), _row(8)], aperture=True
    )
    assert score["control_linked_detections"] == 1
    assert score["new_detections_unmatched_to_injections"] == 1
    assert score["sources"][0]["confounded_by_control"]
    assert not score["sources"][0]["matched_new_detection"]
    assert score["sources"][1]["matched_new_detection"]
    assert _summary(score["sources"])["companions"]["unconfounded_new_matches"] == 1


def test_forced_control_flux_is_subtracted_and_censored_input_stays_missing():
    truth = [_star("existing", 0), _star("new", 2)]
    result = _forced_rows(
        truth, [_row(0.011, 6)], [_row(0.005, 16), _row(2.01, 13)], aperture=True
    )
    assert result[0]["paired_flux_ujy"] == 10
    assert result[1]["paired_flux_ujy"] is None
    assert _summary(result, forced=True)["all"]["n_paired_flux"] == 1


def test_complete_scorer_uses_a_common_unconfounded_set(tmp_path):
    geometry = tmp_path / "patches.json"
    geometry.write_text(
        json.dumps(
            {
                "patches": [
                    {"regions_by_dither": [{"native_center_xy_zero_based": [0, 0]}]}
                ]
            }
        )
    )
    truth = tmp_path / "truth.json"
    truth.write_text(
        json.dumps(
            {
                "sources": [
                    {
                        **_star("x", 0),
                        "patch_index": 0,
                        "native_xy_zero_based_by_dither": [[0, 0]],
                    }
                ]
            }
        )
    )
    methods = ("core_only", "fixed_halo", "joint_halo")
    columns = "\n".join(
        f"{i}. {field}"
        for i, field in enumerate(
            (
                "Extension (zero for base image)",
                "Object X position on reference image",
                "Object Y position on reference image",
                "Object type (1=star)",
                "Photometry quality flag, NIRCAM_F277W",
                "Instrumental ABMAG magnitude, NIRCAM_F277W",
            ),
            1,
        )
    )
    for mode in ("control", "injected"):
        native = tmp_path / "native" / mode
        peer = tmp_path / "peer" / mode
        native.mkdir(parents=True)
        peer.mkdir(parents=True)
        src = [{"native_xy_zero_based_by_dither": [[0, 0]], "flux_ujy": 10}]
        rows = src if mode == "injected" else []
        (native / "blind.json").write_text(
            json.dumps(
                {"patches": [{"methods": {n: {"sources": rows} for n in methods}}]}
            )
        )
        (native / "forced.json").write_text(
            json.dumps({"sources": [_row(0)], "failed_patches": []})
        )
        for tag in ("blind", "forced"):
            (peer / f"m92-{tag}").write_text("1 0.5 0.5 1 0 22.0\n")
            (peer / f"m92-{tag}.columns").write_text(columns)
    product = score(truth, geometry, tmp_path / "native", tmp_path / "peer")
    assert product["common_control_confounded_sources"] == ["x"]
    assert (
        product["blind"]["joint_halo"]["summary"]["all"]["unconfounded_new_matches"]
        == 1
    )
    assert (
        product["blind"]["joint_halo"]["common_unconfounded_summary"]["all"]["truth"]
        == 0
    )
    assert product["forced"]["dolphot"]["summary"]["all"]["n_paired_flux"] == 1
