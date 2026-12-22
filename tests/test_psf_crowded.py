import json
from pathlib import Path

import numpy as np
import pytest
from scipy.special import ndtr

from benchmarks.score_psf_science import score_files
from torchsky_harness.subject import sha256


CARD = Path(__file__).resolve().parents[1] / "benchmarks/scorecards/20261128_crowded"


def test_measured_blend_errors_and_calibration_match_frozen_exports():
    reference_path = CARD / "reference.json"
    reference = json.loads(reference_path.read_text())
    subject_path = CARD / "torchsky.json"
    peer_path = CARD / "photutils_epsf.json"
    score = score_files(reference_path, subject_path, peer_path, "photutils_epsf")
    for key in ("input", "split", "protocol"):
        assert reference[f"{key}_sha256"] == sha256(CARD / f"{key}.json")
    rows = reference["rows"]
    assert len({row["block"] for row in rows.values()}) >= 4
    assert all(row["isolated_calibrators"] == 0 for row in rows.values())
    assert score["zero_isolated_calibrators"]["rows"] == len(rows)
    for role, path in (("torchsky", subject_path), ("peer", peer_path)):
        product = json.loads(path.read_text())
        assert product["source_initialization"] == "pixels"
        assert product["source_count_prior"] == "two_sources_per_field"
        fitted = product["rows"]
        assert fitted.keys() == rows.keys()
        ratio_errors = [
            fitted[i]["flux_ratio"] / rows[i]["flux_ratio"] - 1 for i in rows
        ]
        separation_errors = [
            fitted[i]["separation_px"] - rows[i]["separation_px"] for i in rows
        ]
        centroid_errors = [
            (fitted[i]["x_px"] - rows[i]["x_px"]) ** 2
            + (fitted[i]["y_px"] - rows[i]["y_px"]) ** 2
            for i in rows
        ]
        metrics = score["overall"]["metrics"]
        assert metrics["flux_ratio_fractional_bias"][role] == pytest.approx(
            np.mean(ratio_errors)
        )
        assert metrics["separation_bias_px"][role] == pytest.approx(
            np.mean(separation_errors)
        )
        assert metrics["centroid_rmse_px"][role] == pytest.approx(
            np.sqrt(np.mean(centroid_errors))
        )


def test_calibration_and_evaluation_are_blended_and_the_fifth_dither_is_predicted():
    from benchmarks.bench_psf_crowded import simulate_field

    protocol = json.loads((CARD / "protocol.json").read_text())
    split = json.loads((CARD / "split.json").read_text())
    reference = json.loads((CARD / "reference.json").read_text())
    subject = json.loads((CARD / "torchsky.json").read_text())
    control_hashes = json.loads((CARD / "input.json").read_text())["pixel_arrays"]
    assert set(split["calibration"]).isdisjoint(split["evaluation"])
    assert set(control_hashes) == set(split["calibration"] + split["evaluation"])
    assert set(reference["calibration_isolation_audit"]) == set(split["calibration"])
    assert set(reference["rows"]) == set(split["evaluation"])
    contamination = list(reference["calibration_isolation_audit"].values()) + [
        row["contamination_fractions_by_dither"] for row in reference["rows"].values()
    ]
    assert np.asarray(contamination).shape == (20, 5, 2)
    assert np.min(contamination) >= protocol["isolation_rule"]["minimum_fraction"]

    # Evaluate a frozen fit on an unseen translation using an independent
    # integral of each Gaussian over unit-square pixels in detector (x,y).
    psf = subject["psf"]
    widths = np.array(psf["core_sigma_xy_px"])
    halo = psf["halo_sigma_px"]
    fraction = psf["halo_fraction"]
    dither = protocol["held_out_dither_index"]
    shift = np.array(protocol["native_dithers_xy_px"][dither])
    for field_index, field_id in enumerate(split["evaluation"]):
        pixels, _ = simulate_field("evaluation", field_index)
        record = subject["rows"][field_id]
        frame = pixels[dither]
        y, x = np.indices(frame.shape)
        grid = np.stack((x, y), axis=-1)
        prediction = np.full(frame.shape, record["background_electrons"])
        for center, flux in zip(
            record["centers_xy_px"], record["flux_electrons"], strict=True
        ):
            offsets = grid - center - shift
            for weight, sigma in ((1 - fraction, widths), (fraction, halo)):
                mass = ndtr((offsets + 0.5) / sigma) - ndtr((offsets - 0.5) / sigma)
                prediction += flux * weight * mass.prod(axis=-1)
        residual = frame - prediction
        assert np.sqrt(np.mean(residual**2)) == pytest.approx(
            record["held_out_pixel_rms_electrons"]
        )
        assert np.sum(
            (residual / protocol["noise"]["sigma_electrons"]) ** 2
        ) == pytest.approx(record["held_out_pixel_chi2"])
