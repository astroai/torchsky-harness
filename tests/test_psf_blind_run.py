import json
from pathlib import Path

import numpy as np
import pytest
from scipy.special import ndtr

from benchmarks import bench_psf_blind as bench
from torchsky_harness.subject import sha256


CARD = (
    Path(__file__).resolve().parents[1] / "benchmarks/scorecards/20261129_blind_crowded"
)


def read(name):
    return json.loads((CARD / name).read_text())


def test_development_operating_point_requires_both_control_budgets():
    star = {"x_px": 6.0, "y_px": 5.0}
    spurious = {"x_px": 5.0, "y_px": 9.0}
    truth = {
        "one": {"stratum": "asymmetric_single", "sources": [star]},
        "none": {"stratum": "blank", "sources": []},
    }
    one = {"sources": [star], "selection_chi2": 1.0}
    two = {"sources": [star, spurious], "selection_chi2": 0.0}
    zero = {"sources": [], "selection_chi2": 10.0}
    paths = {
        "one": [zero, one, two],
        "none": [zero, {"sources": [spurious], "selection_chi2": 8.5}],
    }
    point = bench.operating_points(paths, truth)
    assert point["threshold"] == 2
    assert point["curve"][0]["asymmetric_single_false_sources"] == 1
    assert point["curve"][0]["blank_false_sources"] == 1


def test_blind_run_uses_frozen_development_and_whole_fields():
    protocol, dev, input_log, split, reference, execution = [
        read(name + ".json")
        for name in (
            "protocol",
            "development",
            "input",
            "split",
            "reference",
            "execution",
        )
    ]
    assert protocol["development_sha256"] == sha256(CARD / "development.json")
    assert set(split["development"]).isdisjoint(split["evaluation"])
    assert set(input_log["pixel_arrays"]) == set(
        split["evaluation"] + split["development"]
    )
    assert set(split["development"]) == dev["input_arrays"].keys()
    assert set(split["evaluation"]) == reference["rows"].keys()
    assert len(split["evaluation"]) == bench.fixture.N_FIELDS["evaluation"]
    assert all(
        input_log["pixel_arrays"][k] == v for k, v in dev["input_arrays"].items()
    )
    for phase in ("development", "evaluation"):
        assert len(
            {input_log["pixel_arrays"][k]["sha256"] for k in split[phase]}
        ) == len(split[phase])
    for key in ("input", "split", "protocol"):
        assert sha256(CARD / f"{key}.json") == reference[key + "_sha256"]
    assert sha256(CARD / "reference.json") == execution["reference_sha256"]
    for tool in bench.METHODS:
        output = read(tool + ".json")
        assert sha256(CARD / f"{tool}.json") == execution["product_sha256"][tool]
        model = protocol["torchsky_psf"] if tool == "torchsky" else tool
        curve = dev["operating_points"][model]["curve"]
        best = min(
            (r for r in curve if r["eligible"]),
            key=lambda r: (-r["matched_sources"], r["false_sources"], r["penalty"]),
        )
        assert output["threshold"] == reference["thresholds"][tool] == best["penalty"]
        assert output["rows"].keys() == reference["rows"].keys()
        for field in output["rows"].values():
            candidates = field["candidate_path"]
            assert any(c["count"] == 0 and c["proposal"] == "blank" for c in candidates)
            winner = min(
                candidates,
                key=lambda c: (
                    c["selection_chi2"] + c["count"] * best["penalty"],
                    c["count"],
                ),
            )
            assert (winner["count"], winner["selection_chi2"], winner["proposal"]) == (
                len(field["sources"]),
                field["selection_chi2"],
                field["proposal"],
            )


def test_blind_fifth_dither_residuals_from_independent_gaussian_integrals():
    fitted = read("torchsky.json")["rows"]
    model = read("protocol.json")["torchsky_psf"]
    calfile = (
        bench.rotated.ROTATED_CALIBRATION_PATH
        if model == "rotated"
        else bench.fixture.CALIBRATION_DIR / "torchsky.json"
    )
    psf = json.loads(calfile.read_text())["psf"]
    core = np.array(psf["core_sigma_xy_px"])
    rho = psf.get("core_rho_xy", 0.0)
    nodes, weights = np.polynomial.legendre.leggauss(12)
    nx, ny = np.meshgrid(nodes / 2, nodes / 2)
    nodes_xy = np.stack((nx.ravel(), ny.ravel()), axis=-1)
    areas = np.outer(weights, weights).ravel() / 4
    halo, fraction = psf["halo_sigma_px"], psf["halo_fraction"]
    shape = (bench.fixture.SIZE, bench.fixture.SIZE)
    y, x = np.indices(shape)
    grid = np.stack([x, y], axis=-1)
    for index in (0, 1, 2, 3, 4, 5):
        pixels, _ = bench.fixture.simulate("evaluation", index)
        field = fitted[f"evaluation-{index:03d}"]
        predicted = np.full(shape, field["background"])
        for source in field["sources"]:
            offset = grid - [source["x_px"], source["y_px"]] - bench.fixture.DITHERS[4]
            standardized = (offset[..., None, :] + nodes_xy) / core
            u, v = standardized[..., 0], standardized[..., 1]
            exponent = (u**2 - 2 * rho * u * v + v**2) / (1 - rho**2)
            density = np.exp(-exponent / 2) / (
                2 * np.pi * core.prod() * np.sqrt(1 - rho**2)
            )
            halo_mass = (
                ndtr((offset + 0.5) / halo) - ndtr((offset - 0.5) / halo)
            ).prod(axis=-1)
            predicted += source["flux"] * (
                (1 - fraction) * (density @ areas) + fraction * halo_mass
            )
        rms = np.sqrt(np.mean((pixels[4] - predicted) ** 2))
        assert rms == pytest.approx(field["fifth_dither_rms_e"], abs=1e-5)
