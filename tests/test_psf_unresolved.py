"""Controls for discovery, real-data calibration and isolated galaxy photometry."""

import gzip
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from benchmarks import bench_psf_decam_unresolved as decam
from benchmarks import bench_psf_decam_unresolved_transfer as transfer
from benchmarks import bench_psf_unresolved as study
from benchmarks import bench_psf_unresolved_galaxies as galaxies
from benchmarks import bench_psf_unresolved_transfer as hybrid
from benchmarks import score_psf_unresolved as paired
from torchsky_harness.subject import sha256

SCORES = Path(__file__).resolve().parents[1] / "benchmarks/scorecards"
ROOT = SCORES / "20261212_psf_unresolved"
ORIGINAL = SCORES / "20261212_psf_residual_learning/decam"


def read(path):
    return json.loads((ROOT / path).read_text())


def unpack(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def test_trace_matches_explicit_moving_psfs_with_edge_and_unequal_weights():
    rng = np.random.default_rng(457)
    profile = torch.from_numpy(rng.random((2, 21, 21)))
    profile /= profile.sum((1, 2), keepdim=True)
    q = torch.linalg.qr(torch.from_numpy(rng.normal(size=(2, 441, 7)))).Q
    root = torch.from_numpy(rng.uniform(0.02, 2, size=(2, 441)))
    expected = []
    for p, a, w in zip(profile, q, root, strict=True):
        response = decam.ShiftedProfile(p)
        matrix = response(decam.PIXELS.reshape(-1, 1, 2) - decam.CELLS) * w[:, None]
        residual = matrix - a @ (a.T @ matrix)
        expected.append(residual.square().sum())
    torch.testing.assert_close(
        decam.trace_response(profile, root, q), torch.stack(expected)
    )


def test_calibration_never_uses_held_or_incomplete_stamps():
    rng = np.random.default_rng(90)
    stars = dict(
        mesh=rng.normal(size=(6, 21, 21)),
        weight=np.ones((6, 21, 21)),
        held=np.array([0, 1, 0, 1, 0, 0], dtype=bool),
    )
    p = rng.uniform(0.1, 1, size=(6, 21, 21))
    stars["weight"][5, 0, 0] = 0
    before = decam.calibrate(stars, p)
    for a in (stars["mesh"], p):
        a[[1, 3, 5]] = np.nan
    assert before["count"] == 3
    assert before == decam.calibrate(stars, p)


def test_discovery_and_matched_false_alarm_scores():
    data = read("discovery.json")
    audit = read("paired.json")
    assert audit["parent_sha256"] == sha256(ROOT / "discovery.json")
    assert data["per_split"] == 128
    for key, score in data["scores"].items():
        train, null, signal = [
            data["draws"][part][key] for part in ("calibration", "null", "signal")
        ]
        assert len(train) == len(null) == len(signal) == data["per_split"]
        assert study.summarize(train, null, signal) == pytest.approx(score)
        assert score["correct"] + score["wrong"] + score["missed"] == len(signal)
        actual = 0
        for row in signal:
            if (
                row["distance"] is not None
                and row["distance"] <= 0.75
                and row["gain"] > score["cut"]
            ):
                actual += 1
        assert score["correct"] == actual
        family, model = key.split("_")
        for point in audit["results"][family]["empirical_curve"]:
            k = point["false"]
            cutoff = sorted(null, reverse=True)[k]
            assert point[model] == sum(
                row["distance"] is not None
                and row["distance"] <= 0.75
                and row["gain"] > cutoff
                for row in signal
            )
    assert audit["results"] == paired.paired(data)["results"]


def test_equal_alarm_point_never_counts_a_wrong_location():
    draws = dict(
        null={"a": [1, 2, 3, 4]},
        signal={
            "a": [
                dict(gain=4, distance=0),
                dict(gain=10, distance=1),
                dict(gain=3, distance=0),
                dict(gain=5, distance=None),
            ]
        },
    )
    assert paired.point(draws, "a", np.arange(4), np.arange(4), 1) == (1, 1)


def test_real_stars_repeat_flux_and_variance():
    report = read("decam/scores.json")
    parent = unpack(ORIGINAL / "matched.json.gz")
    data = unpack(ROOT / "decam/matched.json.gz")
    assert report["parent_sha256"] == sha256(ORIGINAL / "scores.json")
    assert report["matched_sha256"] == sha256(ROOT / "decam/matched.json.gz")
    assert len(report["training"]) == 122
    assert sum(v["count"] for v in report["training"].values()) == 11712
    for k in ("first", "second"):
        assert parent[k] == data[k]
        assert len({i[0] for i in data[k]}) == 61
    for key, arm in data["measurements"].items():
        for method, rows in arm.items():
            values = np.asarray(rows)
            assert values.shape == (301, 2, 2)
            f = values[:, :, 0]
            assert (values[:, :, 1] > 0).all()
            if key == "torchsky_mesh" and method == "independent":
                np.testing.assert_allclose(
                    f, parent["flux"]["local_level"][key], rtol=1e-9
                )
            score = report["scores"][key][method]
            assert score["positive_pairs"] == (f > 0).all(1).sum()
            if (f > 0).all():
                d = -2.5 * np.log10(f[:, 1] / f[:, 0])
                assert score["rms_mag"] == pytest.approx(
                    np.mean((d - np.median(d)) ** 2) ** 0.5, abs=1e-12
                )
        assert (
            np.asarray(arm["population"])[..., 1]
            >= np.asarray(arm["independent"])[..., 1] - 1e-8
        ).all()


def test_simplex_estimator_handles_interior_and_boundary():
    observations = np.full((4, 2, 2), 100.0)
    offsets = np.array([-3.0, 3.0, -2.0, 2.0])
    observations[:, 1, 0] += offsets
    observations[:, 1, 1] -= 2 * offsets
    np.testing.assert_allclose(transfer.fit_weights(observations), [2 / 3, 1 / 3])
    observations[:, 1, 1] += 4 * offsets
    np.testing.assert_allclose(transfer.fit_weights(observations), [1, 0])


def test_transfer_has_no_shared_detections_and_preserves_flux():
    report = read("transfer/scores.json")
    assert report["parent_sha256"] == sha256(ROOT / "decam/scores.json")
    assert report["calibration_sha256"] == sha256(ROOT / "transfer/calibration.json.gz")
    train = unpack(ROOT / "transfer/calibration.json.gz")
    held = unpack(ROOT / "decam/matched.json.gz")
    base = unpack(ORIGINAL / "matched.json.gz")
    assert min(report["minimum_separation_arcsec"]) > 0.5
    for label in ("first", "second"):
        assert set(map(tuple, train[label])).isdisjoint(map(tuple, held[label]))
    flux = np.asarray(train["flux"])
    assert flux.shape == (925, 2, 3)
    values = held["measurements"]["torchsky_mesh"]
    data = np.stack(
        [
            base["flux"]["mesh"]["torchsky_mesh"],
            np.asarray(values["independent"])[..., 0],
            np.asarray(values["population"])[..., 0],
        ],
        axis=2,
    )
    for label, k in (("without_population", 2), ("with_population", 3)):
        w = transfer.fit_weights(flux[:, :, :k])
        score = report["scores"][label]
        np.testing.assert_allclose(w, score["weights"][:k], atol=1e-10)
        assert np.min(w) >= 0 and sum(w) == pytest.approx(1.0)
        fitted = data[:, :, :k] @ w
        diff = -2.5 * np.log10(fitted[:, 1] / fitted[:, 0])
        assert score["rms_mag"] == pytest.approx(
            np.mean((diff - np.median(diff)) ** 2) ** 0.5
        )


def test_galaxy_likelihood_and_quadrature():
    report = read("galaxies.json")
    assert max(report["quadrature_max_difference"].values()) < 1e-8
    for case, results in report["scores"].items():
        for details in report["mixtures"][case].values():
            assert details["alpha"] == report["grid"][np.argmin(details["losses"])]
        for shape, values in results.items():
            for key, score in values.items():
                draws = np.asarray(report["draws"][case][shape][key])
                assert len(draws) == report["count"]
                assert score == pytest.approx(
                    galaxies.diagnostics(draws, score["sigma"])
                )


def test_stellar_residual_brightness_check():
    audit = read("diagnostic.json")
    assert audit["parent_sha256"] == sha256(ROOT / "decam/scores.json")
    before = read("decam/scores.json")["training"]
    assert audit["detectors"].keys() == before.keys()
    for key, row in audit["detectors"].items():
        assert row["power"] == pytest.approx(before[key]["power"])
        assert sum(v["count"] for v in row["brightness"]) == before[key]["count"]
        assert row["after"] <= row["power"] + 1e-9


def test_hybrid_factors_reproduce_the_selected_covariance_once():
    rng = np.random.default_rng(817)
    train = rng.normal(size=(16, 2, 3, 3))
    power = 33.0
    alpha = 0.25
    scale, options = hybrid.mix(train, power, alpha)
    assert scale == 1 - alpha
    factors = np.vstack(
        [f.numpy().reshape(9, 16) for f in options["covariance_factors"]]
    )
    empirical = np.cov(train.reshape(16, -1), rowvar=False)
    np.testing.assert_allclose(factors @ factors.T, alpha * empirical, atol=1e-12)
    assert (options["unresolved_variance"] == power * (1 - alpha)).all()
    assert hybrid.mix(train, 0.0, 0.0) == (1.0, {})
    with pytest.raises(ValueError):
        hybrid.mix(train, power, 1.0)


def test_held_galaxy_and_search_transfer():
    audit = read("hybrid.json")
    assert audit["parent_sha256"] == sha256(ROOT / "galaxies.json")
    assert max(audit["galaxy_max_error"].values()) < 1e-7
    assert audit["per_split"] == 128
    assert set(audit["scores"]) == {"independent", "shared", "hybrid", "empirical"}
    for model, row in audit["scores"].items():
        parts = [
            audit["draws"][field][model] for field in ("calibration", "null", "signal")
        ]
        assert all(len(part) == 128 for part in parts)
        assert study.summarize(*parts) == pytest.approx(row)
        assert row["correct"] + row["missed"] + row["wrong"] == 128
