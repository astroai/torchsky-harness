"""Check mask, support, training and measurement conventions for sky schedules."""

import gzip
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from benchmarks import bench_psf_decam_neighbor_injection as injection
from benchmarks import bench_psf_decam_relearn as retrain
from benchmarks import bench_psf_decam_sky_cadence as decam
from benchmarks import bench_psf_sky_cadence as sim
from torchsky_harness.subject import sha256

ROOT = Path(__file__).resolve().parents[1] / "benchmarks/scorecards"
REPORT = ROOT / "20261212_psf_sky_cadence"


def test_shift_bank_does_not_wrap_stellar_wings():
    p = torch.arange(441, dtype=torch.float64).view(1, 441)
    z, outer = decam.shift_bank(p)
    pixels = np.pad(p.reshape(21, 21).numpy(), 10)
    expected = []
    for y in range(-10, 11):
        for x in range(-10, 11):
            r2 = x * x + y * y
            assert bool(outer[(10 + y) * 21 + 10 + x]) == (r2 >= 49)
            if 16 <= r2 <= 100:
                expected.append(pixels[10 - y : 31 - y, 10 - x : 31 - x].ravel())
    np.testing.assert_array_equal(z[0].T, expected)


def test_training_cannot_see_held_or_incomplete_stamps():
    rng = np.random.default_rng(152)
    stars = dict(
        mesh=rng.normal(size=(4, 21, 21)),
        weight=np.ones((4, 21, 21)),
        held=np.array([True, False, True, False]),
    )
    stars["weight"][3, 0, 0] = 0
    p = rng.uniform(size=(4, 21, 21))
    basis = torch.from_numpy(rng.normal(size=(441, 6)))

    def residual():
        return torch.cat(list(retrain.training(stars, p, basis, (3, 6, 9))))

    before = residual()
    assert before.shape == (1, 1, 21, 21)
    for value in (stars["mesh"], p):
        value[[0, 2, 3]] = np.nan
    torch.testing.assert_close(residual(), before)


def test_calibration_stream_keeps_the_sky_after_a_stellar_fit():
    # Two orthogonal, centered directions. The known diffuse component
    # must survive even when recovered exactly during the first sky fit.
    star = torch.tensor([1.0, -1.0, 0.0, 0.0], dtype=torch.float64)
    sky = torch.tensor([0.0, 0.0, 1.0, -1.0], dtype=torch.float64)
    example = (310.0 + star * 120 + sky * 12).reshape(1, 1, 2, 2)
    counts = []
    out = list(
        sim.cleaned([example], star[:, None], sky[:, None], (1, 4, 7), 0.0, counts)
    )
    assert counts == [1]
    torch.testing.assert_close(out[0].flatten(), sky * 12)


@pytest.mark.parametrize("directory", ["decam", "relearn"])
def test_schedules_reproduce_all_measured_pairs_and_scores(directory):
    path = REPORT / directory
    parent = (
        ROOT / "20261212_psf_residual_learning/decam"
        if directory == "decam"
        else REPORT / "decam"
    )
    report = json.loads((path / "scores.json").read_text())
    assert report["parent_sha256"] == sha256(parent / "scores.json")
    assert report["matched_sha256"] == sha256(path / "matched.json.gz")
    rows = json.loads(gzip.decompress((path / "matched.json.gz").read_bytes()))
    control = json.loads(gzip.decompress((parent / "matched.json.gz").read_bytes()))
    for field in ("first", "second"):
        assert rows[field] == control[field]
        assert len({row[0] for row in rows[field]}) == 61
    if directory == "relearn":
        assert sum(report["training"].values()) == 11712
        for timing in ("every", "third"):
            for arm in decam.ARMS:
                np.testing.assert_allclose(
                    rows["flux"]["initial_" + timing + "_neighbors"][arm],
                    control["flux"]["modes_" + timing][arm],
                    rtol=1e-9,
                    atol=1e-9,
                )
    assert rows["flux"].keys() == report["scores"].keys()
    assert len(rows["flux"]) == (11 if directory == "decam" else 12)
    for mode, methods in rows["flux"].items():
        assert set(methods) == set(decam.ARMS)
        for arm, counts in methods.items():
            score = report["scores"][mode][arm]
            flux = np.asarray(counts)
            assert flux.shape == (301, 2)
            assert np.isfinite(flux).all()
            assert score["positive_pairs"] == (flux > 0).all(1).sum()
            if (flux <= 0).any():
                assert "rms_mag" not in score
                continue
            diff = -2.5 * np.log10(flux[:, 1] / flux[:, 0])
            abs_err = np.abs(diff - np.median(diff))
            assert score["rms_mag"] == pytest.approx(
                np.mean(abs_err**2) ** 0.5, abs=1e-12
            )
            assert score["median_abs_mag"] == pytest.approx(
                np.median(abs_err), abs=1e-12
            )


def test_fractional_shift_uses_detector_axes_and_drops_edge_light():
    p = torch.zeros((2, 21, 21), dtype=torch.float64)
    p[:, 10, 10] = 42
    o = torch.tensor([[4.25, -5.5], [10.75, 0]], dtype=p.dtype)
    expected = torch.zeros_like(p)
    expected[0, 4:6, 14] = 0.375
    expected[0, 4:6, 15] = 0.125
    expected[1, 10, 20] = 0.25
    torch.testing.assert_close(injection.shift(p, o), expected.flatten(1))


def test_transfer_is_paired_at_identical_injection_scale():
    root = REPORT / "injection"
    report = json.loads((root / "scores.json").read_text())
    assert report["parent_sha256"] == sha256(REPORT / "decam" / "scores.json")
    assert report["responses_sha256"] == sha256(root / "responses.json.gz")
    data = json.loads(gzip.decompress((root / "responses.json.gz").read_bytes()))
    base = json.loads(
        gzip.decompress(
            (ROOT / "20261212_psf_residual_learning/decam/matched.json.gz").read_bytes()
        )
    )
    for k in ("first", "second"):
        assert data[k] == base[k]
    np.testing.assert_allclose(
        data["scale"], 0.1 * np.asarray(base["flux"]["mesh"]["torchsky_mesh"])
    )
    radii = np.linalg.norm(np.asarray(data["offsets"]), axis=-1)
    assert radii.shape == (301, 2) and (radii >= 4).all() and (radii <= 8).all()
    assert set(data["changes"]) == {"psfex", "piff"}
    for renderer, methods in data["changes"].items():
        fraction = np.asarray(data["retained"][renderer])
        assert (fraction > 0).all() and (fraction <= 1 + 1e-12).all()
        assert set(methods) == {"mesh", "frozen", "modes_every", "modes_third"}
        for key, arms in methods.items():
            assert set(arms) == set(decam.ARMS)
            for arm, values in arms.items():
                score = report["scores"][renderer][key][arm]
                assert np.shape(values) == (301, 2)
                assert score["rms"] == pytest.approx(
                    np.linalg.norm(values) / np.sqrt(602)
                )
                assert score["median_abs"] == pytest.approx(np.median(np.abs(values)))


def test_training_schedule_controls():
    report = json.loads((REPORT / "synthetic.json").read_text())
    assert sum(report["training_counts"]) == 2048
    assert set(report["scores"]) == {"initial", "frozen", *decam.SCHEDULES}
    # A sky update after the last blind subtraction can no longer affect it.
    assert report["scores"]["frozen"] == report["scores"]["last"]
    for score in report["scores"].values():
        assert 0 <= score["false"] <= report["per_split"]
        assert 0 <= score["correct"] + score["wrong_location"] <= report["per_split"]
        assert abs(score["bias"]) <= score["rms"]
        assert score["minus_every"]["rms"] == pytest.approx(
            score["rms"] - report["scores"]["every"]["rms"]
        )
