"""Calibration controls, signal transfer and archived full-plane measurements."""

import gzip
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from benchmarks import bench_psf_decam_detector_response as bench
from benchmarks import bench_psf_decam_companions as real
from benchmarks import bench_psf_decam_residual_flux as flux
from benchmarks import bench_psf_detector_injections as synth
from benchmarks import bench_psf_residual_projection as projection
from torchsky_harness.subject import sha256

ROOT = (
    Path(__file__).resolve().parents[1]
    / "benchmarks/scorecards/20261212_psf_detector_response"
)


def test_centre_sign_trust_region_and_positive_flux():
    p = torch.tensor(
        synth.mixture(
            np.array([[0.21, -0.18]]),
            np.array([[1.3, 1.6]]),
            np.array([0.08]),
            np.array([[1.0, 0.0]]),
        )
    )
    design = bench.scene(p, True)
    p = design[:, :, 0].reshape(1, 21, 21)
    for sign, length in ((1, 0.01), (-1, 0.04), (1, 2.0)):
        step = p.new_tensor([0.6, -0.8]) * sign * length
        y = 8000 * (p + (design[:, :, 1:3] @ step).reshape_as(p))
        w = (y.abs() + 15).reciprocal()
        value = bench.response.centre_update(p, y, w)
        torch.testing.assert_close(value[0], step * min(1.0, 0.5 / length))
    dark = bench.response.centre_update(p, -p, torch.ones_like(p))
    torch.testing.assert_close(dark, p.new_zeros(1, 2))


def test_pixel_weights_and_clipping_are_independent_controls():
    p = torch.ones((1, 1, 4), dtype=torch.float64)
    y = p.new_tensor([[[5.0, 5.0, 5.0, 25.0]]])
    w = p.new_tensor([[[1.0, 1.0, 1.0, 0.25]]])
    for uniform in (False, True):
        uncapped, eff = bench.response.amplitude(p, y, w, uniform=uniform, robust=False)
        base = torch.ones_like(w) if uniform else w
        torch.testing.assert_close(eff, base)
        torch.testing.assert_close(uncapped, ((y * base).sum() / base.sum()).reshape(1))
        capped, down = bench.response.amplitude(p, y, w, uniform=uniform, robust=True)
        assert 5 < capped.item() < uncapped.item()
        torch.testing.assert_close(
            down[..., 3], base[..., 3] * (3 / ((25 - capped) * 0.5))[:, None]
        )


def test_held_images_cannot_enter_learning_or_position_updates():
    groups, _ = synth.simulate(chips=2, training=6, reserved=3)
    for s in groups.values():
        s["number"] = np.arange(len(s["held"]))

    def fit():
        return bench.response.train(
            groups, local=True, refine=True, epochs=3, batch_size=8
        )[0]

    before = fit()
    key = bench.input_hash(groups)
    for s in groups.values():
        s["mesh"][s["held"]] = np.nan
        s["weight"][s["held"]] = -1.0
    assert key == bench.input_hash(groups)
    after = fit()
    for k in groups:
        np.testing.assert_array_equal(after[k], before[k])
    groups[0, 0]["mesh"][0] += 1
    assert key != bench.input_hash(groups)
    del groups[0, 0]
    with pytest.raises(ValueError, match="roster"):
        fit()


def test_flux_response_and_analytic_mixture_are_independent_of_amplitude():
    groups, truth = synth.simulate(chips=2, training=8, reserved=3)
    oracle = {k: r["aligned"] for k, r in truth.items()}
    initial = synth.assess(oracle, truth)
    assert initial["psf_rms"] == 0
    assert 0 < initial["mean_crop_loss"] < 0.01
    for k, row in truth.items():
        assert len(row["aligned"]) == int(groups[k]["held"].sum())
        row["flux"] *= 3
        for case in ("clean", "blended"):
            row[case] *= 3
            row[case + "_w"] /= 9
    changed = synth.assess(oracle, truth)
    for case in ("clean", "blended"):
        for mode in ("fixed", "shift", "shape"):
            assert changed[case][mode] == pytest.approx(initial[case][mode])


def test_archived_measurements_and_deletions():
    record = json.loads((ROOT / "scores.json").read_text())
    assert sha256(ROOT / "matched.json.gz") == record["matched_sha256"]
    assert sha256(Path(bench.__file__)) == record["script_sha256"]
    raw = json.loads(gzip.decompress((ROOT / "matched.json.gz").read_bytes()))
    ccd = np.array(raw["first"])[:, 0]
    assert len(ccd) == 301
    assert set(ccd) == set(bench.repeat.pilot.CHIPS)
    assert set(raw["methods"]) == set(bench.ARMS) | set(bench.CONFIGS)
    assert set(record["fits"]) == set(bench.CONFIGS)
    for fit in record["fits"].values():
        assert fit["fit"]["training"] == 11712
        assert fit["fit"]["held"] == 4885
        assert fit["source_sha256"][Path(bench.response.__file__).name] == sha256(
            Path(bench.response.__file__)
        )

    def scatter(name, mode, keep):
        a, b = np.asarray(raw["methods"][name][mode])[keep].T
        d = 2500 * np.log10(a / b)
        return np.mean((d - np.median(d)) ** 2) ** 0.5

    for arm in raw["methods"]:
        for mode in ("fixed", "shift", "shape"):
            row = record["scores"][arm][mode]
            assert row["all_stamps"] == 4885
            assert len(raw["median_errors"][arm][mode]) == 122
            assert scatter(arm, mode, slice(None)) == pytest.approx(
                1000 * row["rms_mag"]
            )
            leave = np.array(
                [
                    scatter(arm, mode, ccd != c) - scatter("piff", mode, ccd != c)
                    for c in np.unique(ccd)
                ]
            )
            expected = np.sqrt(60 / 61 * ((leave - leave.mean()) ** 2).sum())
            assert expected == pytest.approx(
                1000 * row["differences"]["piff"]["jackknife_se_mag"]
            )
    synthetic = json.loads((ROOT / "injections.json").read_text())
    assert (
        sha256(Path(synth.__file__)) == synthetic["hashes"][Path(synth.__file__).name]
    )
    assert set(synthetic["scores"]) == set(bench.CONFIGS) | {"true_profile"}


def test_reflection_in_detector_mapping_and_flux_independence():
    maps = np.broadcast_to(np.eye(2), (3, 2, 2, 2)).copy()
    maps[:, 1] = [[0, 1], [-1, 0]]
    fits = np.ones((3, 2, 7))
    fits[..., 0] = 500
    fits[..., 1] = [125, 72]
    fits[..., 2] = [112, 60]
    fits[..., 3] = [101, 45]
    fits[:, 0, 5:] = [4, 1]
    fits[:, 1, 5:] = [1, -4]
    fits[1, 1, 5:] = [4, 1]
    fits[2, 1, 0] = 0
    fits[0, 1, 4] = -2
    measured, _, common, error = real.select(fits, maps)
    np.testing.assert_array_equal(common, [True, False, False])
    np.testing.assert_allclose(error[0], 0.0)
    np.testing.assert_array_equal(
        measured["common_refined"], [[101, 60], [125, 72], [125, 72]]
    )
    np.testing.assert_array_equal(
        measured["independent_integer"], [[112, 60], [112, 60], [112, 72]]
    )


def test_projected_flux_is_linear_at_fixed_geometry_and_annuli_partition_stamp():
    groups, exact = synth.simulate(chips=1, training=9, reserved=6)
    k = (0, 0)
    data = exact[k]
    xy = groups[k]["xy"][groups[k]["held"]]
    w = bench.tensor(data["blended_w"]).flatten(1)
    p = data["aligned"]
    a = bench.scene(p, True)
    dual = flux.filters(p, w, xy)
    torch.testing.assert_close(dual.sum(-1), torch.ones_like(w))
    b = a.reshape(6, 21, 21, 6).roll((3, -5), dims=(1, 2))
    b[:, :3] = 0
    b[:, :, -5:] = 0
    b = b.flatten(1, 2)
    change = dual[:, :, 1:].sum(2)
    corrected = projection.project(a, w.sqrt(), change, torch.tensor([[-5, 3]] * 6))
    design = torch.cat((a, b), -1)
    torch.testing.assert_close(
        (design.mT @ corrected[..., None])[..., 0], w.new_zeros(6, 12)
    )
    image = bench.tensor(data["blended"]).flatten(1)
    coeff = torch.arange(12, dtype=w.dtype)
    original = dual[:, :, 0] + corrected
    variable = image + (a @ coeff[:6]) + 150 * a[..., 0]
    torch.testing.assert_close(
        (original * (variable - image)).sum(1), w.new_full((6,), 150.0)
    )
    # The correction preserves the single-star filter's pre-existing
    # response to the companion. Only a simultaneous fit removes it.
    companion = b @ coeff[6:]
    leaked = (dual[:, :, 0] * companion).sum(1)
    assert leaked.abs().max() > 0
    torch.testing.assert_close((original * companion).sum(1), leaked)
    pair = bench.solve(design, variable + companion - image, w)
    torch.testing.assert_close(pair[:, 0], w.new_full((6,), 150.0))
    # Independent weighted least-squares dual via linear system.
    direct = torch.linalg.solve(a.mT @ (w[..., None] * a), a.mT * w[:, None, :])[:, 0]
    torch.testing.assert_close(direct, dual[:, :, 0])


def test_archive_search_thresholds_and_sky_match():
    def read(directory):
        report = json.loads((directory / "scores.json").read_text())
        assert sha256(directory / "matched.json.gz") == report["matched_sha256"]
        return json.loads(
            gzip.decompress((directory / "matched.json.gz").read_bytes())
        ), report

    main, _ = read(ROOT)
    scene, control = read(ROOT / "scene")
    assert sha256(ROOT / "scores.json") == control["parent_sha256"]
    resp, check = read(ROOT / "projection")
    assert sha256(ROOT / "flux/scores.json") == check["parent_sha256"]
    for which in ("first", "second"):
        np.testing.assert_array_equal(main[which], scene[which])
        np.testing.assert_array_equal(main[which], resp[which])
    for arm in real.ARMS:
        row = scene["details"][arm]
        v, det, both, _ = real.select(
            np.asarray(row["fits"]), np.asarray(scene["maps"])
        )
        np.testing.assert_array_equal(det, row["detected"])
        np.testing.assert_array_equal(both, row["coincident"])
        for key, value in v.items():
            np.testing.assert_allclose(value, scene["flux"][arm][key])
        table = np.asarray(resp["raw"][arm])
        np.testing.assert_allclose(v["single"], table[..., 0])
        np.testing.assert_allclose(v["independent_refined"], table[..., 3])
        assert np.isfinite(table).all()
    for r in ("projection", "scene", "flux"):
        for name, digest in json.loads((ROOT / r / "scores.json").read_text())[
            "hashes"
        ].items():
            assert sha256(ROOT.parents[1] / name) == digest
    sim = json.loads((ROOT / "companions.json").read_text())
    for name, digest in sim["hashes"].items():
        assert (
            sha256((ROOT if name.endswith(".json") else ROOT.parents[1]) / name)
            == digest
        )


def test_calibration_replay_leakage_bound_and_metric_independence():
    parent = ROOT / "flux"
    report = json.loads((parent / "scores.json").read_text())
    assert sha256(parent / "matched.json.gz") == report["matched_sha256"]
    rows = json.loads(gzip.decompress((parent / "matched.json.gz").read_bytes()))
    train = rows["calibration"]
    x = np.asarray(train["x"])
    assert x.shape == (925, 2, 12)
    assert min(report["min_separation_arcsec"]) > 0.5
    beta, selection = flux.calibrate(x, np.asarray(train["first"])[:, 0])
    np.testing.assert_allclose(
        selection["validation_rms"], report["record"]["validation_rms"]
    )
    np.testing.assert_allclose(beta, report["coefficients"]["learned"])
    gram = np.asarray(report["gram"])
    guarded = flux.constrained(x, selection, gram)
    np.testing.assert_allclose(guarded, report["coefficients"]["guarded"])
    assert guarded @ gram @ guarded <= gram[0, 0] + 1e-12
    assert beta @ gram @ beta > gram[0, 0]
    # Held fluxes are computed per visit, no comparison star at inference time.
    for arm, values in rows["held"]["x"].items():
        obs = np.array(values)
        for key, coefs in report["coefficients"].items():
            counts = obs @ coefs
            mag = 2.5 * np.log10(counts[:, 0] / counts[:, 1])
            residual = np.abs(mag - np.median(mag))
            summary = report["score"][arm][key]
            assert summary["rms_mag"] == pytest.approx(np.mean(residual**2) ** 0.5)
            assert summary["median_abs_mag"] == pytest.approx(np.median(residual))
    audit = json.loads((ROOT / "audit.json").read_text())
    assert audit["parent_sha256"] == sha256(parent / "scores.json")
    assert audit["script_sha256"] == sha256(
        ROOT.parents[1] / "audit_psf_detector_response.py"
    )
    grid = json.loads((ROOT / "grid.json").read_text())
    assert grid["script_sha256"] == sha256(
        ROOT.parents[1] / "bench_psf_detector_grid.py"
    )
