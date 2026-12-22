"""Leakage, algebra and raw-evidence checks for matched DECam and external fields."""

import gzip
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.linalg import block_diag

from benchmarks import bench_psf_decam_field_covariance as stars
from benchmarks import bench_psf_decam_sky_transfer as mosaic
from benchmarks import bench_psf_shared_bulge as bulge
from benchmarks import prepare_psf_decam_sky_fields as fields
from torchsky_harness.subject import sha256

ROOT = (
    Path(__file__).resolve().parents[1]
    / "benchmarks/scorecards/20261212_psf_sky_fields"
)


def read(path):
    return json.loads((ROOT / path).read_text())


def unpack(path):
    return json.loads(gzip.decompress((ROOT / path).read_bytes()))


def test_registration_finds_true_cfht_scale_offset_without_using_held_pixels():
    rng = np.random.default_rng(88)
    y = rng.normal(size=(420, 428))
    b = np.roll(y, (6, -23), axis=(0, 1))
    aligned, solution = bulge.register(y, b, affine=True)
    assert solution["ties"] >= 6
    np.testing.assert_allclose(solution["affine_yx"][0], [6, -23], atol=0.03)
    np.testing.assert_allclose(solution["affine_yx"][1:], 0, atol=0.0002)
    y[335:] *= 10000.0
    again, second = bulge.register(y, b, affine=True)
    assert solution == second
    np.testing.assert_equal(aligned, again)


def test_reference_agreement_attenuates_outliers_without_target_access():
    anchor = np.zeros((3, 5))
    aux = np.broadcast_to([[0.5], [1.0], [1000.0]], anchor.shape)
    correction = np.ones_like(anchor)
    gain = bulge.calibrate_guard(anchor, aux, correction, correction)
    assert gain == dict(scale=1.0, gain=1.0)
    w = bulge.reliability(anchor, aux, gain["scale"]).ravel()
    np.testing.assert_allclose(w, [0.8, 0.5, 1 / 1000001])
    assert bulge.calibrate_guard(anchor, aux, correction, -correction)["gain"] == 0


def test_held_target_change_affects_only_scoring_and_respects_unit_flux():
    rng = np.random.default_rng(97)
    role = np.repeat([0, 1, 2], [12, 5, 4])
    y = rng.normal(size=(len(role), 3, 21, 21))
    xy = rng.random((len(role), 3, 2))

    def compute():
        data = mosaic.aligned_design(y, xy, 1)
        return mosaic.solve(data, role)

    before, params = compute()
    yy, xx = np.indices((mosaic.SIDE,) * 2) - 6
    p = np.exp(-4 * np.log(2) * (xx**2 + yy**2) / 4.5**2)
    y[role == 2, 1, 4:17, 4:17] += 731 * p / p.sum() + 17.0
    after, again = compute()
    assert params == again
    for k, first in before.items():
        np.testing.assert_allclose(
            bulge.probe(after[k]) - bulge.probe(first), 731.0, atol=1e-10, rtol=0.0
        )


def test_native_reference_phase_and_patch_dc():
    rng = np.random.default_rng(1489)
    x = rng.normal(size=(3, 3, 21, 21))
    x[:, 1] = x[:, 0] + 2000.0
    xy = np.zeros((3, 3, 2))
    data = mosaic.aligned_design(x, xy, 0)
    np.testing.assert_allclose(data[:, :, 12], data[:, :, -1], atol=1e-11)
    # Test the shift sign using translated smooth curvatures.
    y0, x0 = np.indices((21, 21)) - 10
    x[:, 0] = x0**2 + y0**2
    x[:, 1] = (x0 - 0.5) ** 2 + (y0 + 0.5) ** 2
    xy[:, 1] = [0.5, -0.5]
    data = mosaic.aligned_design(x, xy, 0)
    np.testing.assert_allclose(data[:, :, 12], data[:, :, -1], atol=1e-11)


def test_empirical_joint_covariance_preserves_both_marginals_and_excludes_validation():
    rng = np.random.default_rng(77)
    y = rng.normal(size=(32, 3, 21, 21))
    y[:, 1] += y[:, 0]
    sample = dict(
        role=np.repeat([0, 1, 2], [24, 4, 4]), data=y, weight=np.full_like(y, 7.0)
    )
    m, f = stars.learn(sample)
    y[24:] *= 1e7
    mm, ff = stars.learn(sample)
    torch.testing.assert_close(m, mm)
    torch.testing.assert_close(f, ff)
    torch.testing.assert_close(m @ m.mT, f @ f.mT)
    assert float((f[0] @ f[1].T).trace()) > 0
    torch.testing.assert_close(
        f.sum(1), torch.zeros_like(f.sum(1)), atol=1e-10, rtol=0.0
    )


def test_visit_contrast_matches_dense_gls_under_mask_and_recovers_variable_flux():
    rng = np.random.default_rng(11)
    p = rng.lognormal(size=(2, 21, 21))
    p /= p.sum((1, 2), keepdims=True)
    a = stars.scene(p, True).numpy()
    x = block_diag(*[np.column_stack((b, np.ones(441))) for b in a])
    y = rng.normal(size=(2, 21, 21))
    w = rng.uniform(0.25, 1, size=y.shape)
    w[0, 1::3, ::2] = 0.0
    f = rng.normal(0, 0.1, (2, 441, 5))
    mask = w.ravel() > 0
    u = f.reshape(882, -1)[mask]
    c = np.diag(1 / w.ravel()[mask]) + u @ u.T
    q = np.linalg.cholesky(c)
    full = np.linalg.solve(q, np.column_stack((x[mask], y.ravel()[mask])))
    oracle = np.linalg.lstsq(full[:, :-1], full[:, -1], rcond=None)[0][[0, 7]]
    args = torch.from_numpy(w), p, torch.from_numpy(f)
    initial = stars.paired(torch.from_numpy(y), *args)
    np.testing.assert_allclose(initial, oracle, atol=1e-10)
    added = np.array([980.0, 317.0])
    y += added[:, None, None] * p
    np.testing.assert_allclose(
        stars.paired(torch.from_numpy(y), *args) - initial, added, atol=1e-10
    )


def test_evidence_and_selection_are_locked():
    meta = read("sky.json")
    assert meta["script_sha256"] == sha256(Path(fields.__file__))
    assert meta["manifest_sha256"] == sha256(fields.MANIFEST)
    assert len(meta["files"]) == 61
    for folder, script, filename, digest in (
        ("transfer", mosaic, "measurements", "measurements_sha256"),
        ("bulge", bulge, "tiles", "tiles_sha256"),
        ("stars", stars, "matched", "matched_sha256"),
    ):
        s = read(f"{folder}/scores.json")
        assert s["script_sha256"] == sha256(Path(script.__file__))
        assert s[digest] == sha256(ROOT / f"{folder}/{filename}.json.gz")
        if folder == "bulge":
            assert s["input_sha256"] == sha256(bulge.MANIFEST)
        else:
            assert s["sky_sha256"] == sha256(ROOT / "sky.json")
        assert (
            s["subject"]["package_content_sha256"]
            == meta["subject"]["package_content_sha256"]
        )
    assert read("transfer/scores.json")["transfer_sha256"] == sha256(
        Path(bulge.__file__)
    )


def test_rebuild_mosaic_scores_from_per_chip_measurements():
    data = unpack("transfer/measurements.json.gz")
    assert set(map(int, data)) == set(fields.pilot.CHIPS)
    for chip in data.values():
        role, valid = fields.partition(np.asarray(chip["world"]))
        assert valid.all() and chip["separation"] > fields.SEPARATION
        np.testing.assert_array_equal(role, chip["role"])
        np.testing.assert_array_equal(np.bincount(role), fields.SIZES)
    for v, arms in read("transfer/scores.json")["scores"].items():
        for name, arm in arms.items():
            sse = np.stack(
                [chip["models"][v]["test_sse"][name] for chip in data.values()]
            )
            flux = np.stack(
                [chip["models"][v]["probe_error"][name] for chip in data.values()]
            )
            assert flux.shape == sse.shape == (61, 48)
            assert arm["pixel_rms"] == pytest.approx(np.sqrt(sse.mean()) / mosaic.SIDE)
            assert arm["probe_rms"] == pytest.approx(np.sqrt((flux**2).mean()))


def test_bulge_fold_guards_and_controls():
    rows = unpack("bulge/tiles.json.gz")
    for v, out in read("bulge/scores.json")["results"].items():
        locations = rows[v]["top_left_xy"]
        assert list(map(len, locations)) == out["counts"]
        x0, y0 = out["origin_xy"]
        for positions, (row, n) in zip(locations, bulge.STRIPS, strict=True):
            x, y = np.asarray(positions).T
            assert (
                (y >= row + y0) & (y + bulge.SIDE <= row + y0 + n * bulge.SIDE)
            ).all()
            assert (x >= x0 + bulge.RADIUS).all()
        for name, stat in out["scores"].items():
            sse = np.asarray(rows[v]["test_sse"][name])
            err = np.asarray(rows[v]["probe_error"][name])
            assert len(sse) == len(err) == len(locations[-1])
            assert stat["pixel_rms"] == pytest.approx(np.sqrt(sse.mean()) / bulge.SIDE)
            assert stat["median_abs_probe"] == pytest.approx(np.median(abs(err)))
        for name, f in rows[v]["filters"].items():
            for k, coeff in zip(bulge.KEYS, f, strict=True):
                if k not in bulge.MODELS[name]:
                    np.testing.assert_array_equal(coeff, 0.0)


def test_replay_calibration_weights_and_star_scatter():
    scores = read("stars/scores.json")
    raw = unpack("stars/matched.json.gz")
    calibration = raw["calibration"]
    test = raw["test"]
    w = stars.fit_weights(np.array(calibration["flux"])[:, :, :4])
    np.testing.assert_allclose(scores["weights"], np.r_[w, 0.0])
    for k in ("first", "second"):
        assert len(test[k]) == 301 and len(calibration[k]) == 925
        assert set(np.array(test[k])[:, 0]) == set(fields.pilot.CHIPS)
        assert not set(map(tuple, test[k])) & set(map(tuple, calibration[k]))
    for arm, values in test["flux"].items():
        y = np.array(values)
        for k, data in scores["scores"][arm].items():
            f = (
                y @ np.asarray(scores["weights"])
                if k == "mixture"
                else y[:, :, stars.NAMES.index(k)]
            )
            diff = stars.delta(f)
            assert data["rms_mag"] == pytest.approx(
                np.mean((diff - np.median(diff)) ** 2) ** 0.5
            )
