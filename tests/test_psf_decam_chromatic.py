"""Source-dependent r-band PSF controls and checks of locked spectral measurements."""

import gzip
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torchsky.spectrophotometry import Passband

from benchmarks import bench_psf_decam_chromatic as sed
from benchmarks import prepare_psf_decam_colours as colours
from torchsky_harness.subject import sha256

ROOT = (
    Path(__file__).resolve().parents[1]
    / "benchmarks/scorecards/20261212_psf_sky_fields"
)


def bands():
    values = {}
    for k, center in zip("gri", (4700, 6200, 7800), strict=True):
        wave = sed.tensor(
            [center - 600, center - 570, center - 10, center + 200, center + 620]
        )
        values[k] = Passband(wave, sed.tensor([0.0, 0.8, 1.0, 0.4, 0.0]))
    return values


def test_colour_inversion_and_direct_native_operator_agree_on_irregular_grid():
    filters = bands()
    s = sed.tensor([-6.0, -2.0, 0.1, 3.0, 7.0])
    colour = sed.synthetic_colour(filters, s)
    torch.testing.assert_close(
        sed.slope_from_colour(filters, colour), s, atol=1e-10, rtol=0
    )
    torch.testing.assert_close(colour[1], sed.tensor(0.0), atol=1e-12, rtol=0)
    weights = sed.spectral_weights(filters["r"], s)
    assert (weights[:, 1].diff() > 0).all()
    knots = torch.arange(1, 442, dtype=s.dtype)
    endpoints = torch.stack((knots, knots.flip(0)), 1) / knots.sum()
    for j in (0, 2, 4):
        explicit = sed.direct_quadrature(
            filters["r"], (filters["r"].wavelength / 6200) ** s[j], endpoints
        )
        torch.testing.assert_close(
            explicit, endpoints @ weights[j], rtol=1e-13, atol=1e-14
        )


def test_colour_selection_uses_no_r_measurements_and_only_training_fallback():
    raw = dict(
        g_clear=np.ones(6, bool),
        i_clear=np.ones(6, bool),
        held=np.arange(6) > 2,
        g=np.column_stack(([100.0, 70.0, 1000.0, 30.0, 0.0, 20.0], np.ones(6))),
        i=np.column_stack((np.full(6, 100.0), np.ones(6))),
    )
    raw["i_clear"][2] = False
    metadata = dict(bands={k: dict(zero_point=26.0) for k in "gi"})
    valid, c, _, weights = sed.estimate(raw, metadata, bands())
    assert valid.tolist() == [True, True, False, True, False, True]
    assert c[2] == c[4] == c[0]
    raw["g"][3, 0] *= 4
    changed = sed.estimate(raw, metadata, bands())[-1]
    torch.testing.assert_close(changed[[0, 1, 2, 4, 5]], weights[[0, 1, 2, 4, 5]])
    assert not torch.allclose(weights[3], changed[3])


def test_positive_spectral_profiles_keep_unit_mass_and_spectral_gradient():
    phase = sed.tensor([[0.1, -0.2], [0.3, 0.4]])
    x = sed.spatial_modes(phase)
    theta = sed.tensor(np.arange(12).reshape(6, 2) * 0.03).requires_grad_()
    mix = sed.tensor([[0.6, 0.4], [0.4, 0.6]])
    p = sed.integrate(
        torch.zeros_like(x[..., 0]), x, theta, mix, "spectral", sed.tensor([0.0, 0.0])
    )
    assert (p > 0).all()
    torch.testing.assert_close(p.sum(1), torch.ones_like(p[:, 0]))
    grad = torch.autograd.grad(p[:, 147].sum(), theta)[0]
    assert torch.isfinite(grad).all() and (grad.norm(dim=0) > 0).all()


def test_masked_colour_counts_and_background_are_separable():
    xy = np.array([[10.1, 9.7]])
    fwhm = 4.0
    p = colours.GaussianPixelResponse(sed.tensor(fwhm / np.sqrt(8 * np.log(2))))(
        colours.GRID - sed.tensor([0.1, -0.3])
    )
    wt = np.ones((21, 21))
    wt[4:7, 6:9] = 0.0
    y = p.numpy() * 3580.0 + 830.0
    y[wt == 0] = 1e11
    result = colours.proxy_counts(y, wt, xy, fwhm)
    assert result[0, 0] == pytest.approx(3580.0, rel=1e-12)
    wt[5:16, 5:16] = 0.0
    assert colours.proxy_counts(y, wt, xy, fwhm)[0, 1] == 0.0


def test_archived_independent_colours_and_repeat_scores():
    def unpack(p):
        return json.loads(gzip.decompress((ROOT / p).read_bytes()))

    meta = json.loads((ROOT / "colours/metadata.json").read_text())
    summary = json.loads((ROOT / "spectral/scores.json").read_text())
    assert sha256(colours.MANIFEST) == meta["manifest_sha256"]
    assert sha256(sed.MANIFEST) == summary["filters_sha256"]
    assert sha256(Path(sed.__file__)) == summary["script_sha256"]
    assert sha256(Path(colours.__file__)) == meta["script_sha256"]
    assert sha256(ROOT / "colours/metadata.json") == summary["colours_sha256"]
    assert sha256(ROOT / "colours/colours.json.gz") == meta["colours_sha256"]
    assert sha256(ROOT / "spectral/matched.json.gz") == summary["matched_sha256"]
    raw = unpack("colours/colours.json.gz")
    stars = unpack("stars/matched.json.gz")
    for k in ("first", "second"):
        assert raw[k] == stars["calibration"][k] + stars["test"][k]
    valid = np.array(raw["g_clear"]) & np.array(raw["i_clear"])
    for k in "gi":
        assert len(meta["bands"][k]["fwhm"]) == 61
        signal, sigma, support = np.asarray(raw[k]).T
        valid &= (
            (sigma > 0)
            & (signal >= summary["independent_colour_snr"] * sigma)
            & (support >= 0.5)
        )
    measured = unpack("spectral/matched.json.gz")
    np.testing.assert_array_equal(valid, measured["valid"])
    held = np.array(raw["held"])
    assert held.sum() == 301
    assert summary["test_valid"] == (valid & held).sum()
    assert summary["training_valid"] == (valid & ~held).sum()
    for arm, values in measured["results"].items():
        for k in ("fixed", "shape"):
            d = sed.delta(np.asarray(values[k]))
            scatter = np.sqrt(np.mean((d - np.median(d)) ** 2))
            assert scatter == pytest.approx(summary["scores"][arm][k]["rms_mag"])
            assert len(d) == 301
    np.testing.assert_allclose(
        measured["results"]["mesh"]["shape"],
        np.asarray(stars["test"]["flux"]["torchsky_mesh"])[:, :, 0],
        rtol=1e-9,
        atol=1e-8,
    )


def test_spectral_curvature_distinguishes_equal_mean_wavelengths():
    wave = sed.tensor([5000.0, 5500.0, 6000.0, 6500.0, 7000.0])
    band = Passband(wave, sed.tensor([0.0, 1.0, 1.0, 1.0, 0.0]))
    spectra = sed.tensor([[0.0, 1.0, 4.0, 1.0, 0.0], [0.0, 2.0, 2.0, 2.0, 0.0]]) / wave
    w2 = sed.photon_mix(band, spectra, 2)
    w3 = sed.photon_mix(band, spectra, 3)
    torch.testing.assert_close(w2[0], w2[1])
    assert not torch.allclose(w3[0], w3[1])
    knots = sed.tensor(np.arange(441))
    nodes = torch.softmax(torch.stack([knots / 27, -knots / 170, -knots / 25], 1), 0)
    for j in range(2):
        torch.testing.assert_close(
            nodes @ w3[j], sed.direct_quadrature(band, spectra[j], nodes)
        )


def test_hats_motion_and_ambiguity_are_applied_before_xp_selection(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from scripts.canfar import select_psf_dr4 as select

    # A has a large positive proper motion, B has two close counterparts,
    # C has no XP solution. Only A should yield a spectrum.
    case = {"world": [[90.0, 0.0], [100.0, 0.0], [120.0, 0.0]]}
    for key in ("dr4", "dr4_xp_continuous"):
        root = tmp_path / key
        tile = root / "dataset/Norder=0/Dir=0"
        tile.mkdir(parents=True)
        (root / "partition_info.csv").write_text("Norder,Npix\n0,0\n")
        case[key] = dict(
            partitions=[[0, 0]], partition_sha256=sha256(root / "partition_info.csv")
        )
        sky = dict(
            source_id=[25, 26, 27, 28],
            ra=[90.0 - 4.7 / 3600, 100.0, 100.0 + 0.7 / 3600, 120.0],
            dec=[0.0] * 4,
            pmra=[1000.0, 0.0, None, 0.0],
            pmdec=[0.0] * 4,
        )
        table = pa.table(sky if key == "dr4" else {"source_id": [27, 26, 25]})
        pq.write_table(table, tile / "Npix=0.parquet", row_group_size=2)
    p = tmp_path / "request.json"
    p.write_text(json.dumps(case))
    out = tmp_path / "hits"
    select.run(p, tmp_path, out)
    assert pq.read_table(out / "sky.parquet")["source_id"].to_pylist() == [25, 28]
    assert pq.read_table(out / "xp.parquet")["source_id"].to_pylist() == [25]


def saved(name):
    return json.loads((ROOT / name / "scores.json").read_text()), json.loads(
        gzip.decompress((ROOT / name / "matched.json.gz").read_bytes())
    )


def replay_scores(values, scores):
    for arm, m in values["results"].items():
        for fit in ("shape", "fixed"):
            diff = sed.delta(np.asarray(m[fit]))
            assert np.sqrt(np.mean((diff - np.median(diff)) ** 2)) == pytest.approx(
                scores[arm][fit]["rms_mag"]
            )


def test_direct_xp_weights_and_calibration_offset_use_only_training_colours():
    from benchmarks import bench_psf_decam_gaia_xp as dr3

    score, measure = saved("xp")
    _, proxy = saved("spectral")
    assert sha256(Path(dr3.__file__)) == score["script_sha256"]
    assert sha256(ROOT / "xp/matched.json.gz") == score["matched_sha256"]
    assert sha256(ROOT / "spectral/scores.json") == score["proxy_sha256"]
    ids = np.asarray(measure["indices"])
    valid = np.array(proxy["valid"])[ids]
    held = np.array(measure["held"])
    offset = np.array(measure["g_minus_i"]) - np.array(proxy["g_minus_i"])[ids]
    fitted = np.median(offset[valid & ~held])
    assert fitted == pytest.approx(
        score["colour_check"]["xp_minus_proxy_calibration_median"]
    )
    assert np.median(abs(offset[valid & held] - fitted)) == pytest.approx(
        score["colour_check"]["test_median_absolute_after_offset"]
    )
    assert len(set(measure["gaia_id"])) == len(ids)
    for weights in measure["weights"].values():
        assert (np.asarray(weights) >= 0).all()
        np.testing.assert_allclose(np.sum(weights, 1), 1.0, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(measure["full_plane"]["weights"])[ids], measure["weights"]["xp"]
    )
    replay_scores(measure, score["scores"])
    replay_scores(measure["full_plane"], score["full_plane"]["scores"])


def test_dr4_controls_match_by_target_row_and_keep_every_detector():
    from benchmarks import bench_psf_decam_dr4 as dr4

    score, rows = saved("dr4")
    _, prev = saved("xp")
    assert sha256(Path(dr4.__file__)) == score["script_sha256"]
    assert sha256(ROOT / "dr4/matched.json.gz") == score["matched_sha256"]
    assert sha256(ROOT / "xp/scores.json") == score["parent_sha256"]
    assert sha256(dr4.SELECTOR) == score["torchgaiaxp"]["selector"]["selector_sha256"]
    assert len(set(rows["ids"])) == len(rows["index"])
    np.testing.assert_array_equal(
        rows["common_index"], np.intersect1d(prev["indices"], rows["index"])
    )
    assert rows["shared_dr3"]["held"] == rows["shared_dr4"]["held"]
    assert score["chips"] == 61
    assert (
        sum(
            score[k]
            for k in ("dr4_test", "dr3_only_test", "proxy_only_test", "median_test")
        )
        == score["test"]
        == 301
    )
    for k in score["runs"]:
        np.testing.assert_allclose(np.sum(rows[k]["weights"], axis=1), 1.0, atol=1e-12)
        replay_scores(rows[k], score["runs"][k]["scores"])
    np.testing.assert_allclose(
        rows["shared_dr3"]["results"]["mesh"]["shape"],
        rows["shared_dr4"]["results"]["mesh"]["shape"],
    )
    np.testing.assert_allclose(
        rows["full"]["results"]["mesh"]["shape"],
        prev["full_plane"]["results"]["mesh"]["shape"],
    )


def test_paired_differences_recomputed_on_common_ccds():
    from benchmarks.plot_psf_sky_fields import compare

    saved = json.loads((ROOT / "paired.json").read_text())
    recomputed = compare(ROOT)
    assert set(saved) == set(recomputed)
    for key, row in saved.items():
        assert row["rms_mmag"] == pytest.approx(recomputed[key]["rms_mmag"])
        for reference in ("Piff", "PSFEx", "Torchsky mesh", "Grey refit", "DR3 first"):
            assert row[reference]["blocks"] == 61
            for metric in (
                "rms_difference_mag",
                "jackknife_se_mag",
                "leave_one_ccd_out_range_mag",
            ):
                assert row[reference][metric] == pytest.approx(
                    recomputed[key][reference][metric]
                )
