import json

from astropy.wcs import WCS
import numpy as np
import torch

from benchmarks import bench_psf_m92_native as bench
from benchmarks.stage_psf_m92_native import MANIFEST, PHASES, stage
from torchsky.map.operators.epsf import SplinePixelResponse
from torchsky_harness.subject import sha256


def test_m92_stage_rejects_nonmatching_frozen_input(tmp_path):
    manifest = json.loads(MANIFEST.read_bytes())
    first = manifest["nominal_dithers"][0]["archive_uri"].rsplit("/", 1)[-1]
    (tmp_path / first).write_bytes(b"not the archived native exposure")
    report = stage(tmp_path, [], tmp_path / "out")
    assert report["verified_exposure_count"] == 0
    assert report["records"][0]["status"] == "invalid"
    assert "frozen bytes and checksum" in report["records"][0]["reason"]
    assert [row["status"] for row in report["records"][1:]] == ["product_missing"] * 2


def test_m92_prediction_exports_native_and_sky_catalogue(tmp_path, monkeypatch):
    manifest = json.loads(MANIFEST.read_bytes())
    box = manifest["footprint"]["box"]
    axis = torch.arange(41, dtype=torch.float64)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    pixels = torch.stack((xx, yy), dim=-1)
    knots = torch.arange(-6, 7, dtype=torch.float64) / 2
    weights = torch.exp(-0.5 * (knots / 0.8).square())
    mass = weights[:, None] * weights[None, :]
    response = SplinePixelResponse(mass / mass.sum(), 2, center_on_mass=True)
    flux = 200.0
    records, truth = [], []
    for index, (expected, phase) in enumerate(
        zip(manifest["nominal_dithers"], PHASES, strict=True)
    ):
        origin = np.array([70 + 12 * index, 100 + 17 * index])
        center = np.array([20 + 0.2 * index, 20 - 0.3 * index])
        truth.append(origin + center)
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [box["ra"], box["dec"]]
        wcs.wcs.crpix = origin + center + 1
        wcs.wcs.cdelt = [-1.75e-5, 1.75e-5]
        path = tmp_path / f"dither-{index}.npz"
        np.savez(
            path,
            SCI=(
                flux * response(pixels - pixels.new_tensor(center)) + 2 + index
            ).numpy(),
            ERR=np.ones((41, 41)),
            AREA=np.ones((41, 41)),
            valid=np.ones((41, 41), dtype=bool),
        )
        records.append(
            {
                "archive_uri": expected["archive_uri"],
                "phase": phase,
                "filter": "F277W",
                "status": "verified",
                "cutout": {"path": str(path), "sha256": sha256(path)},
                "calibration": {"pixel_area_sr": 1e-12},
                "native_pixels": {
                    "detector_shape_yx": [2048, 2048],
                    "bounds_xyxy_zero_based_half_open": np.r_[
                        origin, origin + 41
                    ].tolist(),
                    "native_wcs_header": dict(wcs.to_header(relax=True)),
                },
            }
        )
    report = tmp_path / "ingestion.json"
    report.write_text(
        json.dumps(
            {"manifest_sha256": sha256(MANIFEST), "box": box, "records": records}
        )
    )
    monkeypatch.setattr(bench, "PATCH_COUNT", 1)
    monkeypatch.setattr(
        bench, "SETTINGS", {**bench.SETTINGS, "max_calibration_steps": 2}
    )
    monkeypatch.setattr(bench, "identify_subject", lambda: {})
    geometry = bench.measure(report, prepare_only=True)
    assert "totals" not in geometry
    assert len(geometry["patches"][0]["regions_by_dither"]) == len(PHASES)

    result = bench.measure(report)
    [star] = result["patches"][0]["sources"]
    np.testing.assert_allclose(
        star["native_xy_zero_based_by_dither"], truth, atol=1e-4, rtol=0
    )
    np.testing.assert_allclose(
        star["radec_deg"], [box["ra"], box["dec"]], atol=1e-8, rtol=0
    )
    np.testing.assert_allclose(star["flux_ujy"], flux, rtol=1e-5)
    assert result["totals"]["stationary"]["whitened_rms"] < 1e-4

    fit = tmp_path / "fit.json"
    fit.write_text(json.dumps(result))
    diagnostic = bench.diagnose(report, fit)
    [star] = diagnostic["patches"][0]["sources"]
    assert diagnostic["training"] == result["training"]
    assert star["training_center_pixel_valid"] == [True, True]
    np.testing.assert_allclose(star["training_psf_fraction"], [1, 1], atol=1e-12)
    assert star["flux_information_ujy_inv2"] > 0


def test_flux_information_profiles_degenerate_neighbor_and_mask():
    from torchsky.map.operators.epsf import native_pixel_stamp

    image = torch.ones((5, 5), dtype=torch.float64)
    valid = torch.ones_like(image, dtype=torch.bool)
    valid[2, 2] = False
    stamp = native_pixel_stamp(
        image, image, x_slice=slice(0, 5), y_slice=slice(0, 5), mask=valid
    )
    response = SplinePixelResponse(image / image.sum(), 1)
    positions = image.new_tensor([[[2, 2]], [[2, 2]]])
    first, second = bench._flux_support(response, [stamp], positions)
    assert first == second
    assert first["training_center_pixel_valid"] == [False]
    assert 0 < first["training_psf_fraction"][0] < 1
    assert first["flux_information_ujy_inv2"] < 1e-30
