from __future__ import annotations

import json
from pathlib import Path

from astropy.wcs import WCS
import numpy as np
import pytest
import torch
import torchfits

from benchmarks.stage_psf_lmc_native import (
    PILOT,
    _cutout_geometry,
    _RegisteredWCS,
    main,
    stage,
)
from torchsky_harness.subject import sha256

PRODUCT = "jw01476001002_02101_00001_nrcblong_cal.fits"
PHOTOM = "jwst_nircam_photom_0171.fits"
AREA = "jwst_nircam_area_0223.fits"


def _write(path, primary, *extensions):
    torchfits.HDUList(
        [torchfits.TensorHDU(torch.empty(0), header=primary), *extensions]
    ).write(str(path))


@pytest.fixture
def assets(tmp_path):
    pilot = json.loads(PILOT.read_text())
    box = pilot["box"]
    inputs, refs = (tmp_path / path for path in ("exposures", "references"))
    inputs.mkdir()
    refs.mkdir()
    nominal = {"PIXAR_A2": 1.0, "PIXAR_SR": (np.pi / (180 * 3600)) ** 2}
    identity = {"TELESCOP": "JWST", "INSTRUME": "NIRCAM", "DETECTOR": "NRCBLONG"}
    sci = torch.arange(40 * 50, dtype=torch.float32).reshape(40, 50)
    err = torch.ones_like(sci)
    err[16, 21] = 0
    sci[17, 22] = torch.nan
    dq = torch.zeros(sci.shape, dtype=torch.int64)
    dq[18, 23] = 2147483648
    dq = dq.to(torch.uint32)
    area = (
        1 + torch.arange(sci.numel(), dtype=torch.float32).reshape(sci.shape) / 10_000
    )
    primary = {
        **identity,
        "FILENAME": PRODUCT,
        "FILTER": "F277W",
        "PUPIL": "CLEAR",
        "SUBARRAY": "FULL",
        "SUBSTRT1": 1,
        "SUBSTRT2": 1,
        "SUBSIZE1": 50,
        "SUBSIZE2": 40,
        "S_WCS": "COMPLETE",
        "S_PHOTOM": "COMPLETE",
        "CAL_VER": "3.0.0",
        "CRDS_CTX": "jwst_1584.pmap",
        "R_PHOTOM": f"crds://{PHOTOM}",
        "R_AREA": f"crds://{AREA}",
        "R_FLAT": "crds://unstaged-flat.fits",
    }
    header = {
        **nominal,
        "EXTNAME": "SCI",
        "BUNIT": "MJy/sr",
        "PHOTMJSR": 0.5,
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CRPIX1": 24.0,
        "CRPIX2": 19.0,
        "CRVAL1": box["ra"],
        "CRVAL2": box["dec"],
        "CDELT1": -1 / 3600,
        "CDELT2": 1 / 3600,
    }
    _write(
        inputs / PRODUCT,
        primary,
        torchfits.TensorHDU(sci, header),
        torchfits.TensorHDU(err, {"EXTNAME": "ERR", "BUNIT": "MJy/sr"}),
        torchfits.TensorHDU(dq, {"EXTNAME": "DQ"}),
        torchfits.TensorHDU(area, {"EXTNAME": "AREA"}),
    )
    ref_area = torchfits.TensorHDU(area, {"EXTNAME": "SCI"})
    _write(refs / AREA, {**identity, **nominal, "REFTYPE": "AREA"}, ref_area)
    table = torchfits.TableHDU(
        {
            "filter": ["F277W", "F277W", "F356W"],
            "pupil": ["CLEAR"] * 3,
            "subarray": ["FULL", "SUB160", "FULL"],
            "photmjsr": torch.tensor([0.5, 0.3, 0.9]),
        },
        header={"EXTNAME": "PHOTOM"},
    )
    _write(refs / PHOTOM, {**identity, **nominal, "REFTYPE": "PHOTOM"}, table)
    return inputs, refs, sci.numpy(), err.numpy(), dq.numpy(), area.numpy()


def test_native_cutout_keeps_detector_pixels_and_matches_calibration(tmp_path, assets):
    inputs, refs, sci, err, dq, area = assets
    out = tmp_path / "out"
    report = stage([inputs], [refs], out, [PRODUCT])
    row = report["records"][0]
    assert row["status"] == "verified", row.get("reason")
    assert report["verified_exposure_count"] == 1
    assert (report["frozen_exposure_count"], report["selected_exposure_count"]) == (
        42,
        1,
    )
    assert row["file"]["sha256"] == sha256(inputs / PRODUCT)
    native = row["native_pixels"]
    assert native["box_center_xy_zero_based"] == pytest.approx([23, 18])
    assert native["pixels_in_box"] == 441
    assert native["pixels_valid"] == 438
    assert native["wcs_roundtrip_max_arcsec"] < 1e-8
    assert row["calibration"]["references"]["R_FLAT"]["status"] == "missing"
    assert row["calibration"]["references"]["R_PHOTOM"]["sha256"] == sha256(
        refs / PHOTOM
    )
    assert (
        row["calibration"]["independent_checks"]["photom_mjysr_per_dn_per_second"]
        == 0.5
    )
    x0, y0, x1, y1 = native["bounds_xyxy_zero_based_half_open"]
    with np.load(Path(row["cutout"]["path"]), allow_pickle=False) as cutout:
        for name, source in (("SCI", sci), ("ERR", err), ("DQ", dq), ("AREA", area)):
            np.testing.assert_array_equal(cutout[name], source[y0:y1, x0:x1])
        assert cutout["DQ"].dtype == np.uint32
        assert cutout["valid"].sum() == 438


def test_missing_inputs_are_reported_and_set_cli_exit_status(tmp_path, monkeypatch):
    out = tmp_path / "missing"
    monkeypatch.setattr(
        "sys.argv", ["stage", "--input-dir", str(tmp_path), "--out", str(out)]
    )
    assert main() == 1
    report = json.loads((out / "ingestion.json").read_text())
    assert (report["selected_exposure_count"], report["verified_exposure_count"]) == (
        42,
        0,
    )
    assert {row["status"] for row in report["records"]} == {"product_missing"}


def test_missing_and_mismatched_calibrations_have_distinct_statuses(tmp_path, assets):
    inputs, refs, _, _, _, _ = assets
    missing = stage([inputs], [], tmp_path / "missing_refs", [PRODUCT])["records"][0]
    assert missing["status"] == "photometric_reference_missing"
    assert Path(missing["cutout"]["path"]).is_file()

    torchfits.write(refs / AREA, torch.zeros((1, 1)), overwrite=True)
    invalid = stage([inputs], [refs], tmp_path / "invalid_ref", [PRODUCT])["records"][0]
    assert invalid["status"] == "invalid"
    assert "REFTYPE" in invalid["reason"]
    assert "cutout" not in invalid


def test_registration_records_relative_tangent_shifts_and_fails_closed(
    tmp_path, assets
):
    inputs, refs, *_ = assets
    development = "jw01476003004_04101_00001_nrcblong_cal.fits"
    evaluation = "jw01476001001_02101_00001_nrcblong_cal.fits"
    common = {
        "registered": True,
        "band": "F277W",
        "detector": "NRCBLONG",
        "component": 0,
    }
    data = {
        "config": {"similarity": False},
        "exposures": {
            PRODUCT: {**common, "shift_mas": [700, -800]},
            development: {**common, "shift_mas": [-1700, 1850]},
        },
    }
    registration = tmp_path / "register_xcorr.json"
    registration.write_text(json.dumps(data))
    args = ([inputs], [refs])
    report = stage(
        *args,
        tmp_path / "registered",
        [development, PRODUCT],
        registration=registration,
    )
    assert report["registration"]["reference_archive_uri"].endswith(PRODUCT)
    assert report["registration"]["source"]["sha256"] == sha256(registration)
    assert report["records"][0]["status"] == "verified"
    assert report["records"][0]["registration"]["relative_shift_mas_east_north"] == [
        0,
        0,
    ]
    assert report["records"][1]["registration"]["relative_shift_mas_east_north"] == [
        2400,
        2650,
    ]
    assert report["records"][0]["native_pixels"][
        "box_center_xy_zero_based"
    ] == pytest.approx([23, 18])
    with pytest.raises(ValueError, match="fit and/or development"):
        stage(
            *args,
            tmp_path / "evaluation",
            [PRODUCT, evaluation],
            registration=registration,
        )
    data["exposures"][development]["component"] = 1
    registration.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="incompatible registration component"):
        stage(
            *args,
            tmp_path / "incompatible",
            [PRODUCT, development],
            registration=registration,
        )
    del data["exposures"][development]
    registration.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="missing valid registration"):
        stage(
            *args,
            tmp_path / "unregistered",
            [PRODUCT, development],
            registration=registration,
        )


def test_registration_composes_in_tangent_plane_before_cutout(assets):
    inputs, _, *_ = assets
    box = json.loads(PILOT.read_text())["box"]
    native = WCS(
        dict(torchfits.read_header(str(inputs / PRODUCT), "SCI")), fix=False
    ).celestial
    raw_bounds, _, raw_center, _ = _cutout_geometry(native, box, (40, 50))
    mapping = _RegisteredWCS(native, box, [3000, 2000])
    bounds, _, center, error = _cutout_geometry(mapping, box, (40, 50))
    np.testing.assert_allclose(center, np.asarray(raw_center) + [3, -2], atol=1e-8)
    np.testing.assert_array_equal(bounds, np.asarray(raw_bounds) + [3, -2, 3, -2])
    assert error < 1e-8
    assert native.wcs.crpix.tolist() == [24, 19]
