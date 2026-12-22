from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.audit_cross_instrument_footprints import _ray_mask, audit, main


def _header(*, x_shift=0, width=100, height=100):
    return {
        "NAXIS": 2,
        "NAXIS1": width,
        "NAXIS2": height,
        "CRPIX1": (width + 1) / 2 - x_shift,
        "CRPIX2": (height + 1) / 2,
        "CRVAL1": 359.99,
        "CRVAL2": -30.0,
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CDELT1": 0.001,
        "CDELT2": 0.001,
    }


def _bundle(tmp_path, frame_id, *detectors):
    path = tmp_path / f"{frame_id}.json"
    path.write_text(
        json.dumps({"frames": [{"frame_id": frame_id, "detectors": detectors}]})
    )
    return str(path)


def test_known_overlap_and_unavailable_support_round_trip(tmp_path):
    left = _bundle(
        tmp_path,
        "wide",
        {"hdu": 1, "header": _header()},
        {"hdu": 2, "header": _header(x_shift=220)},
        {"hdu": 3, "header": None, "detector_id": "absent"},
        {"hdu": 4, "header": _header() | {"CTYPE2": "LINEAR"}},
    )
    right = _bundle(tmp_path, "narrow", {"hdu": 1, "header": _header(x_shift=50)})
    output = tmp_path / "report.json"
    main(["--left", left, "--right", right, "--output", str(output), "--omit-disjoint"])
    report = json.loads(output.read_text())
    detectors = report["left_frames"][0]["detectors"]
    assert [d["status"] for d in detectors] == ["valid", "valid", "missing", "invalid"]
    assert detectors[0]["pixel_bounds"] == [0.5, 100.5, 0.5, 100.5]
    assert detectors[0]["area_arcmin2"] == pytest.approx(36.0, rel=1e-5)
    assert detectors[2]["detector_id"] == "absent"
    assert detectors[2]["area_arcmin2"] is None

    pair = report["exposure_pairs"][0]
    assert pair["geometry_status"] == "partial"
    assert pair["detector_pair_counts"] == {
        "overlap": 1,
        "disjoint_bounds": 1,
        "unresolved_zero": 0,
        "unavailable": 2,
    }
    assert [row["left_hdu"] for row in pair["detector_pairs"]] == [1, 3, 4]
    assert [row["overlap_arcmin2"] for row in pair["detector_pairs"][1:]] == [
        None,
        None,
    ]
    overlap = pair["known_union_overlap"]
    assert overlap["status"] == "overlap"
    assert overlap["overlap_arcmin2"] == pytest.approx(18.0, rel=0.003)
    assert overlap["resolution_delta_arcmin2"] < 0.06
    coarse, fine = pair["grids"]["coarse"], pair["grids"]["fine"]
    assert fine["shape_yx"] == [2 * size for size in coarse["shape_yx"]]
    assert fine["cell_arcmin2"] == coarse["cell_arcmin2"] / 4


def test_chip_gap_is_disjoint_even_within_exposure_envelope(tmp_path):
    left = _bundle(
        tmp_path,
        "mosaic",
        {"hdu": 1, "header": _header(x_shift=-90)},
        {"hdu": 2, "header": _header(x_shift=90)},
    )
    right = _bundle(tmp_path, "in_gap", {"hdu": 1, "header": _header(width=50)})

    pair = audit([left], [right])["exposure_pairs"][0]

    assert pair["geometry_status"] == "complete"
    assert pair["known_union_overlap"]["overlap_arcmin2"] == 0.0
    assert pair["known_union_overlap"]["status"] == "disjoint_bounds"
    assert [p["status"] for p in pair["detector_pairs"]] == ["disjoint_bounds"] * 2


def test_exposure_overlap_is_a_union_and_datasec_trims_support(tmp_path):
    header = _header() | {"DATASEC": "[75:26,1:100]"}
    left = _bundle(
        tmp_path,
        "duplicate",
        {"hdu": 1, "header": header},
        {"hdu": 2, "header": header},
    )
    right = _bundle(tmp_path, "full", {"hdu": 1, "header": _header()})
    report = audit([left], [right])

    detector = report["left_frames"][0]["detectors"][0]
    assert detector["pixel_bounds"] == (25.5, 75.5, 0.5, 100.5)
    assert detector["bounds_source"] == "DATASEC"
    pair = report["exposure_pairs"][0]
    overlap = pair["known_union_overlap"]["overlap_arcmin2"]
    assert overlap == pytest.approx(18.0, rel=0.003)
    assert [p["overlap_arcmin2"] for p in pair["detector_pairs"]] == [overlap, overlap]


def test_ray_mask_keeps_a_concave_boundary():
    vertices = np.array([[0, 0], [3, 0], [3, 1], [1, 1], [1, 3], [0, 3]])
    centers = np.array([0.5, 1.5, 2.5])
    result = _ray_mask(vertices, centers, centers)
    assert result.tolist() == [
        [True, True, True],
        [True, False, False],
        [True, False, False],
    ]


def test_staged_wircam_reads_compressed_detector_dimensions_and_wcs():
    path = (
        Path(__file__).resolve().parents[1]
        / "data/wircam/15AD91-OGLE-2008-BLG-270-H/1801935s.fits.fz"
    )
    if not path.is_file():
        pytest.skip("local WIRCam archive product unavailable")
    report = audit([f"1801935s={path}"], [str(path)], resolution=128)
    detectors = report["left_frames"][0]["detectors"]

    assert [d["hdu"] for d in detectors] == [1, 2, 3, 4]
    assert [d["detector_id"] for d in detectors] == [
        "HAWAII-2RG-#77",
        "HAWAII-2RG-#52",
        "HAWAII-2RG-#54",
        "HAWAII-2RG-#60",
    ]
    assert all(d["status"] == "valid" for d in detectors)
    assert all(d["pixel_bounds"] == (0.5, 2048.5, 0.5, 2048.5) for d in detectors)
    assert all(100 < d["area_arcmin2"] < 120 for d in detectors)
    pair = report["exposure_pairs"][0]
    assert pair["geometry_status"] == "complete"
    assert pair["detector_pair_counts"]["overlap"] == 4
    assert pair["known_union_overlap"]["overlap_arcmin2"] == pytest.approx(
        sum(d["area_arcmin2"] for d in detectors),
        rel=0.025,
    )
