import base64
import gzip
import hashlib
import json

import numpy as np
import pytest

from benchmarks import bench_psf_mccd as mccd_bench
from benchmarks import bench_psf_megacam_focal_plane as mosaic
from scripts.canfar.collect_psf_mccd import recover, summarize


def test_mccd_detector_phase_uses_array_axis_order():
    rows = [{"centre": np.array([8.25, 7.75])}]
    np.testing.assert_array_equal(mccd_bench._mccd_shifts(rows), [[-0.75, -0.25]])


def test_mccd_lanczos_shift_preserves_adaptive_size():
    import galsim

    utils = pytest.importorskip("mccd.utils")
    row = {"ccd": "ccd10", "focal": np.array([11500.0, 7400.0])}
    base = mccd_bench._point_images([{**row, "centre": np.array([8.5, 8.5])}])[0]
    target = {**row, "centre": np.array([8.8, 8.1])}
    native = mccd_bench._point_images([target])[0]
    kernels, _ = utils.shift_ker_stack(mccd_bench._mccd_shifts([target]), 1)
    moved = utils.degradation_op(base, kernels[..., 0], 1)
    moments = galsim.hsm.FindAdaptiveMom(galsim.ImageD(moved))
    np.testing.assert_allclose(
        [moments.moments_centroid.x - 1, moments.moments_centroid.y - 1],
        target["centre"],
        atol=1e-4,
        rtol=0,
    )
    assert mosaic.shape_errors(native, moved, galsim)[0] == pytest.approx(0, abs=1e-5)


def test_synthetic_psf_is_pixel_integrated_with_requested_center():
    centre = np.array([8.3, 7.7])
    row = {"ccd": "ccd00", "focal": np.array([2600.0, 1400.0]), "centre": centre}
    image = mccd_bench._point_images([row])[0]
    assert image.sum() == pytest.approx(1, abs=4e-7)
    centroid = np.einsum("ij,ijx->x", image, mosaic.XY) / image.sum()
    np.testing.assert_allclose(centroid, centre, atol=2e-6, rtol=0)


def test_mccd_synthetic_split_covers_all_forty_ccds():
    pytest.importorskip("mccd")
    training, reserved, galaxies = mccd_bench._synthetic_rows(mccd_bench.SEED)
    assert {row["ccd"] for row in training} == set(mosaic.CCD_IDS)
    assert {row["ccd"] for row in reserved} == set(mosaic.CCD_IDS)
    assert {row["ccd"] for row in galaxies} == set(mosaic.CCD_IDS)
    ids = [row["id"] for row in training + reserved + galaxies]
    assert len(ids) == len(set(ids)) == 1000


def test_canfar_result_requires_complete_log_and_complete_mosaic():
    by_ccd = {
        chip: {"scored": int(chip != "ccd39"), "failed": []} for chip in mosaic.CCD_IDS
    }
    by_ccd["ccd39"]["failed"].append({"star_id": "ccd39", "reason": "HSM failure"})
    value = {
        "detectors": {chip: {} for chip in mosaic.CCD_IDS},
        "training_ids": ["cal"],
        "reserved_ids": list(mosaic.CCD_IDS),
        "metrics": {
            method: {
                "star_residuals": {chip: [0.0] * 4 for chip in mosaic.CCD_IDS[:-1]},
                "by_ccd": by_ccd,
            }
            for method in ("mccd", "torchsky")
        },
    }
    raw = json.dumps(value).encode()
    digest = hashlib.sha256(raw).hexdigest()
    encoded = base64.b64encode(gzip.compress(raw)).decode()
    log = f"MCCD_SCORE_SHA256 {digest}  shapes.json\nMCCD_SCORE_BASE64 {encoded}\n"
    with pytest.raises(ValueError, match="no complete successful"):
        recover(log)
    restored, _, actual_digest = recover(log + "MCCD_EXIT 0\n")
    result = summarize(restored, "example", actual_digest)
    assert result["reserved_stars"] == 40 and result["score_sha256"] == digest
    restored, _, _ = recover(log + "MCCD_EXIT 0\n")
    restored["paired_measurable_support"] = {
        "star_count": 39,
        "excluded_ids": ["ccd39"],
        "metrics": json.loads(json.dumps(restored["metrics"])),
    }
    summary = summarize(restored, "example", actual_digest)
    assert (
        summary["paired_measurable_support"]["metrics"]["mccd"][
            "median_signed_fractional_size_error"
        ]
        == 0.0
    )
    value["detectors"].pop("ccd39")
    with pytest.raises(ValueError, match="full mosaic"):
        summarize(value, "example", digest)
