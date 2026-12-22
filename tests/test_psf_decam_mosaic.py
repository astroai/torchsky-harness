"""Regression contracts for the frozen DECaPS-East cohort and CCD footprint."""

from collections import defaultdict
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torchfits

from benchmarks import stage_psf_decam_mosaic as stage


def test_frozen_crowded_mosaic_keeps_nights_and_archive_products_together():
    manifest = Path(__file__).resolve().parents[1] / (
        "campaigns/continuous_sky/protocol/in/psf_decam_east_20261205.json.gz"
    )
    with gzip.open(manifest, "rt") as stream:
        inventory = json.load(stream)
    by_night = defaultdict(set)
    for visit in inventory["visits"]:
        by_night[visit["night"]].add(visit["split"])
        assert set(visit["products"]) == stage.PRODUCTS
        if visit["proposal"] == "2023A-716082":
            assert visit["split"] == "blind_2023"
    assert (
        len(inventory["visits"])
        == len({v["exposure_id"] for v in inventory["visits"]})
        == 1707
    )
    assert len(by_night) == 61 and all(len(splits) == 1 for splits in by_night.values())


def test_roster_follows_physical_ccd_numbers_and_rejects_missing_chips(monkeypatch):
    from contextlib import nullcontext

    hdus = [
        SimpleNamespace(header={"EXPNUM": 11, "NEXTEND": 2}),
        SimpleNamespace(
            header={"CCDNUM": 62, "DETPOS": "N31", "ZNAXIS1": 2046, "ZNAXIS2": 4094}
        ),
        SimpleNamespace(
            header={"CCDNUM": 1, "DETPOS": "S29", "NAXIS1": 2048, "NAXIS2": 4096}
        ),
    ]
    monkeypatch.setattr(stage.torchfits, "open", lambda path: nullcontext(hdus))
    path = Path("native-ooi.fits.fz")
    result = stage.inspect_product(path, 11, {1, 62})
    assert result["ccd"][62]["hdu"] == 1 and result["ccd"][1]["hdu"] == 2
    with pytest.raises(ValueError, match=r"Missing \[2\]"):
        stage.inspect_product(path, 11, {1, 2, 62})
    hdus.append(hdus[2])
    with pytest.raises(ValueError, match="repeats CCD 1"):
        stage.inspect_product(path, 11, {1, 62})


def test_native_window_keeps_original_positions_and_independent_hdu_indices(tmp_path):
    image = torch.arange(20, dtype=torch.float32).reshape(4, 5)
    weight = torch.full_like(image, 2)
    weight[2, 3] = 0
    quality = torch.zeros((4, 5), dtype=torch.int16)
    quality[1, 2] = 4
    products = {}
    for name, pixels, index in (
        ("image", image, 1),
        ("wtmap", weight, 2),
        ("dqmask", quality, 3),
    ):
        path = tmp_path / f"{name}.fits"
        hdus = [torchfits.TensorHDU(torch.full_like(pixels, -1)) for _ in range(index)]
        torchfits.HDUList([*hdus, torchfits.TensorHDU(pixels)]).write(str(path))
        products[name] = {
            "file": path.name,
            "ccd": {17: {"shape_yx": [4, 5], "hdu": index}},
        }
    stamp = stage.read_native_window(tmp_path, {"products": products}, 17, (2, 1, 5, 3))
    torch.testing.assert_close(stamp.data, image[1:3, 2:5])
    torch.testing.assert_close(stamp.pixel_xy[0, 0], torch.tensor([2.0, 1.0]))
    torch.testing.assert_close(stamp.pixel_xy[1, -1], torch.tensor([4.0, 2.0]))
    assert stamp.valid_mask.tolist() == [[False, True, True], [True, False, True]]
    torch.testing.assert_close(stamp.variance[stamp.valid_mask], torch.full((4,), 0.5))
