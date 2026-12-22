"""Exercise Source Extractor, PSFEx and held native stamps end to end."""

import shutil
import subprocess

import numpy as np
import pytest
import torch
import torchfits

from benchmarks._psfex import fit_psfex, render_psfex


def test_psfex_predicts_native_stamps_from_disjoint_ldac_rows(tmp_path):
    pytest.importorskip("galsim")
    sex = shutil.which("source-extractor") or shutil.which("sex")
    exe = shutil.which("psfex")
    if not sex or not exe:
        pytest.skip("requires Source Extractor and PSFEx")

    rng = np.random.default_rng(431)
    size = 640
    image = rng.normal(110, 3, (size, size)).astype(np.float32)
    x, y = np.meshgrid(np.arange(23) - 11, np.arange(23) - 11)
    for cy in range(27, size - 27, 54):
        for cx in range(27, size - 27, 54):
            dx, dy = rng.uniform(-0.4, 0.4, 2)
            sigma = 1.25 + 0.27 * cx / size
            source = rng.uniform(550, 2400) * np.exp(
                -((x - dx) ** 2 + (y - dy) ** 2) / (2 * sigma**2)
            )
            image[cy - 11 : cy + 12, cx - 11 : cx + 12] += source
    science = tmp_path / "science.fits"
    torchfits.write(str(science), torch.from_numpy(image))
    params = tmp_path / "sex.param"
    params.write_text(
        "NUMBER\nX_IMAGE\nY_IMAGE\nFLUX_RADIUS\nSNR_WIN\nFLUX_APER(1)\nFLUXERR_APER(1)\nELONGATION\nFLAGS\nVIGNET(27,27)\n"
    )
    catalog = tmp_path / "stars.ldac"
    subprocess.run(
        [
            sex,
            str(science),
            "-CATALOG_NAME",
            str(catalog),
            "-CATALOG_TYPE",
            "FITS_LDAC",
            "-PARAMETERS_NAME",
            str(params),
            "-FILTER",
            "N",
            "-DETECT_THRESH",
            "5",
            "-ANALYSIS_THRESH",
            "5",
            "-SATUR_LEVEL",
            "65535",
            "-VERBOSE_TYPE",
            "QUIET",
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    with torchfits.open(str(catalog)) as hdus:
        stars = hdus["LDAC_OBJECTS"].read(mmap=False)
    numbers = stars["NUMBER"]
    held = numbers % 4 == 0
    xy = np.stack((stars["X_IMAGE"][held], stars["Y_IMAGE"][held]), -1) - 1
    model, record = fit_psfex(catalog, numbers[~held], tmp_path / "fit", executable=exe)
    stamps = render_psfex(model, xy, np.rint(xy).astype(int) - 10, 21)
    assert stamps.shape == (int(held.sum()), 21, 21) and len(stamps) >= 20
    assert np.isfinite(stamps).all() and np.all(
        (stamps.sum((1, 2)) > 0.96) & (stamps.sum((1, 2)) < 1.04)
    )
    assert record["training_rows"] == int((~held).sum())
    assert (
        6 <= record["accepted_rows"] <= record["loaded_rows"] <= record["training_rows"]
    )
    with torchfits.open(str(model.parent / "training.ldac")) as training:
        np.testing.assert_array_equal(
            training["LDAC_OBJECTS"].read(mmap=False)["NUMBER"], numbers[~held]
        )
