import numpy as np
import torch
import torchfits

from benchmarks.stage_psf_m92_injections import (
    _add_to_planes,
    _inject_exposure,
    pixel_response,
)


def test_integrate_shifted_fine_cells_in_native_pixels():
    model = np.ones((4, 4)) / 16
    axis = np.arange(-3, 4)
    offset = [0.25, -0.5]
    expected = np.zeros((7, 7))
    expected[2:4, 3:5] = [[0.375, 0.125], [0.375, 0.125]]
    np.testing.assert_allclose(pixel_response(model, 4, axis, axis, offset), expected)


def test_paired_flux_noise_and_footprint_are_published_identically(tmp_path):
    signal = np.array([[0, 1], [0, 0]], dtype=np.float64)
    noise = np.ones((2, 2), dtype=np.float32)
    science = np.full((2, 2), 2.0, dtype=np.float32)
    flag = np.zeros((2, 2), dtype=np.uint32)
    masked = np.array([[False, False], [True, False]])
    common, injected = _add_to_planes(
        signal,
        science,
        noise,
        noise,
        flag,
        masked,
        noise,
        5.0,
        np.random.default_rng(8),
    )
    np.testing.assert_array_equal(common[3], injected[3])
    np.testing.assert_array_equal(common[3], [[0, 0], [1, 0]])
    assert np.isnan(common[0][1, 0]) and np.isnan(injected[0][1, 0])
    assert injected[0][0, 1] > common[0][0, 1]
    np.testing.assert_allclose(injected[1] ** 2 - 1, signal / 5, atol=1e-6)
    path = tmp_path / "synthetic.fits"
    torchfits.write(
        path,
        np.zeros((4, 4), dtype=np.float32),
        header={"INSTRUME": "NIRCAM"},
        checksum=True,
    )
    torchfits.write_subset(path, injected[0], (1, 2))
    actual = torchfits.read(path).numpy()
    np.testing.assert_array_equal(actual[1:3, 2:4], injected[0])
    assert torchfits.read_header(path)["INSTRUME"] == "NIRCAM"


def test_injection_preserves_mef_and_common_mask(tmp_path):
    source = tmp_path / "synthetic.fits"
    shape = (39, 43)
    original = np.full(shape, 2.0, dtype=np.float32)
    torchfits.write(source, np.zeros(1), header={"EFFEXPTM": 120.0})
    for index, name in enumerate(("SCI", "ERR", "VAR_POISSON", "DQ", "AREA"), 1):
        data = np.zeros(shape, dtype=np.uint32) if name == "DQ" else original
        torchfits.insert_hdu(
            str(source),
            torch.from_numpy(data),
            index,
            header={"EXTNAME": name, "BUNIT": "MJy/sr"},
        )
    cached = tmp_path / "cutout.npz"
    np.savez(cached, in_box=np.ones(shape, dtype=bool))
    record = {
        "native_pixels": {
            "bounds_xyxy_zero_based_half_open": [0, 0, 43, 39],
            "detector_shape_yx": list(shape),
        },
        "calibration": {"pixel_area_sr": 1e-12, "photom_mjysr_per_dn_per_second": 0.4},
        "cutout": {"path": str(cached)},
    }
    for mode in ("control", "injected"):
        (tmp_path / mode / "images").mkdir(parents=True)
    star = {
        "native_xy_zero_based_by_dither": [[20.25, 19.0]],
        "total_flux_ujy": 20.0,
        "component_core_mask_radius_pixel": 0.6,
        "aperture10_flux_ujy_by_dither": [],
    }
    profile = np.ones((16, 16), dtype=np.float64) / 256
    _inject_exposure(source, tmp_path, record, [star], 0, profile, 4)
    assert star["aperture10_flux_ujy_by_dither"] == [20.0]
    outputs = [
        tmp_path / mode / "images" / source.name for mode in ("control", "injected")
    ]
    masks = [torchfits.read(path, hdu="DQ").numpy() for path in outputs]
    np.testing.assert_array_equal(*masks)
    assert masks[0][19, 20] == 1
    for path in outputs:
        assert torchfits.read_header(path)["EFFEXPTM"] == 120.0
        np.testing.assert_array_equal(
            torchfits.read(path, hdu="AREA").numpy(), original
        )
        assert np.isnan(torchfits.read(path, hdu="SCI").numpy()[19, 20])
    with np.load(tmp_path / "injected" / "cutout.npz") as planes:
        assert not planes["valid"][19, 20]
        assert planes["ERR"][19, 21] > 2
