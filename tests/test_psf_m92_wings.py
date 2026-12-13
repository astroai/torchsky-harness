import json

from astropy.wcs import WCS
import torch

from benchmarks import bench_psf_m92_wings as bench
from benchmarks.bench_psf_m92_wings import LibraryResponse, _methods
from torchsky.catalogs import CrowdedEPSFField, CrowdedFieldExposure
from torchsky.map.operators.epsf import NativePixelStamp
from torchsky_harness.subject import sha256


def test_native_library_interpolates_detector_and_pixel_phase_coordinates():
    sy, sx, py, px = torch.meshgrid(
        torch.arange(5, dtype=torch.float64),
        torch.arange(5, dtype=torch.float64),
        torch.arange(7, dtype=torch.float64),
        torch.arange(7, dtype=torch.float64),
        indexing="ij",
    )
    table = (1 + sx + 2 * sy + 3 * px + 4 * py)[..., None, None].expand(
        5, 5, 7, 7, 49, 49
    )
    response = LibraryResponse(table)
    centers = table.new_tensor([[256.2, 639.8], [1407.7, 767.1]]).requires_grad_()
    xy = (centers.detach() + 0.5).floor()[:, None, :] + table.new_tensor(
        [[0, 0], [1, -1], [27, 0]]
    )
    answer = response.pixel_fractions(xy, centers[:, None, :])
    phase = (centers - (centers + 0.5).floor()) * 5 + 3
    field = (centers + 0.5) / 512
    expected = 1 + field[:, 0] + 2 * field[:, 1] + 3 * phase[:, 0] + 4 * phase[:, 1]
    torch.testing.assert_close(answer[:, :2], expected[:, None].expand(2, 2))
    torch.testing.assert_close(answer[:, 2], torch.zeros_like(expected))
    derivative = torch.autograd.grad(answer[:, 0].sum(), centers)[0]
    torch.testing.assert_close(
        derivative, table.new_tensor([[15 + 1 / 512, 20 + 2 / 512]]).expand(2, 2)
    )


def test_wing_alternatives_preserve_common_aperture_and_nominal_mean():
    axis = torch.arange(-24, 25, dtype=torch.float64)
    radius2 = axis[:, None].square() + axis.square()
    response, methods = _methods((1 + radius2).pow(-2).expand(5, 5, 7, 7, 49, 49))
    weak, strong = methods["wing_ensemble"]
    aperture = radius2 <= 100
    for table in (response.table, weak.table, strong.table):
        mass = table[..., aperture].sum(-1)
        torch.testing.assert_close(mass, torch.ones_like(mass))
    torch.testing.assert_close((weak.table + strong.table) / 2, response.table)
    assert strong.table[0, 0, 3, 3, 24, 29] > weak.table[0, 0, 3, 3, 24, 29]


def test_native_benchmark_fits_two_stamps_and_scores_reserved_stamp(
    monkeypatch, tmp_path
):
    axis = torch.arange(-24, 25, dtype=torch.float64)
    radius2 = axis[:, None].square() + axis.square()
    table = (1 + radius2).pow(-2).expand(5, 5, 7, 7, 49, 49)
    model, _ = _methods(table)
    local = torch.arange(-9, 10, dtype=axis.dtype)
    yy, xx = torch.meshgrid(local, local, indexing="ij")
    pixels = torch.stack((xx, yy), -1)
    shots = []
    for index in range(3):
        origin = axis.new_tensor([81 + 10 * index, 114 + 5 * index])
        xy = pixels + origin
        image = 15 * model.pixel_fractions(xy, origin) + index
        stamp = NativePixelStamp(image, torch.full_like(image, 1e-4), xy)

        def transform(position, origin=origin):
            return position + origin

        shots.append((stamp, transform))

    def exposures(response):
        return [
            CrowdedFieldExposure(stamp, response, mapping)
            for stamp, mapping in shots[:2]
        ]

    field = CrowdedEPSFField(exposures, axis.new_zeros((1, 2)))
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    records = [
        {
            "archive_uri": f"synthetic-dither-{i}",
            "native_pixels": {"native_wcs_header": dict(wcs.to_header())},
        }
        for i in range(3)
    ]
    monkeypatch.setattr(
        bench,
        "prepare_lmc_fields",
        lambda *args, **kwargs: (
            records,
            [axis.new_zeros((2,))],
            [field],
            [(shots[2:], [0.0, 0.0, 0.0])],
        ),
    )
    ingestion = tmp_path / "ingestion.json"
    ingestion.write_text(json.dumps({"manifest_sha256": sha256(bench.MANIFEST)}))
    result = bench.measure(ingestion, table, cap=1)
    assert result["training"] == ["synthetic-dither-0", "synthetic-dither-1"]
    assert result["reserved"] == "synthetic-dither-2"
    nominal = result["results"]["library"]
    assert nominal["totals"]["rms_ujy_per_pixel"] < 1e-10
    [ensemble_patch] = result["results"]["wing_ensemble"]["patches"]
    [star] = ensemble_patch["sources"]
    assert 14 < star["flux_ujy"] < 16
