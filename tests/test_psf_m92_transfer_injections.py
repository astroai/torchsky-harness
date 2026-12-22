from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarks import bench_psf_m92_transfer_injections as bench
from torchsky.map.operators.epsf import native_pixel_stamp


def test_transfer_weights_include_only_the_library_and_four_frozen_models():
    report = {
        "library_sha256": "pinned",
        "modes": bench.MODE_COUNT,
        "max_relative_change": bench.MAX_RELATIVE_CHANGE,
        "results": {
            f"{family}_{n}_exposures": {"weights": [0.01] * width}
            for n in bench.LMC_FIT_COUNTS
            for family, width in (("shared", 10), ("spatial", 30))
        },
    }
    report["results"]["stsci_optics"] = {"weights": []}
    weights = bench._weights(report, "pinned")
    assert list(weights) == [
        "library",
        "shared_2_exposures",
        "spatial_2_exposures",
        "shared_5_exposures",
        "spatial_5_exposures",
    ]
    report["results"]["spatial_5_exposures"]["weights"][0] = 1.0
    with pytest.raises(ValueError, match="invalid frozen correction weights"):
        bench._weights(report, "pinned")


def test_forced_transfer_pairs_fluxes_and_keeps_the_archived_peer_population(
    monkeypatch,
):
    dtype = torch.float64
    native = np.array([[6.0, 7.0], [9.1, 8.3]])
    locations = torch.from_numpy(np.vstack((native, [7.7, 6.1])))
    ids = ["a", "b"]
    axis = torch.arange(17, dtype=dtype)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    pixels = torch.stack((xx, yy), dim=-1)
    keep = torch.ones_like(xx, dtype=torch.bool)
    keep[7, 6] = False

    def fractions(pixel, center):
        return (-0.5 * (pixel - center).square().sum(-1)).exp() / (2 * np.pi)

    response = SimpleNamespace(pixel_fractions=fractions)

    def groups(mode, *args):
        exposures = []
        flux = locations.new_tensor([8, 3, 2] if mode == "control" else [12, 4, 2])
        for dx, background in ((0.0, 2.0), (0.3, -1.0)):

            def project(xy, dx=dx):
                return xy + xy.new_tensor([dx, -dx])

            signal = fractions(pixels[..., None, :], project(locations)) @ flux
            stamp = native_pixel_stamp(
                signal + background,
                1 + xx / 20,
                x_slice=slice(0, 17),
                y_slice=slice(0, 17),
                mask=keep,
            )
            exposures.append(
                SimpleNamespace(stamp=stamp, reference_to_detector=project)
            )
        yield 0, ids, native, exposures, locations.numpy()

    monkeypatch.setattr(bench, "_forced_groups", groups)
    fits = {
        mode: bench._fit(mode, None, response, None, None, {"library": np.empty(0)})
        for mode in bench.IMAGE_ROLES
    }
    truth = {
        "sources": [
            {
                "source_id": source_id,
                "native_xy_zero_based_by_dither": [position.tolist()],
                "aperture10_flux_ujy_by_dither": [injected, injected],
                "component": "primary",
                "boundary_case": False,
                "primary_core_mask_radius_pixel": 0,
            }
            for source_id, position, injected in zip(ids, native, (4, 1), strict=True)
        ]
    }
    peer_rows = [
        {
            "source_id": "a",
            "matched": False,
            "paired_flux_ujy": None,
            "injected_flux_ujy": 4,
        },
        {
            "source_id": "b",
            "matched": True,
            "paired_flux_ujy": 1.2,
            "injected_flux_ujy": 1,
        },
    ]
    for row in peer_rows:
        row.update(
            component="primary", boundary_case=False, primary_core_mask_radius_pixel=0
        )
    peer = {"forced": {"dolphot": {"sources": peer_rows}}}
    common, result = bench._score(truth, peer, fits)
    assert common == ["b"]
    library = result["library"]
    np.testing.assert_allclose(
        [row["paired_flux_ujy"] for row in library["sources"]], [4, 1], atol=1e-12
    )
    assert library["summary"]["all"]["n_paired_flux"] == 2
    assert library["common_measured_summary"]["all"]["n_paired_flux"] == 1
    assert result["dolphot"]["summary"]["all"]["n_paired_flux"] == 1
