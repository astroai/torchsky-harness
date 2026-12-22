import json

from astropy.wcs import WCS
import numpy as np
import pytest
import torch

from benchmarks.bench_psf_lmc_spatial import (
    PRODUCTS,
    _compare,
    _detector_bounds,
    _fit_bilinear,
    _training_support,
)
from benchmarks.smoke_psf_lmc_dithers import prepare_lmc_fields
from torchsky.catalogs import CrowdedEPSFField, CrowdedFieldExposure, fit_crowded_epsf
from torchsky.map.operators.epsf import SplinePixelResponse, native_pixel_stamp
from torchsky_harness.subject import sha256


@pytest.mark.parametrize("registered", [False, True])
def test_native_preparation_preserves_absolute_coordinates_and_frozen_products(
    tmp_path,
    registered,
):
    image = np.zeros((41, 41))
    image[20, 20] = 10
    flat = np.ones_like(image)
    records = []
    origins = [(100, 210), (102, 460), (280, 461), (280, 323)]
    phase = "development" if registered else "evaluation"
    products = (
        (*PRODUCTS[:3], "jw01476003004_04101_00001_nrcblong_cal.fits")
        if registered
        else PRODUCTS
    )
    phases = ("fit", "fit", "fit", phase)
    for index, (product, phase, (x0, y0)) in enumerate(
        zip(products, phases, origins, strict=True)
    ):
        path = tmp_path / (product + ".npz")
        np.savez(path, SCI=image, ERR=flat, AREA=flat, valid=flat.astype(bool))
        wcs = WCS(naxis=2)
        wcs.wcs.crpix = [x0 + 21, y0 + 21]
        wcs.wcs.crval = [80.0, -69.0]
        wcs.wcs.cdelt = [-1e-5, 1e-5]
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        shifted = registered and index > 0
        if shifted:
            wcs.wcs.crpix += [3, 2]
        records.append(
            {
                "archive_uri": f"mast:JWST/product/{product}",
                "phase": phase,
                "filter": "F277W",
                "status": "verified",
                "cutout": {"path": str(path), "sha256": sha256(path)},
                "calibration": {"pixel_area_sr": 1e-12},
                "native_pixels": {
                    "detector_shape_yx": [600, 500],
                    "bounds_xyxy_zero_based_half_open": [x0, y0, x0 + 41, y0 + 41],
                    "native_wcs_header": dict(wcs.to_header()),
                },
            }
        )
        if registered:
            records[-1]["registration"] = {
                "component": 0,
                "relative_shift_mas_east_north": [-108, 72] if shifted else [0, 0],
            }
    report = tmp_path / "ingestion.json"
    ingestion = {"records": records}
    if registered:
        ingestion.update(
            registration={
                "component": 0,
                "reference_archive_uri": records[0]["archive_uri"],
            },
            box={"ra": 80.0, "dec": -69.0},
        )
    report.write_text(json.dumps(ingestion))
    _, centers, training, held = prepare_lmc_fields(
        report, phases=phases, patch_count=1, detector_coordinates=True
    )
    lower, upper = _detector_bounds(records, products=products)
    assert lower.tolist() == [0, 0]
    assert upper.tolist() == [499, 599]
    assert centers[0].tolist() == [20, 20]
    rows = training[0].exposures(None)
    exposures = [(row.stamp, row.reference_to_detector) for row in rows]
    for (x0, y0), (stamp, transform) in zip(
        origins, [*exposures, *held[0][0]], strict=True
    ):
        expected = torch.tensor([x0 + 20, y0 + 20], dtype=torch.float64)
        torch.testing.assert_close(transform(lower), expected, atol=1e-7, rtol=0)
        torch.testing.assert_close(stamp.pixel_xy[9, 9], expected)
        assert stamp.data[9, 9] == 10
    if registered:
        records[-1]["phase"] = "evaluation"
        report.write_text(json.dumps(ingestion))
        with pytest.raises(ValueError, match="fit/development products"):
            prepare_lmc_fields(
                report,
                phases=(*phases[:3], "evaluation"),
                patch_count=1,
                detector_coordinates=True,
            )
    records[-1]["archive_uri"] = records[0]["archive_uri"]
    with pytest.raises(ValueError, match="four frozen NRCBLONG pilot products"):
        _detector_bounds(records, products=products)


def test_spatial_comparison_checks_support_and_scores_common_pixels():
    dtype = torch.float64
    lower = torch.zeros(2, dtype=dtype)
    upper = lower.new_full((2,), 127)
    axis = torch.arange(-1, 1.5, 0.5, dtype=dtype)
    search = torch.cartesian_prod(axis, axis)
    pixel_axis = torch.arange(-9, 10, dtype=dtype)
    yy, xx = torch.meshgrid(pixel_axis, pixel_axis, indexing="ij")
    local = torch.stack((xx, yy), dim=-1)
    knots = torch.arange(-6, 7, dtype=dtype) / 2
    fields, held = [], []
    for x0, y0 in ((22, 23), (95, 23), (22, 96), (95, 96)):
        sigma = lower.new_tensor([0.8 + x0 / 50000, 0.8 + y0 / 50000])
        density = torch.exp(-0.5 * (knots[:, None] / sigma).square())
        mass = density[:, 1, None] * density[None, :, 0]
        model = SplinePixelResponse(mass / mass.sum(), 2, center_on_mass=True)
        rows = []
        for index, (dx, dy) in enumerate(((0, 0), (2, -1), (0, -1), (5, 2))):
            origin = lower.new_tensor([x0 + dx, y0 + dy])

            def transform(positions, origin=origin):
                return positions + origin

            stars = model(local - lower.new_tensor([0.5, -0.5])) * 200
            variance = 1.0 + xx.abs() / 30
            stamp = native_pixel_stamp(
                stars + 2 + index, variance, x_slice=slice(0, 19), y_slice=slice(0, 19)
            )
            stamp.pixel_xy += local[0, 0] + origin
            rows.append((stamp, transform))

        def exposures(response, rows=tuple(rows[:2])):
            return [
                CrowdedFieldExposure(stamp, response, transform)
                for stamp, transform in rows
            ]

        fields.append(CrowdedEPSFField(exposures, search))
        held.append((tuple(rows[2:]), [0.0] * 4))

    with pytest.raises(ValueError, match="repeat native pixels"):
        _compare([fields[0], fields[0]], [held[0], held[0]], lower, upper)
    with pytest.raises(ValueError, match="training weights have rank"):
        _training_support(
            lower.new_tensor([[10, 5], [20, 5], [30, 5], [40, 5]]), lower, upper
        )

    result = _compare(fields, held, lower, upper, calibration_steps=2)
    support = result["training_support"]
    assert support["rank"] == 4
    assert support["source_visits"] == 8
    totals = result["totals"]["independent_visit"]
    assert len(totals["by_detector_quadrant"]) == 4
    assert totals["training_hull_coverage"]["outside"] >= 2
    methods = totals["all"]
    assert methods["stationary"]["pixels"] == methods["bilinear"]["pixels"]
    for name, metrics in methods.items():
        assert metrics["whitened_rms"] < 0.2
        fit = result["training_fits"][name]
        assert fit["calibration_chi2"] < fit["initial_chi2"]

    settings = dict(min_delta_chi2=36, max_sources=5, max_calibration_steps=2)
    stationary = fit_crowded_epsf(fields, model, **settings)
    cold, warmed, _, _ = _fit_bilinear(
        fields, model, stationary, lower, upper, settings, warm_starts=(0.0, 100.0)
    )
    assert set(warmed) == {0.0, 100.0}
    assert cold.initial_chi2 > stationary.chi2
    for fit in warmed.values():
        torch.testing.assert_close(fit.initial_chi2, stationary.chi2)
        assert fit.chi2 <= fit.initial_chi2
