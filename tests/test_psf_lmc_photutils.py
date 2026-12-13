import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from benchmarks import bench_psf_lmc_photutils as bench
from benchmarks.bench_psf_lmc_photutils import (
    _fit_field,
    _fit_scene_transfer,
    _held_metrics,
    _reserved_products,
    _torch_response,
    measure,
)
from benchmarks.bench_psf_lmc_spatial import PRODUCTS
from benchmarks.stage_psf_lmc_native import PILOT
import torchsky.catalogs as catalogs
from torchsky.catalogs import CrowdedEPSFField, CrowdedFieldExposure
from torchsky.map.operators.epsf import (
    BilinearSplinePixelResponse,
    GaussianPixelResponse,
    SplinePixelResponse,
    native_pixel_stamp,
)
from torchsky_harness.subject import sha256


def test_reserved_ingestion_checks_frozen_products_and_phases(tmp_path):
    development = "jw01476003004_04101_00001_nrcblong_cal.fits"
    evaluation = "jw01476001001_02101_00002_nrcblong_cal.fits"
    products = (*PRODUCTS[:3], development)
    report = tmp_path / "ingestion.json"
    ingestion = {
        "manifest_sha256": sha256(PILOT),
        "records": [{"archive_uri": f"mast:JWST/product/{name}"} for name in products],
    }
    report.write_text(json.dumps(ingestion))
    assert _reserved_products(report, development, "development") == products

    with pytest.raises(ValueError, match="frozen F277W development"):
        _reserved_products(report, evaluation, "development")
    with pytest.raises(ValueError, match="frozen F277W evaluation"):
        _reserved_products(report, development, "evaluation")

    ingestion["records"][-1]["archive_uri"] = f"mast:JWST/product/{evaluation}"
    report.write_text(json.dumps(ingestion))
    assert _reserved_products(report, evaluation, "evaluation") == (
        *PRODUCTS[:3],
        evaluation,
    )
    with pytest.raises(ValueError, match="four frozen NRCBLONG pilot products"):
        _reserved_products(report, development, "development")
    with pytest.raises(ValueError, match="choose one development or evaluation"):
        measure(
            report, "", development_product=development, evaluation_product=evaluation
        )

    with pytest.raises(ValueError, match="requires --compare-stationary-start"):
        measure(report, "", spatial_regularization=(1.0,))
    with pytest.raises(ValueError, match="positive and finite"):
        measure(
            report, "", compare_stationary_start=True, spatial_regularization=(0.0,)
        )


def test_common_fit_and_reserved_metric_on_native_dithered_blend():
    dtype = torch.float64
    xy = torch.tensor([[-0.34, 0.22], [1.16, 0.59]], dtype=dtype)
    flux = torch.tensor([19.0, 7.5], dtype=dtype)
    centers = (8.4, 9.6)
    model = GaussianPixelResponse(torch.tensor([0.7, 0.83], dtype=dtype))
    y, x = torch.meshgrid(
        torch.arange(19, dtype=dtype), torch.arange(19, dtype=dtype), indexing="ij"
    )
    pixels = torch.stack((x, y), -1)
    training = []
    for index, origin in enumerate((centers, (9.1, 8.23), (8.2, 9.27))):
        center = xy.new_tensor(origin)

        def transform(points, center=center):
            return points + center

        signal = model(pixels[..., None, :] - transform(xy)) @ flux
        level = 3 - index * 0.2
        keep = torch.ones_like(x, dtype=torch.bool)
        keep[8 + index, 9] = False
        stamp = native_pixel_stamp(
            signal + level,
            0.3 + (x + y) / 70,
            x_slice=slice(0, 19),
            y_slice=slice(0, 19),
            mask=keep,
        )
        training.append(CrowdedFieldExposure(stamp, model, transform))

    start = torch.cat((xy + 0.16, 1.02 * flux[:, None]), dim=-1).numpy()
    profile = _torch_response(model)
    fit, backgrounds, chi2, converged = _fit_field(training[:2], profile, start)
    assert converged
    assert chi2 < 1e-16
    np.testing.assert_allclose(fit[:, :2], xy.numpy(), atol=2e-8)
    np.testing.assert_allclose(fit[:, 2], flux.numpy(), atol=2e-7)
    np.testing.assert_allclose(backgrounds, [3, 2.8], atol=2e-8)
    reserve = training[2]
    metrics = _held_metrics(reserve.stamp, reserve.reference_to_detector, fit, profile)
    assert metrics["pixels"] > 150 and metrics["chi2"] < 1e-16


def test_common_solver_keeps_absolute_detector_position_for_spatial_psf():
    dtype = torch.float64
    origin = torch.tensor([30.0, 40.0], dtype=dtype)
    upper = origin + 10
    narrow = torch.zeros((3, 3), dtype=dtype)
    narrow[1, 1] = 1
    broad = torch.full_like(narrow, 1 / 9)
    corner_masses = torch.stack((narrow, broad, narrow, broad)).reshape(2, 2, 3, 3)
    model = BilinearSplinePixelResponse(corner_masses, 2, origin, upper)
    axis = torch.arange(19, dtype=dtype)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    native = torch.stack((xx, yy), dim=-1) + origin - 4
    reference_xy = origin.new_tensor([[0.1, -0.2], [1.65, 0.55]])
    flux = origin.new_tensor([17.0, 9.0])
    training = []
    for index, dx in enumerate((1.7, 6.5, 4.1)):
        detector_origin = origin + origin.new_tensor([dx, 4.8])

        def transform(points, detector_origin=detector_origin):
            return points + detector_origin

        centers = transform(reference_xy)
        offset = native[..., None, :] - centers
        weight = (centers[:, 0] - origin[0]) / 10
        columns = (1 - weight) * SplinePixelResponse(narrow, 2)(offset)
        columns += weight * SplinePixelResponse(broad, 2)(offset)
        stamp = native_pixel_stamp(
            columns @ flux + 2 + index,
            1.0 + xx / 50,
            x_slice=slice(0, 19),
            y_slice=slice(0, 19),
        )
        stamp.pixel_xy += native[0, 0]
        training.append(CrowdedFieldExposure(stamp, model, transform))

    profile = _torch_response(model)
    start = torch.cat((reference_xy + 0.15, flux[:, None] * 1.03), dim=-1).numpy()
    fit, _, chi2, converged = _fit_field(training[:2], profile, start)
    assert converged and chi2 < 1e-15
    np.testing.assert_allclose(fit[:, :2], reference_xy.numpy(), atol=1e-8)
    np.testing.assert_allclose(fit[:, 2], flux.numpy(), atol=1e-7)
    reserve = training[-1]
    metrics = _held_metrics(reserve.stamp, reserve.reference_to_detector, fit, profile)
    assert metrics["pixels"] > 150 and metrics["chi2"] < 1e-15


@pytest.mark.parametrize("transfer", [False, True])
def test_visit_adaptation_fits_disjoint_target_patches_and_scores_only_reserved(
    tmp_path, monkeypatch, transfer
):
    source = "jw01476003004_04101_00001_nrcblong_cal.fits"
    development = "jw01476003004_04101_00002_nrcblong_cal.fits" if transfer else source
    targets = (source, development) if transfer else (development,)
    transfer_product = source if transfer else None
    records = [
        {
            "archive_uri": f"mast:JWST/product/{product}",
            "registration": {"component": 0, "relative_shift_mas_east_north": [i, i]},
            "native_pixels": {
                "detector_shape_yx": [64, 64],
                "bounds_xyxy_zero_based_half_open": [0, 0, 64, 64],
            },
        }
        for i, product in enumerate((*PRODUCTS[:3], *targets))
    ]
    report = tmp_path / "ingestion.json"
    ingestion = {"manifest_sha256": sha256(PILOT), "records": records}
    report.write_text(json.dumps(ingestion))
    with pytest.raises(ValueError, match="requires a registered development product"):
        measure(
            report,
            "",
            compare_visit_adaptation=True,
            development_product=development,
            scene_transfer_product=transfer_product,
        )
    if transfer:
        with pytest.raises(ValueError, match="same development visit"):
            _reserved_products(
                report,
                development,
                "development",
                scene_transfer_product="jw04447001004_04101_00001_nrcblong_cal.fits",
            )
    ingestion["registration"] = {"component": 0}
    report.write_text(json.dumps(ingestion))

    xy = torch.tensor([[0.1, 0.2]], dtype=torch.float64)
    flux = xy.new_tensor([17.0])
    shift = xy.new_tensor([0.35, -0.2])
    gain = 1.2
    source_shift, source_gain = xy.new_tensor([-0.17, 0.26]), 0.92
    updated_xy, updated_flux_factor = xy + xy.new_tensor([0.25, -0.15]), 1.55
    mass = xy.new_ones((3, 3)) / 9
    response = SplinePixelResponse(mass, 2, center_on_mass=True)
    axis = torch.arange(19, dtype=xy.dtype)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    local = torch.stack((xx, yy), dim=-1)
    centers, training, reserved = [], [], []
    for offset in (0, 30):
        center = xy.new_tensor([9 + offset, 9 + offset])
        centers.append(center.numpy())

        def transform(points, center=center):
            return points + center

        def stamp(shift_xy, factor, scene_xy=xy):
            pixels = local + offset
            fractions = response(pixels[..., None, :] - transform(scene_xy) - shift_xy)
            image = native_pixel_stamp(
                fractions @ (factor * flux) + 2,
                1 + xx / 30 + yy / 40,
                x_slice=slice(0, 19),
                y_slice=slice(0, 19),
            )
            image.pixel_xy += offset
            return image

        fixed = stamp(0, 1)
        visit_xy = updated_xy if transfer and offset == 0 else xy
        visit_factor = updated_flux_factor if transfer and offset == 0 else 1
        target = stamp(shift, gain * visit_factor, visit_xy)
        training.append(
            CrowdedEPSFField(
                lambda psf, fixed=fixed, transform=transform: [
                    CrowdedFieldExposure(fixed, psf, transform),
                    CrowdedFieldExposure(fixed, psf, transform),
                ],
                xy.new_tensor([[-1, -1], [1, 1]]),
            )
        )
        measured = [(fixed, transform)]
        if transfer:
            measured.append(
                (stamp(source_shift, source_gain * visit_factor, visit_xy), transform)
            )
        measured.append((target, transform))
        reserved.append((measured, [0.0] * len(records)))

    def prepare(path, *, phases, patch_count, detector_coordinates):
        assert (phases, patch_count, detector_coordinates) == (
            ("fit", "fit", "fit", *(["development"] * len(targets))),
            2,
            True,
        )
        return records, centers, training, reserved

    discovery = SimpleNamespace(positions_xy=xy, flux=flux, stop_reason="threshold")
    base = SimpleNamespace(
        discoveries=[discovery, discovery],
        response=response,
        initial_chi2=1.0,
        chi2=0.0,
    )
    calls = []

    def fit_visit(fields, initial_response, **settings):
        (field,) = fields
        source_fit = transfer and field.stamp is reserved[1][0][-2][0]
        assert source_fit or field.stamp is reserved[1][0][-1][0]
        torch.testing.assert_close(field.source_xy, xy + 39)
        torch.testing.assert_close(field.flux, flux)
        assert initial_response is response
        calls.append(settings)
        return SimpleNamespace(
            response=response,
            shift_xy=source_shift if source_fit else shift,
            gain=source_gain if source_fit else gain,
            initial_chi2=1.0,
            chi2=0.0,
            background=xy.new_tensor([2.0]),
        )

    monkeypatch.setattr(bench, "PATCH_COUNT", 1)
    monkeypatch.setattr(bench, "VISIT_CALIBRATION_PATCHES", 1)
    monkeypatch.setattr(bench, "prepare_lmc_fields", prepare)
    monkeypatch.setattr(bench, "fit_crowded_epsf", lambda *args, **kwargs: base)
    monkeypatch.setattr(
        bench, "_fit_photutils", lambda *args: (_torch_response(response), {})
    )
    monkeypatch.setattr(bench, "identify_subject", lambda: {})
    wheel_identity = json.dumps({"archive_info": {"hashes": {"sha256": "wheel"}}})
    monkeypatch.setattr(
        bench,
        "distribution",
        lambda _: SimpleNamespace(read_text=lambda _: wheel_identity),
    )
    monkeypatch.setattr(
        catalogs,
        "CrowdedVisitField",
        lambda stamp, source_xy, flux: SimpleNamespace(
            stamp=stamp, source_xy=source_xy, flux=flux
        ),
        raising=False,
    )
    monkeypatch.setattr(catalogs, "fit_visit_epsf", fit_visit, raising=False)

    def run():
        return measure(
            report,
            "wheel",
            compare_visit_adaptation=True,
            development_product=development,
            scene_transfer_product=transfer_product,
        )

    result = run()
    assert [call["fit_shape"] for call in calls] == (
        [False, True, True] if transfer else [False, True]
    )
    assert [call["shape_regularization"] for call in calls] == (
        [0, 10_000, 10_000] if transfer else [0, 10_000]
    )
    assert result["setup"]["training_patches"] == 2
    assert [row["patch_index"] for row in result["patches"]] == [0]
    visit = result["visit_adaptation"]
    assert [row["patch_index"] for row in visit["calibration_patches"]] == [1]
    assert visit["target_patch_overlap_checked"]
    assert set(result["totals"]["same_visit"]) == {"torchsky", "photutils"}
    scores = result["totals"]["development_visit"]
    assert scores["torchsky"]["whitened_rms"] > 0.1
    for method in ("torchsky_visit_shift_gain", "torchsky_visit_shape_shift_gain"):
        if not transfer:
            assert scores[method]["whitened_rms"] < 1e-12
        assert scores[method]["pixels"] == scores["torchsky"]["pixels"]
        assert visit["fits"][method]["shift_xy_px"] == shift.tolist()
        assert visit["fits"][method]["gain"] == gain
    if transfer:
        details = result["scene_transfer"]
        assert details["source_exposure"].endswith(source)
        assert details["score_exposure"].endswith(development)
        (fit,) = details["source_scene_fits"]
        np.testing.assert_allclose(
            fit["flux_only_scene_xy_flux"][0][:2], xy[0].numpy(), atol=1e-10
        )
        truth = torch.cat((updated_xy, (updated_flux_factor * flux)[:, None]), dim=1)
        np.testing.assert_allclose(
            fit["flux_centroid_scene_xy_flux"], truth.numpy(), atol=1e-8
        )
        baseline = scores["torchsky_visit_shape_shift_gain"]["whitened_rms"]
        assert 1e-3 < scores["torchsky_scene_transfer_flux"]["whitened_rms"] < baseline
        assert scores["torchsky_scene_transfer_flux_centroid"]["whitened_rms"] < 1e-10
        for method in ("flux", "flux_centroid"):
            joint = scores[f"torchsky_scene_transfer_reference_source_{method}"]
            assert joint["pixels"] == scores["torchsky"]["pixels"]
        assert details["reference_source_fit_exposures"] == [
            records[i]["archive_uri"] for i in (0, 1, 3)
        ]

        target_stamp = reserved[0][0][-1][0]
        target_stamp.data[9, 9] += 20
        perturbed = run()
        assert perturbed["scene_transfer"] == details
        assert perturbed["visit_adaptation"] == visit
        assert (
            perturbed["totals"]["development_visit"][
                "torchsky_scene_transfer_flux_centroid"
            ]["whitened_rms"]
            > 0.1
        )


def test_reference_pixels_stabilize_scene_transfer_when_a_core_is_masked():
    xy = torch.tensor([[0.16, -0.24]], dtype=torch.float64)
    flux = 17.0
    axis = torch.arange(19, dtype=xy.dtype)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    pixels = torch.stack((xx, yy), dim=-1)
    reference_response = GaussianPixelResponse(xy.new_tensor([0.73, 0.82]))
    source_response = GaussianPixelResponse(xy.new_tensor([0.64, 0.70]))
    shift, gain = xy.new_tensor([0.27, -0.19]), 1.14

    def observation(
        origin, response, location, amplitude, level, variance, mask, shift=0
    ):
        offset = xy.new_tensor(origin)

        def transform(points):
            return points + offset

        signal = response(pixels - transform(location)[0] - shift) * amplitude
        stamp = native_pixel_stamp(
            signal + level,
            variance * (1 + xx / 100),
            x_slice=slice(0, 19),
            y_slice=slice(0, 19),
            mask=mask,
        )
        return stamp, transform

    reference = []
    keep = torch.ones_like(xx, dtype=torch.bool)
    for origin, level in (((9.3, 8.8), 2), ((8.8, 9.15), 11)):
        stamp, transform = observation(
            origin, reference_response, xy, flux, level, 0.05, keep
        )
        reference.append(CrowdedFieldExposure(stamp, reference_response, transform))

    # Deliberately biased wing-only measurement. The source core is unavailable on A.
    biased_xy = xy + xy.new_tensor([0.6, -0.4])
    core_mask = (pixels - xy.new_tensor([9.2, 8.9])).square().sum(dim=-1) > 2.4**2
    source = observation(
        (9.2, 8.9), source_response, biased_xy, 10 * flux * gain, 4, 1, core_mask, shift
    )
    start = torch.cat((xy, xy.new_full((1, 1), flux)), dim=1).numpy()
    updates, fit = _fit_scene_transfer(
        [source],
        [reference],
        [(start, None, 0, True)],
        (_torch_response(source_response), shift.numpy(), gain),
        _torch_response(reference_response),
    )
    [a_only] = updates["torchsky_scene_transfer_flux_centroid"]
    assert a_only[0, 2] > 8 * flux
    assert np.linalg.norm(a_only[0, :2] - xy[0].numpy()) > 0.5
    for method in ("flux", "flux_centroid"):
        [joint] = updates[f"torchsky_scene_transfer_reference_source_{method}"]
        np.testing.assert_allclose(joint[:, :2], start[:, :2], atol=0.02)
        np.testing.assert_allclose(joint[:, 2], start[:, 2], rtol=0.01)
    [diagnostics] = fit["reference_source_scene_fits"]
    assert diagnostics["flux_centroid_converged"]
    assert diagnostics["flux_centroid_chi2"] <= diagnostics["flux_only_chi2"]
