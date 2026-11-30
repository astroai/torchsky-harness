"""Archive fixture comparisons using TorchFITS at the I/O boundary."""

from __future__ import annotations

import csv
import gzip
from itertools import islice
import os
import re
from pathlib import Path

import numpy as np
import pytest
import torch
import torchfits

from torchsky.spectral import SpectralReader
from torchsky.spectral_fit import fit_spectral_templates
from torchsky.spectral_response import plan_spectral_lsf, plan_spectral_rebin
from torchsky.spectral_survey import read_gaia_dr3_rvs_fits, read_spherex_exposure


def test_alma_m33_moment_maps_use_matched_radio_bins() -> None:
    path = os.environ.get("TORCHSKY_ALMA_M33_CUBE")
    if path is None:
        pytest.skip("set TORCHSKY_ALMA_M33_CUBE to the published M33 tutorial cutout")
    units = pytest.importorskip("astropy.units", exc_type=ImportError)
    astropy_wcs = pytest.importorskip("astropy.wcs", exc_type=ImportError)
    spectral_cube = pytest.importorskip("spectral_cube", exc_type=ImportError)
    cube = SpectralReader.read_data_cube(path)
    assert cube.header is not None
    wcs = astropy_wcs.WCS(cube.header)
    data = cube.data
    if cube.stokes_axis_index is not None:
        assert data.shape[cube.stokes_axis_index] == 1
        wcs = wcs.dropaxis(data.ndim - 1 - cube.stokes_axis_index)
        data = data.select(cube.stokes_axis_index, 0)
    units_native = units.Unit(cube.spectral_axis.unit)
    raw = data.to(dtype=torch.float64).numpy()
    mask = spectral_cube.BooleanArrayMask(np.isfinite(raw), wcs=wcs)
    reference = spectral_cube.SpectralCube(data=raw * units.K, wcs=wcs, mask=mask)
    reference = reference.with_spectral_unit(units_native)
    measured = cube.moments(sampling="center")
    actual_flux = measured.integral.value.squeeze().numpy()
    expected_flux = reference.moment0().to_value(units.K * units_native)
    finite = np.isfinite(expected_flux) & np.isfinite(actual_flux)
    assert finite.sum() >= 100
    np.testing.assert_allclose(
        actual_flux[finite], expected_flux[finite], atol=2e-4, rtol=3e-7
    )
    # Where the measured flux is securely nonzero, also compare the centroid.
    actual_center = measured.centroid.squeeze().numpy()
    expected_center = reference.moment1().to_value(units_native)
    useful = finite & (expected_flux > 0.01 * np.nanmax(expected_flux))
    assert useful.sum() >= 10
    np.testing.assert_allclose(
        actual_center[useful], expected_center[useful], atol=2e-3, rtol=5e-8
    )


def test_spherex_dr1_hips_cube_matches_published_wcs_table() -> None:
    path = os.environ.get("TORCHSKY_SPHEREX_DR1_CUBE")
    if path is None:
        pytest.skip("set TORCHSKY_SPHEREX_DR1_CUBE to the published HiPS tile")
    cube = SpectralReader.read_data_cube(
        path, hdu="IMAGE", fits_axis=3, mask_hdu="NHITS", dq_hdu="FLAGS"
    )
    assert cube.data.shape == (102, 512, 512)
    assert cube.spectral_axis_index == 0
    assert cube.mask is not None and cube.dq is not None
    assert cube.header is not None
    assert cube.spatial_wcs is not None
    header = cube.header
    coordinate_column = header["PS3_1"]
    wave = torchfits.read(path, "WCS-WAVE", columns=[coordinate_column])[
        coordinate_column
    ].reshape(-1)
    channels = torchfits.read(
        path, "SPECTRAL_CHANNELS", columns=["WAVELENGTH", "BANDWIDTH"]
    )
    torch.testing.assert_close(wave, channels["WAVELENGTH"])
    torch.testing.assert_close(cube.spectral_axis.values, wave.to(torch.float64))
    assert cube.spatial_wcs.pixel_n_dim == 3
    pixel = torch.tensor([255, 255, 0], dtype=torch.float64).expand(102, 3).clone()
    pixel[:, 2] = torch.arange(102)
    world = cube.spatial_wcs.pixel_to_world(pixel)
    torch.testing.assert_close(world[:, 2], wave.to(world.dtype))
    assert cube.mask[0].any() and not cube.mask[50:52].any()
    assert (channels["BANDWIDTH"] > 0).all()


def test_spherex_qr3_calibrated_cutout_and_native_epsf_fit() -> None:
    path = os.environ.get("TORCHSKY_SPHEREX_QR3_CUTOUT")
    calibration = os.environ.get("TORCHSKY_SPHEREX_QR3_CALIBRATION")
    if path is None or calibration is None:
        pytest.skip(
            "set the QR3 archive cutout and release-matched spectral calibration"
        )
    exp = read_spherex_exposure(path, calibration_path=calibration, include_epsf=True)
    assert exp.detector == 1 and exp.image.shape == (15, 15)
    assert exp.detector_origin_xy == (872, 1212) and exp.epsf is not None
    # Detector 1 uses the same x direction in both coordinate orientations.
    for plane, actual in (("CWAVE", exp.wavelength_um), ("CBAND", exp.bandwidth_um)):
        expected = torchfits.read_subset(calibration, plane, 872, 1212, 887, 1227)
        torch.testing.assert_close(actual, expected)
    height, width = exp.image.shape
    y, x = torch.meshgrid(
        torch.arange(height, dtype=torch.float64),
        torch.arange(width, dtype=torch.float64),
        indexing="ij",
    )
    source_xy = x.new_tensor([7.2, 7.0])
    zone = exp.epsf.nearest_zone(source_xy + x.new_tensor(exp.detector_origin_xy))
    psf = exp.epsf.sample(torch.stack((x, y), dim=-1) - source_xy, zone=zone)
    assert psf.shape == exp.image.shape and psf.sum() > 0
    native_templates = torch.stack((psf.flatten(), torch.ones_like(psf).flatten()))
    fit_input = exp.image.double().flatten()
    variance = exp.variance.double().flatten()
    valid = exp.valid.flatten()
    original = fit_spectral_templates(
        fit_input, native_templates, variance=variance, mask=valid
    )
    injected = fit_spectral_templates(
        fit_input + 8.0 * psf.flatten(), native_templates, variance=variance, mask=valid
    )
    assert original.solved and injected.solved
    torch.testing.assert_close(
        injected.coefficients - original.coefficients, x.new_tensor([8.0, 0.0])
    )


def test_spherex_repeat_visits_joint_native_spectral_injection() -> None:
    paths = [
        os.environ.get("TORCHSKY_SPHEREX_QR3_CUTOUT"),
        os.environ.get("TORCHSKY_SPHEREX_DR1_REPEAT"),
    ]
    calibration = os.environ.get("TORCHSKY_SPHEREX_QR3_CALIBRATION")
    if calibration is None or any(path is None for path in paths):
        pytest.skip("set the DR1 and QR3 cutouts and the detector-1 v5 calibration")
    ndimage = pytest.importorskip("scipy.ndimage")
    visits = [
        read_spherex_exposure(path, calibration_path=calibration, include_epsf=True)
        for path in paths
        if path is not None
    ]
    first, second = visits
    assert first.observation_id != second.observation_id
    seeds = torch.tensor([[6.7, 7.0], [8.25, 7.35]], dtype=torch.float64)
    sky = first.sky_wcs.pixel_to_world(seeds)
    wavelength = torch.linspace(7500, 12000, 151, dtype=seeds.dtype)
    measure = torch.full_like(wavelength, 30)
    color = torch.stack((torch.ones_like(wavelength), wavelength / 9500))
    state = torch.eye(2, dtype=seeds.dtype)[..., None] * color

    def bandpass(wave, center, bandwidth):
        # A bounded control response uses the two archived moment maps. It
        # isolates detector, masks, spectral transport, and joint extraction.
        return (1 - ((wave - center) / bandwidth).abs()).clamp_min(0) / bandwidth

    models, data, noise, mask = [], [], [], []
    for visit in visits:
        assert visit.epsf is not None and visit.wavelength_um is not None
        assert visit.bandwidth_um is not None and visit.detector == 1
        coordinates = visit.sky_wcs.world_to_pixel(sky)
        assert torch.isfinite(coordinates).all()
        operator = visit.source_operator(
            coordinates, wavelength, measure, bandpass, clip_negative_epsf=True
        )
        actual = operator.forward(state)
        expected = []
        origin = np.array(visit.detector_origin_xy)
        centers = visit.epsf.centers_xy.numpy()
        y, x = np.indices(visit.image.shape)
        wave = wavelength.numpy()
        cwave = visit.wavelength_um.double().numpy()[..., None] * 1e4
        cband = visit.bandwidth_um.double().numpy()[..., None] * 1e4
        spectral = np.clip(1 - np.abs((wave - cwave) / cband), 0, None) / cband
        for position, spectrum in zip(coordinates.numpy(), color.numpy(), strict=True):
            zone = np.argmin(np.sum((centers - position - origin) ** 2, axis=-1))
            stamp = visit.epsf.stamps[zone].double().numpy()
            ovs_x, ovs_y = visit.epsf.oversampling_xy
            offsets = [
                (y - position[1]) * ovs_y + (stamp.shape[0] - 1) / 2,
                (x - position[0]) * ovs_x + (stamp.shape[1] - 1) / 2,
            ]
            spatial = ndimage.map_coordinates(
                stamp, offsets, order=1, mode="constant", prefilter=False
            ).clip(0)
            amplitude = (spectral * measure.numpy() * spectrum).sum(axis=-1)
            expected.append(np.where(visit.valid.numpy(), spatial * amplitude, 0))
        np.testing.assert_allclose(
            actual.numpy(), np.asarray(expected).reshape(2, -1), atol=1e-14, rtol=2e-12
        )
        assert (actual.square().sum(-1) > 0).all()
        models.append(actual)
        data.append(visit.image.flatten().double())
        noise.append(visit.variance.flatten().double())
        mask.append(visit.valid.flatten())
    design = torch.cat(models, dim=-1)
    background = torch.block_diag(*[torch.ones_like(plane)[None, :] for plane in data])
    design = torch.cat((design, background), dim=0)
    values, variance, usable = torch.cat(data), torch.cat(noise), torch.cat(mask)
    truth = seeds.new_tensor([9.0, 4.5, 0.0, 0.0])
    base = fit_spectral_templates(values, design, variance=variance, mask=usable)
    injected = fit_spectral_templates(
        values + truth @ design, design, variance=variance, mask=usable
    )
    assert base.solved and injected.solved
    torch.testing.assert_close(
        injected.coefficients - base.coefficients, truth, atol=1e-10, rtol=2e-10
    )


def test_desi_dr1_coadd_native_resolution_matches_archive_diagonals() -> None:
    path = os.environ.get("TORCHSKY_DESI_DR1_COADD")
    if path is None:
        pytest.skip("set TORCHSKY_DESI_DR1_COADD to the published DESI coadd")
    scipy = pytest.importorskip("scipy.sparse")
    target_ids = torchfits.read(path, "FIBERMAP", columns=["TARGETID"])["TARGETID"][:3]
    assert target_ids.unique().numel() == 3
    for arm in ("B", "R", "Z"):
        wavelength = torchfits.read(path, f"{arm}_WAVELENGTH")
        flux = torchfits.read(path, f"{arm}_FLUX")[:3].double()
        diagonal = torchfits.read(path, f"{arm}_RESOLUTION")[:3].double()
        assert (wavelength.diff() > 0).all() and flux.isfinite().all()
        _, taps, size = diagonal.shape
        assert wavelength.shape == (size,) and flux.shape == (3, size)
        offsets = torch.arange(taps // 2, -(taps // 2) - 1, -1)
        source = torch.arange(size)[:, None] + offsets
        inside = (source >= 0) & (source < size)
        coefficients = diagonal[:, torch.arange(taps), source.clamp(0, size - 1)]
        response = plan_spectral_lsf(
            torch.where(inside, coefficients, 0),
            n_bins=size,
            offsets=offsets,
            varying=True,
            normalize=False,
        )
        # DESI publishes a SciPy DIA buffer with decreasing offsets and
        # diagonal values indexed by matrix column.
        probe = flux + 0.1 * torch.sin(wavelength.double())
        expected = np.stack(
            [
                scipy.dia_matrix((band.numpy(), offsets.numpy()), shape=(size, size))
                @ samples.numpy()
                for band, samples in zip(diagonal, probe, strict=True)
            ]
        )
        np.testing.assert_allclose(response.apply(probe).numpy(), expected, atol=1e-12)


def test_eso_espresso_single_spectrum_conserves_flux() -> None:
    path = os.environ.get("TORCHSKY_ESPRESSO_SPECTRUM")
    if path is None:
        pytest.skip("set TORCHSKY_ESPRESSO_SPECTRUM to the ESO tutorial spectrum")
    spec = SpectralReader.read_spectrum_1d(
        path, 1, wave_col="WAVE", error_col="ERR", ivar_col=None
    )
    assert spec.flux.ndim == 1 and spec.flux.numel() > 100_000
    assert spec.ivar is not None and spec.spectral_axis.direction == 1
    flux, ivar = spec.flux.double(), spec.ivar.double()
    valid = flux.isfinite() & (ivar > 0)
    assert valid.sum() > 100_000
    edges = spec.spectral_axis.edges().double()
    edges = edges[: edges.numel() - ((edges.numel() - 1) % 4)]
    size = edges.numel() - 1
    plan = plan_spectral_rebin(edges, edges[::4], output_kind="integral")
    projected = plan.project(
        flux[:size], ivar=ivar[:size], mask=valid[:size], coverage="partial"
    )
    expected = torch.where(valid[:size], flux[:size], 0) * edges.diff()
    torch.testing.assert_close(
        projected.values, expected.unflatten(0, (-1, 4)).sum(1), atol=1e-9, rtol=1e-11
    )


def test_gaia_dr3_bulk_rvs_samples_survive_torchfits_roundtrip(tmp_path: Path) -> None:
    path = os.environ.get("TORCHSKY_GAIA_DR3_RVS_CSV")
    if path is None:
        pytest.skip("set TORCHSKY_GAIA_DR3_RVS_CSV to the published Gaia CSV gzip file")
    with gzip.open(path, "rt", newline="") as stream:
        rows = list(
            islice(csv.DictReader(row for row in stream if not row.startswith("#")), 4)
        )

    def array(name: str) -> torch.Tensor:
        return torch.tensor(
            [
                [
                    float(value) if value.lower() != "null" else float("nan")
                    for value in re.split(r"[,\s]+", row[name].strip(" []{}()"))
                ]
                for row in rows
            ],
            dtype=torch.float64,
        )

    identifiers = torch.tensor(
        [int(row["source_id"]) for row in rows], dtype=torch.int64
    )
    flux, errors = array("flux"), array("flux_error")
    assert flux.shape == errors.shape == (4, 2401)
    path_fits = tmp_path / "published-rvs-samples.fits"
    torchfits.HDUList(
        [
            torchfits.TensorHDU(torch.empty(0)),
            torchfits.TableHDU(
                {"source_id": identifiers, "flux": flux, "flux_error": errors}
            ),
        ]
    ).write(str(path_fits))
    result = read_gaia_dr3_rvs_fits(path_fits)
    assert result.release == "dr3" and result.spectral_frame == "SOURCE"
    torch.testing.assert_close(result.source_id, identifiers)
    torch.testing.assert_close(result.flux, flux, equal_nan=True)
    torch.testing.assert_close(result.variance, errors.square(), equal_nan=True)
    torch.testing.assert_close(
        result.valid, flux.isfinite() & errors.isfinite() & (errors > 0)
    )
    assert result.coordinates[0, 0] == 846.0 and result.coordinates[-1, -1] == 870.0
