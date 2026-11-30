"""Compare the installed subject with upstream in-memory spectroscopy APIs."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from _gate_helpers import f64, to_np

from torchsky.spectral_fit import extract_aperture, gaussian_line_profile
from torchsky.spectral_measure import (
    equivalent_width,
    integrate_spectral,
    spectral_moments,
)
from torchsky.spectral_response import plan_spectral_interpolation, plan_spectral_rebin
from torchsky.wcs.spectral import convert_spectral


def _edges(centers: np.ndarray) -> np.ndarray:
    delta = np.diff(centers)
    return np.r_[
        centers[0] - delta[0] / 2, centers[:-1] + delta / 2, centers[-1] + delta[-1] / 2
    ]


def _optical_spectrum() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    wave = 4000 + np.cumsum(np.linspace(1.1, 2.1, 128))
    output = np.linspace(wave[5], wave[-6], 47)
    flux = 1.5 + 0.2 * np.sin(wave / 13) + 0.4 * np.exp(-(((wave - 4120) / 4) ** 2))
    return wave, output, flux


def test_batched_overlap_noise_and_flags_against_dense_oracle() -> None:
    source = np.array([[0, 1, 2.5, 3, 5], [5, 4, 2, 0.8, 0]])
    target = np.array([-0.5, 0.65, 2, 4.5, 6])
    values = np.array([[2, 4, 6, 8], [7, 5, 3, 1]])
    variance = np.array([[2, 3, 5, 7], [7, 5, 3, 2]])
    mask = np.array([[True, False, True, True], [True, True, True, True]])
    flags = np.array([[1, 2, 4, 8], [8, 4, 2, 1]], dtype=np.int32)
    lo = np.minimum(source[:, :-1], source[:, 1:])
    hi = np.maximum(source[:, :-1], source[:, 1:])
    overlap = (
        np.minimum(hi[:, None, :], target[1:, None])
        - np.maximum(lo[:, None, :], target[:-1, None])
    ).clip(0)
    matrix = overlap / np.diff(target)[None, :, None]
    usable = matrix * mask[:, None, :]
    coverage = usable.sum(axis=-1)
    covariance = (usable * variance[:, None, :]) @ usable.transpose(0, 2, 1)
    dq = np.bitwise_or.reduce(np.where(overlap > 0, flags[:, None, :], 0), axis=-1)

    plan = plan_spectral_rebin(f64(source), f64(target))
    inverse_variance = f64(1 / variance)
    valid_input = torch.as_tensor(mask, device=plan.device)
    dq_input = torch.as_tensor(flags, device=plan.device)
    probe = f64([[3, 5, 7, 2], [4, 1, 3, 6]])
    partial = plan.project(
        f64(values),
        ivar=inverse_variance,
        mask=valid_input,
        dq=dq_input,
        coverage="partial",
    )
    strict = plan.project(
        f64(values), ivar=inverse_variance, mask=valid_input, dq=dq_input
    )
    np.testing.assert_allclose(
        to_np(partial.values), np.einsum("roi,ri->ro", usable, values)
    )
    np.testing.assert_allclose(to_np(partial.coverage), coverage)
    np.testing.assert_array_equal(to_np(partial.mask), coverage > 0)
    np.testing.assert_array_equal(to_np(strict.mask), np.isclose(coverage, 1))
    np.testing.assert_array_equal(to_np(partial.dq), dq)
    np.testing.assert_allclose(
        to_np(partial.covariance.apply_covariance(probe)),
        np.einsum("roi,ri->ro", covariance, to_np(probe)),
    )
    np.testing.assert_allclose(
        to_np(plan.adjoint(probe)), np.einsum("roi,ro->ri", matrix, to_np(probe))
    )


def test_specutils_flux_conserving_resampler() -> None:
    specutils = pytest.importorskip("specutils", exc_type=ImportError)
    units = pytest.importorskip("astropy.units", exc_type=ImportError)
    from specutils.manipulation import FluxConservingResampler

    wave, output, flux = _optical_spectrum()
    spec = specutils.Spectrum(spectral_axis=wave * units.AA, flux=flux * units.Jy)
    reference = FluxConservingResampler()(spec, output * units.AA)
    plan = plan_spectral_rebin(
        f64(spec.spectral_axis.bin_edges.value),
        f64(reference.spectral_axis.bin_edges.value),
    )
    actual = plan.project(f64(flux))
    assert bool(actual.mask.all())
    np.testing.assert_allclose(to_np(actual.values), reference.flux.value, rtol=1e-10)


@pytest.mark.parametrize("descending", [False, True])
def test_specutils_integrated_line_flux_and_noise(descending: bool) -> None:
    specutils = pytest.importorskip("specutils", exc_type=ImportError)
    units = pytest.importorskip("astropy.units", exc_type=ImportError)
    nddata = pytest.importorskip("astropy.nddata", exc_type=ImportError)
    from specutils.analysis import line_flux

    coordinate = 6563.0 + np.array([-4, -2.1, -0.8, 0, 0.7, 1.9, 4.6])
    flux = 3 * np.exp(-0.5 * ((coordinate - 6563.2) / 1.4) ** 2)
    stddev = np.linspace(0.03, 0.14, coordinate.size)
    if descending:
        coordinate = coordinate[::-1].copy()
        flux = flux[::-1].copy()
        stddev = stddev[::-1].copy()
    density_unit = units.erg / (units.s * units.cm**2 * units.AA)
    spectrum = specutils.Spectrum(
        spectral_axis=coordinate * units.AA,
        flux=flux * density_unit,
        uncertainty=nddata.StdDevUncertainty(stddev * density_unit),
    )
    expected = line_flux(spectrum)
    edges = spectrum.spectral_axis.bin_edges.to_value(units.AA).copy()
    actual = integrate_spectral(
        f64(flux),
        f64(edges),
        ivar=f64(stddev**-2),
    )
    integral_unit = density_unit * units.AA
    assert bool(actual.mask)
    assert float(actual.coverage) == pytest.approx(1.0)
    np.testing.assert_allclose(
        to_np(actual.value), expected.to_value(integral_unit), rtol=2e-12
    )
    np.testing.assert_allclose(
        to_np(actual.variance),
        expected.uncertainty.to_value(integral_unit) ** 2,
        rtol=2e-12,
    )


def test_linetools_flux_conserving_rebin_on_interior() -> None:
    xspectrum = pytest.importorskip(
        "linetools.spectra.xspectrum1d", exc_type=ImportError
    )
    units = pytest.importorskip("astropy.units", exc_type=ImportError)
    wave, output, flux = _optical_spectrum()
    reference = xspectrum.XSpectrum1D.from_tuple((wave * units.AA, flux * units.Jy))
    expected = reference.rebin(output * units.AA).flux.value
    actual = plan_spectral_rebin(f64(_edges(wave)), f64(_edges(output))).apply(
        f64(flux)
    )
    # XSpectrum1D stores the flux in single precision. The compared bins lie inside
    # its supported cumulative-interpolation interval by several input channels.
    np.testing.assert_allclose(to_np(actual), expected, rtol=2e-6)


def test_linetools_continuum_normalization_for_absorption_equivalent_width() -> None:
    xspectrum = pytest.importorskip(
        "linetools.spectra.xspectrum1d", exc_type=ImportError
    )
    units = pytest.importorskip("astropy.units", exc_type=ImportError)
    wave = 3933.7 + np.cumsum(np.linspace(0.08, 0.16, 73)) - 4.2
    continuum = 2.3 + 0.13 * (wave - 3933.7)
    flux = continuum * (1 - 0.45 * np.exp(-0.5 * ((wave - 3933.7) / 0.83) ** 2))
    stddev = 0.03 + 0.02 * continuum
    reference = xspectrum.XSpectrum1D.from_tuple((wave * units.AA, flux, stddev))
    reference.normalize(continuum)
    widths = np.diff(_edges(wave))
    expected = np.dot(1 - reference.flux.value.astype(np.float64), widths)
    expected_variance = np.square(reference.sig.value * widths).sum()
    actual = equivalent_width(
        f64(flux), f64(continuum), f64(_edges(wave)), ivar=f64(stddev**-2)
    )
    assert bool(actual.mask)
    assert expected > 0
    # Linetools stores both flux and continuum as float32.
    np.testing.assert_allclose(to_np(actual.value), expected, rtol=2e-6)
    np.testing.assert_allclose(to_np(actual.variance), expected_variance, rtol=2e-6)


def test_pyspeckit_radio_velocity() -> None:
    pytest.importorskip("pyspeckit", exc_type=ImportError)
    units = pytest.importorskip("astropy.units", exc_type=ImportError)
    from pyspeckit.spectrum.units import SpectroscopicAxis

    rest = 1_420_405_751.0
    frequency = rest + np.array([-700_000.0, -31_000.0, 0.0, 52_000.0, 800_000.0])
    source = SpectroscopicAxis(
        frequency, unit=units.Hz, refX=rest * units.Hz, velocity_convention="radio"
    )
    expected = source.as_unit(units.km / units.s).value
    actual = convert_spectral(
        f64(frequency),
        "FREQ",
        "VRAD",
        from_unit="Hz",
        to_unit="km/s",
        rest_frequency=rest,
    )
    np.testing.assert_allclose(to_np(actual), expected, rtol=3e-10, atol=3e-10)


@pytest.mark.parametrize("center,sigma,peak", [(1.7, 0.85, 2.3), (-2.4, 3.1, -0.8)])
def test_pyspeckit_gaussian_point_profile(
    center: float, sigma: float, peak: float
) -> None:
    model = pytest.importorskip(
        "pyspeckit.spectrum.models.inherited_gaussfitter", exc_type=ImportError
    )
    velocity = np.linspace(-16, 14, 91) + 0.03 * np.sin(np.arange(91))
    expected = model.gaussian(velocity, amplitude=peak, dx=center, width=sigma)
    area = float(model.gaussian_integral(peak, sigma))
    # The upstream default uses a peak amplitude. TorchSky multiplies its
    # unit-area template by integrated flux, including for absorption lines.
    actual = area * gaussian_line_profile(f64(velocity), center, sigma)
    np.testing.assert_allclose(to_np(actual), expected, rtol=2e-12, atol=2e-15)


def test_specreduce_boxcar_flux_and_variance() -> None:
    extraction = pytest.importorskip("specreduce.extract", exc_type=ImportError)
    trace = pytest.importorskip("specreduce.tracing", exc_type=ImportError)
    nddata = pytest.importorskip("astropy.nddata", exc_type=ImportError)
    units = pytest.importorskip("astropy.units", exc_type=ImportError)
    y, x = np.mgrid[:13, :19]
    light = np.exp(-0.5 * ((y - 6) / 1.4) ** 2) * (4 + np.cos(x / 3))
    variance = 0.2 + light / 10
    image = nddata.NDData(
        light, unit=units.ct, uncertainty=nddata.VarianceUncertainty(variance)
    )
    reference = extraction.BoxcarExtract(image, trace.FlatTrace(image, 6), width=5)()
    aperture = (y >= 4) & (y <= 8)
    actual = extract_aperture(f64(light), f64(variance), aperture=f64(aperture).bool())
    assert bool(actual.valid.all())
    np.testing.assert_allclose(to_np(actual.flux), reference.flux.value, rtol=2e-12)
    np.testing.assert_allclose(
        to_np(actual.variance),
        reference.uncertainty.represent_as(nddata.VarianceUncertainty).array,
        rtol=2e-12,
    )


def test_specreduce_gaussian_horne_flux_and_variance() -> None:
    extraction = pytest.importorskip("specreduce.extract", exc_type=ImportError)
    trace = pytest.importorskip("specreduce.tracing", exc_type=ImportError)
    nddata = pytest.importorskip("astropy.nddata", exc_type=ImportError)
    models = pytest.importorskip("astropy.modeling.models", exc_type=ImportError)
    units = pytest.importorskip("astropy.units", exc_type=ImportError)
    center, sigma = 18, 2.0
    y, x = np.mgrid[:37, :25]
    profile = np.exp(-0.5 * ((y[:, :1] - center) / sigma) ** 2)
    light = profile * (4 + 0.1 * (x - 12))
    variance = 0.2 + 0.04 * light + 0.003 * y
    rejected = np.zeros_like(light, dtype=bool)
    # Paired exclusions retain the mean Gaussian profile used by Specreduce.
    rejected[center + 1, [3, 21]] = True
    rejected[center - 2, [5, 19]] = True
    image = nddata.NDData(
        light,
        unit=units.ct,
        uncertainty=nddata.VarianceUncertainty(variance),
        mask=rejected,
    )
    background = models.Const1D(0, fixed={"amplitude": True})
    reference = extraction.HorneExtract(
        image, trace.FlatTrace(image, center), bkgrd_prof=background
    )()
    values = f64(light)
    actual = extract_aperture(
        values,
        f64(variance),
        profile=f64(profile),
        mask=torch.as_tensor(~rejected, device=values.device),
    )
    # At this width and extent the sampled sum and the continuous Gaussian
    # normalization agree within double precision. Allow for profile fitting.
    assert bool(actual.valid.all())
    np.testing.assert_allclose(to_np(actual.flux), reference.flux.value, rtol=2e-8)
    np.testing.assert_allclose(
        to_np(actual.variance),
        reference.uncertainty.represent_as(nddata.VarianceUncertainty).array,
        rtol=2e-8,
    )


def test_spectral_cube_radio_moments() -> None:
    spectral_cube = pytest.importorskip("spectral_cube", exc_type=ImportError)
    astropy_wcs = pytest.importorskip("astropy.wcs", exc_type=ImportError)
    units = pytest.importorskip("astropy.units", exc_type=ImportError)
    n, start, width = 25, 1.420e9, 2500.0
    frequency = start + width * np.arange(n)
    y, x = np.mgrid[:3, :4]
    line = np.exp(-0.5 * ((np.arange(n)[:, None, None] - (10 + x / 3)) / 2) ** 2)
    radio = line * (1 + y / 3) + 0.01
    wcs = astropy_wcs.WCS(naxis=3)
    wcs.wcs.ctype = ("RA---TAN", "DEC--TAN", "FREQ")
    wcs.wcs.cunit = ("deg", "deg", "Hz")
    wcs.wcs.crpix = (1, 1, 1)
    wcs.wcs.crval = (12, 36, start)
    wcs.wcs.cdelt = (-0.001, 0.001, width)
    mask = spectral_cube.BooleanArrayMask(np.ones_like(radio, dtype=bool), wcs=wcs)
    oracle = spectral_cube.SpectralCube(data=radio * units.K, wcs=wcs, mask=mask)
    actual = spectral_moments(
        f64(np.moveaxis(radio, 0, -1)), f64(_edges(frequency)), sampling="center"
    )
    np.testing.assert_allclose(
        to_np(actual.integral.value),
        oracle.moment0().to_value(units.K * units.Hz),
        rtol=2e-10,
    )
    np.testing.assert_allclose(
        to_np(actual.centroid), oracle.moment1().to_value(units.Hz), rtol=0, atol=1e-5
    )
    np.testing.assert_allclose(
        to_np(actual.variance), oracle.moment2().to_value(units.Hz**2), rtol=2e-10
    )


def test_spectrapy_rectification_affine_control() -> None:
    kernel = pytest.importorskip(
        "spectrapy.extraction.resamplingkernel", exc_type=ImportError
    )
    y, x = np.mgrid[:13, :45]
    image = np.ma.array(0.7 * x - 0.3 * y + 6, mask=np.zeros_like(x, dtype=bool))
    column = np.arange(5.5, 38.0, 4)
    row = 6
    # Mirror symmetry at these interior half-pixel centers makes both
    # interpolators reproduce an affine signal, despite their different kernels.
    reference = [
        kernel.ResamplingKernel().interpolate(np.array([center, row]), image)
        for center in column
    ]
    np.testing.assert_allclose([item[2] for item in reference], 1.0, rtol=0, atol=1e-14)
    actual = plan_spectral_interpolation(f64(x[row]), f64(column)).apply(
        f64(image.data[row])
    )
    np.testing.assert_allclose(to_np(actual), 0.7 * column - 0.3 * row + 6, rtol=2e-12)
    np.testing.assert_allclose(
        to_np(actual), [item[0] for item in reference], rtol=np.finfo(np.float32).eps
    )
