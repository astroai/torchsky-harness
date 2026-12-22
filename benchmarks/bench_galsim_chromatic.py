"""Compare native chromatic pixel integrals with GalSim and Gaussian CDFs."""

from __future__ import annotations

import argparse
from importlib.metadata import distribution, version
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import ndtr
import torch

from benchmarks.bench_poppy_fraunhofer import _write_json
from torchsky.map.operators.continuous_response import NativeQuadratureResponseOp
from torchsky_harness.subject import identify_subject, sha256

CASE = "chromatic_response"
TRACK = "common_grid"
BAND_FILE = "WFC3_ir_F160W.dat"
SIZE = 17
LINE_NM = 1555.37
LINE_SIGMA_NM = 0.65
FIXTURES = (
    ("blue_point", (0.21, -0.34), 0.0, -1.8, 0.0),
    ("red_point", (0.21, -0.34), 0.0, 2.1, 0.0),
    ("emission_line_galaxy", (7.60, -1.02), 0.49, 0.4, 420.0),
)


def _spectrum(wavelength_nm, continuum_index, line_peak):
    """Incident photons per nm for unit collecting area and exposure time."""
    return 3 * (wavelength_nm / 1550) ** continuum_index + line_peak * np.exp(
        -0.5 * ((wavelength_nm - LINE_NM) / LINE_SIGMA_NM) ** 2
    )


def _sigma(wavelength_nm):
    return 0.84 * (wavelength_nm / 1550) ** 0.7


def _dx(wavelength_nm):
    return (wavelength_nm - 1550) * 0.0018


def _dy(wavelength_nm):
    return (wavelength_nm - 1550) * -0.0011


def _reference(grid, table, fixture, *, tolerance):
    _, center, source_sigma, index, line = fixture
    wave_nm, throughput = table.T

    def pixels(w):
        offset = grid - center - (_dx(w), _dy(w))
        sigma = np.hypot(_sigma(w), source_sigma)
        fraction = (ndtr((offset + 0.5) / sigma) - ndtr((offset - 0.5) / sigma)).prod(
            -1
        )
        return fraction * np.interp(w, wave_nm, throughput) * _spectrum(w, index, line)

    points = np.r_[wave_nm, LINE_NM + np.array([-8, -4, 0, 4, 8]) * LINE_SIGMA_NM]
    image, _, result = quad_vec(
        pixels,
        wave_nm[0],
        wave_nm[-1],
        points=points,
        epsabs=tolerance,
        epsrel=tolerance,
        full_output=True,
    )
    if not result.success:
        raise RuntimeError(f"Gaussian CDF wavelength integral failed: {result.message}")
    return image


def _native_response(
    detector_xy, source_xy, wavelength_angstrom, *, detector_footprint
):
    wavelength_nm = wavelength_angstrom / 10
    off = (
        detector_xy
        - source_xy
        - torch.stack((_dx(wavelength_nm), _dy(wavelength_nm)), dim=-1)
    )
    scale = 2**0.5 * _sigma(wavelength_nm)[..., None]
    return (
        0.5 * (torch.erf((off + 0.5) / scale) - torch.erf((off - 0.5) / scale))
    ).prod(-1)


def _torchsky(grid, table, fixture, *, spatial_order, spectral_order):
    _, center, source_sigma, index, line = fixture
    wave_nm, throughput = table.T
    knots = np.unique(
        np.r_[wave_nm, LINE_NM + np.array([-8, -4, 0, 4, 8]) * LINE_SIGMA_NM]
    )
    t, q = np.polynomial.legendre.leggauss(spectral_order)
    half = np.diff(knots) / 2
    w = (knots[:-1, None] + half[:, None] * (1 + t)).ravel()
    wavelength_measure_nm = (half[:, None] * q).ravel()
    f = _spectrum(w, index, line) * np.interp(w, wave_nm, throughput)
    if source_sigma == 0:
        xy, weights = np.array([center]), np.ones(1)
    else:
        t, q = np.polynomial.hermite.hermgauss(spatial_order)
        xx, yy = np.meshgrid(t, t, indexing="xy")
        xy = np.stack((xx.ravel(), yy.ravel()), axis=1) * 2**0.5 * source_sigma + center
        weights = np.outer(q, q).ravel() / np.pi
    op = NativeQuadratureResponseOp(
        response=_native_response,
        source_xy=torch.from_numpy(xy),
        detector_xy=torch.from_numpy(grid.reshape(-1, 2)),
        wavelength_angstrom=torch.from_numpy(w * 10),
        source_measure=torch.from_numpy(weights),
        wavelength_measure=torch.from_numpy(wavelength_measure_nm),
        source_chunk_size=36,
        detector_chunk_size=128,
        wavelength_chunk_size=64,
    )
    return (
        op.forward(torch.from_numpy(f).expand(len(xy), -1)).numpy().reshape(SIZE, SIZE)
    )


def _galsim(galsim, table, fixture, *, max_step=None):
    _, center, source_sigma, index, line = fixture
    wave_nm, throughput = table.T
    if max_step is not None:
        # Insert wavelengths without changing the piecewise-linear bandpass.
        line_limits = LINE_NM + np.array([-8, 8]) * LINE_SIGMA_NM
        knots = np.unique(np.r_[wave_nm, line_limits])
        in_line = (knots[:-1] >= line_limits[0]) & (knots[1:] <= line_limits[1])
        step = np.where(in_line, max_step / 10, max_step)
        samples = np.maximum(np.ceil(np.diff(knots) / step).astype(int), 1)
        w = np.r_[
            np.concatenate(
                [
                    np.linspace(left, right, count, endpoint=False)
                    for left, right, count in zip(
                        knots[:-1], knots[1:], samples, strict=True
                    )
                ]
            ),
            wave_nm[-1],
        ]
        throughput = np.interp(w, wave_nm, throughput)
        wave_nm = w
    band = galsim.Bandpass(
        galsim.LookupTable(wave_nm, throughput, interpolant="linear"), "nm"
    )
    spectrum = galsim.SED(lambda w: _spectrum(w, index, line), "nm", "fphotons")
    # Gaussian convolution adds variances. Use GalSim's own chromatic and
    # native pixel integration on that convolved profile at each wavelength.
    accuracy = galsim.GSParams(
        folding_threshold=1e-8, maxk_threshold=1e-10, kvalue_accuracy=1e-10
    )
    profile = galsim.ChromaticObject(galsim.Gaussian(sigma=1, gsparams=accuracy))
    profile = profile.dilate(lambda w: np.hypot(_sigma(w), source_sigma))
    profile = profile.shift(lambda w: (center[0] + _dx(w), center[1] + _dy(w)))
    image = (profile * spectrum).drawImage(
        band, image=galsim.ImageD(SIZE, SIZE, scale=1), method="fft"
    )
    return image.array.copy()


def _max_error(prediction, truth):
    return float(np.max(np.abs(prediction - truth)))


def measure(output, wheel_sha256):
    import galsim

    origin = json.loads(distribution("galsim").read_text("direct_url.json") or "{}")
    installed = origin.get("archive_info", {}).get("hashes", {}).get("sha256")
    if installed != wheel_sha256:
        raise ValueError("install GalSim from the wheel whose checksum is supplied")

    band_path = Path(galsim.meta_data.share_dir) / "bandpasses" / BAND_FILE
    table = np.loadtxt(band_path)
    a = np.arange(SIZE, dtype=np.float64) - SIZE // 2
    grid = np.stack(np.meshgrid(a, a, indexing="xy"), axis=-1)
    output.mkdir(parents=True, exist_ok=False)
    identity = identify_subject()
    methods = {"torchsky": identity["import_path"], "galsim": galsim.__file__}
    _write_json(
        output / "input.json",
        {
            "generator_sha256": sha256(Path(__file__)),
            "band_file": BAND_FILE,
            "band_sha256": sha256(band_path),
            "band_nm_and_total_throughput": table.tolist(),
            "fixture_columns": [
                "name",
                "centre_xy_pix",
                "source_sigma_pix",
                "continuum_index",
                "line_peak_ph_per_nm",
            ],
            "fixtures": FIXTURES,
            "line_nm": LINE_NM,
            "line_sigma_nm": LINE_SIGMA_NM,
        },
    )
    _write_json(output / "split.json", {"evaluation": [row[0] for row in FIXTURES]})
    _write_json(
        output / "protocol.json",
        {
            "passband": "Piecewise-linear GalSim distribution of STScI WFC3/IR F160W total throughput.",
            "reference": "Gaussian CDF differences, closed-form source convolution, adaptive quad_vec with passband and emission-line breakpoints.",
            "torchsky": "Gauss–Hermite source nodes and composite Gauss–Legendre photon wavelength integral.",
            "galsim": "ChromaticObject with FFT pixel integration. Evaluate the default band knots, then refine at maximum steps of 2 and 1 nm in the continuum and 0.2 and 0.1 nm within eight line widths.",
            "versions": {tool: version(tool) for tool in methods},
            "galsim_wheel_sha256": wheel_sha256,
            "reference_max_tolerance_electrons": 1e-7,
            "torchsky_max_tolerance_electrons": 1e-5,
        },
    )
    common = {
        "case": CASE,
        "track": TRACK,
        **{
            name + "_sha256": sha256(output / (name + ".json"))
            for name in ("input", "split", "protocol")
        },
    }
    images = {name: [] for name in ("truth", *methods, "galsim_default")}
    evidence = []
    for fixture in FIXTURES:
        truth = _reference(grid, table, fixture, tolerance=1e-11)
        check = _reference(grid, table, fixture, tolerance=1e-8)
        subject = _torchsky(grid, table, fixture, spatial_order=12, spectral_order=12)
        coarse = _torchsky(grid, table, fixture, spatial_order=8, spectral_order=8)
        comparator = _galsim(galsim, table, fixture, max_step=2.0)
        half_step = _galsim(galsim, table, fixture, max_step=1.0)
        default = _galsim(galsim, table, fixture)
        for method, arr in zip(
            images, (truth, subject, half_step, default), strict=True
        ):
            images[method].append(arr)
        evidence.append(
            {
                "fixture": fixture[0],
                "retained_electrons": {
                    method: float(rows[-1].sum()) for method, rows in images.items()
                },
                "reference_convergence_electrons": _max_error(check, truth),
                "torchsky_convergence_electrons": _max_error(coarse, subject),
                "galsim_convergence_electrons": _max_error(comparator, half_step),
                "torchsky_max_error_electrons": _max_error(subject, truth),
                "galsim_max_error_electrons": _max_error(half_step, truth),
                "galsim_default_max_error_electrons": _max_error(default, truth),
            }
        )
    np.save(output / "pixel_xy.npy", grid)
    contract = {
        "unit": "electron",
        "shape": [len(FIXTURES), SIZE, SIZE],
        "grid_sha256": sha256(output / "pixel_xy.npy"),
    }
    channels = {}
    for method, arrays in images.items():
        path = output / (method + ".npy")
        np.save(path, np.stack(arrays))
        channels[method] = {**contract, "path": path.name, "sha256": sha256(path)}
    for method, import_path in methods.items():
        _write_json(
            output / (method + ".json"),
            {
                **common,
                "tool": method,
                "version": version(method),
                "source": import_path,
                "channels": {"expected_electrons": channels[method]},
            },
        )
    _write_json(
        output / "reference.json",
        {
            **common,
            "channels": {
                "expected_electrons": {**contract, "truth": channels["truth"]}
            },
        },
    )
    _write_json(
        output / "runs.json",
        {
            "batches": [
                {
                    "case": CASE,
                    "track": TRACK,
                    "reference": "reference.json",
                    "subject": "torchsky.json",
                    "comparators": {"galsim": "galsim.json"},
                }
            ]
        },
    )
    passed = all(
        row["reference_convergence_electrons"] <= 1e-7
        and row["torchsky_max_error_electrons"] <= 1e-5
        for row in evidence
    )
    _write_json(
        output / "execution.json",
        {
            "passed": passed,
            "fixtures": evidence,
            "torchsky": identity,
            "galsim_default_product": channels["galsim_default"],
        },
    )
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--galsim-wheel", type=Path, required=True)
    args = parser.parse_args()
    return 0 if measure(args.out, sha256(args.galsim_wheel)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
