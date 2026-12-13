"""Compare sampled free-space propagation to a continuous finite aperture."""

from __future__ import annotations

import argparse
from importlib.metadata import distribution, version
import json
from pathlib import Path

import numpy as np
import torch

from torchsky.map.operators.waveoptics import propagate_angular_spectrum
from torchsky_harness.subject import identify_subject, sha256

WAVELENGTH_M = 1e-6
K = 2 * np.pi  # All coordinates below are in wavelengths.
APERTURE_LIMIT = 16
QUADRATURE_ORDERS = (448, 640)
GRIDS = ((40, 1.0), (40, 0.5), (80, 0.5), (160, 0.5), (160, 0.25))


def _illumination(x, y, *, center, radii, direction):
    dx, dy = x - center[0], y - center[1]
    radius2 = (dx / radii[0]) ** 2 + (dy / radii[1]) ** 2
    inside = radius2 < 1
    result = np.zeros_like(radius2, dtype=np.complex128)
    envelope = np.exp(1 - 1 / (1 - radius2[inside]))
    phase = K * (direction[0] * dx[inside] + direction[1] * dy[inside])
    result[inside] = envelope * np.exp(1j * phase)
    return result


def _near_axis(x, y):
    return _illumination(x, y, center=(1, -2), radii=(6, 8), direction=(0.025, -0.017))


def _oblique(x, y):
    return _illumination(x, y, center=(-7, -3), radii=(5, 8), direction=(0.57, 0.21))


def _interfering(x, y):
    left = _illumination(x, y, center=(-8, 0), radii=(4, 7), direction=(0.40, 0.03))
    right = _illumination(x, y, center=(8, 0), radii=(5, 7), direction=(-0.48, 0.07))
    return left + (0.6 + 0.35j) * right


def _rayleigh_sommerfeld_kernel(transverse2, distance):
    """Evaluate the outgoing spherical Green function's normal derivative."""
    r = np.sqrt(transverse2 + distance**2)
    amplitude = distance * (1 - 1j * K * r) / (K * r**3)
    # r - z, evaluated without subtracting two nearly equal lengths.
    phase = K * transverse2 / (r + distance)
    return amplitude * np.exp(1j * phase)


def _direct_integral(illuminate, distance, probes, order):
    """Integrate the full derivative of the outgoing spherical Green function."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    nodes *= APERTURE_LIMIT
    weights *= APERTURE_LIMIT
    x, y = np.meshgrid(nodes, nodes, indexing="xy")
    weighted = illuminate(x, y) * (weights[:, None] * weights[None, :])
    nz = weighted != 0
    x, y, weighted = x[nz], y[nz], weighted[nz]
    answer = []
    for xp, yp in probes:
        transverse2 = (x - xp) ** 2 + (y - yp) ** 2
        answer.append(
            np.sum(weighted * _rayleigh_sommerfeld_kernel(transverse2, distance))
        )
    return np.asarray(answer)


def _sampled_fields(poppy, illuminate, distance, probes, extent, pitch):
    from astropy import units as u

    n = round(extent / pitch)
    axis = (np.arange(n) - n // 2) * pitch
    x, y = np.meshgrid(axis, axis, indexing="xy")
    field = illuminate(x, y)
    indices = np.rint(probes / pitch).astype(np.int64) + n // 2
    ix, iy = indices.T
    assert np.array_equal(np.column_stack((axis[ix], axis[iy])), probes)

    wave = poppy.FresnelWavefront(
        beam_radius=extent * WAVELENGTH_M * u.m / 8,
        wavelength=WAVELENGTH_M * u.m,
        npix=n // 4,
        oversample=4,
        dtype=np.complex128,
    )
    # The padding fixes the physical extent. Fill all known input samples,
    # with exact zero outside the compact aperture.
    wave.wavefront[:] = field
    wave.propagate_fresnel(distance * WAVELENGTH_M * u.m)
    np.testing.assert_allclose(
        wave.pixelscale.to_value(u.m / u.pixel), pitch * WAVELENGTH_M, rtol=1e-14
    )
    poppy_intensity = np.asarray(wave.intensity)[iy, ix]

    samples = torch.from_numpy(field)
    wavelength = samples.real.new_tensor(WAVELENGTH_M)
    exact = propagate_angular_spectrum(
        samples, wavelength, wavelength * distance, pixel_pitch_m=pitch * WAVELENGTH_M
    ).numpy()[iy, ix]
    return exact, poppy_intensity, n


def _relative_error(result, reference):
    return float(np.linalg.norm(result - reference) / np.linalg.norm(reference))


def measure(wheel_sha):
    import poppy

    installed = json.loads(distribution("poppy").read_text("direct_url.json") or "{}")
    if installed.get("archive_info", {}).get("hashes", {}).get("sha256") != wheel_sha:
        raise ValueError("install POPPY from the recorded wheel")

    x, y = np.meshgrid(np.arange(-16, 17, 4), np.arange(-12, 13, 4), indexing="xy")
    probes = np.column_stack((x.ravel(), y.ravel()))
    fields = []
    for name, illuminate, distance in (
        ("near_axis_tapered", _near_axis, 12),
        ("high_angle_tapered", _oblique, 19),
        ("oblique_double_aperture", _interfering, 18),
    ):
        coarse, reference = (
            _direct_integral(illuminate, distance, probes, order)
            for order in QUADRATURE_ORDERS
        )
        reference_error = _relative_error(coarse, reference)
        assert reference_error < 2e-6
        true_intensity = np.abs(reference) ** 2
        trials = []
        for extent, pitch in GRIDS:
            exact, peer, size = _sampled_fields(
                poppy, illuminate, distance, probes, extent, pitch
            )
            trials.append(
                {
                    "extent_wavelengths": extent,
                    "pitch_wavelengths": pitch,
                    "grid_size": size,
                    "torchsky_relative_complex_field_l2": _relative_error(
                        exact, reference
                    ),
                    "torchsky_relative_intensity_l2": _relative_error(
                        np.abs(exact) ** 2, true_intensity
                    ),
                    "poppy_relative_intensity_l2": _relative_error(
                        peer, true_intensity
                    ),
                }
            )
        assert trials[-1]["torchsky_relative_complex_field_l2"] < 2e-3
        assert trials[-1]["torchsky_relative_intensity_l2"] < 2e-3
        if name == "high_angle_tapered":
            assert trials[0]["torchsky_relative_intensity_l2"] > 0.05
            assert trials[-1]["poppy_relative_intensity_l2"] > 0.05
        fields.append(
            {
                "fixture": name,
                "distance_wavelengths": distance,
                "reference_quadrature_relative_complex_difference": reference_error,
                "grids": trials,
                "reference_field_real": reference.real.tolist(),
                "reference_field_imag": reference.imag.tolist(),
            }
        )
    return {
        "scope": "Scalar propagation of smooth compact finite apertures, sampled on physical output coordinates",
        "reference": "Two-dimensional Gauss-Legendre integration of z(1-ikr)e^{ik(r-z)}/(2πr³) over the aperture",
        "quadrature_orders_per_axis": list(QUADRATURE_ORDERS),
        "wavelength_m": WAVELENGTH_M,
        "output_probes_xy_wavelengths": probes.tolist(),
        "poppy": version("poppy"),
        "poppy_wheel_sha256": wheel_sha,
        "subject": identify_subject(),
        "generator_sha256": sha256(Path(__file__)),
        "fields": fields,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--poppy-wheel", type=Path, required=True)
    args = parser.parse_args()
    report = measure(sha256(args.poppy_wheel))
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
