"""Measure wide-field coordinate and Fresnel approximation errors in POPPY."""

from __future__ import annotations

import argparse
from importlib.metadata import distribution, version
import json
from pathlib import Path

import numpy as np

from torchsky_harness.subject import identify_subject, sha256

SIZE = 256
WAVELENGTH_M = 1e-6
PITCH_M = WAVELENGTH_M
ARCSEC_PER_RAD = 180 * 3600 / np.pi
MODES = ((2, 1), (4, 3), (8, 6), (16, 6), (32, 21), (62, 44), (106, 76))
DISTANCES_IN_WAVELENGTHS = (8, 24)
AMPLITUDE_RATIO = 0.37


def _longitudinal_phases(direction_radius, distance_in_wavelengths):
    """Exact Helmholtz and Fresnel relative phases, with piston removed."""
    rho2 = np.square(direction_radius)
    if np.any(rho2 >= 1):
        raise ValueError("this oracle requires propagating reference and tilted waves")
    piston_scale = -np.pi * distance_in_wavelengths * rho2
    return 2 * piston_scale / (1 + np.sqrt(1 - rho2)), piston_scale


def _relative_intensity(argument, propagation_phase):
    contrast = 2 * AMPLITUDE_RATIO / (1 + AMPLITUDE_RATIO**2)
    return 1 + contrast * np.cos(argument + propagation_phase)


def measure(wheel_sha256):
    from astropy import units as u
    import poppy
    import torch
    from torchsky.map.operators.waveoptics import fraunhofer_image

    origin = json.loads(distribution("poppy").read_text("direct_url.json") or "{}")
    if origin.get("archive_info", {}).get("hashes", {}).get("sha256") != wheel_sha256:
        raise ValueError("install POPPY from the recorded wheel before measuring")

    axis = np.arange(SIZE) - SIZE // 2
    y, x = np.meshgrid(axis, axis, indexing="ij")
    radius = np.hypot(x, y)
    # An annular, asymmetric pupil with a spider makes a wrong Fourier sign or
    # an accidental axis swap visible in the full focal-plane comparison.
    pupil = (radius < 71) & (radius > 21) & (np.abs(y - 0.38 * x) > 0.85)
    pupil = pupil.astype(np.float64) * np.where(x > 7, 0.75, 1.0)
    entrance_energy = np.sum(pupil**2)
    planes = poppy.poppy_core.PlaneType
    focal = poppy.optics.ScalarTransmission(planetype=planes.image)
    edges = []
    for nx, ny in MODES:
        direction = (
            np.array([nx, ny], dtype=np.float64) * WAVELENGTH_M / (SIZE * PITCH_M)
        )
        radial_cosine = np.linalg.norm(direction)
        angle = np.arcsin(radial_cosine)
        phase_argument = 2 * np.pi * (nx * x + ny * y) / SIZE + 0.31
        tilted_opd = PITCH_M * (direction[0] * x + direction[1] * y)

        wf = poppy.Wavefront(
            wavelength=WAVELENGTH_M * u.m,
            npix=SIZE,
            diam=SIZE * PITCH_M * u.m,
            oversample=1,
            dtype=np.complex128,
        )
        wf *= poppy.ArrayOpticalElement(
            transmission=pupil, opd=-tilted_opd, planetype=planes.pupil
        )
        wf.propagate_to(focal)
        result = fraunhofer_image(
            torch.from_numpy(pupil),
            torch.zeros((SIZE, SIZE), dtype=torch.float64),
            torch.tensor(WAVELENGTH_M, dtype=torch.float64),
            pupil_pitch_m=PITCH_M,
            source_direction_xy=torch.from_numpy(direction),
        )
        ts = result.intensity.numpy() / entrance_energy
        peer = np.asarray(wf.intensity) / entrance_energy
        iy, ix = SIZE // 2 + ny, SIZE // 2 + nx
        assert np.unravel_index(ts.argmax(), ts.shape) == (iy, ix)
        assert np.unravel_index(peer.argmax(), peer.shape) == (iy, ix)
        y_angle, x_angle = wf.coordinates()
        peer_radius_rad = np.hypot(x_angle[iy, ix], y_angle[iy, ix]) / ARCSEC_PER_RAD
        subject_direction = np.array([result.direction_x[ix], result.direction_y[iy]])
        np.testing.assert_allclose(subject_direction, direction, rtol=0, atol=1e-15)
        np.testing.assert_allclose(peer_radius_rad, radial_cosine, rtol=0, atol=1e-15)
        fourier_error = float(np.max(np.abs(ts - peer)))
        assert fourier_error < 2e-12
        np.testing.assert_allclose(
            [ts.sum(), peer.sum()], [1.0, 1.0], atol=2e-12, rtol=0
        )

        regimes = []
        for distance in DISTANCES_IN_WAVELENGTHS:
            physical_z = distance * WAVELENGTH_M
            fresnel = poppy.FresnelWavefront(
                beam_radius=SIZE * PITCH_M / 2 * u.m,
                wavelength=WAVELENGTH_M * u.m,
                npix=SIZE,
                oversample=1,
                dtype=np.complex128,
            )
            # Two exact periodic plane waves. Matching pitch and extent isolate
            # the longitudinal phase approximation from padding and resampling.
            fresnel.wavefront[:] = 1 + AMPLITUDE_RATIO * np.exp(1j * phase_argument)
            fresnel.propagate_fresnel(physical_z * u.m)
            np.testing.assert_allclose(
                fresnel.pixelscale.to_value(u.m / u.pixel), PITCH_M, rtol=1e-14
            )
            assert fresnel.intensity.shape == (SIZE, SIZE)
            exact_phase, fresnel_phase = _longitudinal_phases(radial_cosine, distance)
            exact = _relative_intensity(phase_argument, exact_phase)
            paraxial = _relative_intensity(phase_argument, fresnel_phase)
            actual = np.asarray(fresnel.intensity) / (1 + AMPLITUDE_RATIO**2)
            paraxial_max_error = float(np.max(np.abs(actual - paraxial)))
            assert paraxial_max_error < 2e-11
            regimes.append(
                {
                    "distance_wavelengths": distance,
                    "phase_error_rad": float(fresnel_phase - exact_phase),
                    "max_relative_intensity_error_vs_fresnel": paraxial_max_error,
                    "rms_relative_intensity_error_vs_helmholtz": float(
                        np.sqrt(np.mean((actual - exact) ** 2))
                    ),
                }
            )
        edges.append(
            {
                "dft_mode_xy": [nx, ny],
                "source_angle_deg": float(np.degrees(angle)),
                "coordinates_as_angle_error_arcsec": float(
                    (angle - peer_radius_rad) * ARCSEC_PER_RAD
                ),
                "coordinates_as_tan_radius_error_arcsec_equivalent": float(
                    (np.tan(angle) - peer_radius_rad) * ARCSEC_PER_RAD
                ),
                "max_torchsky_poppy_fraction_difference": fourier_error,
                "fresnel": regimes,
            }
        )

    errors = [
        row["fresnel"][-1]["rms_relative_intensity_error_vs_helmholtz"] for row in edges
    ]
    assert errors[0] < 1e-5 and errors[-1] > 0.1
    assert all(np.diff(errors) > 0)
    return {
        "scope": "Sampled scalar diffraction on a matched angular grid and periodic plane-to-plane propagation",
        "fresnel_reference": "Closed-form interference of two propagating Helmholtz plane waves and the quadratic paraxial limit",
        "geometry_reference": "Spherical direction and ideal gnomonic projection from the prescribed input wavevector",
        "pupil_pitch_m": PITCH_M,
        "wavelength_m": WAVELENGTH_M,
        "grid_size": SIZE,
        "poppy_version": version("poppy"),
        "poppy_wheel_sha256": wheel_sha256,
        "generator_sha256": sha256(Path(__file__)),
        "subject": identify_subject(),
        "fields": edges,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--poppy-wheel", type=Path, required=True)
    args = parser.parse_args()
    data = json.dumps(measure(sha256(args.poppy_wheel)), indent=2, allow_nan=False)
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(data + "\n")


if __name__ == "__main__":
    main()
