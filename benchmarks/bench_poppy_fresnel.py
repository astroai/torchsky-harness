"""Compare scalar Helmholtz and POPPY Fresnel propagation on matched grids."""

from __future__ import annotations

import argparse
from importlib.metadata import distribution, version
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from torchsky.map.operators.waveoptics import propagate_angular_spectrum
from torchsky_harness.subject import identify_subject, sha256

CASE = "optical_propagation"
TRACK = "fresnel_common_grid"
CHANNEL = "pixel_flux_fraction"
SIZE = 80
WAVE_M = 1e-6
PITCH_M = WAVE_M


def _write(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _fixtures():
    axis = np.arange(SIZE) - SIZE // 2
    y, x = np.meshgrid(axis, axis, indexing="ij")

    def tilt(mx, my):
        return np.exp(2j * np.pi * (mx * x + my * y) / SIZE)

    elliptic = np.exp(-0.5 * ((x / 6) ** 2 + ((y - 2) / 9) ** 2))
    ellipse = elliptic * tilt(24, -15)
    beam_a = np.exp(-0.5 * (((x - 9) / 5) ** 2 + ((y + 3) / 7) ** 2)) * tilt(-26, 6)
    beam_b = np.exp(-0.5 * (((x + 8) / 7) ** 2 + ((y - 4) / 4) ** 2)) * tilt(22, -8)
    return [
        ("near_axis_fringe", 4, 1 + 0.4j * tilt(1, -1)),
        ("high_angle_fringe", 24, 1 + 0.4j * tilt(28, 21)),
        ("tilted_elliptical_beam", 18, ellipse),
        ("intersecting_localized_beams", 22, beam_a + (0.64 + 0.17j) * beam_b),
    ]


def _direct(field, distance_waves, *, paraxial=False):
    sample = np.arange(SIZE)
    modes = (sample + SIZE // 2) % SIZE - SIZE // 2
    freq = modes / SIZE * (WAVE_M / PITCH_M)
    # Explicit complex Fourier matrices rather than an FFT implementation.
    transform = np.exp(-2j * np.pi * np.outer(modes, sample) / SIZE) / np.sqrt(SIZE)
    coeff = transform @ field @ transform.T
    transverse = freq**2 + freq[:, None] ** 2
    longitudinal = (
        -transverse / 2
        if paraxial
        else np.sqrt((1 - transverse).astype(np.complex128)) - 1
    )
    landed = coeff * np.exp(2j * np.pi * distance_waves * longitudinal)
    return transform.conj().T @ landed @ transform.conj()


def _poppy(poppy, field, distance_waves):
    from astropy import units as u

    wf = poppy.FresnelWavefront(
        beam_radius=SIZE * PITCH_M * u.m / 2,
        wavelength=WAVE_M * u.m,
        npix=SIZE,
        oversample=1,
        dtype=np.complex128,
    )
    wf.wavefront[:] = field
    wf.propagate_fresnel(distance_waves * WAVE_M * u.m)
    np.testing.assert_allclose(
        wf.pixelscale.to_value(u.m / u.pixel), PITCH_M, rtol=1e-14
    )
    return np.asarray(wf.intensity)


def _cuda_scale():
    """Test a chunked batch against analytic intensities and phase gradients."""
    device = torch.device("cuda")
    n, total, chunk = 1024, 64, 8
    axis = torch.arange(n, device=device)
    x_phase = ((333 * axis) % n).to(torch.float32) / n
    y_phase = ((-207 * axis) % n).to(torch.float32) / n
    angular = (x_phase + y_phase[:, None]) * (2 * np.pi)
    initial = torch.linspace(-0.47, 0.98, total, device=device)
    wave = initial.new_tensor(WAVE_M)
    distance = 24 * wave
    ratio = 0.4
    cos_z = np.sqrt(1 - (333 / n) ** 2 - (207 / n) ** 2)
    phase = 2 * np.pi * 24 * (cos_z - 1)

    def operate(verify):
        biggest_image_error = biggest_grad_error = 0.0
        for values in initial.split(chunk):
            parameter = values.detach().requires_grad_()
            angle = angular + parameter[:, None, None]
            field = 1 + torch.polar(torch.full_like(angle, ratio), angle)
            output = propagate_angular_spectrum(
                field, wave, distance, pixel_pitch_m=PITCH_M
            )
            intensity = output.abs().square()
            center = intensity[:, 0, 0]
            gradient = torch.autograd.grad(center.sum(), parameter)[0]
            if verify:
                want = 1 + ratio**2 + 2 * ratio * (angle + phase).cos()
                want_gradient = -2 * ratio * (parameter + phase).sin()
                biggest_image_error = max(
                    biggest_image_error,
                    float((intensity.detach() - want.detach()).abs().max()),
                )
                biggest_grad_error = max(
                    biggest_grad_error,
                    float((gradient - want_gradient.detach()).abs().max()),
                )
        return biggest_image_error, biggest_grad_error

    image_error, gradient_error = operate(True)
    assert image_error < 1e-5 and gradient_error < 1e-5
    times, allocations = [], []
    for _ in range(3):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        operate(False)
        torch.cuda.synchronize()
        times.append(perf_counter() - start)
        allocations.append(torch.cuda.max_memory_allocated())
    return {
        "gpu": torch.cuda.get_device_name(),
        "torch_cuda": torch.version.cuda,
        "fields": total,
        "grid_size": n,
        "batch": chunk,
        "max_intensity_error": image_error,
        "max_phase_gradient_error": gradient_error,
        "forward_backward_seconds": times,
        "median_seconds": median(times),
        "peak_allocated_bytes": max(allocations),
    }


def measure(out, device, wheel_sha):
    import poppy

    origin = json.loads(distribution("poppy").read_text("direct_url.json") or "{}")
    if origin.get("archive_info", {}).get("hashes", {}).get("sha256") != wheel_sha:
        raise ValueError("install POPPY from the recorded wheel")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CANFAR GPU mode requires CUDA")
    fixtures = _fixtures()
    out.mkdir(exist_ok=False, parents=True)
    _write(
        out / "input.json",
        {
            "grid_size": SIZE,
            "pitch_m": PITCH_M,
            "wavelength_m": WAVE_M,
            "fixtures": [
                {"id": name, "distance_wavelengths": z} for name, z, _ in fixtures
            ],
            "generator_sha256": sha256(Path(__file__)),
        },
    )
    _write(out / "split.json", {"evaluation": [name for name, _, _ in fixtures]})
    _write(
        out / "protocol.json",
        {
            "same_input": "Identical complex fields and sample pitches. Normalize intensity by incident square-field sum.",
            "reference": "Direct matrix discrete Fourier sum, exact scalar Helmholtz phase for each mode.",
            "numerical_tolerance_fraction_per_pixel": 2e-13,
            "method_versions": {tool: version(tool) for tool in ("torchsky", "poppy")},
            "poppy_wheel_sha256": wheel_sha,
            "torchsky_device": str(device),
            "poppy_device": "cpu",
        },
    )
    headers = {
        "case": CASE,
        "track": TRACK,
        **{
            name + "_sha256": sha256(out / (name + ".json"))
            for name in ("input", "split", "protocol")
        },
    }
    subject, peer, oracle, results = [], [], [], []
    grid = (np.arange(SIZE) - SIZE // 2) * PITCH_M
    np.save(out / "coordinate_m.npy", grid)
    contract = {
        "unit": "1",
        "shape": [len(fixtures), SIZE, SIZE],
        "grid_sha256": sha256(out / "coordinate_m.npy"),
    }

    for name, z, field in fixtures:
        amplitude = torch.from_numpy(field).to(device)
        wave = amplitude.real.new_tensor(WAVE_M)
        out_field = propagate_angular_spectrum(
            amplitude, wave, z * wave, pixel_pitch_m=PITCH_M
        )
        incident = np.sum(np.abs(field) ** 2)
        prediction = out_field.abs().square().cpu().numpy() / incident
        poppy_intensity = _poppy(poppy, field, z) / incident
        truth = np.abs(_direct(field, z)) ** 2 / incident
        fresnel_reference = np.abs(_direct(field, z, paraxial=True)) ** 2 / incident
        torchsky_error = float(np.max(np.abs(prediction - truth)))
        poppy_quadratic_error = float(
            np.max(np.abs(poppy_intensity - fresnel_reference))
        )
        assert torchsky_error < 2e-13
        assert poppy_quadratic_error < 2e-13
        np.testing.assert_allclose(
            [prediction.sum(), poppy_intensity.sum(), truth.sum()],
            1.0,
            rtol=0,
            atol=3e-13,
        )
        subject.append(prediction)
        peer.append(poppy_intensity)
        oracle.append(truth)
        results.append(
            {
                "fixture": name,
                "distance_wavelengths": z,
                "torchsky_max_error_per_pixel": torchsky_error,
                "poppy_max_error_against_quadratic_Fresnel": poppy_quadratic_error,
                **{
                    tool + "_rms_relative_to_mean_intensity": float(
                        np.sqrt(np.mean((data - truth) ** 2)) / truth.mean()
                    )
                    for tool, data in (
                        ("torchsky", prediction),
                        ("poppy", poppy_intensity),
                    )
                },
            }
        )
    # Verify the independent cases span a valid near-axis limit and a
    # measurable high-angle approximation error.
    assert results[0]["poppy_rms_relative_to_mean_intensity"] < 1e-5
    assert (
        min(row["poppy_rms_relative_to_mean_intensity"] for row in results[1:]) > 0.02
    )
    for name, data in (("torchsky", subject), ("poppy", peer), ("reference", oracle)):
        np.save(out / (name + ".npy"), np.stack(data))

    def product(name):
        path = out / (name + ".npy")
        return {**contract, "path": path.name, "sha256": sha256(path)}

    identity = identify_subject()
    for tool, source in (
        ("torchsky", identity["import_path"]),
        ("poppy", poppy.__file__),
    ):
        _write(
            out / (tool + ".json"),
            {
                **headers,
                "tool": tool,
                "version": version(tool),
                "source": source,
                "channels": {CHANNEL: product(tool)},
            },
        )
    _write(
        out / "reference.json",
        {**headers, "channels": {CHANNEL: {**contract, "truth": product("reference")}}},
    )
    _write(
        out / "runs.json",
        {
            "batches": [
                {
                    "case": CASE,
                    "track": TRACK,
                    "reference": "reference.json",
                    "subject": "torchsky.json",
                    "comparators": {"poppy": "poppy.json"},
                }
            ]
        },
    )
    _write(
        out / "execution.json",
        {
            "subject": identity,
            "fixtures": results,
            "cuda_scale": _cuda_scale() if device.type == "cuda" else None,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--poppy-wheel", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--scale-only", action="store_true")
    args = parser.parse_args()
    if args.scale_only:
        if args.device != "cuda" or not torch.cuda.is_available():
            parser.error("the scale test requires a visible CUDA device")
        report = _cuda_scale()
        report["subject"] = identify_subject()
        report["generator_sha256"] = sha256(Path(__file__))
        _write(args.out, report)
        return
    if args.poppy_wheel is None:
        parser.error("--poppy-wheel is required for the paired comparison")
    measure(args.out, torch.device(args.device), sha256(args.poppy_wheel))


if __name__ == "__main__":
    main()
