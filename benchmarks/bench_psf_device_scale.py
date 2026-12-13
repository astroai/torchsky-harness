"""Measure PSF forward and backward throughput with science checks on CPU/CUDA."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from torchsky.map.operators.continuous_response import NativeQuadratureResponseOp
from torchsky.map.operators.waveoptics import fraunhofer_image
from torchsky_harness.subject import identify_subject, sha256


def _timed(operation, device, repeats):
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    if device.type == "cuda":
        torch.cuda.empty_cache()
    operation()
    sync()
    samples, peak_allocated, peak_reserved = [], [], []
    result = None
    for _ in range(repeats):
        result = None
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        result = operation()
        sync()
        samples.append(perf_counter() - start)
        if device.type == "cuda":
            peak_allocated.append(torch.cuda.max_memory_allocated(device))
            peak_reserved.append(torch.cuda.max_memory_reserved(device))
    return result, {
        "seconds_median": median(samples),
        "seconds_all": samples,
        "torch_peak_allocated_bytes": max(peak_allocated, default=None),
        "torch_peak_reserved_bytes": max(peak_reserved, default=None),
    }


def _optical_problem(size, count, coronagraph, device, dtype):
    grid = (torch.arange(size, device=device, dtype=dtype) - size // 2) / size
    y, x = torch.meshgrid(grid, grid, indexing="ij")
    r2 = x.square() + y.square()
    pupil = ((r2 < 0.19**2) & (r2 > 0.055**2) & ((y - 0.2 * x).abs() > 0.005)).to(dtype)
    modes = torch.stack((r2 * 24 - 0.37, x * (r2 * 130 - 2.1), x * y * 27))
    waveform = torch.linspace(-0.14, 0.19, count, device=device, dtype=dtype)
    coefficients = torch.stack(
        (waveform, 0.3 * waveform.cos(), 0.21 * waveform.sin()), dim=1
    )
    focal_mode = (x * size).square() + (y * size).square()
    mask = (focal_mode > 2.1**2).to(dtype) if coronagraph else None
    stop = (pupil * (r2 < 0.172**2)) if coronagraph else None
    wave = pupil.new_tensor(1.65e-6)
    energy = pupil.square().sum()

    def render(coeffs):
        phase_waves = torch.einsum("bm,mxy->bxy", coeffs, modes)
        return (
            fraunhofer_image(
                pupil,
                phase_waves * wave,
                wave,
                pupil_pitch_m=0.025,
                focal_plane_mask=mask,
                lyot_stop=stop,
            ).intensity
            / energy
        )

    return coefficients, render


def _optical_operation(render, coefficients, chunk, training):
    energy, center, gradients = [], [], []
    for piece in coefficients.split(chunk):
        piece = piece.detach().requires_grad_(training)
        intensity = render(piece)
        i = intensity.shape[-1] // 2
        core = intensity[..., i - 1 : i + 2, i - 1 : i + 2].sum(dim=(-2, -1))
        if training:
            gradients.append(torch.autograd.grad(core.sum(), piece)[0].detach())
        energy.append(intensity.detach().sum(dim=(-2, -1)))
        center.append(core.detach())
    return (
        torch.cat(energy),
        torch.cat(center),
        torch.cat(gradients) if gradients else None,
    )


def _optical_case(size, count, chunk, coronagraph, device, dtype, repeats):
    coeff, render = _optical_problem(size, count, coronagraph, device, dtype)
    forward, forward_time = _timed(
        lambda: _optical_operation(render, coeff, chunk, False), device, repeats
    )
    result, backward_time = _timed(
        lambda: _optical_operation(render, coeff, chunk, True), device, repeats
    )
    assert result is not None and forward is not None
    energy, center, grad = result
    assert grad is not None
    torch.testing.assert_close(forward[1], center, atol=1e-7, rtol=2e-6)
    assert torch.isfinite(grad).all() and grad.abs().amax() > 0
    if coronagraph:
        assert (energy > 0).all() and (energy < 1).all()
    else:
        torch.testing.assert_close(energy, torch.ones_like(energy), atol=2e-6, rtol=0)
    # Chunking changes the FFT batch shape without changing the science result.
    subset = min(len(coeff), chunk + 1)
    alternate = _optical_operation(render, coeff[:subset], max(1, chunk // 2), True)
    for left, right in zip(result, alternate, strict=True):
        assert left is not None and right is not None
        torch.testing.assert_close(left[:subset], right, atol=2e-6, rtol=2e-5)
    return {
        "pupil_size": size,
        "wavefronts": count,
        "wavefront_batch": chunk,
        "coronagraph": coronagraph,
        "dtype": str(dtype),
        "minimum_retained_energy": float(energy.min()),
        "maximum_retained_energy": float(energy.max()),
        "forward": {
            **forward_time,
            "wavefronts_per_second": count / forward_time["seconds_median"],
        },
        "forward_backward": {
            **backward_time,
            "wavefronts_per_second": count / backward_time["seconds_median"],
        },
    }


def _chromatic_tent(detector_xy, source_xy, wavelength_angstrom, *, detector_footprint):
    """Separable compact, pixel-integrated ePSF for a sparse transport test."""
    u = (wavelength_angstrom - 6500) / 2500
    shift = 0.2 * u
    d = detector_xy - source_xy
    dx = d[..., 0] - shift
    dy = d[..., 1] + 0.4 * shift
    width = 1 + 0.15 * u + 0.05 * (0.11 * source_xy[..., 0]).sin()

    def integrate(offset):
        center = -offset.abs() / width
        half = 0.5 / width

        def cdf(x):
            return torch.where(
                x < 0,
                0.5 * (x + 1).clamp(0, 1).square(),
                1 - 0.5 * (1 - x).clamp(0, 1).square(),
            )

        return cdf(center + half) - cdf(center - half)

    return integrate(dx) * integrate(dy)


def _native_problem(count, n_wave, edge_chunk, device, dtype):
    index = torch.arange(count, device=device)
    grid_side = math.isqrt(count - 1) + 1
    detector_side = 2 * grid_side + 5
    sx = 3 + 2 * (index % grid_side)
    sy = 3 + 2 * (index // grid_side)
    px = torch.arange(detector_side, device=device)
    dy, dx = torch.meshgrid(px, px, indexing="ij")
    detector = torch.stack((dx.ravel(), dy.ravel()), dim=-1).to(dtype)
    ox, oy = torch.meshgrid(
        torch.arange(-2, 3, device=device),
        torch.arange(-2, 3, device=device),
        indexing="xy",
    )
    neighbors = sx[:, None] + ox.ravel() + detector_side * (sy[:, None] + oy.ravel())
    edges = torch.stack(
        (neighbors, index[:, None].expand_as(neighbors)), dim=-1
    ).reshape(-1, 2)
    angle = index.remainder(101).to(dtype) * 0.1
    source = torch.stack((sx + 0.23 * angle.sin(), sy + 0.19 * angle.cos()), dim=-1)
    waves = torch.linspace(4000, 9000, n_wave, device=device, dtype=dtype)
    weights = (0.6 + 0.31 * torch.sin(waves / 1732)).expand(count, -1)
    flux = (1.4 + 0.7 * angle.cos()[:, None]) * (
        1.8 + (waves / 3248 + angle[:, None]).cos()
    )
    op = NativeQuadratureResponseOp(
        _chromatic_tent,
        source,
        detector,
        waves,
        torch.ones_like(angle),
        torch.ones_like(waves),
        source_spectral_weight=weights,
        interaction_pairs=edges,
        pair_chunk_size=edge_chunk,
        interaction_support="Every nonzero compact tent contribution is within ±2 pixels of the integer source base",
    )
    return op, flux, (flux * weights).sum()


def _native_operation(op, flux, training):
    flux = flux.detach().requires_grad_(training)
    prediction = op.forward(flux)
    gradient = (
        torch.autograd.grad(0.5 * prediction.square().sum(), flux)[0]
        if training
        else None
    )
    return prediction.detach(), gradient


def _native_case(count, n_wave, edge_chunk, device, dtype, repeats):
    op, flux, source_total = _native_problem(count, n_wave, edge_chunk, device, dtype)
    _, forward_time = _timed(
        lambda: _native_operation(op, flux, False), device, repeats
    )
    result, backward_time = _timed(
        lambda: _native_operation(op, flux, True), device, repeats
    )
    assert result is not None
    prediction, gradient = result
    assert gradient is not None
    torch.testing.assert_close(prediction.sum(), source_total, atol=1e-6, rtol=4e-6)
    torch.testing.assert_close(op.adjoint(prediction), gradient, atol=3e-6, rtol=2e-5)
    samples = 25 * count * n_wave
    return {
        "sources": count,
        "pixels": len(prediction),
        "interaction_edges": 25 * count,
        "wavelength_nodes": n_wave,
        "dtype": str(dtype),
        "edge_batch": edge_chunk,
        "relative_flux_error": float(
            ((prediction.sum() - source_total) / source_total).abs()
        ),
        "forward": {
            **forward_time,
            "edge_wavelength_pairs_per_second": samples
            / forward_time["seconds_median"],
        },
        "forward_backward": {
            **backward_time,
            "edge_wavelength_pairs_per_second": samples
            / backward_time["seconds_median"],
        },
    }


def _device_parity(device):
    reports = []
    for dtype, atol, rtol in (
        (torch.float32, 3e-6, 2e-5),
        (torch.float64, 4e-13, 2e-11),
    ):
        cpu = torch.device("cpu")
        images = []
        for place in (cpu, device):
            coeff, render = _optical_problem(64, 5, True, place, dtype)
            images.append(
                (render(coeff).cpu(), _optical_operation(render, coeff, 3, True)[2])
            )
        images_cpu, grad_cpu = images[0]
        images_dev, grad_dev = images[1]
        assert grad_cpu is not None and grad_dev is not None
        torch.testing.assert_close(images_dev, images_cpu, atol=atol, rtol=rtol)
        torch.testing.assert_close(grad_dev.cpu(), grad_cpu, atol=atol, rtol=rtol)
        transport = []
        for place in (cpu, device):
            op, flux, _ = _native_problem(20, 8, 79, place, dtype)
            transport.append(_native_operation(op, flux, True))
        for left, right in zip(*transport, strict=True):
            assert left is not None and right is not None
            torch.testing.assert_close(right.cpu(), left, atol=atol, rtol=rtol)
        reports.append(
            {
                "dtype": str(dtype),
                "optical_max_pixel_error": float((images_dev - images_cpu).abs().max()),
                "optical_max_gradient_error": float(
                    (grad_dev.cpu() - grad_cpu).abs().max()
                ),
            }
        )
    return reports


def measure(device, profile, repeats):
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("the CUDA test requires a visible CUDA device")
    if profile == "scale" and device.type != "cuda":
        raise ValueError("use the smoke profile for a local CPU check")
    if repeats < 1:
        raise ValueError("repeats must be positive")
    parity = _device_parity(device)
    optical = (
        [(64, 5, 3, True)]
        if profile == "smoke"
        else [
            (256, 32, 8, False),
            (512, 64, 8, True),
            (1024, 128, 8, True),
            (2048, 96, 4, True),
        ]
    )
    native = (
        [(40, 6, 113)]
        if profile == "smoke"
        else [
            (2048, 8, 16384),
            (16384, 12, 16384),
            (65536, 16, 32768),
        ]
    )
    props = torch.cuda.get_device_properties(device) if device.type == "cuda" else None
    return {
        "profile": profile,
        "device": str(device),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "gpu": props.name if props else None,
        "device_memory_bytes": props.total_memory if props else None,
        "subject": identify_subject(),
        "generator_sha256": sha256(Path(__file__)),
        "warmups": 1,
        "repeats": repeats,
        "numerical_parity": parity,
        "coherent": [
            _optical_case(*case, device, torch.float32, repeats) for case in optical
        ],
        "native_chromatic": [
            _native_case(*case, device, torch.float32, repeats) for case in native
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), required=True)
    parser.add_argument("--profile", choices=("smoke", "scale"), default="smoke")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = measure(torch.device(args.device), args.profile, args.repeats)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
