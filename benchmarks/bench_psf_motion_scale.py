"""Check and measure source-conditioned shutter integration on native pixels."""

import argparse
import json
from pathlib import Path

import torch
from torchsky.map.operators.epsf import GaussianPixelResponse, IntegratedPixelResponse
from torchsky_harness.subject import identify_subject

from .bench_psf_device_scale import _timed


class VignettedGaussian:
    """A calibrated optical width and spatially varying native throughput."""

    def __init__(self, sigma):
        self.gaussian = GaussianPixelResponse(sigma)

    def pixel_fractions(self, detector, source):
        return (source[..., 0] * 0.001).sigmoid() * self.gaussian(detector - source)


def problem(count, device, dtype):
    row = torch.arange(count, device=device, dtype=dtype)
    sources = torch.stack((row.remainder(1021), row.remainder(1019)), dim=-1)
    sources += torch.stack((0.32 * row.sin(), 0.27 * row.cos()), dim=-1)
    axis = torch.arange(-4, 5, device=device, dtype=dtype)
    pixels = torch.cartesian_prod(axis, axis)
    time = torch.linspace(-0.5, 0.5, 12, dtype=dtype, device=device)
    shifts = torch.stack((1.3 * time, 0.72 * time + 1.4 * time.square()), dim=-1)
    weights = 1 + 1.1 * time
    weights /= weights.sum()
    models = tuple(
        VignettedGaussian(time.new_tensor([0.81, 0.93]) + 0.12 * t) for t in time
    )
    return sources, pixels, shifts, weights, models


def operation(data, chunk, training):
    sources, pixels, shifts, weights, models = data
    shifts = shifts.detach().requires_grad_(training)
    integrated = IntegratedPixelResponse(models, shifts, weights)
    mass = sources.new_zeros(())
    max_overcapture = sources.new_zeros(())
    grad = torch.zeros_like(shifts)
    source_grad_norm = sources.new_zeros(())
    for field in sources.split(chunk):
        fixed_pixels = field.round()[:, None, :] + pixels
        field = field.detach().requires_grad_(training)
        response = integrated.pixel_fractions(fixed_pixels, field[:, None, :])
        expected = (0.001 * (field[:, :1] + shifts[:, 0])).sigmoid() @ weights
        max_overcapture = torch.maximum(
            max_overcapture, (response.detach().sum(-1) - expected.detach()).max()
        )
        mass = mass + response.detach().sum()
        if training:
            loss = (response * (0.5 + pixels[:, 0] / 10)).sum()
            ds, dm = torch.autograd.grad(loss, (field, shifts))
            grad += dm
            source_grad_norm += ds.square().sum()
    return mass, max_overcapture, grad, source_grad_norm


def measure(device, profile, repeats):
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("the CUDA lane requires a visible GPU")
    parity = {}
    for dtype in (torch.float32, torch.float64):
        reference = operation(problem(37, torch.device("cpu"), dtype), 13, True)
        candidate = operation(problem(37, device, dtype), 11, True)
        tolerance = (
            {"atol": 8e-6, "rtol": 8e-6}
            if dtype == torch.float32
            else {"atol": 1e-13, "rtol": 1e-12}
        )
        for a, b in zip(reference, candidate, strict=True):
            torch.testing.assert_close(a, b.cpu(), **tolerance)
        parity[str(dtype)] = [
            float((a - b.cpu()).abs().max())
            for a, b in zip(reference, candidate, strict=True)
        ]
    count_grid = (512, 8192, 131072) if profile == "scale" else (100,)
    measurements = []
    for count in count_grid:
        fixture = problem(count, device, torch.float32)
        result, inference = _timed(
            lambda: operation(fixture, 4096, False), device, repeats
        )
        fitted, training = _timed(
            lambda: operation(fixture, 4096, True), device, repeats
        )
        torch.testing.assert_close(result[0], fitted[0])
        if not all(bool(x.isfinite().all()) for x in fitted) or float(result[1]) > 3e-7:
            raise ValueError(
                "nonfinite result or apparent photon creation in shutter integration"
            )
        if not 0.49 < float(result[0]) / count < 0.74:
            raise ValueError(
                "captured energy is inconsistent with the fixture's throughput"
            )
        nodes = len(fixture[2])
        pixels = len(fixture[1])
        rows = count * nodes * pixels
        measurements.append(
            {
                "sources": count,
                "shutter_nodes": nodes,
                "native_pixels_per_source": pixels,
                "source_pixel_node_values": rows,
                "source_chunk": 4096,
                "mean_captured_fraction": float(result[0]) / count,
                "maximum_flux_above_full_plane": float(result[1]),
                "forward": {
                    **inference,
                    "source_pixel_node_values_per_second": rows
                    / inference["seconds_median"],
                },
                "forward_backward": {
                    **training,
                    "source_pixel_node_values_per_second": rows
                    / training["seconds_median"],
                },
            }
        )
    return {
        "subject": identify_subject(),
        "device": str(device),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "profile": profile,
        "parity_absolute_differences": parity,
        "cases": measurements,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--profile", choices=("smoke", "scale"), default="smoke")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(
            measure(torch.device(args.device), args.profile, args.repeats),
            stream,
            indent=2,
            allow_nan=False,
        )
        stream.write("\n")
