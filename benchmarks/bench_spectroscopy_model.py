"""Time banded response, channel moments and native weighted fits on resident data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from torchsky.spectral_fit import fit_spectral_templates, gaussian_line_profile
from torchsky.spectral_measure import spectral_moments
from torchsky.spectral_response import plan_spectral_lsf
from torchsky_harness.benchmarks.bench_spectroscopy import _rss_peak, _synchronize
from torchsky_harness.subject import identify_subject


@torch.inference_mode()
def run(device: str, rows: int, channels: int, repeats: int) -> dict:
    edges = torch.linspace(-3, 3, channels + 1, device=device)
    centers = edges[:-1] + edges.diff() / 2
    templates = torch.stack(
        (torch.ones_like(centers), centers, gaussian_line_profile(centers, 0.52, 0.39))
    )
    taps = edges.new_tensor([0.13, 0.71, 0.16])
    response = plan_spectral_lsf(taps, n_bins=channels, normalize=False)
    index = torch.arange(rows, device=device, dtype=edges.dtype)
    truth = torch.stack(
        (2 + 0.1 * index.cos(), 0.1 * index.sin(), 1 - 0.2 * index.sin()), dim=-1
    )
    native = truth @ templates
    padded = torch.nn.functional.pad(native, (1, 1))
    expected = taps[0] * padded[:, :-2] + taps[1] * native + taps[2] * padded[:, 2:]
    samples = response.apply(native)
    torch.testing.assert_close(samples, expected, atol=2e-6, rtol=2e-6)
    valid = (torch.arange(channels, device=device)[None] + index[:, None]) % 37 != 0
    variance = (0.3 + centers.square())[None].expand_as(samples)
    folded = response.apply(templates)

    def solve():
        return fit_spectral_templates(samples, folded, variance=variance, mask=valid)

    def measure():
        return spectral_moments(samples, edges, mask=valid)

    estimate = solve()
    assert estimate.solved.all()
    torch.testing.assert_close(estimate.coefficients, truth, atol=3e-5, rtol=3e-5)
    integral = measure().integral.value
    exact = (torch.where(valid, expected, 0) * edges.diff()).sum(-1)
    torch.testing.assert_close(integral, exact, atol=2e-6, rtol=2e-6)
    operations = {
        "banded_lsf": lambda: response.apply(native),
        "masked_moments": measure,
        "weighted_fit": solve,
    }
    reports = {}
    for name, operation in operations.items():
        for _ in range(2):
            operation()
        _synchronize(device)
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
        durations = []
        for _ in range(repeats):
            start = perf_counter()
            operation()
            _synchronize(device)
            durations.append(perf_counter() - start)
        elapsed = median(durations)
        reports[name] = {
            "seconds": durations,
            "samples_per_second": rows * channels / elapsed,
            "peak_rss_bytes": _rss_peak(),
            "peak_allocated_cuda_bytes": (
                torch.cuda.max_memory_allocated(device)
                if device.startswith("cuda")
                else None
            ),
        }
    return {
        "device": device,
        "rows": rows,
        "input_channels": channels,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(device)
        if device.startswith("cuda")
        else None,
        "fit_max_abs_coefficient_error": (estimate.coefficients - truth)
        .abs()
        .max()
        .item(),
        "results": reports,
        "subject": identify_subject(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--channels", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.rows, args.repeats, args.threads) < 1 or args.channels < 8:
        parser.error(
            "positive rows, repeats and threads and at least eight channels required"
        )
    torch.set_num_threads(args.threads)
    result = run(args.device, args.rows, args.channels, args.repeats)
    payload = json.dumps(result, indent=2) + "\n"
    args.json_out.write_text(payload)
    print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
