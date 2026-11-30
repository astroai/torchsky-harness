"""Time conservative spectral rebinning on bounded CPU or CUDA workloads."""

from __future__ import annotations

import argparse
import json
import multiprocessing
from pathlib import Path
import resource
from statistics import median
import sys
from time import perf_counter
from typing import NamedTuple

import numpy as np
import torch

from torchsky.spectral import flux_conserving_rebin
from torchsky.spectral_response import plan_spectral_rebin
from torchsky_harness.subject import identify_subject


class Workload(NamedTuple):
    rows: int
    bins: int
    output_bins: int
    varying_grid: bool = False


WORKLOADS = {
    "cube": Workload(128 * 128, 512, 384),
    "echelle": Workload(64, 8192, 6144, True),
    "medium": Workload(1024, 2048, 1536),
    "low": Workload(8192, 102, 64, True),
}
METHODS = ("legacy", "planned_rebuild", "planned_reuse")


def _grids(
    config: Workload, start: int, stop: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.linspace(0, 1, config.bins + 1, dtype=torch.float64, device=device)
    output = torch.linspace(0, 1, config.output_bins + 1, dtype=x.dtype, device=device)
    if config.varying_grid:
        row = torch.arange(start, stop, dtype=x.dtype, device=device)[:, None]
        x = x + (0.02 + 0.035 * torch.sin(row)) * x * (1 - x)
        output = output + 0.04 * torch.cos(row) * output * (1 - output)
    return x, output


def _legacy_rebin(
    flux: torch.Tensor, edges: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    if edges.ndim == 1:
        return flux_conserving_rebin(flux, edges, target).flux
    return torch.stack(
        [
            flux_conserving_rebin(samples, source, destination).flux
            for samples, source, destination in zip(flux, edges, target, strict=True)
        ]
    )


def _validate(config: Workload, device: str, dtype: torch.dtype) -> dict:
    # Dense overlaps are formed for only a few rows and output bins, independent
    # of the sparse plan and the legacy prefix-integral implementation.
    n = min(3, config.rows)
    generator = torch.Generator(device="cpu").manual_seed(723)
    flux = torch.rand((n, config.bins), generator=generator, dtype=dtype).to(device)
    edges, target = _grids(config, 0, n, device)
    plan = plan_spectral_rebin(edges, target)
    actual = plan.apply(flux)
    legacy = _legacy_rebin(flux, edges, target)
    col = np.unique(np.linspace(0, config.output_bins - 1, 13).astype(int))
    source_ref = np.broadcast_to(edges.cpu().numpy(), (n, config.bins + 1))
    target_ref = np.broadcast_to(target.cpu().numpy(), (n, config.output_bins + 1))
    left, right = target_ref[:, col], target_ref[:, col + 1]
    overlap = (
        np.minimum(source_ref[:, None, 1:], right[:, :, None])
        - np.maximum(source_ref[:, None, :-1], left[:, :, None])
    ).clip(0)
    expected = np.sum(overlap * flux.cpu().numpy()[:, None, :], axis=-1) / (
        right - left
    )
    atol = 4e-7 if dtype == torch.float32 else 2e-14
    # The legacy prefix integral subtracts two rounded values up to one in
    # magnitude before dividing by a channel width. The plan sums local terms.
    legacy_atol = 4 * torch.finfo(dtype).eps / float((right - left).min())
    np.testing.assert_allclose(
        actual.cpu().numpy()[:, col], expected, atol=atol, rtol=atol
    )
    np.testing.assert_allclose(
        legacy.cpu().numpy()[:, col], expected, atol=legacy_atol, rtol=0
    )
    integrated = (actual * target.diff(dim=-1)).sum(dim=-1)
    expected_integral = (flux * edges.diff(dim=-1)).sum(dim=-1)
    torch.testing.assert_close(integrated, expected_integral, atol=atol, rtol=atol)
    return {
        "checked_rows": n,
        "checked_output_bins_per_row": len(col),
        "plan_max_abs_error": float(
            np.max(np.abs(actual.cpu().numpy()[:, col] - expected))
        ),
        "legacy_max_abs_error": float(
            np.max(np.abs(legacy.cpu().numpy()[:, col] - expected))
        ),
        "plan_max_integral_abs_error": float(
            (integrated - expected_integral).abs().max().item()
        ),
        "plan_absolute_and_relative_tolerance": atol,
        "legacy_absolute_tolerance": legacy_atol,
    }


def _synchronize(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


def _rss_peak() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def _time_method(
    connection, method: str, config: Workload, args: argparse.Namespace
) -> None:
    torch.set_num_threads(args.threads)
    device = args.device
    dtype = getattr(torch, args.dtype)
    cuda = device.startswith("cuda")
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    flux = torch.rand((config.rows, config.bins), generator=generator, dtype=dtype).to(
        device
    )
    batch = args.batch_rows or min(config.rows, 512)
    slices = [
        slice(start, min(start + batch, config.rows))
        for start in range(0, config.rows, batch)
    ]
    grids = (
        [_grids(config, sl.start, sl.stop, device) for sl in slices]
        if config.varying_grid
        else [_grids(config, 0, 1, device)]
    )

    rss_before = _rss_peak()
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
        cuda_before = torch.cuda.memory_allocated(device)
    start = perf_counter()
    plans = (
        [plan_spectral_rebin(*grid) for grid in grids]
        if method == "planned_reuse"
        else None
    )
    _synchronize(device)
    preparation_seconds = perf_counter() - start if plans is not None else None

    def execute() -> None:
        for index, sl in enumerate(slices):
            grid_index = index if config.varying_grid else 0
            samples = flux[sl]
            if method == "legacy":
                _legacy_rebin(samples, *grids[grid_index])
            elif plans is None:
                plan_spectral_rebin(*grids[grid_index]).apply(samples)
            else:
                plans[grid_index].apply(samples)

    for _ in range(args.warmups):
        execute()
    _synchronize(device)
    seconds = []
    for _ in range(args.runs):
        start = perf_counter()
        execute()
        _synchronize(device)
        seconds.append(perf_counter() - start)
    rss_peak = _rss_peak()
    duration = median(seconds)
    row = {
        "method": method,
        "preparation_seconds": preparation_seconds,
        "seconds": seconds,
        "median_seconds": duration,
        "spectra_per_second": config.rows / duration,
        "input_samples_per_second": config.rows * config.bins / duration,
        "process_peak_rss_bytes": rss_peak,
        "preparation_and_run_rss_high_water_growth_bytes": max(
            0, rss_peak - rss_before
        ),
    }
    if cuda:
        peak = torch.cuda.max_memory_allocated(device)
        row["cuda_peak_allocated_bytes"] = peak
        row["cuda_peak_growth_bytes"] = peak - cuda_before
    connection.send(row)
    connection.close()


def _isolated_timing(method: str, config: Workload, args: argparse.Namespace) -> dict:
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_time_method, args=(sender, method, config, args))
    process.start()
    sender.close()
    with receiver:
        try:
            result = receiver.recv()
        except EOFError as exc:
            process.join()
            raise RuntimeError(
                f"{method} isolated timing failed with exit code {process.exitcode}"
            ) from exc
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(
            f"{method} isolated timing failed with exit code {process.exitcode}"
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", choices=WORKLOADS, default="low")
    parser.add_argument("--rows", type=int)
    parser.add_argument("--bins", type=int)
    parser.add_argument("--output-bins", type=int)
    parser.add_argument("--batch-rows", type=int)
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:<index>")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--seed", type=int, default=723)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    dims = (
        args.rows,
        args.bins,
        args.output_bins,
        args.batch_rows,
        args.runs,
        args.threads,
    )
    if any(value is not None and value < 1 for value in dims) or args.warmups < 0:
        parser.error(
            "dimensions, batch size, runs, and threads must be positive, with nonnegative warmups"
        )
    device = torch.device(args.device)
    if device.type not in {"cpu", "cuda"}:
        parser.error("device must be CPU or CUDA")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this environment")
    torch.set_num_threads(args.threads)
    defaults = WORKLOADS[args.workload]
    config = Workload(
        args.rows or defaults.rows,
        args.bins or defaults.bins,
        args.output_bins or defaults.output_bins,
        defaults.varying_grid,
    )
    gate = _validate(config, args.device, getattr(torch, args.dtype))
    result = {
        "subject": identify_subject(),
        "torch_version": torch.__version__,
        "device": str(device),
        "cuda_device_name": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else None,
        "dtype": args.dtype,
        "workload": args.workload,
        "dimensions": config._asdict(),
        "batch_rows": args.batch_rows or min(config.rows, 512),
        "torch_cpu_threads": args.threads,
        "seed": args.seed,
        "warmups": args.warmups,
        "correctness": gate,
        "timings": [_isolated_timing(method, config, args) for method in args.methods],
    }
    report = json.dumps(result, indent=2, allow_nan=False)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(report + "\n", encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
