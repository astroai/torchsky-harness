"""Measure bounded projection and check every output of a generated survey stream."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path
from time import perf_counter

import torch

from torchsky.spectral_batch import SpectralBatch, iter_spectral_batches
from torchsky.spectral_response import plan_spectral_rebin
from torchsky_harness.benchmarks.bench_spectroscopy import _rss_peak, _synchronize
from torchsky_harness.subject import identify_subject


SURVEYS = {
    "cube": (2048 * 2048, 4096),
    "medium": (30_000_000, 3000),
    "low": (1_000_000_000, 102),
}


def _source(
    rows: int, shard_rows: int, edges: torch.Tensor, seed: int
) -> Iterator[SpectralBatch]:
    generator = torch.Generator(device=edges.device).manual_seed(seed)
    channels = torch.arange(edges.numel() - 1, device=edges.device)
    for start in range(0, rows, shard_rows):
        stop = min(start + shard_rows, rows)
        ids = torch.arange(start, stop, device=edges.device)
        valid = (ids[:, None] % 17 + channels) % 17 != 0
        values = torch.rand(
            valid.shape, dtype=edges.dtype, device=edges.device, generator=generator
        )
        yield SpectralBatch(
            values, edges, ivar=torch.ones_like(values), mask=valid, source_ids=ids
        )


@torch.inference_mode()
def _benchmark(args: argparse.Namespace, rows: int, channels: int) -> dict:
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    edges = torch.arange(channels + 1, dtype=torch.float32, device=device)
    plan = plan_spectral_rebin(edges, edges[::2], output_kind="integral")
    fixed_bytes = edges.numel() * edges.element_size()
    # Two float32 sample planes, one bool plane, and one int64 source ID.
    row_bytes = channels * 9 + 8
    limit = args.batch_bytes
    if limit < fixed_bytes + row_bytes:
        raise ValueError("batch budget cannot hold one row and shared edges")
    batch_rows = (limit - fixed_bytes) // row_bytes
    shard_rows = min(rows, 2 * batch_rows)
    source = _source(rows, shard_rows, edges, args.seed)
    failures = torch.zeros((), dtype=torch.int64, device=device)
    blocks = 0
    seen = 0
    max_block_rows = 0
    _synchronize(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    for block in iter_spectral_batches(source, max_bytes=limit):
        assert block.ivar is not None and block.mask is not None
        assert block.source_ids is not None
        projected = plan.project(
            block.values, ivar=block.ivar, mask=block.mask, coverage="partial"
        )
        # The grid groups exactly two equal-width input channels per output.
        # Compare pairwise sums and the independent noise and coverage laws.
        pair = torch.where(block.mask, block.values, 0).unflatten(-1, (-1, 2))
        count = block.mask.unflatten(-1, (-1, 2)).sum(dim=-1)
        expected_ids = torch.arange(seen, seen + len(block.values), device=device)
        invalid = (
            (projected.values != pair.sum(dim=-1))
            | (projected.coverage != count * 0.5)
            | (projected.mask != (count > 0))
            | (projected.ivar != count.clamp_min(1).reciprocal() * (count > 0))
        )
        failures += invalid.sum() + (block.source_ids != expected_ids).sum()
        blocks += 1
        seen += len(block.values)
        max_block_rows = max(max_block_rows, len(block.values))
    _synchronize(args.device)
    seconds = perf_counter() - start
    errors = failures.item()
    if seen != rows or errors:
        raise RuntimeError(
            f"expected {rows} rows, received {seen} with {errors} mismatches"
        )
    result = {
        "workload": args.workload,
        "source": "generated on execution device, shared grid",
        "device": args.device,
        "torch_version": str(torch.__version__),
        "threads": args.threads,
        "spectra": seen,
        "input_samples": seen * channels,
        "checked_output_samples": seen * (channels // 2),
        "mismatches": errors,
        "seconds_including_generation_and_checks": seconds,
        "spectra_per_second": seen / seconds,
        "samples_per_second": seen * channels / seconds,
        "blocks": blocks,
        "max_source_shard_rows": shard_rows,
        "max_emitted_payload_bytes": fixed_bytes + max_block_rows * row_bytes,
        "process_peak_rss_bytes": _rss_peak(),
        "subject": identify_subject(),
    }
    if device.type == "cuda":
        result["gpu"] = torch.cuda.get_device_name(device)
        result["peak_allocated_cuda_bytes"] = torch.cuda.max_memory_allocated(device)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", choices=SURVEYS, default="medium")
    parser.add_argument("--rows", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-bytes", type=int, default=32 * 1024**2)
    parser.add_argument("--seed", type=int, default=723)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    default_rows, channels = SURVEYS[args.workload]
    rows = default_rows if args.rows is None else args.rows
    if rows < 1 or args.threads < 1:
        parser.error("rows and threads must both be positive")
    result = json.dumps(_benchmark(args, rows, channels), indent=2) + "\n"
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(result)
    print(result, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
