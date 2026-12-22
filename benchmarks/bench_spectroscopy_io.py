"""Measure bounded FITS reads, device projection, and resumable FITS outputs."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor
import torchfits

from torchsky.spectral_batch import SpectralBatch
from torchsky.spectral_response import plan_spectral_rebin
from torchsky_harness.benchmarks.bench_spectroscopy import _rss_peak, _synchronize
from torchsky_harness.subject import identify_subject, sha256


PRESETS = {"cube": (4096, 512), "medium": (4096, 3072), "low": (16384, 102)}
OUTPUT_COLUMNS = ("ROW", "SOURCE_ID", "FLUX", "IVAR", "COVERAGE", "VALID", "DQ")


class Shard(NamedTuple):
    path: Path
    start: int
    stop: int
    row_offset: int


@dataclass(frozen=True, slots=True)
class Archive:
    edges: Tensor
    shards: tuple[Shard, ...]
    flux_hdu: str
    ivar_hdu: str
    flags_hdu: str
    catalog_hdu: str
    id_column: str
    cube: bool = False


def _write_table(path: Path, columns: dict[str, Tensor], edges: Tensor) -> None:
    temp = path.with_name(path.stem + "-pending.fits")
    torchfits.HDUList(
        [
            torchfits.TensorHDU(torch.empty(0)),
            torchfits.TableHDU(columns, header={"EXTNAME": "SPECTRA"}),
            torchfits.TensorHDU(
                edges, header={"EXTNAME": "WAVE_EDGES", "BUNIT": "Angstrom"}
            ),
        ]
    ).write(str(temp))
    os.replace(temp, path)


def _create_fixture(
    root: Path, rows: int, channels: int, shard_rows: int, cube: bool
) -> Archive:
    # Vary samples analytically by input identity so any shard can be recreated.
    edges = torch.arange(channels + 1, dtype=torch.float64) * 0.5 + 3500
    channel = torch.arange(channels)
    shards = []
    for start in range(0, rows, shard_rows):
        stop = min(start + shard_rows, rows)
        row = torch.arange(start, stop)[:, None]
        ids = (10_000_003 + 13 * row[:, 0]).to(torch.int64)
        flux = (0.5 + ((row + 3 * channel) % 137) * 0.01).float()
        ivar = (0.6 + ((row + channel) % 43) * 0.1).float()
        flagged = (row + channel) % 31 < 2
        flags = torch.where(flagged, 1 << (channel % 2), 0).to(torch.int32)
        if cube:
            # FITS storage is spectral-first. Each file is a column strip of
            # spaxels, with native (channel, spatial row, spatial column) axes.
            flux, ivar, flags = (
                plane.T.contiguous().unsqueeze(-1) for plane in (flux, ivar, flags)
            )
        path = root / f"input-{start:09d}.fits"
        torchfits.HDUList(
            [
                torchfits.TensorHDU(torch.empty(0)),
                torchfits.TensorHDU(flux, header={"EXTNAME": "FLUX"}),
                torchfits.TensorHDU(ivar, header={"EXTNAME": "IVAR"}),
                torchfits.TensorHDU(flags, header={"EXTNAME": "DQ"}),
                torchfits.TableHDU({"SOURCE_ID": ids}, header={"EXTNAME": "CATALOG"}),
                torchfits.TensorHDU(
                    edges, header={"EXTNAME": "WAVE_EDGES", "BUNIT": "Angstrom"}
                ),
            ]
        ).write(str(path))
        shards.append(Shard(path, 0, stop - start, start))
    edges = torchfits.read(str(shards[0].path), "WAVE_EDGES", use_cache=False)
    return Archive(
        edges, tuple(shards), "FLUX", "IVAR", "DQ", "CATALOG", "SOURCE_ID", cube
    )


def _desi_archive(path: Path, arm: str, rows: int | None, batch_rows: int) -> Archive:
    flux_hdu, ivar_hdu, flags_hdu = (
        f"{arm}_{name}" for name in ("FLUX", "IVAR", "MASK")
    )
    wave = torchfits.read(str(path), f"{arm}_WAVELENGTH", use_cache=False).double()
    if wave.ndim != 1 or wave.numel() < 3:
        raise ValueError("DESI wavelength HDU must have at least three centers")
    half_width = wave.diff() * 0.5
    edges = torch.cat(
        (wave[:1] - half_width[:1], wave[:-1] + half_width, wave[-1:] + half_width[-1:])
    )
    available = int(torchfits.read_header(str(path), flux_hdu)["NAXIS2"])
    available = min(available, torchfits.read_nrows(str(path), hdu="FIBERMAP"))
    count = available if rows is None else min(rows, available)
    shards = tuple(
        Shard(path, start, min(start + batch_rows, count), 0)
        for start in range(0, count, batch_rows)
    )
    return Archive(edges, shards, flux_hdu, ivar_hdu, flags_hdu, "FIBERMAP", "TARGETID")


def _read(
    archive: Archive, shard: Shard, readers: tuple, flags_column: str | None
) -> SpectralBatch:
    path, start, stop, _ = shard
    channels = archive.edges.numel() - 1
    x_stop = 1 if archive.cube else channels

    def plane(reader) -> Tensor:
        values = reader(0, start, x_stop, stop)
        return values.squeeze(-1).T.contiguous() if archive.cube else values

    flux, ivar = (plane(reader).float() for reader in readers[:2])
    if flags_column is None:
        dq = plane(readers[2]).to(torch.int32)
    else:
        packed = torchfits.read(
            str(path),
            archive.flags_hdu,
            columns=[flags_column],
            start_row=start + 1,
            num_rows=stop - start,
            use_cache=False,
        )
        dq = packed[flags_column].reshape(flux.shape).to(torch.int32)
    catalog = torchfits.read(
        str(path),
        archive.catalog_hdu,
        columns=[archive.id_column],
        start_row=start + 1,
        num_rows=stop - start,
        use_cache=False,
    )
    ids = catalog[archive.id_column].reshape(-1).to(torch.int64)
    return SpectralBatch(
        flux, archive.edges, ivar=ivar, mask=dq == 0, dq=dq, source_ids=ids
    )


@contextmanager
def _reader_group(archive: Archive, path: Path) -> Iterator[tuple[tuple, str | None]]:
    flags_header = torchfits.read_header(str(path), archive.flags_hdu)
    flags_column = None
    names = (archive.flux_hdu, archive.ivar_hdu, archive.flags_hdu)
    if flags_header.get("XTENSION", "").strip() == "BINTABLE":
        columns = torchfits.read_colnames(str(path), hdu=archive.flags_hdu)
        if len(columns) != 1:
            raise ValueError("the DESI mask table must have one vector column")
        flags_column = columns[0]
        names = names[:2]
    with ExitStack() as stack:
        readers = tuple(
            stack.enter_context(torchfits.open_subset_reader(str(path), name))
            for name in names
        )
        yield readers, flags_column


def _target_edges(edges: Tensor) -> Tensor:
    paired = edges[::2]
    return torch.cat((paired, edges[-1:])) if edges.numel() % 2 == 0 else paired


def _validate(source: SpectralBatch, output: dict[str, Tensor]) -> None:
    # This is the two-channel special case of the integral, squared noise
    # weights, supported width, and bitset union. A trailing odd channel is legal.
    flux, ivar, dq = (
        value.numpy() for value in (source.values, source.ivar, source.dq)
    )
    width = source.edges.diff().numpy()
    valid = (dq == 0) & np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0)
    weighted = np.where(valid, flux, 0) * width
    variance = np.divide(width**2, ivar, out=np.zeros_like(weighted), where=valid)
    supported = np.add.reduceat(
        np.where(valid, width, 0), np.arange(0, len(width), 2), axis=-1
    )
    indices = np.arange(0, len(width), 2)
    total_var = np.add.reduceat(variance, indices, axis=-1)
    expected = {
        "FLUX": np.add.reduceat(weighted, indices, axis=-1),
        "IVAR": np.divide(
            1, total_var, out=np.zeros_like(total_var), where=total_var > 0
        ),
        "COVERAGE": supported / np.add.reduceat(width, indices),
    }
    for name, reference in expected.items():
        np.testing.assert_allclose(
            output[name].numpy(), reference, atol=3e-7, rtol=2e-6
        )
    np.testing.assert_array_equal(output["VALID"].numpy(), supported > 0)
    np.testing.assert_array_equal(
        output["DQ"].numpy(), np.bitwise_or.reduceat(dq, indices, axis=-1)
    )
    torch.testing.assert_close(output["SOURCE_ID"], source.source_ids, rtol=0, atol=0)


def _shard_path(root: Path, index: int) -> Path:
    return root / f"projected-{index:07d}.fits"


def _output(root: Path, index: int) -> dict[str, Tensor]:
    return torchfits.read(
        str(_shard_path(root, index)), 1, columns=list(OUTPUT_COLUMNS), use_cache=False
    )


def _process(archive: Archive, root: Path, device: str, first: int, last: int) -> dict:
    stages = {
        name: 0.0
        for name in (
            "reader_setup",
            "input_read",
            "host_to_device",
            "planning",
            "projection",
            "device_to_host",
            "output_write",
            "closed_form_check",
        )
    }
    start = perf_counter()
    edges = archive.edges.to(device)
    output_edges = _target_edges(archive.edges)
    plan = plan_spectral_rebin(edges, output_edges.to(device), output_kind="integral")
    _synchronize(device)
    stages["planning"] = perf_counter() - start
    rows = 0
    max_rows = 0
    output_bytes = 0
    with ExitStack() as stack:
        path = None
        for index in range(first, last):
            shard = archive.shards[index]
            if shard.path != path:
                start = perf_counter()
                stack.close()
                readers, flags_column = stack.enter_context(
                    _reader_group(archive, shard.path)
                )
                path = shard.path
                stages["reader_setup"] += perf_counter() - start
            start = perf_counter()
            host = _read(archive, shard, readers, flags_column)
            stages["input_read"] += perf_counter() - start

            start = perf_counter()
            batch = host.to(device)
            _synchronize(device)
            stages["host_to_device"] += perf_counter() - start

            start = perf_counter()
            projected = plan.project(
                batch.values,
                ivar=batch.ivar,
                mask=batch.mask,
                dq=batch.dq,
                coverage="partial",
            )
            _synchronize(device)
            stages["projection"] += perf_counter() - start

            start = perf_counter()
            output = {
                "ROW": torch.arange(
                    shard.row_offset + shard.start, shard.row_offset + shard.stop
                ),
                "SOURCE_ID": host.source_ids,
                "FLUX": projected.values.cpu(),
                "IVAR": projected.ivar.cpu(),
                "COVERAGE": projected.coverage.cpu(),
                "VALID": projected.mask.cpu().to(torch.uint8),
                "DQ": projected.dq.cpu(),
            }
            _synchronize(device)
            stages["device_to_host"] += perf_counter() - start
            del projected, batch

            start = perf_counter()
            file = _shard_path(root, index)
            _write_table(file, output, output_edges)
            output_bytes += file.stat().st_size
            stages["output_write"] += perf_counter() - start
            del output

            start = perf_counter()
            _validate(host, _output(root, index))
            stages["closed_form_check"] += perf_counter() - start
            rows += len(host.values)
            max_rows = max(max_rows, len(host.values))
            del host
    return {
        "stage_seconds": stages,
        "rows": rows,
        "max_shard_rows": max_rows,
        "written_fits_bytes": output_bytes,
    }


def _resume_from(root: Path, archive: Archive) -> int:
    # A benchmark checkpoint is the highest contiguous atomically written
    # shard. The stored final row detects gaps or stale checkpoint numbering.
    count = 0
    while count < len(archive.shards) and _shard_path(root, count).is_file():
        count += 1
    if count == 0:
        raise RuntimeError("restart experiment needs one completed shard")
    prior = archive.shards[count - 1]
    saved = _output(root, count - 1)
    if int(saved["ROW"][-1]) != prior.row_offset + prior.stop - 1:
        raise RuntimeError("checkpoint row does not match the input shard boundary")
    return count


def _compare_outputs(reference: Path, resumed: Path, archive: Archive) -> dict:
    digest = hashlib.sha256()
    last = 0
    for index, shard in enumerate(archive.shards):
        expected_ordinals = torch.arange(last, last + shard.stop - shard.start)
        original = _output(reference, index)
        restart = _output(resumed, index)
        torch.testing.assert_close(
            restart["ROW"], expected_ordinals, atol=0, rtol=0, check_dtype=False
        )
        for name in OUTPUT_COLUMNS:
            torch.testing.assert_close(restart[name], original[name], atol=0, rtol=0)
        for root in (reference, resumed):
            path = str(_shard_path(root, index))
            edges = torchfits.read(path, "WAVE_EDGES", use_cache=False)
            torch.testing.assert_close(
                edges, _target_edges(archive.edges), atol=0, rtol=0
            )
        digest.update(restart["SOURCE_ID"].numpy().astype("<i8", copy=False).tobytes())
        last += len(expected_ordinals)
    return {
        "matched_rows": last,
        "matched_shards": len(archive.shards),
        "source_id_sha256": digest.hexdigest(),
    }


@torch.inference_mode()
def _benchmark(args: argparse.Namespace, root: Path) -> dict:
    torch.set_num_threads(args.threads)
    torchfits.clear_file_cache()
    start = perf_counter()
    if args.desi_coadd:
        archive = _desi_archive(args.desi_coadd, args.arm, args.rows, args.batch_rows)
        source = {
            "kind": "DESI DR1 coadd",
            "path": str(args.desi_coadd.resolve()),
            "arm": args.arm,
        }
    else:
        rows, channels = PRESETS[args.workload]
        archive = _create_fixture(
            root,
            args.rows or rows,
            args.channels or channels,
            args.batch_rows,
            args.workload == "cube",
        )
        source = {
            "kind": "generated FITS",
            "workload": args.workload,
            "cube": archive.cube,
        }
    setup_seconds = perf_counter() - start
    if len(archive.shards) < 2:
        raise ValueError(
            "restart equivalence needs at least two shards; reduce --batch-rows"
        )
    reference, resumed = root / "uninterrupted", root / "resumed"
    reference.mkdir()
    resumed.mkdir()
    peak_before = _rss_peak()
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(args.device)
    start = perf_counter()
    uninterrupted = _process(archive, reference, args.device, 0, len(archive.shards))
    uninterrupted["wall_seconds"] = perf_counter() - start
    cut = len(archive.shards) // 2
    first = _process(archive, resumed, args.device, 0, cut)
    next_shard = _resume_from(resumed, archive)
    if next_shard != cut:
        raise RuntimeError("checkpoint did not identify the expected completed prefix")
    rest = _process(archive, resumed, args.device, next_shard, len(archive.shards))
    peak = _rss_peak()
    cuda_peak = (
        torch.cuda.max_memory_allocated(args.device)
        if args.device.startswith("cuda")
        else None
    )
    start = perf_counter()
    equivalence = _compare_outputs(reference, resumed, archive)
    equivalence["comparison_seconds"] = perf_counter() - start
    channels = archive.edges.numel() - 1
    stages = uninterrupted["stage_seconds"]
    timed = uninterrupted["wall_seconds"] - stages["closed_form_check"]
    if args.desi_coadd:
        source["sha256"] = sha256(args.desi_coadd)
    return {
        "source": source,
        "directory": str(root.resolve()),
        "input_channels": channels,
        "output_channels": (channels + 1) // 2,
        "threads": args.threads,
        "device": args.device,
        "torch": str(torch.__version__),
        "torchfits": version("torchfits"),
        "gpu": torch.cuda.get_device_name(args.device)
        if cuda_peak is not None
        else None,
        "subject": identify_subject(),
        "fixture_or_metadata_setup_seconds": setup_seconds,
        "uninterrupted": uninterrupted,
        "input_samples_per_second_excluding_checks": uninterrupted["rows"]
        * channels
        / timed,
        "spectra_per_second_excluding_checks": uninterrupted["rows"] / timed,
        "process_hwm_rss_bytes": peak,
        "rss_hwm_growth_since_fixture_or_metadata_setup_bytes": peak - peak_before,
        "peak_allocated_cuda_bytes": cuda_peak,
        "restart": {
            "first": first,
            "resumed": rest,
            "checkpoint_shards": next_shard,
            **equivalence,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:<index>")
    parser.add_argument(
        "--work-dir", type=Path, required=True, help="Parent for a new run directory"
    )
    parser.add_argument("--workload", choices=PRESETS, default="low")
    parser.add_argument(
        "--rows", type=int, help="Limit DESI rows or override generated size"
    )
    parser.add_argument(
        "--channels", type=int, help="Override generated spectra channel count"
    )
    parser.add_argument("--batch-rows", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--desi-coadd", type=Path)
    parser.add_argument("--arm", choices=("B", "R", "Z"), default="B")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    dimensions = (args.rows, args.channels, args.batch_rows, args.threads)
    if any(value is not None and value < 1 for value in dimensions):
        parser.error("rows, channels, batch rows, and threads must be positive")
    if args.channels is not None and args.channels < 3:
        parser.error("generated fixtures require at least three channels")
    if args.desi_coadd and (args.channels is not None or not args.desi_coadd.is_file()):
        parser.error(
            "DESI mode requires a local FITS file and uses its archive channels"
        )
    device = torch.device(args.device)
    if (
        device.type not in {"cpu", "cuda"}
        or device.type == "cuda"
        and not torch.cuda.is_available()
    ):
        parser.error("choose CPU or an available CUDA device")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    root = Path(mkdtemp(prefix="spectroscopy-io-", dir=args.work_dir))
    result = json.dumps(_benchmark(args, root), indent=2, allow_nan=False) + "\n"
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(result, encoding="utf-8")
    print(result, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
