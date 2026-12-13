"""Check frozen LMC PSF corrections on matched forced M92 injections."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from benchmarks.bench_psf_m92_injected import (
    _forced_groups,
    _forced_sources,
    read_positions,
)
from benchmarks.bench_psf_m92_wings import (
    LibraryResponse,
    _load_table,
    _response_tables,
)
from benchmarks.bench_psf_native_transfer import (
    LMC_FIT_COUNTS,
    MAX_RELATIVE_CHANGE,
    MODE_COUNT,
    _design,
    fit_flux,
)
from benchmarks.score_psf_m92_injections import _forced_rows, _summary
from torchsky_harness.subject import identify_subject, sha256

IMAGE_ROLES = ("control", "injected")


def _weights(transfer, library_sha256):
    if (
        transfer["library_sha256"] != library_sha256
        or transfer["modes"] != MODE_COUNT
        or transfer["max_relative_change"] != MAX_RELATIVE_CHANGE
    ):
        raise ValueError("transfer result does not match the library correction model")
    weights = {"library": np.empty(0)}
    for count in LMC_FIT_COUNTS:
        for family, width in (("shared", MODE_COUNT), ("spatial", MODE_COUNT * 3)):
            name = f"{family}_{count}_exposures"
            coeff = np.asarray(transfer["results"][name]["weights"], dtype=float)
            if (
                coeff.shape != (width,)
                or not np.isfinite(coeff).all()
                or np.abs(coeff).sum() > MAX_RELATIVE_CHANGE + 8 * np.finfo(float).eps
            ):
                raise ValueError(f"invalid frozen correction weights for {name}")
            weights[name] = coeff
    return weights


def _archived_fit_inputs(recovery_path, targets, nuisance):
    expected = {"targets_sha256": sha256(targets), "nuisance_sha256": sha256(nuisance)}
    archived = {}
    for mode in IMAGE_ROLES:
        path = recovery_path.parent / "torchsky" / mode / "forced.json"
        report = json.loads(path.read_bytes())
        if any(report[key] != value for key, value in expected.items()):
            raise ValueError(
                "target and nuisance CSVs must be the original archived forcing inputs"
            )
        archived[mode] = (sha256(path), report)
    return archived


def _fit(ingestion, geometry, response, targets, nuisance, weights):
    output = {
        name: {"sources": [], "failed_patches": [], "fit_chi2_by_patch": {}}
        for name in weights
    }
    for index, ids, native, exposures, xy in _forced_groups(
        ingestion, geometry, response, targets, nuisance
    ):
        locations = torch.from_numpy(xy)
        designs = [
            _design(row.stamp, row.reference_to_detector, locations, response)
            for row in exposures
        ]
        for name, coeff in weights.items():
            method = output[name]
            try:
                flux, chi2 = fit_flux(designs, coeff)
            except (ValueError, RuntimeError) as error:
                method["failed_patches"].append(
                    {"patch_index": index, "targets": ids, "reason": str(error)}
                )
                continue
            method["sources"].extend(_forced_sources(ids, native, flux))
            method["fit_chi2_by_patch"][str(index)] = chi2
    return output


def _score(truth, archived, fits):
    rows = [
        {
            **row,
            "x_px": row["native_xy_zero_based_by_dither"][0][0],
            "y_px": row["native_xy_zero_based_by_dither"][0][1],
        }
        for row in truth["sources"]
    ]
    truth_ids = {row["source_id"] for row in rows}
    peer = archived["forced"]["dolphot"]["sources"]
    if {row["source_id"] for row in peer} != truth_ids or len(peer) != len(rows):
        raise ValueError(
            "archived DOLPHOT rows must identify the same injection targets"
        )
    common = {row["source_id"] for row in peer if row["paired_flux_ujy"] is not None}

    def summarize(method):
        return {
            "summary": _summary(method, forced=True),
            "common_measured_summary": _summary(
                [row for row in method if row["source_id"] in common], forced=True
            ),
            "sources": method,
        }

    output = {"dolphot": summarize(peer)}
    for name, control in fits["control"].items():
        injected = fits["injected"][name]
        measurements = _forced_rows(
            rows, control["sources"], injected["sources"], aperture=True
        )
        output[name] = {
            **summarize(measurements),
            "failed_patches": {
                "control": control["failed_patches"],
                "injected": injected["failed_patches"],
            },
            "fit_chi2_by_patch": {
                "control": control["fit_chi2_by_patch"],
                "injected": injected["fit_chi2_by_patch"],
            },
        }
    return sorted(common), output


def _replay_check(fitted, archived):
    current = {row["source_id"]: row["flux_ujy"] for row in fitted["sources"]}
    before = {row["source_id"]: row["flux_ujy"] for row in archived["sources"]}
    shared = current.keys() & before.keys()
    return {
        "archived_sources": len(before),
        "refitted_sources": len(current),
        "matched_sources": len(shared),
        "max_absolute_flux_difference_ujy": max(
            (abs(current[key] - before[key]) for key in shared), default=None
        ),
    }


def measure(
    control,
    injected,
    geometry,
    library,
    targets,
    nuisance,
    transfer_result,
    truth,
    recovery,
):
    library_hash = sha256(library)
    weights = _weights(json.loads(transfer_result.read_bytes()), library_hash)
    archived = _archived_fit_inputs(recovery, targets, nuisance)
    response = LibraryResponse(_response_tables(_load_table(library))[0])
    fits = {
        name: _fit(path, geometry, response, targets, nuisance, weights)
        for name, path in zip(IMAGE_ROLES, (control, injected), strict=True)
    }

    # Open scoring truth and the peer result only after all forced fits finish.
    recovery_report = json.loads(recovery.read_bytes())
    truth_report = json.loads(truth.read_bytes())
    truth_hash, geometry_hash = sha256(truth), sha256(geometry)
    if (
        truth_hash != recovery_report["truth_sha256"]
        or geometry_hash != recovery_report["geometry_sha256"]
        or geometry_hash != truth_report["geometry_sha256"]
    ):
        raise ValueError(
            "scoring truth and geometry must match the archived recovery run"
        )
    if any(
        recovery_report["input_sha256"]["torchsky"][f"{name}/forced.json"] != checksum
        for name, (checksum, _) in archived.items()
    ):
        raise ValueError(
            "archived torchsky forcing results do not match the recovery scorecard"
        )
    if set(read_positions(targets)[0]) != {
        row["source_id"] for row in truth_report["sources"]
    }:
        raise ValueError("scoring truth does not identify all forced targets")
    common, results = _score(truth_report, recovery_report, fits)
    return {
        "scope": "Paired forced M92 flux recovery with frozen LMC PSF corrections, matched fixed source and nuisance positions, and native masks",
        "flux_convention": "Library and learned fits use the aperture-10 injection truth averaged over the first two dithers. Archived DOLPHOT fluxes use total-flux truth.",
        "subject": identify_subject(),
        "input_sha256": {
            name: sha256(path)
            for name, path in {
                "control_ingestion": control,
                "injected_ingestion": injected,
                "geometry": geometry,
                "library": library,
                "targets": targets,
                "nuisance": nuisance,
                "transfer_result": transfer_result,
                "truth": truth,
                "archived_recovery": recovery,
            }.items()
        },
        "weights": {name: coeff.tolist() for name, coeff in weights.items()},
        "dolphot_paired_source_ids": common,
        "library_replay": {
            name: _replay_check(fits[name]["library"], archived[name][1])
            for name in IMAGE_ROLES
        },
        "forced": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    names = (
        "control",
        "injected",
        "geometry",
        "library",
        "targets",
        "nuisance",
        "transfer-result",
        "truth",
        "recovery",
        "out",
    )
    for name in names:
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = measure(
        args.control,
        args.injected,
        args.geometry,
        args.library,
        args.targets,
        args.nuisance,
        args.transfer_result,
        args.truth,
        args.recovery,
    )
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
