"""Score paired PSF products and report missing comparisons in the campaign inventory."""

from __future__ import annotations

import argparse
import json
import math
import re
import tomllib
from pathlib import Path

import numpy as np

from torchsky_harness.subject import sha256


INVENTORY = Path("campaigns/continuous_sky/psf_comparisons.toml")
BOUNDED_CASE = ("epsf_gaussian_contract", "photutils")
ROLES = ("science_peer", "component_reference", "transfer_method")
TRUTH_COMPONENTS = {"stellar_psf", "galaxy_profiles", "structured_background"}
SCIENCE_TRACKS = {
    "weak_lensing": ("known_shear",),
    "extragalactic": ("forced_galaxy_measurements", "single_band_galaxy_measurements"),
    "surface_brightness_fluctuations": ("masked_fluctuation_flux",),
    "crowded_field": ("forced_blends", "zero_isolation"),
    "adaptive_optics": ("withheld_ao_stars", "extreme_ao_stars"),
    "direct_imaging": ("blind_companion_search",),
    "trails": ("injected_trails", "ephemeris_trails"),
    "low_photon_video": ("simulated_bursts", "observed_bursts_with_injections"),
}
# Secondary diagnostics are produced by a shared downstream evaluator, in
# fixed bins/coordinates. The reference carries independent truth (or a
# preregistered null target) for each channel of these diagnostic tracks.
DIAGNOSTICS = {
    "surface_brightness_fluctuations": (
        "fluctuation_diagnostics",
        ("fluctuation_flux_bias", "interval_coverage", "masked_power_spectrum"),
    ),
    "extragalactic": (
        "reserved_galaxy_diagnostics",
        (
            "colour_bias_mag",
            "centroid_residual_mas",
            "flux_interval_coverage",
            "masked_pixel_flux_bias",
        ),
    ),
    "weak_lensing": (
        "reserved_star_shapes",
        (
            "size_residual",
            "ellipticity_residual",
            "fourth_moment_residual",
            "rho_statistics",
        ),
    ),
    "crowded_field": (
        "blind_source_search",
        (
            "completeness",
            "false_sources_per_field",
            "centroid_bias_pix",
            "flux_fractional_bias",
            "interval_coverage",
            "encircled_energy",
        ),
    ),
    "adaptive_optics": (
        "telemetry_tiers",
        (
            "strehl",
            "encircled_energy",
            "psf_ellipticity",
            "extracted_flux",
            "interval_coverage",
        ),
    ),
    "direct_imaging": (
        "companion_characterization",
        (
            "off_axis_throughput",
            "flux_ratio",
            "spectrum",
            "centroid_bias_pix",
            "completeness_at_false_positive_budget",
        ),
    ),
    "trails": (
        "tracking_limits",
        (
            "along_track_bias_pix",
            "cross_track_bias_pix",
            "aperture_flux_fraction",
            "completeness_at_false_positive_budget",
        ),
    ),
    "low_photon_video": (
        "resolution_and_cadence",
        (
            "flux_fractional_bias",
            "centroid_bias_pix",
            "spatial_transfer",
            "temporal_transfer",
            "interval_coverage",
        ),
    ),
}


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def read_json(path):
    result = json.loads(path.read_text(), object_pairs_hook=unique_keys)
    if not isinstance(result, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return result


def load_inventory(path):
    with path.open("rb") as stream:
        rows = tomllib.load(stream)["comparison"]
    inventory = {}
    for row in rows:
        case, tool, role = row["case"], row["tool"], row["role"]
        key = case, tool
        if key in inventory or role not in ROLES or tool == "torchsky":
            raise ValueError(f"invalid or duplicate comparison {key}, {role}")
        for field in ("case", "tool", "observable", "reference"):
            if not isinstance(row[field], str) or not row[field].strip():
                raise ValueError(f"missing {field} for {key}")
        if not isinstance(row.get("optional", False), bool):
            raise ValueError(f"optional must be a boolean for {key}")
        if role == "science_peer" and case not in SCIENCE_TRACKS:
            raise ValueError(f"unknown science case {case}")
        if role == "science_peer" and "tracks" in row:
            tracks = row["tracks"]
            supported = (*SCIENCE_TRACKS[case], DIAGNOSTICS[case][0])
            if (
                not isinstance(tracks, list)
                or not tracks
                or not all(
                    isinstance(track, str) and track in supported for track in tracks
                )
                or len(set(tracks)) != len(tracks)
            ):
                raise ValueError(f"invalid science tracks for {key}")
        elif role != "science_peer":
            channels = row["channels"]
            if (
                not isinstance(channels, list)
                or not channels
                or not all(isinstance(c, str) and c.strip() for c in channels)
                or len(set(channels)) != len(channels)
            ):
                raise ValueError(f"invalid numeric channels for {key}")
            tracks = row.get("tracks", ["common_grid"])
            if (
                not isinstance(tracks, list)
                or not tracks
                or not all(isinstance(t, str) and t.strip() for t in tracks)
                or len(set(tracks)) != len(tracks)
            ):
                raise ValueError(f"invalid response tracks for {key}")
        inventory[key] = row
    science_cases = {
        case for (case, _), row in inventory.items() if row["role"] == "science_peer"
    }
    if science_cases != SCIENCE_TRACKS.keys():
        raise ValueError(
            f"missing science cases: {sorted(SCIENCE_TRACKS.keys() - science_cases)}"
        )
    return inventory


def checked_digest(value, label):
    if not isinstance(value, str) or re.fullmatch("[0-9a-f]{64}", value) is None:
        raise ValueError(f"invalid SHA-256 for {label}")
    return value


def load_channel(root, record, contract):
    if record["unit"] != contract["unit"] or not contract["unit"]:
        raise ValueError("channel units differ or are absent")
    grid = checked_digest(contract["grid_sha256"], "coordinate grid")
    if record["grid_sha256"] != grid:
        raise ValueError("channel grids differ")
    path = root / record["path"]
    if sha256(path) != checked_digest(record["sha256"], path):
        raise ValueError(f"content hash mismatch: {path}")
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if not isinstance(array, np.ndarray) or array.dtype.kind not in "fiu":
        raise ValueError(f"expected a real numeric .npy file: {path}")
    if not array.size or list(array.shape) != contract["shape"]:
        raise ValueError(f"shape disagrees with frozen grid: {path}")
    return array


def residual_metrics(subject, peer):
    """Compare every frozen sample, with bounded temporary storage."""
    blocks = np.nditer(
        [subject, peer],
        flags=["external_loop", "buffered"],
        op_dtypes=[np.float64] * 2,
        casting="same_kind",
        buffersize=65536,
    )
    squared_error, max_error, bias_sum = 0.0, 0.0, 0.0
    for left, right in blocks:
        error = left - right
        if not np.isfinite(error).all():
            raise ValueError("nonfinite paired channel values")
        squared_error += float(np.sum(np.square(error)))
        bias_sum += float(np.sum(error))
        max_error = max(max_error, float(np.max(np.abs(error))))
    metrics = {
        "rmse": math.sqrt(squared_error / subject.size),
        "bias": bias_sum / subject.size,
        "max_absolute_difference": max_error,
    }
    if not all(math.isfinite(value) for value in metrics.values()):
        raise ValueError("nonfinite channel metrics")
    return metrics


def _posterior_metrics(samples, truth, *, intervals):
    """Score the common predictive targets and, for ensembles, empirical CRPS."""
    n, columns = samples.shape
    # Integrate the quantile loss on each 1/draws interval. The empirical
    # quantile is constant there, so midpoint integration is exact. Sort
    # within each pixel only, with no pairing of random draws across tools.
    q = (np.arange(columns) + 0.5) / columns
    totals = np.zeros(6)
    chunk = max(1, 65536 // columns)
    for start in range(0, n, chunk):
        values = np.asarray(samples[start : start + chunk], dtype=float)
        target = np.asarray(truth[start : start + chunk], dtype=float)
        if not np.isfinite(values).all() or not np.isfinite(target).all():
            raise ValueError("nonfinite posterior samples or truth")
        if intervals:
            estimate, lower, upper = values.T
            if np.any(lower > upper):
                raise ValueError("reversed forecast interval")
            mean_error = estimate - target
            crps_sum = 0.0
        else:
            values = np.sort(values, axis=1)
            error = values - target[:, None]
            mean_error = error.mean(axis=1)
            crps_sum = 2 * np.maximum((1 - q) * error, -q * error).mean(axis=1).sum()
            lower, upper = np.quantile(values, [0.05, 0.95], axis=1)
        width = upper - lower
        # Central interval score at alpha=0.1, with penalty 2/alpha per miss.
        miss = np.maximum(0, lower - target) + np.maximum(0, target - upper)
        totals += (
            mean_error.sum(),
            np.square(mean_error).sum(),
            crps_sum,
            ((lower <= target) & (target <= upper)).sum(),
            width.sum(),
            (width + 20 * miss).sum(),
        )
    if not np.isfinite(totals).all():
        raise ValueError("nonfinite posterior metrics")
    bias, mse, score, coverage, width, interval_score = (totals / n).tolist()
    return dict(
        pixel_count=n,
        mean_bias=bias,
        mean_rmse=math.sqrt(mse),
        crps=None if intervals else score,
        crps_unavailable="only mean and interval supplied" if intervals else None,
        coverage_90=coverage,
        mean_width_90=width,
        interval_score_90=interval_score,
    )


def _score_posterior(contract, reference, products):
    """Freeze the forecast representation and the signal/mask bins before fitting."""
    draws = contract["draw_count"]
    if type(draws) is not int or draws < 2 or contract["unit"] != "electron":
        raise ValueError("expected multiple posterior draws in electrons")
    truth = load_channel(reference.parent, contract["truth"], contract)
    bins = contract["strata"]
    if truth.ndim != 1 or not isinstance(bins, list):
        raise ValueError("expected a pixel vector and ordered posterior strata")
    strata = {}
    start = 0
    for item in bins:
        name, size = item["label"], item["pixel_count"]
        if (
            not isinstance(name, str)
            or not name.strip()
            or name in strata
            or type(size) is not int
            or size < 1
        ):
            raise ValueError("invalid posterior stratum")
        strata[name] = slice(start, start + size)
        start += size
    if start != truth.size:
        raise ValueError("posterior strata must partition the reference pixels")
    subject_format = contract.get("torchsky_format", "draws")
    if subject_format not in ("draws", "mean_interval_90"):
        raise ValueError("unknown Torchsky forecast format")
    result = {"unit": contract["unit"], "sample_count": truth.size, "draw_count": draws}
    for label, (path, channel) in zip(
        ("torchsky_vs_reference", "peer_vs_reference"), products, strict=True
    ):
        expected = subject_format if label == "torchsky_vs_reference" else "draws"
        if channel.get("format", "draws") != expected:
            raise ValueError("forecast format differs from frozen contract")
        intervals = expected == "mean_interval_90"
        layout = {**contract, "shape": [truth.size, 3 if intervals else draws]}
        samples = load_channel(path.parent, channel, layout)
        result[label] = _posterior_metrics(samples, truth, intervals=intervals)
        result[label]["format"] = expected
        result[label]["strata"] = {
            name: _posterior_metrics(samples[rows], truth[rows], intervals=intervals)
            for name, rows in strata.items()
        }
    return result


def score_channels(row, reference, subject_path, peer_path, diagnostic=False):
    protocol = read_json(reference)
    outputs = [read_json(subject_path), read_json(peer_path)]
    names = row["channels"]
    if protocol["case"] != row["case"]:
        raise ValueError("component reference case differs from inventory")
    if not set(names) <= protocol["channels"].keys():
        raise ValueError("reference is missing a required channel")
    for tool, output in zip(("torchsky", row["tool"]), outputs, strict=True):
        if output["tool"] != tool or output["case"] != row["case"]:
            raise ValueError(f"wrong tool or case for {tool}")
        if (
            row["case"] in TRUTH_COMPONENTS | {"psf_posterior"}
            and output["track"] != protocol["track"]
        ):
            raise ValueError("product target differs from the reference track")
        for field in ("version", "source"):
            if not isinstance(output[field], str) or not output[field].strip():
                raise ValueError(f"missing {field} for {tool}")
        for field in ("input_sha256", "split_sha256", "protocol_sha256"):
            if output[field] != checked_digest(protocol[field], field):
                raise ValueError(f"{tool} does not match reference {field}")
    channels = {}
    for name in names:
        contract = protocol["channels"][name]
        if row["case"] == "psf_posterior":
            channels[name] = _score_posterior(
                contract,
                reference,
                (
                    (subject_path, outputs[0]["channels"][name]),
                    (peer_path, outputs[1]["channels"][name]),
                ),
            )
            continue
        left = load_channel(subject_path.parent, outputs[0]["channels"][name], contract)
        right = load_channel(peer_path.parent, outputs[1]["channels"][name], contract)
        channels[name] = {
            "unit": contract["unit"],
            "sample_count": left.size,
            **residual_metrics(left, right),
        }
        if diagnostic or row["case"] in TRUTH_COMPONENTS or "truth" in contract:
            truth = load_channel(reference.parent, contract["truth"], contract)
            channels[name]["torchsky_vs_reference"] = residual_metrics(left, truth)
            channels[name]["peer_vs_reference"] = residual_metrics(right, truth)
    return {
        "case": row["case"],
        "channels": channels,
        "tools": [
            {k: out[k] for k in ("tool", "version", "source")} for out in outputs
        ],
    }


def required_tracks(row):
    if (row["case"], row["tool"]) == BOUNDED_CASE:
        return ("dithered_binary",)
    if row["role"] == "science_peer":
        if "tracks" in row:
            return tuple(row["tracks"])
        return (*SCIENCE_TRACKS[row["case"]], DIAGNOSTICS[row["case"]][0])
    return tuple(row.get("tracks", ["common_grid"]))


def score_campaign(
    inventory_path, runs_path=None, case=None, tool=None, role=None, track=None
):
    inventory = load_inventory(inventory_path)
    selected = {
        key: row
        for key, row in inventory.items()
        if (case is None or key[0] == case)
        and (tool is None or key[1] == tool)
        and (role is None or row["role"] == role)
        and (track is None or track in required_tracks(row))
    }
    if not selected:
        raise ValueError("no inventory rows match selection")
    records = {}
    if runs_path is None:
        with inventory_path.open("rb") as stream:
            indexes = [
                inventory_path.parent / name
                for name in tomllib.load(stream).get("measured_runs", [])
            ]
    else:
        indexes = [runs_path]
    for index_path in indexes:
        batches = read_json(index_path)["batches"]
        if not isinstance(batches, list):
            raise ValueError("batches must be a list")
        for batch in batches:
            group = batch["case"], batch["track"]
            comparators = batch["comparators"]
            if not isinstance(comparators, dict) or not comparators:
                raise ValueError(f"expected named comparator products in {group}")
            for peer, product in comparators.items():
                key = batch["case"], peer
                if (
                    key == BOUNDED_CASE
                    or key not in inventory
                    or batch["track"] not in required_tracks(inventory[key])
                ):
                    raise ValueError(
                        f"unregistered comparison {key} on track {batch['track']}"
                    )
                if key in selected:
                    record_key = (*key, batch["track"])
                    if record_key in records:
                        raise ValueError(f"duplicate comparison {record_key}")
                    records[record_key] = tuple(
                        index_path.parent / p
                        for p in (batch["reference"], batch["subject"], product)
                    )
    results = []
    selected_track = track
    for (family, peer), row in selected.items():
        tracks = (
            (selected_track,) if selected_track is not None else required_tracks(row)
        )
        for track in tracks:
            entry = {
                "case": family,
                "tool": peer,
                "role": row["role"],
                "track": track,
                "observable": row["observable"],
                "status": "missing",
            }
            if row.get("optional", False):
                entry["optional"] = True
            paths = records.get((family, peer, track))
            if (family, peer) == BOUNDED_CASE:
                from .bench_photutils_epsf import load_measured_scorecard

                path = inventory_path.parent / row["scorecard"]
                if path.is_file():
                    try:
                        summary = load_measured_scorecard(path)
                        entry.update(
                            status="scored",
                            result=summary,
                            files={
                                "scorecard": {"path": str(path), "sha256": sha256(path)}
                            },
                        )
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        entry.update(status="invalid", reason=str(exc))
            elif paths is not None:
                reference, subject, comparator = paths
                try:
                    reference_header = read_json(reference)
                    if reference_header["track"] != track:
                        raise ValueError("wrong reference track")
                    if (
                        family == "crowded_field"
                        and track == "blind_source_search"
                        and "rows" in reference_header
                    ):
                        from .score_psf_blind_catalog import score_catalogs

                        metrics = score_catalogs(reference, subject, comparator, peer)
                    elif (
                        row["role"] == "science_peer"
                        and track == DIAGNOSTICS[family][0]
                    ):
                        metrics = score_channels(
                            {**row, "channels": DIAGNOSTICS[family][1]},
                            reference,
                            subject,
                            comparator,
                            diagnostic=True,
                        )
                    elif row["role"] == "science_peer":
                        from .score_psf_science import score_files

                        metrics = score_files(reference, subject, comparator, peer)
                        if family == "low_photon_video":
                            faint = metrics["subelectron_per_frame"].get("metrics", {})
                            for required in (
                                "completeness",
                                "amplitude_fractional_bias",
                            ):
                                if faint.get(required, {}).get("difference") is None:
                                    raise ValueError(
                                        "video benchmark requires subelectron-per-frame "
                                        "detections and injected variability to be evaluated"
                                    )
                    else:
                        metrics = score_channels(row, reference, subject, comparator)
                    if metrics["case"] != family:
                        raise ValueError("scored case differs from inventory")
                    entry.update(
                        status="scored",
                        result=metrics,
                        files={
                            label: {"path": str(path), "sha256": sha256(path)}
                            for label, path in zip(
                                ("reference", "subject", "comparator"),
                                paths,
                                strict=True,
                            )
                        },
                    )
                except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
                    entry.update(status="invalid", reason=str(exc))
            if entry["status"] == "missing":
                entry["reason"] = (
                    "no paired products for this comparator and test track"
                )
            results.append(entry)
    counts = {
        status: sum(r["status"] == status for r in results)
        for status in ("scored", "missing", "invalid")
    }
    return {
        "inventory_sha256": sha256(inventory_path),
        "counts": counts,
        "all_selected_scored": counts["scored"] == len(results),
        "all_required_scored": all(
            row["status"] == "scored" or row.get("optional", False) for row in results
        ),
        "comparisons": results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=INVENTORY)
    parser.add_argument(
        "--runs", type=Path, help="JSON batches of frozen subject and peer products"
    )
    parser.add_argument("--case")
    parser.add_argument("--tool")
    parser.add_argument("--track", help="restrict coverage to a named test track")
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)
    try:
        report = score_campaign(
            args.inventory, args.runs, args.case, args.tool, args.role, args.track
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    else:
        for row in report["comparisons"]:
            print(
                row["status"],
                row["case"],
                row["track"],
                row["tool"],
                row.get("reason", ""),
            )
    print("PSF comparison coverage", report["counts"])
    return (
        0 if report["all_required_scored"] and report["counts"]["invalid"] == 0 else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
