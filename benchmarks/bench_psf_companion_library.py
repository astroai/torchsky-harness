"""Compare two failure policies using installed Torchsky companion fits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torchsky.catalogs import (
    fit_crowded_companions,
    fit_crowded_field,
    profile_crowded_field,
)

from benchmarks import bench_psf_confirmation_recovery as recovery
from torchsky_harness.subject import identify_subject, sha256

previous = recovery.previous
merge = recovery.merge
CARD = Path(__file__).with_name("scorecards") / "20261214_psf_companion_library"
LOCK = "cad02050e09b29ef5771207de4337c932db7c9137f25ba1002a6d227535a3c93"
ARMS = ("strict", "guarded")


def compare(window, positions, *, primary_failed=False):
    """Map the shared model evidence to calibrated comparison policies."""
    empty = positions[:0]
    model = merge.Hypotheses(
        window.primary.positions_xy if window.primary is not None else empty,
        window.pair.positions_xy if window.pair is not None else empty,
        float(window.primary_delta_chi2),
        float(window.companion_delta_chi2),
    )
    failed = (
        primary_failed
        or window.primary_refinement_failed
        or bool(window.failed_candidates)
    )
    strict = merge.Hypotheses(empty, empty, 0, 0) if failed else model
    return {"strict": strict, "guarded": model}


def trial(scene, cfg, settings, bank):
    discovery = previous.trim(scene.exposures, (0, 1))
    confirmation = previous.trim(scene.exposures, (2,))
    candidates = fit_crowded_field(
        discovery,
        bank,
        min_delta_chi2=cfg["proposal_delta_chi2"],
        max_sources=cfg["max_sources"],
        max_refinement_steps=cfg["refinement_steps"],
        max_topology_steps=cfg["topology_steps"],
    )
    positions = candidates.positions_xy
    empty = positions[:0]
    blank = merge.Hypotheses(empty, empty, 0, 0)
    flags = {
        "failed_discovery_seeds": [],
        "failed_companion_indices": [],
        "nonpositive_companion_indices": [],
    }
    usable = []
    for index, position in enumerate(positions):
        try:
            fit = profile_crowded_field(discovery, position[None])
        except ValueError:
            flags["failed_discovery_seeds"].append(index)
            continue
        if fit.flux[0] > 0:
            usable.append((float(fit.chi2), index))
    if not usable:
        return dict.fromkeys(ARMS, blank), flags, candidates

    primary_index = min(usable)[1]
    opts = {
        "max_primary_shift": settings["maximum_primary_shift_px_per_axis"],
        "max_refinement_steps": settings["maximum_refinement_steps"],
    }
    discovery_primary = fit_crowded_companions(
        discovery, positions[primary_index], empty, **opts
    )
    flags["discovery_refinement_failed"] = discovery_primary.primary_refinement_failed
    if discovery_primary.primary is None:
        return dict.fromkeys(ARMS, blank), flags, candidates

    indices = [index for index in range(len(positions)) if index != primary_index]
    model = fit_crowded_companions(
        confirmation,
        discovery_primary.primary.positions_xy[0],
        positions[indices],
        **opts,
    )
    flags["confirmation_refinement_failed"] = model.primary_refinement_failed
    flags["failed_companion_indices"] = [
        indices[index] for index in model.failed_candidates
    ]
    flags["nonpositive_companion_indices"] = [
        indices[index] for index in model.nonpositive_candidates
    ]
    policies = compare(
        model,
        positions,
        primary_failed=discovery_primary.primary_refinement_failed
        or bool(flags["failed_discovery_seeds"]),
    )
    return policies, flags, candidates


def run(output):
    path = CARD / "protocol.json"
    if sha256(path) != LOCK:
        raise ValueError("changed library comparison protocol")
    settings = json.loads(path.read_text())
    if (
        sha256(recovery.CARD / "recovery_protocol.json")
        != settings["parent_recovery_protocol_sha256"]
    ):
        raise ValueError("changed parent recovery protocol")
    cfg = previous.protocol.config()["synthetic"]
    span = cfg["search_half_width_px"]
    axis = torch.linspace(
        -span, span, cfg["search_grid_side"], dtype=previous.GRID.dtype
    )
    bank = torch.cartesian_prod(axis, axis)
    draws = settings["draws_per_family"]

    calibration = {arm: {} for arm in ARMS}
    for family, kind in enumerate(cfg["nulls"]):
        print("calibrating", kind, flush=True)
        gains = {arm: [] for arm in ARMS}
        for index in range(draws):
            scene = previous.simulate(
                kind, index, settings["null_calibration_seed"] + 1000 * family
            )
            policies, _, _ = trial(scene, cfg, settings, bank)
            for arm, model in policies.items():
                gains[arm].append(model.largest_false_gain(scene.positions))
        for arm in ARMS:
            calibration[arm][kind] = gains[arm]
    thresholds = {
        arm: max(
            previous.upper_order_statistic(values, cfg["confirmation_alpha"])
            for values in families.values()
        )
        for arm, families in calibration.items()
    }

    results = {}
    for kind in [*cfg["nulls"], *cfg["separations_px"]]:
        print("testing", kind, thresholds, flush=True)
        attempts = {arm: [] for arm in ARMS}
        for index in range(draws):
            scene = previous.simulate(kind, index, settings["evaluation_seed"])
            policies, flags, search = trial(scene, cfg, settings, bank)
            for arm, model in policies.items():
                row, failures = recovery.predict(
                    scene,
                    model,
                    thresholds[arm],
                    search.stop_reason,
                    guarded=arm == "guarded",
                )
                row.update(
                    proposals=len(search.positions_xy),
                    diagnostics=flags,
                    prediction_failures=failures,
                    confirmation_gains=[model.anchor_gain, model.companion_gain],
                )
                attempts[arm].append(row)
        results[str(kind)] = {
            "scores": {
                arm: {
                    **previous.summarize(rows, (2 * span) ** 2),
                    "primary_matches": sum("0" in row["flux_errors"] for row in rows),
                }
                for arm, rows in attempts.items()
            },
            "attempts": attempts,
        }

    duplicate = []
    for index in range(settings["duplicate_control_draws"]):
        scene = previous.simulate("constant", index, settings["evaluation_seed"] + 5000)
        confirmation = previous.trim(scene.exposures, (2,))
        fits = fit_crowded_companions(
            confirmation,
            scene.positions[0],
            scene.positions,
            max_primary_shift=0,
        )
        policies = compare(fits, scene.positions)
        duplicate.append(
            {
                "failed_candidates": fits.failed_candidates,
                "positive_primary": fits.primary is not None,
                "accepted_primary": {
                    arm: bool(len(model.accept(thresholds[arm])))
                    for arm, model in policies.items()
                },
            }
        )
    output.write_text(
        json.dumps(
            {
                "protocol_sha256": LOCK,
                "code_sha256": sha256(Path(__file__)),
                "subject": identify_subject(),
                "thresholds": thresholds,
                "null_calibration": calibration,
                "results": results,
                "duplicate_control": duplicate,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
