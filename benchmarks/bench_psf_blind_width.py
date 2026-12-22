"""Transfer a shared width correction from unlabelled training patches to new blends."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch
from torchsky.catalogs import fit_crowded_field
from torchsky.map.operators.stellar_photometry import fit_shared_response
from torchsky_harness.subject import identify_subject, sha256

from benchmarks import bench_psf_seed_budget as search
from benchmarks import bench_psf_variable_blends as sim

CALIBRATION_SEED = 671902


def scaled(epochs, factor):
    return tuple(
        replace(e, response=replace(e.response, sigma_xy=e.response.sigma_xy * factor))
        for e in epochs
    )


def detect(epochs):
    return fit_crowded_field(
        epochs,
        sim.SEARCH_XY,
        temporal_basis=sim.SEARCH_XY.new_tensor(sim.phase_design(sim.TRAIN_PHASE)),
        min_delta_chi2=sim.DISCOVERY_DELTA_CHI2,
        max_sources=sim.DISCOVERY_CAP,
        max_trial_seeds=1,
        max_refinement_steps=12,
        candidate_batch_size=64,
    ).positions_xy


def patch(epochs, xy, capacity, *, extent=False):
    """Profile three light-curve columns per detection and one sky per visit."""
    if not 0 < len(xy) <= capacity:
        raise ValueError("invalid count for response calibration")
    offsets = [
        e.stamp.pixel_xy.reshape(-1, 1, 2) - e.reference_to_detector(xy) for e in epochs
    ]

    def render(log_scale):
        psf = torch.stack(
            [
                e.response(d)
                for e, d in zip(scaled(epochs, log_scale.exp()), offsets, strict=True)
            ]
        )
        time = xy.new_tensor(sim.phase_design(sim.TRAIN_PHASE))
        basis = torch.cat((torch.ones_like(time[:, :1]), time), dim=-1)
        return (psf[..., None] * basis[:, None, None, :]).reshape(-1, 3 * len(xy))

    nominal, slope = torch.func.jvp(render, (xy.new_zeros(()),), (xy.new_ones(()),))
    y = torch.cat([e.stamp.data.flatten() for e in epochs])
    precision = torch.cat(
        [
            torch.where(e.stamp.valid_mask, e.stamp.variance.reciprocal(), 0).flatten()
            for e in epochs
        ]
    )
    if extent:
        # A constant unresolved second moment contributes a Laplacian of
        # the *current* PSF. Differentiate the pixel integrals with respect
        # to additive isotropic variance, apart from the flux-dependent
        # multiplicative width error. Profile a signed amplitude per source.
        def broaden(variance):
            return torch.cat(
                [
                    replace(
                        e.response,
                        sigma_xy=(e.response.sigma_xy.square() + variance).sqrt(),
                    )(d)
                    for e, d in zip(epochs, offsets, strict=True)
                ]
            )

        _, moment = torch.func.jvp(broaden, (xy.new_zeros(()),), (xy.new_ones(()),))
        nominal = torch.cat((nominal, moment), dim=1)
    # Each absent source column gets an independent unit equation 0 = c.
    # These rows carry no response, sky or real flux information. This gives
    # variable-count catalogues a rectangular, full-rank batched QR problem.
    columns = 4 if extent else 3
    missing = columns * (capacity - len(xy))
    extra = columns * (capacity - 1)
    light = torch.nn.functional.pad(
        torch.block_diag(nominal, torch.eye(missing, dtype=y.dtype)),
        (0, 0, 0, extra - missing),
    )
    jac = torch.nn.functional.pad(slope, (0, light.shape[1] - slope.shape[1], 0, extra))
    sky = torch.eye(len(epochs), dtype=y.dtype).repeat_interleave(
        torch.tensor([e.stamp.data.numel() for e in epochs]), dim=0
    )
    return (
        torch.cat((y, y.new_zeros(extra))),
        torch.cat((light, torch.nn.functional.pad(sky, (0, 0, 0, extra))), dim=1),
        jac[..., None],
        torch.cat((precision, y.new_ones(missing), y.new_zeros(extra - missing))),
    )


def calibrate(training, rounds=2, *, extent=False):
    """Rediscover sources between response fits. No truth or held phases."""
    if not training or rounds < 1:
        raise ValueError("need training scenes and at least one response update")
    factor = 1.0
    history = []
    for _ in range(rounds):
        fields = [scaled(exposures, factor) for exposures in training]
        detections = [detect(epochs) for epochs in fields]
        capacity = max(map(len, detections))
        if not capacity:
            raise ValueError("calibration found no stars")
        inputs = [
            patch(epochs, xy, capacity, extent=extent)
            for epochs, xy in zip(fields, detections, strict=True)
            if len(xy)
        ]
        y, design, mode, ivar = (
            torch.stack(items) for items in zip(*inputs, strict=True)
        )
        fit = fit_shared_response(y, design, mode, inverse_variance=ivar)
        factor *= float(fit.response[0].exp())
        history.append(
            {
                "counts": list(map(len, detections)),
                "log_increment": float(fit.response[0]),
                "correction": factor,
                "conditional_log_sigma": float(fit.response_covariance[0, 0].sqrt()),
                "linearized_chi2": fit.loss_history.tolist(),
            }
        )
    return history


def evaluate(reference, width, blended, *, extent=False):
    # Simulator truth enters only here to generate nominal observation models
    # and to score inferred catalogues. fit functions receive just training pixels,
    # noise, mapping and nominal instrument response.
    calibration = [
        scaled(
            sim.simulate(
                i,
                sim.SEPARATIONS_PX[i % len(sim.SEPARATIONS_PX)] if blended else None,
                seed=CALIBRATION_SEED,
            ).training,
            width,
        )
        for i in range(12)
    ]
    history = calibrate(calibration, extent=extent)
    applied = width * history[-1]["correction"]
    before = reference["cases"][f"steps_12_width_{width}"]
    rows = []
    for row in before:
        fitted = search.trial(row["index"], row["separation_px"], applied, 12)
        # Pair by the supplied instrument model. Keep the fitted model separately.
        fitted["applied_width_factor"] = fitted["width_factor"]
        fitted["width_factor"] = width
        rows.append(fitted)
    return {
        "history": history,
        "applied_width_factor": applied,
        "comparison": search.compare(before, rows),
        "by_separation": {
            str(sep): search.compare(
                *[
                    [r for r in group if r["separation_px"] == sep]
                    for group in (before, rows)
                ]
            )
            for sep in (None, *sim.SEPARATIONS_PX)
        },
        "rows": rows,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    ref = json.loads(args.reference.read_text())
    subject = identify_subject()
    if (
        ref["subject"]["package_content_sha256"] != subject["package_content_sha256"]
        or ref["code"] != sha256(Path(search.__file__))
        or ref["simulator"] != sha256(Path(sim.__file__))
        or ref["seed"] != search.SEED
        or ref["seed"] == CALIBRATION_SEED
    ):
        raise ValueError("reference or calibration split mismatch")
    out = {
        "subject": subject,
        "reference_sha256": sha256(args.reference),
        "script_sha256": sha256(Path(__file__)),
        "calibration_seed": CALIBRATION_SEED,
        "cases": {},
    }
    for design in ("blended_extent", "blended", "isolated"):
        for width in (1.08, 1.0):
            name = f"{design}_{width}"
            case = evaluate(
                ref, width, design != "isolated", extent=design == "blended_extent"
            )
            out["cases"][name] = case
            print(name, case["applied_width_factor"], case["comparison"], flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(out, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
