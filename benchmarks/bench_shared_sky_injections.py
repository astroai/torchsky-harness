"""Paired, independently rendered science injections on native NIRCam development frames."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from astropy.wcs import WCS
from torch import nn
from torch.nn import functional as F
from torchsky.map.operators.epsf import SplinePixelResponse

from benchmarks import _shared_sky_injection_truth as truth
from benchmarks import bench_psf_47tuc_holdout as tuc
from benchmarks import bench_shared_sky_47tuc as pilot
from benchmarks import refine_shared_sky_native_operator as replay
from benchmarks.bench_shared_sky_representations import (
    AtomBank,
    Fit,
    fit_atoms,
    fit_neural,
    grid,
    refine,
    tensor,
)
from torchsky_harness.subject import identify_subject, sha256


class PixelBasis(nn.Module):
    """A nonnegative, bilinearly interpolated sky on a fixed coarse lattice."""

    def __init__(self, side, dtype):
        super().__init__()
        self.raw = nn.Parameter(torch.zeros((1, 1, side, side), dtype=dtype))

    def forward(self, xy):
        side = int(len(xy) ** 0.5)
        return F.interpolate(
            F.softplus(self.raw),
            size=(side, side),
            mode="bilinear",
            align_corners=False,
        ).reshape(-1)


def fit_pixels(xy, pixels, protocol):
    start = perf_counter()
    field = PixelBasis(protocol["pixel_basis_side"], xy.dtype)
    optimizer = torch.optim.Adam(field.parameters(), lr=0.25)
    for _ in range(protocol["pixel_basis_adam_steps"]):
        optimizer.zero_grad()
        loss = pixels.objective(field(xy)) / len(pixels.data)
        loss.backward()
        optimizer.step()
    refine(field, xy, pixels, protocol["pixel_basis_refine_steps"])
    with torch.no_grad():
        loss = float(pixels.objective(field(xy)))
    return Fit(field, loss, perf_counter() - start, {})


def candidate_operators(frames, primary, joint):
    staged = replay.restored_operators(frames, primary["calibration"])
    candidate = staged.copy()
    for i, op in enumerate(staged[1:], start=1):
        c = joint["visits"][str(i)]["candidate_parameters"]
        candidate[i] = replace(
            op,
            psf=SplinePixelResponse(
                tensor(c["psf_mass_yx"]), op.psf.oversampling, center_on_mass=True
            ),
            shift=np.array(c["shift_xy"]),
            linear=np.array(c["affine_delta"]),
            throughput=c["throughput"],
        )
    return {"staged": staged, "joint": candidate}


def injection_geometry(arms):
    """Fix one known map half way between the two archived calibrations."""
    return [
        replace(
            earlier,
            shift=(earlier.shift + later.shift) / 2,
            linear=(earlier.linear + later.linear) / 2,
            throughput=float(np.sqrt(earlier.throughput * later.throughput)),
        )
        for earlier, later in zip(arms["staged"], arms["joint"], strict=True)
    ]


def matched_patches(primary, settings):
    eligible = [i for i, p in enumerate(primary["patches"]) if p["status"] == "scored"]
    rng = np.random.default_rng(
        primary["protocol"]["seed"] + settings["patch_seed_offset"]
    )
    return sorted(
        rng.choice(eligible, settings["patches_per_field"], replace=False).tolist()
    )


def cases(center, sigma, protocol):
    c = np.asarray(center)
    flux = protocol["primary_flux_in_training_err"] * sigma
    sig = (protocol["compact_sigma_reference_pixels"],) * 2
    components = (
        truth.GaussianComponent(tuple(c + [-1.05, 1.0]), float(flux), sig),
        truth.GaussianComponent(
            tuple(c + [1.11, 1.45]), float(flux * protocol["companion_to_primary"]), sig
        ),
    )
    diffuse = (
        truth.GaussianComponent(
            tuple(c + [0.45, -1.95]),
            float(protocol["diffuse_flux_in_training_err"] * sigma),
            (2.5, 1.65),
            0.48,
        ),
    )
    wing = protocol["truth_nominal_wing_fraction"]
    stress = protocol["truth_stress_wing_fraction"]
    core = protocol["truth_core_sigma_detector_xy"]
    ordinary = truth.GaussianMixturePSF(
        [1 - wing, wing], [core, protocol["truth_wing_sigma_detector_xy"]]
    )
    broadened = truth.GaussianMixturePSF(
        [1 - stress, stress], [core, protocol["truth_stress_wing_sigma_detector_xy"]]
    )
    return {
        "pair": (components, ordinary),
        "pair_wings": (components, broadened),
        "diffuse": (diffuse, ordinary),
    }


def incident_density(components, xy, area):
    """Analytic intrinsic truth as integrated flux per numerical sky node."""
    result = np.zeros(len(xy))
    for c in components:
        a = c.angle_radians
        rotation = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        standardized = ((xy - c.center_xy) @ rotation) / np.array(c.sigma_xy)
        result += (
            c.flux
            * area
            / (2 * np.pi * np.prod(c.sigma_xy))
            * np.exp(-0.5 * np.square(standardized).sum(1))
        )
    return result


def diffuse_weight(xy, center):
    d = xy - center
    r2 = (d * d).sum(1)
    inner, outer = np.exp(-r2 / (2 * 3.0**2)), np.exp(-r2 / (2 * 6.0**2))
    w = inner - (inner.sum() / outer.sum()) * outer
    planes = np.column_stack((np.ones(len(xy)), d))
    q, _ = np.linalg.qr(planes, mode="reduced")
    return w - q @ (q.T @ w)


def pair_apertures(xy, centers):
    d2 = np.square(xy[:, None, :] - centers[None]).sum(2)
    side = d2.argmin(1)
    return np.exp(-d2 / (2 * 1.30**2)) * (side[:, None] == np.arange(2))


def window_observables(weight, flux, xy):
    irradiance = weight * flux[:, None]
    total = irradiance.sum(0)
    if np.any(total <= 0):
        return total, None, None
    xy_moment = irradiance.T @ xy / total[:, None]
    return total, float(total[1] / total[0]), xy_moment[1] - xy_moment[0]


def angular_vector(wcs: WCS, center, vec):
    sky = wcs.pixel_to_world(*center)
    end = wcs.pixel_to_world(*(center + vec))
    east, north = sky.spherical_offsets_to(end)
    return np.array([east.mas, north.mas])


def score_contrasts(xy, fine_area, native_scale, patch_center, science, diff, wcs):
    references = {
        label: incident_density(spec[0], xy, fine_area * native_scale**2)
        for label, spec in science.items()
    }
    pair_centers = np.array([c.center_xy for c in science["pair"][0]])
    w_pair = pair_apertures(xy, pair_centers)
    w_diffuse = diffuse_weight(xy, np.array(science["diffuse"][0][0].center_xy))
    diffuse_truth = float(w_diffuse @ references["diffuse"])
    if diffuse_truth <= 0:
        raise ValueError("injectable diffuse aperture has no positive contrast")
    truth_total, truth_ratio, truth_sep = window_observables(
        w_pair, references["pair"], xy
    )
    result = {
        "diffuse_throughput": float(w_diffuse @ diff["diffuse"] / diffuse_truth),
        "diffuse_truth_compensated_microjy": diffuse_truth,
        "stellar_false_diffuse_over_diffuse_truth": float(
            w_diffuse @ (diff["pair"] - references["pair"]) / diffuse_truth
        ),
        "wing_change_false_diffuse_over_diffuse_truth": float(
            w_diffuse @ (diff["pair_wings"] - diff["pair"]) / diffuse_truth
        ),
        "compact_windows": {},
    }
    for label in ("pair", "pair_wings"):
        estimate, ratio, separation = window_observables(w_pair, diff[label], xy)
        error = None
        if separation is not None:
            error = angular_vector(wcs, patch_center, separation) - angular_vector(
                wcs, patch_center, truth_sep
            )
        result["compact_windows"][label] = {
            "status": "positive_window_fluxes"
            if ratio is not None
            else "nonpositive_window_flux",
            "combined_flux_fractional_error": float(
                estimate.sum() / truth_total.sum() - 1
            ),
            "window_flux_fractional_errors": (estimate / truth_total - 1).tolist(),
            "flux_ratio_fractional_error": None
            if ratio is None
            else float(ratio / truth_ratio - 1),
            "separation_vector_error_east_north_mas": None
            if error is None
            else error.tolist(),
            "separation_vector_error_norm_mas": None
            if error is None
            else float(np.linalg.norm(error)),
        }
    return result


def prepare_injections(science, baseline_operator, patches, settings):
    values = {"base": [torch.zeros_like(p.counts) for p in patches]}
    audit = {}
    for label, (components, psf) in science.items():
        values[label] = []
        audit[label] = []
        for op, p in zip(baseline_operator, patches, strict=True):
            model = truth.render_components(
                components, op, p.xy, psf, order=settings["truth_quadrature_order"]
            )
            check = truth.render_components(
                components, op, p.xy, psf, order=settings["truth_check_order"]
            )
            delta = tensor(check.sum(0))
            discrepancy = (model - check).sum(0) / p.sigma.numpy()
            fractions = check.sum(1) / (
                np.array([c.flux for c in components]) * op.throughput
            )
            audit[label].append(
                {
                    "max_quadrature_difference_over_err": float(
                        np.abs(discrepancy).max()
                    ),
                    "retained_fraction": fractions.tolist(),
                }
            )
            values[label].append(delta)
    return values, audit


def compare_calibration(
    ops, patches, train, held, center, sigma, values, science, config, protocol, seed
):
    grids = [
        grid(protocol[k])
        for k in ("fit_grid_side", "held_grid_side", "check_grid_side")
    ]
    xy, _ = grids[0]
    held_xy, held_area = grids[1]
    check_xy, _ = grids[2]
    scale = config["reference_pixels_per_sky_unit"]

    def matrix(i, gr):
        coords, area = gr
        return ops[i].quadrature_matrix(
            patches[i].xy, center + scale * coords.numpy(), area
        )

    matrices = [matrix(i, grids[0]) for i in train]
    held_matrices = {i: [matrix(i, grid_spec) for grid_spec in grids[1:]] for i in held}
    sigmas = [patches[i].sigma / sigma for i in train]
    prior = config["pedestal_prior_in_median_pixel_sigma"] * torch.stack(
        [s.median() for s in sigmas]
    )
    blank = [ops[i].blank / sigma for i in train]
    bank = None
    saved = {}
    fit_log = {}
    for label, delta in values.items():
        pixels = pilot.WeightedPixels(
            matrices,
            [(patches[i].counts + delta[i]) / sigma for i in train],
            sigmas,
            blank,
            prior,
        )
        g = config["gaussian"]
        if bank is None:
            bank = AtomBank.build(xy, pixels, g["proposal_grid_side"])
        fits = {
            "gaussian": fit_atoms(xy, pixels, bank, g["cap"], g["refine_steps"]),
            "neural": fit_neural(xy, pixels, seed=seed, **config["neural"]),
            "pixel_basis": fit_pixels(xy, pixels, protocol),
        }
        saved[label] = {
            name: (fit.evaluate(held_xy), fit.evaluate(check_xy))
            for name, fit in fits.items()
        }
        fit_log[label] = {
            name: {
                "objective": fit.train_chi2,
                "seconds": fit.seconds,
                "parameters": sum(p.numel() for p in fit.field.parameters()),
            }
            for name, fit in fits.items()
        }
    result = {}
    for name in saved["base"]:
        base, base_check = saved["base"][name]
        differences = {label: saved[label][name][0] - base for label in science}
        flux = {
            label: sigma * held_area * density.numpy()
            for label, density in differences.items()
        }
        contrasts = score_contrasts(
            center + scale * held_xy.numpy(),
            held_area,
            scale,
            center,
            science,
            flux,
            ops[0].reference.wcs,
        )
        per_case = {}
        for label, estimate in differences.items():
            check_density = saved[label][name][1] - base_check
            per_case[label] = {}
            for i, (main_mat, check_mat) in held_matrices.items():
                prediction = sigma * (main_mat @ estimate)
                residual = (prediction - values[label][i]) / patches[i].sigma
                resolution_error = (
                    sigma * (check_mat @ check_density) - prediction
                ) / patches[i].sigma
                snr = (values[label][i] / patches[i].sigma).norm()
                per_case[label][str(i)] = {
                    "pixels": len(residual),
                    "incremental_error_rms_over_err": float(
                        residual.square().mean().sqrt()
                    ),
                    "signed_mean_residual_over_err": float(residual.mean()),
                    "relative_incremental_l2": float(residual.norm() / snr),
                    "fit_quadrature_check_rms_over_err": float(
                        resolution_error.square().mean().sqrt()
                    ),
                }
        result[name] = {"contrasts": contrasts, "held": per_case}
    return {"models": result, "fit_summary": fit_log}


def run(primary, joint, input_dir, settings):
    config = primary["protocol"]
    torch.set_num_threads(config["cpu_threads"])
    frames = [
        tuc.read(
            input_dir / row["file"],
            {
                "bytes": config["input_bytes"],
                "primary": config["primary"],
                "sha256": row["sha256"],
            },
        )
        for row in config["products"]
    ]
    operators = candidate_operators(frames, primary, joint)
    injecting = injection_geometry(operators)
    train = [i for i, row in enumerate(config["products"]) if not row["held"]]
    held = [i for i, row in enumerate(config["products"]) if row["held"]]
    results = []
    for j in matched_patches(primary, settings):
        started = perf_counter()
        record = primary["patches"][j]
        center = np.array(record["reference_center_xy"])
        patches = [
            pilot.patch_pixels(
                frames[0],
                frame,
                pilot.Calibration(np.zeros(2), 1.0, 0.0),
                center,
                config[
                    "held_half_side_pixels" if i in held else "train_half_side_pixels"
                ],
            )
            for i, frame in enumerate(frames)
        ]
        support = [{"attempted": p.attempted, "live": p.live} for p in patches]
        if support != record["support"]:
            raise ValueError("injection benchmark changed original support")
        sigma = float(torch.cat([patches[i].sigma for i in train]).median())
        science = cases(center, sigma, settings)
        values, convergence = prepare_injections(science, injecting, patches, settings)
        results.append(
            {
                "primary_patch_index": j,
                "center_xy": center.tolist(),
                "support": support,
                "median_training_err_microjy": sigma,
                "truth_resolution": convergence,
                "calibration_arms": {
                    name: compare_calibration(
                        ops,
                        patches,
                        train,
                        held,
                        center,
                        sigma,
                        values,
                        science,
                        config,
                        settings,
                        config["seed"] + 10 + j,
                    )
                    for name, ops in operators.items()
                },
                "seconds": perf_counter() - started,
            }
        )
        print(
            f"{config['target']}: checked injection response on patch {center.tolist()}",
            flush=True,
        )
    return {"target": config["target"], "settings": settings, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("primary", "joint", "input-dir", "protocol", "json-out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    primary = json.loads(args.primary.read_text())
    joint = json.loads(args.joint.read_text())
    if joint["primary_sha256"] != sha256(args.primary):
        raise ValueError("staged and joint scorecards refer to different acquisitions")
    scores = run(primary, joint, args.input_dir, json.loads(args.protocol.read_text()))
    scores.update(
        protocol_sha256=sha256(args.protocol),
        primary_sha256=sha256(args.primary),
        joint_sha256=sha256(args.joint),
        source_sha256=sha256(Path(__file__)),
        truth_source_sha256=sha256(Path(truth.__file__)),
        torchsky_subject=identify_subject(),
    )
    with args.json_out.open("x") as out:
        json.dump(scores, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
