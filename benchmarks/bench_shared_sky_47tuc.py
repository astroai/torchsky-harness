"""Fit and predict native NIRCam pixels in real 47 Tuc sky patches."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from astropy.wcs import WCS
from scipy.spatial import cKDTree
from torch import Tensor
from torchsky.map.operators.epsf import SplinePixelResponse

from benchmarks import bench_psf_47tuc_holdout as tuc
from benchmarks import bench_psf_renderer_cross as crossed
from benchmarks.bench_shared_sky_representations import (
    AtomBank,
    ProfiledPixels,
    fit_atoms,
    fit_neural,
    grid,
    tensor,
)
from torchsky_harness.subject import identify_subject, sha256


@dataclass(frozen=True)
class Calibration:
    shift: np.ndarray
    throughput: float
    blank: float


@dataclass(frozen=True)
class PatchPixels:
    xy: np.ndarray
    counts: Tensor
    sigma: Tensor
    live: int
    attempted: int


class WeightedPixels(ProfiledPixels):
    """Reuse pedestal elimination with the calibrated per-pixel ERR plane."""

    def __init__(self, operators, counts, sigmas, blanks, prior_sigma):
        inverse = [sigma.reciprocal() for sigma in sigmas]
        self.operator = torch.cat(
            [matrix * w[:, None] for matrix, w in zip(operators, inverse, strict=True)]
        )
        self.data = torch.cat(
            [(y - b) * w for y, b, w in zip(counts, blanks, inverse, strict=True)]
        )
        self.design = torch.block_diag(*[w[:, None] for w in inverse])
        self.prior_sigma = prior_sigma
        self.blank_precision = (
            self.design.square().sum(dim=0) + prior_sigma.reciprocal().square()
        )

    def objective(self, density):
        residual, offset = self.residual(density)
        return residual.square().sum() + (offset / self.prior_sigma).square().sum()


def project(from_wcs: WCS, to_wcs: WCS, xy: np.ndarray) -> np.ndarray:
    if from_wcs is to_wcs:
        return xy
    return to_wcs.all_world2pix(from_wcs.all_pix2world(xy, 0), 0)


def far_from_patches(xy, centers, distance):
    return cKDTree(centers).query(xy, p=np.inf)[0] > distance


def choose_patches(frames, config):
    """Use only header geometry and the frozen seed."""
    axis = np.arange(config["lattice_step_pixels"], 2048, config["lattice_step_pixels"])
    lattice = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    margin = config["calibration_guard_pixels"] + config["train_half_side_pixels"]
    xy = [project(frames[0].wcs, frame.wcs, lattice) for frame in frames]
    inside = np.logical_and.reduce(
        [((q >= margin) & (q < 2048 - margin)).all(1) for q in xy]
    )
    eligible = lattice[inside]
    count = config["number_of_patches"]
    if len(eligible) < count:
        raise ValueError("too few common geometry-only patch centers")
    rng = np.random.default_rng(config["seed"])
    centers = eligible[rng.choice(len(eligible), size=count, replace=False)]
    return centers, len(eligible)


def offpatch_stars(frames, centers, peaks, config):
    guard = config["calibration_guard_pixels"]
    eligible = np.ones(len(peaks), dtype=bool)
    xy = []
    for frame in frames:
        native = project(frames[0].wcs, frame.wcs, peaks)
        native_centers = project(frames[0].wcs, frame.wcs, centers)
        eligible &= tuc.footprint(native) & far_from_patches(
            native, native_centers, guard
        )
        xy.append(native)
    return np.stack(xy, axis=1), eligible


def usable_stamps(frame, xy):
    live = tuc.wir.extract(frame.weight, xy) > 0
    central = tuc.wir.R2 <= 4
    return live[:, central].all(1) & (live[:, tuc.wir.OUTER].mean(1) >= 0.9)


def star_batch(frame, xy):
    return crossed.stamps(
        xy[:, None, :],
        tuc.wir.extract(frame.image, xy)[:, None, :, :],
        tuc.wir.extract(frame.weight, xy)[:, None, :, :],
    )


def offpatch_blank(frames, centers, peaks, config):
    stride = config["blank_stride_pixels"]
    axis = np.arange(stride // 2, 2048, stride)
    candidates = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(
        -1, 2
    )
    away = (
        cKDTree(peaks).query(candidates)[0] > config["blank_distance_from_peak_pixels"]
    )
    candidates = candidates[away]
    all_pixels, live = [], []
    for frame in frames:
        xy = np.rint(project(frames[0].wcs, frame.wcs, candidates)).astype(int)
        native_centers = project(frames[0].wcs, frame.wcs, centers)
        good = ((xy >= 0) & (xy < 2048)).all(1)
        good &= far_from_patches(xy, native_centers, config["calibration_guard_pixels"])
        x, y = xy.clip(0, 2047).T
        all_pixels.append(frame.image[y, x])
        live.append(good & (frame.weight[y, x] > 0))
    common = np.logical_and.reduce(live)
    if common.sum() < 100:
        raise ValueError("too few matched off-patch blank proxy pixels")
    return [float(np.median(values[common])) for values in all_pixels], int(
        common.sum()
    )


def fit_calibration(frames, centers, config):
    peaks, snr = tuc.wir.detect(frames[0].image, frames[0].weight > 0)
    star_xy, offpatch = offpatch_stars(frames, centers, peaks, config)
    nearest = cKDTree(peaks).query(peaks, k=2)[0][:, 1]
    ids = np.flatnonzero(
        offpatch
        & (snr >= config["psf_snr_min"])
        & (nearest >= config["psf_neighbor_min_pixels"])
    )
    ids = ids[usable_stamps(frames[0], star_xy[ids, 0])]
    rng = np.random.default_rng(config["seed"] + 1)
    randomized = rng.permutation(ids)
    template_ids = randomized[: config["psf_template_limit"]]
    calibration_ids = randomized[config["psf_template_limit"] :][
        : config["registration_star_limit"]
    ]
    if min(len(template_ids), len(calibration_ids)) < 30:
        raise ValueError(
            f"too few disjoint stars, {len(template_ids)} PSF and {len(calibration_ids)} calibration"
        )
    psf, history = crossed.prior.spline(
        star_batch(frames[0], star_xy[template_ids, 0]), config["spline"]
    )
    print(f"template fit from {len(template_ids)} off-patch stars", flush=True)

    def response(phase):
        return psf(tuc.wir.GRID[None] - phase[:, None, None, :]).flatten(1)

    centers_fitted, fluxes, statuses, live_counts = [], [], [], []
    for e, frame in enumerate(frames):
        xy = star_xy[calibration_ids, e]
        live = usable_stamps(frame, xy)
        if live.sum() < 20:
            raise ValueError(
                f"only {live.sum()} calibration stars have native support on exposure {e}"
            )
        batch = star_batch(frame, xy[live])
        image, root, phase = crossed.prior.rows(batch, slice(None))
        result, status = crossed.iterate(
            response, image, root, phase, config["calibration_fit"]
        )
        shifts = np.full_like(xy, np.nan)
        flux = np.full(len(xy), np.nan)
        good = np.zeros(len(xy), dtype=bool)
        shifts[live] = result[:, 1:3].numpy()
        flux[live] = result[:, 0].numpy()
        good[live] = status.numpy() == 0
        centers_fitted.append(xy + shifts)
        fluxes.append(flux)
        statuses.append(good)
        live_counts.append(int(live.sum()))

    blanks, n_blank = offpatch_blank(frames, centers, peaks, config)
    calibrations, visits = [], []
    for e, frame in enumerate(frames):
        valid = statuses[0] & statuses[e]
        if valid.sum() < 20:
            raise ValueError(
                f"only {valid.sum()} calibration stars converged on exposure {e}"
            )
        predicted = project(frames[0].wcs, frame.wcs, centers_fitted[0][valid])
        delta = centers_fitted[e][valid] - predicted
        shift = np.median(delta, axis=0)
        log_ratio = np.log(fluxes[e][valid] / fluxes[0][valid])
        throughput = float(np.exp(np.median(log_ratio)))
        calibrations.append(Calibration(shift, throughput, blanks[e]))
        visits.append(
            {
                "attempted_stars": len(valid),
                "usable_native_stars": live_counts[e],
                "matched_converged": int(valid.sum()),
                "shift_xy_pixels": shift.tolist(),
                "registration_residual_p90_pixels": float(
                    np.quantile(np.linalg.norm(delta - shift, axis=1), 0.9)
                ),
                "throughput_relative_to_reference": throughput,
                "relative_flux_scatter_log_mad": float(
                    1.4826 * np.median(np.abs(log_ratio - np.median(log_ratio)))
                ),
                "background_proxy_microjy_per_pixel": blanks[e],
            }
        )
    return (
        psf,
        calibrations,
        {
            "templates": len(template_ids),
            "template_history": history,
            "common_blank_proxy_samples": n_blank,
            "visits": visits,
            "psf_oversampling": psf.oversampling,
            "psf_mass_yx": psf.mass_yx.tolist(),
        },
    )


def patch_pixels(reference, frame, calibration, center, half_side):
    corners = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]) * half_side + center
    native = project(reference.wcs, frame.wcs, corners) + calibration.shift
    low = np.floor(native.min(0)).astype(int) - 1
    high = np.ceil(native.max(0)).astype(int) + 1
    axes = [
        np.arange(max(0, a), min(2048, b + 1)) for a, b in zip(low, high, strict=True)
    ]
    pixels = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)
    in_reference = project(frame.wcs, reference.wcs, pixels - calibration.shift)
    pixels = pixels[(np.abs(in_reference - center) <= half_side + 1e-7).all(1)]
    x, y = pixels.T
    kept = frame.weight[y, x] > 0
    return PatchPixels(
        pixels[kept],
        tensor(frame.image[y[kept], x[kept]]),
        tensor(frame.weight[y[kept], x[kept]] ** -0.5),
        int(kept.sum()),
        len(kept),
    )


def exact_matrix(
    psf: SplinePixelResponse, xy: Tensor, sources: Tensor, multiplier: float
):
    """Evaluate all physical support pairs and leave cropped flux unnormalized."""
    ny, nx = psf.mass_yx.shape
    radius = (tensor([nx, ny]) - 1) / 2
    mass = psf.mass_yx
    moment = (
        torch.stack(
            (
                mass.sum(0) @ (torch.arange(nx, dtype=mass.dtype) - radius[0]),
                mass.sum(1) @ (torch.arange(ny, dtype=mass.dtype) - radius[1]),
            )
        )
        / mass.sum()
    )
    if not psf.center_on_mass:
        moment = torch.zeros_like(moment)
    limits = (radius + 1) / psf.oversampling + 0.5
    rows = []
    for chunk in xy.split(32):
        offsets = chunk[:, None, :] - sources
        support = ((offsets + moment / psf.oversampling).abs() <= limits).all(dim=-1)
        result = offsets.new_zeros(offsets.shape[:2])
        result[support] = psf(offsets[support])
        rows.append(result)
    return multiplier * torch.cat(rows)


def projected_nodes(reference, frame, cal, center, sky, scale):
    ref_xy = center + scale * sky.numpy()
    target = project(reference.wcs, frame.wcs, ref_xy)
    back = project(frame.wcs, reference.wcs, target)
    roundtrip = float(np.max(np.abs(back - ref_xy)))
    if roundtrip > 1e-3:
        raise ValueError(f"WCS round trip is {roundtrip} pixels")
    return tensor(target + cal.shift), roundtrip


def pixel_scores(observed, predicted, sigma):
    residual = (observed - predicted) / sigma
    return {
        "pixels": len(observed),
        "weighted_squared_error": float(residual.square().sum()),
        "rms_over_err": float(residual.square().mean().sqrt()),
        "median_abs_over_err": float(residual.abs().quantile(0.5)),
        "p90_abs_over_err": float(residual.abs().quantile(0.9)),
        "sum_prediction_minus_observed_microjy": float((predicted - observed).sum()),
    }


def compare_patch(center, frames, calibrations, psf, config, patch_seed):
    n = len(frames)
    train = [i for i in range(n) if not config["products"][i]["held"]]
    held = [i for i in range(n) if config["products"][i]["held"]]
    patches = [
        patch_pixels(
            frames[0],
            frame,
            cal,
            center,
            config["held_half_side_pixels"]
            if e in held
            else config["train_half_side_pixels"],
        )
        for e, (frame, cal) in enumerate(zip(frames, calibrations, strict=True))
    ]
    record = {
        "reference_center_xy": center.tolist(),
        "support": [{"attempted": p.attempted, "live": p.live} for p in patches],
    }
    if any(
        p.live < config["minimum_live_fraction"] * max(1, p.attempted) for p in patches
    ):
        return {**record, "status": "insufficient_live_pixels"}
    common_scale = float(torch.cat([patches[i].sigma for i in train]).median())

    coarse_xy, coarse_area = grid(config["fit_grid_side"])
    fine_xy, fine_area = grid(config["held_grid_side"])
    scale = config["reference_pixels_per_sky_unit"]
    geometry = {"max_wcs_roundtrip_pixels": 0.0}

    def matrix(i, xy, area):
        cal = calibrations[i]
        sources, roundtrip = projected_nodes(
            frames[0], frames[i], cal, center, xy, scale
        )
        geometry["max_wcs_roundtrip_pixels"] = max(
            geometry["max_wcs_roundtrip_pixels"], roundtrip
        )
        return exact_matrix(psf, tensor(patches[i].xy), sources, area * cal.throughput)

    train_matrices = [matrix(i, coarse_xy, coarse_area) for i in train]
    uncertainties = [patches[i].sigma / common_scale for i in train]
    prior_sigma = config["pedestal_prior_in_median_pixel_sigma"] * torch.stack(
        [sigma.median() for sigma in uncertainties]
    )
    pixels = WeightedPixels(
        train_matrices,
        [patches[i].counts / common_scale for i in train],
        uncertainties,
        [calibrations[i].blank / common_scale for i in train],
        prior_sigma,
    )
    start = perf_counter()
    settings = config["gaussian"]
    bank = AtomBank.build(coarse_xy, pixels, settings["proposal_grid_side"])
    setup_seconds = perf_counter() - start
    fits = {
        "gaussian": fit_atoms(
            coarse_xy, pixels, bank, settings["cap"], settings["refine_steps"]
        ),
        "neural": fit_neural(coarse_xy, pixels, seed=patch_seed, **config["neural"]),
    }
    held_matrices = {
        i: (matrix(i, coarse_xy, coarse_area), matrix(i, fine_xy, fine_area))
        for i in held
    }
    arms = {
        "background_proxy": {
            "held": {
                str(i): pixel_scores(
                    patches[i].counts, calibrations[i].blank, patches[i].sigma
                )
                for i in held
            }
        }
    }
    for label, fit in fits.items():
        coarse_density = fit.evaluate(coarse_xy)
        fine_density = fit.evaluate(fine_xy)
        row = {}
        for i, (coarse, fine) in held_matrices.items():
            prediction = common_scale * (fine @ fine_density)
            prediction += calibrations[i].blank
            p = patches[i]
            discrepancy = common_scale * (
                (fine @ fine_density) - (coarse @ coarse_density)
            )
            row[str(i)] = {
                **pixel_scores(p.counts, prediction, p.sigma),
                "quadrature_rms_over_err": float(
                    (discrepancy / p.sigma).square().mean().sqrt()
                ),
            }
        arms[label] = {
            "held": row,
            "train_profiled_chi2": fit.train_chi2,
            "parameters": sum(p.numel() for p in fit.field.parameters()),
            "seconds_fit": fit.seconds,
            **fit.details,
        }
    return {
        **record,
        **geometry,
        "status": "scored",
        "atom_bank_seconds": setup_seconds,
        "arms": arms,
    }


def summarize(patches, held, seed, replications):
    """Resample complete sky patches, preserving both visits and both models."""
    completed = [p for p in patches if p["status"] == "scored"]
    if not completed:
        raise ValueError("no common supported patches")
    rng = np.random.default_rng(seed)
    drawn = rng.integers(len(completed), size=(replications, len(completed)))

    def compare(indices):
        rows = [
            [
                [
                    p["arms"][arm]["held"][str(i)][metric]
                    for metric in ("weighted_squared_error", "pixels")
                ]
                for arm in ("background_proxy", "gaussian", "neural")
                for i in indices
            ]
            for p in completed
        ]
        by_patch = np.array(rows).reshape(len(rows), 3, len(indices), 2).sum(axis=2)
        error, count = by_patch.sum(axis=0).T
        sample_error, sample_count = by_patch[drawn].sum(axis=1).transpose(2, 0, 1)
        rms = np.sqrt(error / count)
        sample_rms = np.sqrt(sample_error / sample_count)
        change = 100 * (sample_rms[:, 2] / sample_rms[:, 1] - 1)
        return {
            "pixels_per_arm": int(count[0]),
            "rms_over_err": dict(
                zip(
                    ("background_proxy", "gaussian", "neural"),
                    rms.tolist(),
                    strict=True,
                )
            ),
            "neural_vs_gaussian_rms_percent": float(100 * (rms[2] / rms[1] - 1)),
            "neural_vs_gaussian_patch_bootstrap_95_percent": np.quantile(
                change, [0.025, 0.975]
            ).tolist(),
        }

    return {
        "patches_attempted": len(patches),
        "patches_scored": len(completed),
        "joint": compare(held),
        "by_held_index": {str(i): compare([i]) for i in held},
    }


def run(input_dir, config):
    torch.set_num_threads(config["cpu_threads"])
    frames = [
        tuc.read(
            input_dir / product["file"],
            {
                "bytes": config["input_bytes"],
                "primary": config["primary"],
                "sha256": product["sha256"],
            },
        )
        for product in config["products"]
    ]
    centers, n_eligible = choose_patches(frames, config)
    print(
        f"geometry selection {len(centers)} of {n_eligible} patch centers", flush=True
    )
    psf, calibrations, calibration_log = fit_calibration(frames, centers, config)
    print("calibration frozen", calibration_log["visits"], flush=True)
    rows = []
    for j, center in enumerate(centers):
        row = compare_patch(
            center, frames, calibrations, psf, config, config["seed"] + 10 + j
        )
        print(
            f"patch {j + 1}/{len(centers)} {row['reference_center_xy']} {row['status']}",
            flush=True,
        )
        rows.append(row)
    indices = [i for i, product in enumerate(config["products"]) if product["held"]]
    return {
        "protocol": config,
        "eligible_patch_centers": n_eligible,
        "calibration": calibration_log,
        "summary": summarize(
            rows, indices, config["seed"], config["bootstrap_replicates"]
        ),
        "patches": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.protocol.read_text())
    scores = run(args.input_dir, config)
    scores.update(
        protocol_sha256=sha256(args.protocol),
        torchsky_subject=identify_subject(),
        torch_version=torch.__version__,
        source_sha256=sha256(Path(__file__)),
    )
    with args.json_out.open("x") as output:
        json.dump(scores, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
