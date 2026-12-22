"""Measure SBF flux bias from PSF wings in two masked native dithers.

The generator uses a Gaussian core and an infinite radial power-law halo.
Fit a Gaussian, a positive Gaussian mixture and a power-law halo with
and without a learned lobe on separate crowded calibration stamps.
Hold the subtracted smooth scene, pixel noise,
latent sky grid and masks fixed across fits to isolate covariance errors.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scipy.stats import chi2
import torch

from torchsky_harness.subject import identify_subject, sha256


@dataclass(frozen=True)
class Camera:
    shift: tuple[float, float]
    width: float
    halo_scale: float
    halo_fraction: float
    secondary_fraction: float = 0.0
    split_lobe: bool = False


CAMERAS = (Camera((0.0, 0.0), 0.73, 3.8, 0.18), Camera((0.39, -0.27), 0.92, 4.5, 0.22))
TRUTH = 19.0
TRIALS = torch.arange(0.0, 101.0, dtype=torch.float64)


def _pixels(radius):
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    return np.stack((x, y), axis=-1).astype(float)


def _render(offset, camera):
    """Integrate the halo by the solid angle of a rectangle over a half-space."""
    upper = (offset + 0.5) / camera.width
    lower = (offset - 0.5) / camera.width
    core = (ndtr(upper) - ndtr(lower)).prod(-1)
    x, y = np.moveaxis(offset, -1, 0)
    a = camera.halo_scale

    def corner(u, v):
        return np.arctan2(u * v, a * np.sqrt(a * a + u * u + v * v))

    halo = (
        corner(x + 0.5, y + 0.5)
        + corner(x - 0.5, y - 0.5)
        - corner(x - 0.5, y + 0.5)
        - corner(x + 0.5, y - 0.5)
    ) / (2 * np.pi)
    if camera.secondary_fraction:
        # An extended displaced Gaussian lobe breaks circular symmetry and
        # puts additional light outside the core calibration aperture.
        def lobe(shift, widths):
            off_axis = offset - shift
            return (
                ndtr((off_axis + 0.5) / widths) - ndtr((off_axis - 0.5) / widths)
            ).prod(-1)

        if camera.split_lobe:
            secondary = 0.65 * lobe([-4.0, 2.0], [3.4, 6.8]) + 0.35 * lobe(
                [4.6, 5.3], [5.1, 3.0]
            )
        else:
            secondary = lobe([3.0, -2.0], [8.0, 4.5])
        halo = halo + camera.secondary_fraction * (secondary - halo)
    return (1 - camera.halo_fraction) * core + camera.halo_fraction * halo


def _calibration(camera, rng, *, radius=20):
    from torchsky.map.operators.epsf import NativePixelStamp

    xy = _pixels(radius)
    positions = np.array([[-3.7, 0.5], [0.2, -1.1], [2.6, 2.4]]) + camera.shift
    rates = np.array([360000.0, 710000.0, 250000.0])
    expected = _render(xy[..., None, :] - positions, camera) @ rates + 55.0
    data = rng.poisson(expected) + rng.normal(0, 3, expected.shape)
    mask = rng.random(expected.shape) > 0.025
    stamp = NativePixelStamp(
        torch.from_numpy(data),
        torch.from_numpy(expected + 9),
        torch.from_numpy(xy),
        torch.from_numpy(mask),
    )
    return stamp, torch.from_numpy(positions)


def _extend_calibration(camera, stamp, rng):
    """Observe additional sky and wings around the very same blended stars."""
    wide, _ = _calibration(camera, rng, radius=48)
    offset = (wide.data.shape[0] - stamp.data.shape[0]) // 2
    centre = slice(offset, -offset)
    wide.data[centre, centre] = stamp.data
    wide.mask[centre, centre] = stamp.valid_mask
    return wide


def _calibrate(stamp, positions, *, family):
    from torchsky.catalogs import CrowdedFieldExposure, profile_crowded_field
    from torchsky.map.operators.epsf import CauchyPixelResponse, GaussianPixelResponse

    nodes = (2.0, 4.5, 11.0) if family == "wings" else ()
    initial = {
        "core": [0.0],
        "wings": [0.0] + [-3.0] * len(nodes),
        "power_law": [0.0, np.log(3.0), -2.0],
        "hybrid": [0.0, np.log(3.0), -2.0, -3.0, np.log(5.0), np.log(5.0), 0.0, 0.0],
    }[family]
    params = positions.new_tensor(initial, requires_grad=True)

    def profile(parameters):
        if family in ("power_law", "hybrid"):
            widths = parameters[:2].exp()
            components = [
                GaussianPixelResponse(widths[0]),
                CauchyPixelResponse(widths[1]),
            ]
            logits = parameters[2:4]
            if family == "hybrid":
                lobe = GaussianPixelResponse(parameters[4:6].exp())
                components.append(lambda offset: lobe(offset - parameters[6:8]))
        else:
            widths = torch.cat([parameters[:1].exp(), parameters.new_tensor(nodes)])
            components = [GaussianPixelResponse(width) for width in widths]
            logits = parameters[1:]
        weights = torch.cat([parameters.new_zeros(1), logits]).softmax(0)

        def response(offset):
            return (
                torch.stack([component(offset) for component in components], -1)
                @ weights
            )

        return response, widths, weights

    optimizer = torch.optim.LBFGS([params], max_iter=60, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        response, _, _ = profile(params)
        fit = profile_crowded_field([CrowdedFieldExposure(stamp, response)], positions)
        loss = fit.chi2 / int(stamp.valid_mask.sum())
        loss.backward()
        return loss

    optimizer.step(closure)
    response, widths, weights = profile(params.detach())
    fitted = {"widths_px": widths.tolist(), "weights": weights.tolist()}
    if family == "hybrid":
        fitted["lobe_width_xy_px"] = params[4:6].detach().exp().tolist()
        fitted["lobe_offset_xy_px"] = params[6:8].detach().tolist()
    return response, fitted


def _science_fields(rng, count, cameras):
    from torchsky.map.operators.epsf import NativePixelStamp

    xy = _pixels(4)
    cells = _pixels(14).reshape(-1, 2)
    cells += rng.uniform(-0.48, 0.48, cells.shape)
    radius = np.linalg.norm((cells - [2.1, -1.5]) / [8.0, 5.0], axis=-1)
    mean = 2200 * np.exp(-radius)
    # One Poisson population per field. Both dithers see exactly those stars.
    sky = TRUTH * rng.poisson(mean / TRUTH, (count, len(cells)))
    fields = [[] for _ in range(count)]
    for index, camera in enumerate(cameras):
        response = _render(xy[..., None, :] - (cells + camera.shift), camera)
        smooth = response @ mean
        intensity = (sky @ response.reshape(-1, len(cells)).T).reshape(
            count, *smooth.shape
        )
        background = 130 + 40 * index
        residuals = (
            rng.poisson(intensity + background)
            + rng.normal(0, 4, intensity.shape)
            - smooth
        )
        noise = smooth + background + 16.0
        for field, data in zip(fields, residuals, strict=True):
            mask = rng.random(smooth.shape) > 0.07
            mask[2 + index : 4 + index, 4 + index] = False
            data[~mask] = np.nan
            field.append(
                NativePixelStamp(
                    torch.from_numpy(data),
                    torch.from_numpy(noise),
                    torch.from_numpy(xy),
                    torch.from_numpy(mask),
                )
            )
    return fields, torch.from_numpy(cells), torch.from_numpy(mean)


def _estimate(loss):
    """Locate the grid minimum and refine an interior minimum quadratically."""
    index = int(loss.argmin())
    if index == 0 or index == len(TRIALS) - 1:
        return float(TRIALS[index])
    left, centre, right = loss[index - 1 : index + 2]
    delta = (left - right) / (2 * (left + right - 2 * centre))
    return float(TRIALS[index] + delta * (TRIALS[1] - TRIALS[0]))


def _summary(losses):
    estimates = np.array([_estimate(loss) for loss in losses])
    error = estimates / TRUTH - 1
    likelihoods = torch.stack(losses)
    deviance = 2 * (likelihoods[:, TRIALS == TRUTH].squeeze(1) - likelihoods.amin(1))
    return {
        "pooled_flux": _estimate(likelihoods.sum(0)),
        "mean_fractional_bias": float(error.mean()),
        "mean_absolute_fractional_error": float(np.abs(error).mean()),
        "fractional_rmse": float(np.sqrt(np.mean(error**2))),
        "grid_likelihood_ratio_95_coverage": float(
            (deviance <= chi2.ppf(0.95, 1)).double().mean()
        ),
        "boundary_count": int(np.isin(estimates, [0, float(TRIALS[-1])]).sum()),
        "field_flux": estimates.tolist(),
    }


def run(seed, count, *, geometry="symmetric"):
    from torchsky.catalogs import (
        CrowdedFieldExposure,
        surface_brightness_fluctuation_nll,
    )

    if count < 2:
        raise ValueError("at least two independent stellar realizations are required")
    subject = identify_subject()
    if (
        not subject["install_record"]
        or subject["install_record"]["import_path"] != subject["import_path"]
    ):
        raise RuntimeError("expected an explicitly installed torchsky subject")
    calibration_seed, field_seed = np.random.SeedSequence(seed).spawn(2)
    calibration_rng = np.random.default_rng(calibration_seed)
    outer_rng = np.random.default_rng(calibration_seed.spawn(1)[0])
    cameras = {
        "symmetric": CAMERAS,
        "asymmetric": tuple(replace(c, secondary_fraction=0.35) for c in CAMERAS),
        "split": tuple(
            replace(c, secondary_fraction=0.45, split_lobe=True) for c in CAMERAS
        ),
    }[geometry]
    fields, cells, mean = _science_fields(
        np.random.default_rng(field_seed), count, cameras
    )
    families = ("core", "wings", "power_law", "hybrid")
    arms = {name: [] for name in ("oracle", *families, "hybrid_wide")}
    calibration = []
    for camera in cameras:
        stamp, positions = _calibration(camera, calibration_rng)
        observed = {}
        for name in families:
            model, fitted = _calibrate(stamp, positions, family=name)
            arms[name].append(model)
            observed[name] = fitted
        wide = _extend_calibration(camera, stamp, outer_rng)
        wide_model, observed["hybrid_wide"] = _calibrate(
            wide, positions, family="hybrid"
        )
        arms["hybrid_wide"].append(wide_model)
        arms["oracle"].append(
            lambda delta, c=camera: torch.from_numpy(_render(delta.numpy(), c))
        )
        calibration.append(observed)

    losses = {name: [] for name in (*arms, "power_law_independent_dithers")}
    for field in fields:
        for name, models in arms.items():
            exposures = [
                CrowdedFieldExposure(
                    stamp, model, lambda xy, d=camera.shift: xy + xy.new_tensor(d)
                )
                for stamp, model, camera in zip(field, models, cameras, strict=True)
            ]
            losses[name].append(
                surface_brightness_fluctuation_nll(exposures, cells, mean, TRIALS)
            )
            if name == "power_law":
                separate = [
                    surface_brightness_fluctuation_nll([exposure], cells, mean, TRIALS)
                    for exposure in exposures
                ]
                losses["power_law_independent_dithers"].append(
                    torch.stack(separate).sum(0)
                )

    results = {name: _summary(values) for name, values in losses.items()}
    oracle = np.asarray(results["oracle"]["field_flux"])
    for result in results.values():
        delta = (np.asarray(result["field_flux"]) - oracle) / TRUTH
        result["rms_fractional_shift_from_oracle"] = float(np.sqrt(np.mean(delta**2)))

    def difference(left, right):
        a = np.asarray(results[left]["field_flux"])
        b = np.asarray(results[right]["field_flux"])
        paired = (np.abs(a - TRUTH) - np.abs(b - TRUTH)) / TRUTH
        return {
            "mean": float(paired.mean()),
            "conditional_standard_error": float(paired.std(ddof=1) / np.sqrt(count)),
        }

    return {
        "protocol": "masked two-dither shared Poisson stars, fixed smooth mean, fitted sky",
        "seed": seed,
        "geometry": geometry,
        "fields": count,
        "fluctuation_flux": TRUTH,
        "cameras": [vars(camera) for camera in cameras],
        "calibration": calibration,
        "results": results,
        "paired_absolute_fractional_error": {
            "wide_minus_original_hybrid": difference("hybrid_wide", "hybrid"),
            "hybrid_minus_power_law": difference("hybrid", "power_law"),
            "hybrid_minus_wings": difference("hybrid", "wings"),
            "power_law_minus_core": difference("power_law", "core"),
            "power_law_minus_wings": difference("power_law", "wings"),
            "joint_minus_independent": difference(
                "power_law", "power_law_independent_dithers"
            ),
        },
        "subject": subject,
        "runner_sha256": sha256(Path(__file__)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=771211)
    parser.add_argument("--fields", type=int, default=64)
    parser.add_argument(
        "--geometry", choices=("symmetric", "asymmetric", "split"), default="symmetric"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.seed, args.fields, geometry=args.geometry)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, values in result["results"].items():
        print(
            name, {key: value for key, value in values.items() if key != "field_flux"}
        )


if __name__ == "__main__":
    main()
