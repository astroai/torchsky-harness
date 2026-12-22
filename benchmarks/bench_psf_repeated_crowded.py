"""Test native core and wing learning on new visits, bands and crowded scenes."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torchsky.map.operators.empirical_psf import EmpiricalNeuralPSF
from torchsky_harness.subject import identify_subject

SEED = 8701
# Times are normalized, w is a normalized synthetic monochromatic band.
TRAIN = [(-1.0, -1.0), (-0.7, 0.0), (-0.34, 1.0), (0.0, -1.0), (0.35, 0.0), (0.7, 1.0)]
HOLD = {
    "new_visits": [(-0.55, -1.0), (0.52, 1.0)],
    "new_band_and_visits": [(-0.2, 0.5), (0.25, 0.5)],
}
CHIPS = ((-0.75, -0.75), (-0.75, 0.75), (0.75, -0.75), (0.75, 0.75))
RADII = (3.5, 7.5, 11.5)


def simulate(visits, seed, *, detector_jumps=False, blank_sky_pixels=0):
    rng = torch.Generator().manual_seed(seed)
    axis = torch.arange(-13, 14, dtype=torch.float32)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    pixels = torch.stack((x.flatten(), y.flatten()), dim=-1)
    count = len(visits) * len(CHIPS) * 5
    time, band = (
        torch.tensor(visits).repeat_interleave(len(CHIPS) * 5, dim=0).unbind(-1)
    )
    chip = torch.arange(len(CHIPS)).repeat_interleave(5).repeat(len(visits))
    phase = torch.rand((count, 2, 2), generator=rng) - 0.5
    angle = torch.rand(count, generator=rng) * (2 * math.pi)
    separation = 2.6 + 3.4 * torch.rand(count, generator=rng)
    phase[:, 1] += separation[:, None] * torch.stack((angle.cos(), angle.sin()), dim=-1)
    focal = torch.tensor(CHIPS)[chip, None, :] + 0.18 * torch.rand(
        (count, 2, 2), generator=rng
    )
    colour = torch.rand((count, 2), generator=rng) * 2 - 1
    seeing = (time * 3.0).sin()
    context = torch.stack((time, band, seeing), dim=-1)[:, None].expand(-1, 2, -1)
    features = torch.cat((focal, context, colour[..., None]), dim=-1)
    px, py = focal.unbind(-1)
    chromatic = band[:, None] + 0.24 * colour
    core_x = 0.98 + 0.14 * px + 0.19 * seeing[:, None] - 0.10 * chromatic
    core_y = 1.12 - 0.14 * py + 0.16 * seeing[:, None] - 0.13 * chromatic
    wing = 0.075 + 0.02 * px + 0.02 * chromatic + 0.012 * time[:, None]
    if detector_jumps:
        width_step = torch.tensor([0.09, -0.06, 0.07, -0.10])[chip, None]
        core_x += width_step
        core_y -= 0.6 * width_step
        wing += torch.tensor([0.015, -0.010, -0.012, 0.007])[chip, None]
    shift = torch.stack((0.8 + 0.5 * px, 0.55 * py + 0.5 * chromatic), dim=-1)
    delta = pixels - phase[:, :, None, :]

    def integrated_gaussian(center, sigma):
        normalized = delta - center[:, :, None, :]
        scale = math.sqrt(2) * sigma[:, :, None, :]
        return (
            0.5
            * (
                torch.erf((normalized + 0.5) / scale)
                - torch.erf((normalized - 0.5) / scale)
            )
        ).prod(-1)

    core = integrated_gaussian(
        -wing[..., None] * shift, torch.stack((core_x, core_y), dim=-1)
    )
    tail = integrated_gaussian(
        (1 - wing[..., None]) * shift,
        torch.stack((4.7 + 0.5 * chromatic, 4.2 + 0.3 * py), dim=-1),
    )
    truth = (1 - wing[..., None]) * core + wing[..., None] * tail
    total = 24000 + 60000 * torch.rand(count, generator=rng)
    ratio = 0.055 + 0.43 * torch.rand(count, generator=rng)
    flux = torch.stack((total, total * ratio), dim=-1)
    sky = 70 + 140 * torch.rand(count, generator=rng)
    mean = (truth * flux[..., None]).sum(1) + sky[:, None]
    counts = torch.poisson(mean, generator=rng) + 5 * torch.randn(
        mean.shape, generator=rng
    )
    # The same known variances are passed to every forced-photometry arm.
    invvar = (mean + 25).reciprocal()
    if blank_sky_pixels:
        blank = torch.poisson(sky * blank_sky_pixels, generator=rng)
        blank += 5 * math.sqrt(blank_sky_pixels) * torch.randn(sky.shape, generator=rng)
        sky_prior = torch.stack(
            (blank / blank_sky_pixels, blank_sky_pixels / (sky + 25)), dim=-1
        )
    else:
        sky_prior = sky.new_zeros((count, 2))
    return pixels, (
        phase,
        features,
        truth,
        flux,
        counts,
        invvar,
        chip,
        delta.norm(dim=-1),
        sky_prior,
    )


def profile(columns, data, invvar, sky_prior=None):
    design = columns.transpose(-1, -2)
    design = torch.cat((design, torch.ones_like(design[..., :1])), -1)
    weighted = design.transpose(-1, -2) * invvar[:, None, :]
    normal = weighted @ design
    rhs = weighted @ data.unsqueeze(-1)
    if sky_prior is not None:
        value, precision = sky_prior.unbind(-1)
        normal[..., -1, -1] += precision
        rhs[..., -1, 0] += precision * value
    coefficient = torch.linalg.solve(normal, rhs).squeeze(-1)
    residual = (design @ coefficient.unsqueeze(-1)).squeeze(-1) - data
    chi2 = (residual.square() * invvar).sum(-1)
    if sky_prior is not None:
        chi2 = chi2 + precision * (coefficient[:, -1] - value).square()
    return coefficient[:, :2], chi2 / data.shape[-1]


def predict(model, pixels, phase, condition, feature_mask, detector_index=None):
    condition = condition * feature_mask
    detector = (
        {"detector_index": detector_index[:, None, None]}
        if detector_index is not None
        else {}
    )
    return model(
        pixels, phase[:, :, None, :], condition=condition[:, :, None, :], **detector
    )


def score(model, pixels, dataset, feature_mask, *, hierarchy=False):
    phase, features, truth, flux, counts, invvar, chips, radius, sky_prior = dataset
    with torch.no_grad():
        estimate = predict(
            model, pixels, phase, features, feature_mask, chips if hierarchy else None
        )
        fitted_flux, chi2 = profile(estimate, counts, invvar, sky_prior)
    errors = fitted_flux / flux - 1
    # Only the primary has a complete aperture even at the largest radius.
    primary_residual = estimate[:, 0] - truth[:, 0]
    aperture = torch.stack(
        [(primary_residual * (radius[:, 0] <= r)).sum(-1) for r in RADII], dim=-1
    )

    def metrics(selected):
        return {
            "scenes": int(selected.sum()),
            "mean_chi2_per_pixel": float(chi2[selected].mean()),
            "primary_flux_bias": float(errors[selected, 0].mean()),
            "faint_flux_bias": float(errors[selected, 1].mean()),
            "faint_flux_rms": float(errors[selected, 1].square().mean().sqrt()),
            "primary_encircled_energy_rms": aperture[selected]
            .square()
            .mean(0)
            .sqrt()
            .tolist(),
        }

    by_ccd = {str(chip): metrics(chips == chip) for chip in range(len(CHIPS))}
    return {
        "pooled": metrics(torch.ones_like(chips, dtype=torch.bool)),
        "by_ccd": by_ccd,
        "worst_ccd_faint_flux_rms": max(
            ccd["faint_flux_rms"] for ccd in by_ccd.values()
        ),
    }


def run(
    device, steps, *, compare_hierarchy=False, detector_jumps=False, blank_sky_pixels=0
):
    fixture = {"detector_jumps": detector_jumps, "blank_sky_pixels": blank_sky_pixels}
    pixels, training = simulate(TRAIN, SEED, **fixture)
    pixels = pixels.to(device)
    training = tuple(value.to(device) for value in training)
    withheld = {
        name: tuple(v.to(device) for v in simulate(visits, SEED + i + 1, **fixture)[1])
        for i, (name, visits) in enumerate(HOLD.items())
    }
    result = {}
    all_features = (1, 1, 1, 1, 1, 1)
    arms = (
        ("core", False, all_features),
        ("unconditioned_wings", True, (0, 0, 0, 0, 0, 0)),
        ("conditioned_wings", True, all_features),
        ("wings_without_spatial", True, (0, 0, 1, 1, 1, 1)),
        ("wings_without_temporal", True, (1, 1, 0, 1, 0, 1)),
        ("wings_without_spectral", True, (1, 1, 1, 0, 1, 0)),
    )
    if compare_hierarchy:
        arms = (
            ("conditioned_wings", True, all_features),
            ("gaussian_start_wings", True, all_features),
            ("hierarchical_core", False, all_features),
            ("hierarchical_wings", True, all_features),
        )
    for name, wings, features_kept in arms:
        hierarchy = name.startswith("hierarchical_")
        gaussian_start = hierarchy or name == "gaussian_start_wings"
        feature_mask = pixels.new_tensor(features_kept)
        torch.manual_seed(SEED)
        model = EmpiricalNeuralPSF(
            knot_shape=(15, 15),
            oversampling=2,
            hidden_features=24,
            condition_features=6,
            wing_knot_shape=(7, 7) if wings else None,
            wing_knot_spacing=3.5,
            initial_wing_fraction=0.06,
            **({"initial_core_sigma": 1.1} if gaussian_start else {}),
            **({"detector_count": len(CHIPS)} if hierarchy else {}),
        ).to(device)
        optim = torch.optim.Adam(model.parameters(), lr=0.022)
        gen = torch.Generator().manual_seed(SEED + 15)
        for _ in range(steps):
            batch = torch.randperm(training[0].shape[0], generator=gen)[:20].to(device)
            phase, features, _, _, counts, invvar, chips, _, sky_prior = [
                v[batch] for v in training
            ]
            estimate = predict(
                model,
                pixels,
                phase,
                features,
                feature_mask,
                chips if hierarchy else None,
            )
            _, chi2 = profile(estimate, counts, invvar, sky_prior)
            optim.zero_grad()
            objective = chi2.mean()
            if hierarchy:
                objective = objective + 0.01 * model.detector_deviation_penalty()
            objective.backward()
            optim.step()
        result[name] = {
            split: score(model, pixels, data, feature_mask, hierarchy=hierarchy)
            for split, data in withheld.items()
        }
    return {
        "case": "synthetic-forced-crowded-mosaic",
        "seed": SEED,
        "device": str(device),
        "steps": steps,
        "subject": identify_subject(),
        "aperture_radii_native_px": RADII,
        "train_visits": TRAIN,
        "holdouts": HOLD,
        **(
            {"blank_sky_pixels_per_patch": blank_sky_pixels} if blank_sky_pixels else {}
        ),
        **(
            {"detector_jumps": detector_jumps, "detector_deviation_penalty": 0.01}
            if compare_hierarchy
            else {}
        ),
        "methods": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compare-hierarchy", action="store_true")
    parser.add_argument("--detector-jumps", action="store_true")
    parser.add_argument("--blank-sky-pixels", type=int, default=0)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.blank_sky_pixels < 0:
        parser.error("--blank-sky-pixels must be nonnegative")
    args.out.write_text(
        json.dumps(
            run(
                torch.device(args.device),
                args.steps,
                compare_hierarchy=args.compare_hierarchy,
                detector_jumps=args.detector_jumps,
                blank_sky_pixels=args.blank_sky_pixels,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
