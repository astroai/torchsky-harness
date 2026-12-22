"""Calibration-only fit variants for the real MegaCam PSF ablation."""

from __future__ import annotations

import numpy as np
import torch
from torchsky.map.operators.empirical_psf import EmpiricalNeuralPSF

from .bench_psf_megacam_focal_plane import CCD_IDS, FOCAL_SIZE, XY

_MODEL_SEED = 30514
_BATCH_SEED = 2431
_BATCH_SIZE = 64
_MODEL_LR = 0.016
_CENTRE_LR = 0.01
_CENTRE_SIGMA_PX = 0.15
_DETECTOR_PENALTY = 1e-7
_HUBER_SIGMA = 3.0
_HUBER_REFITS = 4


def _profile_flux_sky(profile, data, weights, sky, sky_precision):
    """Solve weighted least squares for nonnegative flux and a signed constant sky.

    The optional independent sky observation has a zero entry in the flux
    column. Its precision is zero for stars without a sky anchor.
    """
    axes = (-2, -1)
    total_precision = weights.sum(axes) + sky_precision
    # Subtract an arbitrary reference before taking the weighted mean. This
    # preserves an exact zero centred profile for a constant flux column.
    sky_profile = -profile[:, 0, 0]
    shifted_profile = profile + sky_profile[:, None, None]
    mean_profile = (
        (weights * shifted_profile).sum(axes) + sky_precision * sky_profile
    ) / total_precision
    mean_data = ((weights * data).sum(axes) + sky_precision * sky) / total_precision
    centred_profile = shifted_profile - mean_profile[:, None, None]
    centred_sky_profile = sky_profile - mean_profile
    centred_data = data - mean_data[:, None, None]
    information = (weights * centred_profile.square()).sum(axes)
    information = information + sky_precision * centred_sky_profile.square()
    covariance = (weights * centred_profile * centred_data).sum(axes)
    covariance = covariance + sky_precision * centred_sky_profile * (sky - mean_data)
    # A flat PSF with no external sky does not identify the flux. Use the
    # zero-flux solution, which leaves the full constant term in the sky.
    identifiable = information > 0
    flux = (
        torch.where(identifiable, covariance, 0)
        / torch.where(identifiable, information, 1)
    ).clamp_min(0)
    return flux, mean_data - flux * (mean_profile - sky_profile)


def _calibration_terms(profile, data, weights, sky, sky_precision, robust):
    # The least-squares solution profiles out the nuisance parameters. The
    # robust arm repeats that solve with Huber weights from calibrated noise
    # units. Differentiate the final pixel objective at the profiled values.
    std_inverse = weights.sqrt()
    with torch.no_grad():
        flux, background = _profile_flux_sky(profile, data, weights, sky, sky_precision)
        if robust:
            for _ in range(_HUBER_REFITS):
                residual = (
                    data - flux[:, None, None] * profile - background[:, None, None]
                )
                scale = (residual.abs() * std_inverse).clamp_min(_HUBER_SIGMA)
                flux, background = _profile_flux_sky(
                    profile, data, weights * (_HUBER_SIGMA / scale), sky, sky_precision
                )

    residual = data - flux[:, None, None] * profile - background[:, None, None]
    standardized = residual * std_inverse
    squared = standardized.square()
    outliers = standardized.abs() > _HUBER_SIGMA
    pixel_cost = (
        torch.where(
            outliers, 2 * _HUBER_SIGMA * standardized.abs() - _HUBER_SIGMA**2, squared
        )
        if robust
        else squared
    )
    anchor_cost = (background - sky).square() * sky_precision
    weighted_cost = pixel_cost.sum((-2, -1)) + anchor_cost
    return weighted_cost, squared.sum((-2, -1)), outliers.sum()


def _locations(rows, device):
    focal = np.stack([row["focal"] for row in rows]) / FOCAL_SIZE * 2 - 1
    colour = (np.array([row["colour"] for row in rows]) - 1.1) / 1.5
    condition = torch.as_tensor(
        np.column_stack((focal, colour)), dtype=torch.float32, device=device
    )
    centres = torch.as_tensor(
        np.stack([row["centre"] for row in rows]), dtype=torch.float32, device=device
    )
    detector = torch.tensor([CCD_IDS.index(row["ccd"]) for row in rows], device=device)
    return condition, centres, detector


def _calibration_data(rows, device, use_sky_anchor):
    stamp = torch.as_tensor(
        np.stack([row["stamp"] for row in rows]), dtype=torch.float32, device=device
    )
    variance = torch.as_tensor(
        np.stack([row["variance"] for row in rows]), dtype=torch.float32, device=device
    )
    if stamp.shape != variance.shape or stamp.shape[1:] != XY.shape[:2]:
        raise ValueError(
            "calibration stamps and variances must have the registered MegaCam shape"
        )
    valid = torch.isfinite(stamp) & torch.isfinite(variance) & (variance > 0)
    precision = torch.where(valid, variance, 1).reciprocal()
    valid = valid & torch.isfinite(precision)
    if not bool(valid.flatten(1).any(dim=1).all()):
        raise ValueError("every calibration star must have valid pixels")
    anchors = [row.get("sky_anchor") if use_sky_anchor else None for row in rows]
    sky_value, sky_variance = torch.tensor(
        [(0.0, 0.0) if anchor is None else anchor for anchor in anchors],
        dtype=torch.float32,
        device=device,
    ).T
    valid_sky = (
        torch.isfinite(sky_value) & torch.isfinite(sky_variance) & (sky_variance > 0)
    )
    sky_precision = torch.where(valid_sky, sky_variance, 1).reciprocal()
    valid_sky = valid_sky & torch.isfinite(sky_precision)
    return (
        torch.where(valid, stamp, 0),
        torch.where(valid, precision, 0),
        torch.where(valid_sky, sky_value, 0),
        torch.where(valid_sky, sky_precision, 0),
    )


def fit_ablation(
    training,
    reserved,
    *,
    device,
    steps,
    detector_offsets=False,
    wings=False,
    sky_anchor=False,
    refine_centres=False,
    robust=False,
    centre_warmup_steps=0,
):
    """Fit the registered spline control and return held stamps in row order.

    Centroid offsets are calibration-star parameters in native (x, y) pixels.
    Held predictions depend only on the supplied locations and colours.
    """
    if not training or not reserved or steps < 1:
        raise ValueError(
            "the ablation needs calibration stars, held stars and positive steps"
        )
    if not 0 <= centre_warmup_steps < steps or (
        centre_warmup_steps and not refine_centres
    ):
        raise ValueError(
            "centroid warm-up needs refinement and must be shorter than the fit"
        )
    device = torch.device(device)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(_MODEL_SEED)
        model = EmpiricalNeuralPSF(
            knot_shape=(23, 23),
            oversampling=2,
            hidden_features=24,
            condition_features=3,
            initial_core_sigma=1.5,
            detector_count=len(CCD_IDS) if detector_offsets else 0,
            wing_knot_shape=(7, 7) if wings else None,
            wing_knot_spacing=2.5,
            initial_wing_fraction=0.03,
        ).to(device)
    pixels = torch.as_tensor(XY, dtype=torch.float32, device=device)

    def render(condition, centres, detectors):
        return model(
            pixels,
            centres[:, None, None, :],
            condition=condition[:, None, None, :],
            detector_index=detectors[:, None, None] if detector_offsets else None,
        )

    train_locations = _locations(training, device)
    data = _calibration_data(training, device, sky_anchor)
    pixel_precision = data[1].sum((-2, -1))
    parameters = [{"params": list(model.parameters()), "lr": _MODEL_LR}]
    centre_delta = torch.zeros_like(train_locations[1], requires_grad=refine_centres)
    if refine_centres:
        parameters.append({"params": [centre_delta], "lr": _CENTRE_LR})
    optimizer = torch.optim.Adam(parameters)

    def calibration(indices, *, update_centres=True):
        condition, centres, detector = (array[indices] for array in train_locations)
        delta = centre_delta[indices]
        if not update_centres:
            delta = delta.detach()
        profile = render(condition, centres + delta, detector)
        cost, chi2, outliers = _calibration_terms(
            profile, *(array[indices] for array in data), robust
        )
        # Both the nuisance objective and the Gaussian registration prior are
        # in chi-square units before applying the matched per-star weighting.
        centre_cost = (delta / _CENTRE_SIGMA_PX).square().sum(-1)
        precision = pixel_precision[indices]
        return (cost + centre_cost) / precision, cost / precision, chi2.sum(), outliers

    generator = torch.Generator().manual_seed(_BATCH_SEED)
    batches = iter(())
    detector_penalty = _DETECTOR_PENALTY if detector_offsets else 0.0
    for step in range(steps):
        indices = next(batches, None)
        if indices is None:
            order = torch.randperm(len(training), generator=generator).to(device)
            batches = iter(order.split(_BATCH_SIZE))
            indices = next(batches)
        objective, _, _, _ = calibration(
            indices, update_centres=step >= centre_warmup_steps
        )
        loss = objective.mean() + detector_penalty * model.detector_deviation_penalty()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        calibration_batch_scores = []
        for indices in torch.arange(len(training), device=device).split(_BATCH_SIZE):
            _, cost, chi2, outliers = calibration(indices)
            calibration_batch_scores.append((cost.sum(), chi2, outliers))
        final_cost, chi2, outliers = (
            torch.stack(values).sum().item()
            for values in zip(*calibration_batch_scores, strict=True)
        )
        valid_pixels = int(torch.count_nonzero(data[1]).item())
        registered_sky_anchors = int(torch.count_nonzero(data[3]).item())
        shifts = torch.linalg.vector_norm(centre_delta, dim=-1).cpu().numpy()
        held_locations = _locations(reserved, device)
        output = np.concatenate(
            [
                render(*batch).cpu().numpy()
                for batch in zip(
                    *(x.split(_BATCH_SIZE) for x in held_locations), strict=True
                )
            ]
        )

    return output, {
        "steps": steps,
        "device": str(device),
        "calibration_stars": len(training),
        "calibration_pixels": valid_pixels,
        "calibration_loss": final_cost / len(training),
        "calibration_chi_square_per_pixel": chi2 / valid_pixels,
        "batch_seed": _BATCH_SEED,
        "model_seed": _MODEL_SEED,
        "batch_size": _BATCH_SIZE,
        "model_learning_rate": _MODEL_LR,
        "core_start_sigma_px": 1.5,
        "detector_offsets": detector_offsets,
        "detector_penalty": detector_penalty,
        "wing_grid": [7, 7, 2.5] if wings else None,
        "initial_wing_fraction": 0.03 if wings else None,
        "sky_anchor_enabled": sky_anchor,
        "calibration_sky_anchors": registered_sky_anchors,
        "centres_refined": refine_centres,
        "centre_warmup_steps": centre_warmup_steps,
        "centre_learning_rate": _CENTRE_LR if refine_centres else None,
        "centre_tether_sigma_px": _CENTRE_SIGMA_PX if refine_centres else None,
        "centre_shift_median_px": float(np.median(shifts)),
        "centre_shift_p90_px": float(np.quantile(shifts, 0.90)),
        "centre_shift_max_px": float(shifts.max()),
        "held_centres": "registered",
        "robust_huber_sigma": _HUBER_SIGMA if robust else None,
        "robust_refits": _HUBER_REFITS if robust else 0,
        "calibration_huber_downweighted_fraction": outliers / valid_pixels
        if robust
        else None,
    }
