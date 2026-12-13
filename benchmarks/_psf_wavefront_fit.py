"""Fit a shared optical-path field with torchsky's coherent propagator."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torchsky.map.operators.waveoptics import fraunhofer_image
from torchsky_harness.subject import identify_subject


def _project_pupil_residual(correction, mask, basis):
    """Remove piston and modeled pupil modes from each residual OPD map."""
    illuminated = correction[:, mask]
    projected = correction.new_zeros(correction.shape)
    projected[:, mask] = illuminated - (illuminated @ basis) @ basis.T
    return projected


def fit_wavefront(
    data,
    steps,
    *,
    pixel_samples,
    stamp_size,
    seed,
    residual,
    polish_steps=0,
    staged=False,
):
    """Fit on calibration stars and predict on the remaining field positions."""
    xy, weights, wave, stars, pupil = (
        torch.from_numpy(data[key])
        for key in ("positions", "weights", "wave_um", "train", "pupil")
    )
    pupil_size = pupil.shape[-1]
    axis = torch.linspace(-1, 1, pupil_size, dtype=pupil.dtype)
    py, px = torch.meshgrid(axis, axis, indexing="ij")
    mask = pupil.bool()
    powers = [(i, degree - i) for degree in range(5) for i in range(degree + 1)]
    raw_basis = torch.stack([px[mask] ** i * py[mask] ** j for i, j in powers], dim=1)
    # Piston is unobservable. Scale the orthogonal basis to unit pupil RMS.
    pupil_basis = torch.linalg.qr(raw_basis).Q
    orthogonal = pupil_basis[:, 1:].T * mask.sum().sqrt()
    modes = pupil.new_zeros(len(orthogonal), *pupil.shape)
    modes[:, mask] = orthogonal
    u, v = xy.unbind(-1)
    spatial = torch.stack((torch.ones_like(u), u, v, u.square(), u * v, v.square()), -1)
    torch_rng = torch.Generator().manual_seed(seed)
    # Perturb the in-focus phase to start away from the sign symmetry.
    coefficients = torch.nn.Parameter(
        0.015 * torch.randn((spatial.shape[1], len(modes)), generator=torch_rng)
    )
    correction = torch.nn.Parameter(pupil.new_zeros(spatial.shape[1], *pupil.shape))
    half = stamp_size * pixel_samples // 2
    nodes = []
    for size, wavelength in zip(data["phase_size"], wave, strict=True):
        width = int(size)
        pad = (width - pupil_size) // 2
        region = slice(
            width // 2 - half, width // 2 - half + stamp_size * pixel_samples
        )
        nodes.append((pad, region, F.pad(pupil, (pad,) * 4), wavelength * 1e-6))

    def residual_maps():
        if staged:
            return _project_pupil_residual(correction, mask, pupil_basis)
        return correction

    def render(index, use_residual, spatial_terms=6):
        maps = torch.einsum("fm,myx->fyx", coefficients[:spatial_terms], modes)
        if use_residual:
            maps = maps + residual_maps()
        if spatial_terms == 1:
            # A constant field needs one diffraction calculation per wavelength.
            opd_m = maps * 1e-6
        else:
            opd_m = (
                torch.einsum("nf,fyx->nyx", spatial[index, :spatial_terms], maps) * 1e-6
            )
        combined = pupil.new_zeros((len(index), stamp_size, stamp_size))
        for q, (pad, region, padded_pupil, wavelength) in enumerate(nodes):
            intensity = fraunhofer_image(
                padded_pupil,
                F.pad(opd_m, (pad,) * 4),
                wavelength,
                pupil_pitch_m=1.2 / pupil_size,
            ).intensity[..., region, region]
            detector = intensity.reshape(
                len(opd_m), stamp_size, pixel_samples, stamp_size, pixel_samples
            ).sum((-3, -1))
            combined = combined + weights[index, q, None, None] * (
                detector / detector.sum((-2, -1), keepdim=True)
            )
        return combined

    batch_size = 12
    valid_dy = mask[1:] & mask[:-1]
    valid_dx = mask[:, 1:] & mask[:, :-1]
    rng = np.random.default_rng(seed)
    warmup_steps = min(30, steps)
    calibration_batches = np.array_split(
        np.arange(len(stars)), (len(stars) + batch_size - 1) // batch_size
    )

    def residual_penalty():
        maps = residual_maps()
        dy, dx = maps.diff(dim=-2), maps.diff(dim=-1)
        return 8e-5 * (
            dy[:, valid_dy].square().mean() + dx[:, valid_dx].square().mean()
        )

    @torch.no_grad()
    def calibration_mse(use_residual):
        return (
            sum(
                float((render(ids, use_residual) - stars[ids]).square().sum())
                for ids in calibration_batches
            )
            / stars.numel()
        )

    def run_phase(parameters, learning_rate, use_residual, batches, spatial_terms=6):
        optimizer = torch.optim.Adam(parameters, lr=learning_rate)
        for ids in batches:
            mse = (
                (render(ids, use_residual, spatial_terms) - stars[ids]).square().mean()
            )
            objective = mse
            if use_residual:
                # Penalize differences inside the illuminated pupil only.
                objective = objective + residual_penalty()
            optimizer.zero_grad()
            objective.backward()
            optimizer.step()
        return float(mse.detach())

    def batches(count):
        return [rng.choice(len(stars), batch_size, replace=False) for _ in range(count)]

    starts_um = (0.0, -0.07, 0.07)
    focus = (px.square() + py.square())[mask]
    focus = (focus - focus.mean()) / focus.std(correction=0)
    focus_in_basis = (orthogonal @ focus) / mask.sum()
    base = coefficients.detach().clone()
    warmup = batches(warmup_steps)
    linear_batches = batches(warmup_steps if staged else 0)
    physical_batches = batches(steps if staged else 0)
    starts = []
    for focus_um in starts_um:
        with torch.no_grad():
            coefficients.copy_(base)
            if staged:
                coefficients[1:].zero_()
            coefficients[0].add_(focus_um * focus_in_basis)
        initial = run_phase(
            [coefficients], 0.004, False, warmup, spatial_terms=1 if staged else 6
        )
        if staged:
            run_phase([coefficients], 0.004, False, linear_batches, spatial_terms=3)
            initial = run_phase([coefficients], 0.004, False, physical_batches)
        starts.append((calibration_mse(False), coefficients.detach().clone(), initial))
    selected = min(range(len(starts)), key=lambda index: starts[index][0])
    _, selected_coefficients, initial = starts[selected]
    with torch.no_grad():
        coefficients.copy_(selected_coefficients)
    if not staged:
        initial = run_phase([coefficients], 0.004, False, batches(steps))
    final = (
        run_phase([coefficients, correction], 0.001, True, batches(steps))
        if residual
        else None
    )
    calibration_before = calibration_mse(residual)
    if polish_steps:
        scale = max(calibration_before, torch.finfo(stars.dtype).eps)
        parameters = [coefficients, correction] if residual else [coefficients]
        optimizer = torch.optim.LBFGS(
            parameters,
            max_iter=polish_steps,
            line_search_fn="strong_wolfe",
            tolerance_grad=1e-9,
            tolerance_change=1e-12,
        )

        def closure():
            optimizer.zero_grad()
            total = 0.0
            for ids in calibration_batches:
                loss = (render(ids, residual) - stars[ids]).square().sum() / (
                    stars.numel() * scale
                )
                loss.backward()
                total += float(loss.detach())
            if residual:
                penalty = residual_penalty() / scale
                penalty.backward()
                total += float(penalty.detach())
            return total

        optimizer.step(closure)
    with torch.no_grad():
        predictions = torch.cat(
            [
                render(ids, residual)
                for ids in np.array_split(np.arange(len(stars), len(xy)), 4)
            ]
        ).numpy()
    subject = identify_subject()
    metadata = {
        "source": subject["import_path"],
        "version": subject["version"],
        "subject": subject,
        "pupil_modes": "14 non-piston orthogonal polynomial modes through degree four",
        "spatial_degree": 2,
        "smooth_opd_residual": residual,
        "training_mse": [initial, final],
        "focus_initializations_um_rms": starts_um,
        "warmup_steps_per_initialization": warmup_steps,
        **(
            {"warmup_calibration_mse": [loss for loss, _, _ in starts]}
            if not staged
            else {}
        ),
        "selected_initial_focus_um_rms": starts_um[selected],
        "physical_updates": steps,
        "residual_updates": steps if residual else 0,
        "polish_max_iterations": polish_steps,
        "calibration_mse_before_polish": calibration_before,
        "calibration_mse_after_polish": calibration_mse(residual)
        if polish_steps
        else calibration_before,
    }
    if staged:
        metadata.update(
            fit_strategy="staged_spatial_degree_and_orthogonal_residual",
            linear_warmup_steps_per_initialization=warmup_steps,
            physical_updates_per_initialization=steps,
            physical_selection_calibration_mse=[loss for loss, _, _ in starts],
            residual_projected_off_piston_and_polynomial_modes=residual,
        )
    return predictions, metadata
