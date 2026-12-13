"""Calibration-only interventions for the installed empirical neural response."""

from __future__ import annotations

from time import perf_counter

import numpy as np
import torch
from torchsky.map.operators.empirical_psf import EmpiricalNeuralPSF
from torchsky.map.operators.stellar_photometry import stellar_shape_modes


def amplitude(p, y, precision, *, uniform, robust):
    """Profile one amplitude per stamp, independently of any other exposure."""
    axes = (-2, -1)
    base = torch.ones_like(p) if uniform else precision
    effective = base
    for _ in range(3 if robust else 1):
        flux = (
            (p * y * effective).sum(axes) / (p.square() * effective).sum(axes)
        ).clamp_min(0)
        if robust:
            z = (flux[:, None, None] * p - y) * precision.sqrt()
            effective = base * (3.0 / z.abs().clamp_min(3.0))
    return flux, effective


@torch.no_grad()
def centre_update(p, y, weights):
    """Solve simultaneous amplitude and displacement, staying within half a pixel per step."""
    shift = stellar_shape_modes(p)[:, :2]
    design = torch.cat((p[:, None], shift), dim=1).flatten(2).mT
    root = weights.flatten(1).sqrt()
    coeff = torch.linalg.lstsq(
        design * root[..., None], (y.flatten(1) * root)[..., None], driver="gels"
    ).solution[..., 0]
    flux = coeff[:, :1]
    step = coeff[:, 1:] / torch.where(flux > 0, flux, torch.ones_like(flux))
    radius = torch.linalg.vector_norm(step, dim=1, keepdim=True)
    return torch.where(flux > 0, step / (2 * radius).clamp_min(1), 0)


def features(xy, exposures):
    """Quadratic field on zero-based DECam x,y, with a two-visit indicator."""
    x, y = (xy / xy.new_tensor([1024, 2048]) - 1).unbind(-1)
    terms = [x, y, (3 * x.square() - 1) / 2, x * y, (3 * y.square() - 1) / 2]
    return torch.stack(
        terms + [exposures.to(x.dtype), 1 - exposures.to(x.dtype)], dim=-1
    )


def train(
    groups,
    *,
    local,
    refine,
    uniform=False,
    robust=True,
    taper=False,
    epochs=20,
    batch_size=192,
    device="cpu",
):
    """Compare fixed and updated phases for a common model with or without local trends."""
    keys = sorted(groups)
    visits = sorted({k[0] for k in keys})
    chips = sorted({k[1] for k in keys})
    if len(visits) != 2 or set(keys) != {(v, c) for v in visits for c in chips}:
        raise ValueError("expected a complete two-visit detector roster")

    def stack(name):
        return np.concatenate([groups[key][name] for key in keys])

    def tensor(value):
        return torch.as_tensor(value, dtype=torch.float32, device=device)

    lengths = [len(groups[k]["held"]) for k in keys]
    held = stack("held")
    if not held.any() or held.all() or epochs < 2 or batch_size < 1:
        raise ValueError("invalid split or training budget")
    rows = torch.as_tensor(np.flatnonzero(~held), device=device)
    test = torch.as_tensor(np.flatnonzero(held), device=device)
    vid, ccd = (
        torch.as_tensor(np.repeat(codes, lengths), dtype=torch.long, device=device)
        for codes in (
            [visits.index(k[0]) for k in keys],
            [chips.index(k[1]) for k in keys],
        )
    )
    xy = stack("xy")
    phase = tensor(xy - np.rint(xy))
    offsets = torch.zeros_like(phase)
    context = features(tensor(xy), vid)
    detector = ccd + len(chips) * vid
    data = tensor(np.concatenate([groups[k]["mesh"][~groups[k]["held"]] for k in keys]))
    precision = tensor(
        np.concatenate([groups[k]["weight"][~groups[k]["held"]] for k in keys])
    )
    flux = data.sum((-2, -1))
    if not bool(
        torch.isfinite(data).all()
        & torch.isfinite(precision).all()
        & (precision > 0).all()
        & (flux > 0).all()
    ):
        raise ValueError("invalid training pixels")
    width = data.shape[-1]
    if data.shape[-2] != width or width % 2 != 1:
        raise ValueError("expected odd square stamps")
    axis = torch.arange(width, device=device, dtype=data.dtype) - width // 2
    floor = (precision.rsqrt().flatten(1).median(1).values / flux).median() / len(
        rows
    ) ** 0.5
    median = (data / flux[:, None, None]).median(0).values.clamp_min(floor)
    knots = 2 * width - 1
    reference = torch.nn.functional.interpolate(
        median[None, None], size=(knots, knots), mode="bilinear", align_corners=True
    )[0, 0]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(781)
        model = EmpiricalNeuralPSF(
            knot_shape=(knots, knots),
            oversampling=2,
            hidden_features=32,
            reference_mass_yx=reference.cpu(),
            condition_features=context.shape[-1],
            detector_count=len(chips) * 2,
            detector_feature_indices=(0, 1, 2, 3, 4) if local else (),
        ).to(device)

    def render(idx):
        return model.pixel_grid(
            axis,
            axis,
            phase[idx] + offsets[idx],
            condition=context[idx],
            detector_index=detector[idx],
        )

    optimizer = torch.optim.Adam(model.parameters(), lr=0.0015)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    generator = torch.Generator().manual_seed(8091)
    losses = []
    start = perf_counter()
    for epoch in range(epochs):
        total = data.new_zeros(())
        for batch in torch.randperm(len(rows), generator=generator).split(batch_size):
            batch = batch.to(device)
            idx = rows[batch]
            p = render(idx)
            y = data[batch]
            w = precision[batch]
            with torch.no_grad():
                f, effective = amplitude(p, y, w, uniform=uniform, robust=robust)
                if refine and epoch >= epochs // 2:
                    offsets[idx] += centre_update(
                        p, y, effective * p if taper else effective
                    )
            residual = p * f[:, None, None] - y
            if robust:
                penalty = torch.nn.functional.huber_loss(
                    residual * w.sqrt(),
                    torch.zeros_like(y),
                    reduction="none",
                    delta=3.0,
                )
                # Keep the clipping threshold in noise units even for unit weights.
                penalty = penalty / w if uniform else penalty
            else:
                penalty = residual.square() if uniform else residual.square() * w
            power = y.square() if uniform else y.square() * w
            cost = penalty.sum((-2, -1)) / power.sum((-2, -1))
            loss = cost.mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(batch)
        decay.step()
        losses.append(float(total / len(rows)))
    with torch.no_grad():
        pred = torch.cat([render(i).cpu() for i in test.split(batch_size)]).numpy()
    if (
        not np.isfinite(pred).all()
        or not np.isfinite(losses).all()
        or offsets[test].any()
    ):
        raise ValueError("nonfinite model or held centres changed")
    radii = torch.linalg.vector_norm(offsets[rows], dim=1).cpu().numpy()
    ends = np.cumsum([int(groups[k]["held"].sum()) for k in keys])
    return dict(zip(keys, np.split(pred, ends[:-1]), strict=True)), dict(
        training=len(rows),
        held=len(test),
        epochs=epochs,
        batch_size=batch_size,
        losses=losses,
        local=local,
        refine=refine,
        uniform=uniform,
        robust=robust,
        taper=taper,
        parameters=sum(p.numel() for p in model.parameters()),
        shift_pixels_q50_q90_q99_max=np.quantile(radii, [0.5, 0.9, 0.99, 1.0]).tolist(),
        seconds=perf_counter() - start,
    )
