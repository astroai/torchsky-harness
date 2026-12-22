"""A single empirical ePSF trained on native multi-visit DECam star cutouts."""

from __future__ import annotations

import numpy as np
import torch
from torchsky.map.operators.empirical_psf import EmpiricalNeuralPSF


def _coherent_cost(standardized):
    """Huber loss on disjoint, unit-variance 3x3 sums of whitened pixels."""
    if standardized.shape[-1] % 3 or standardized.shape[-2] % 3:
        raise ValueError("need complete 3x3 blocks")
    pooled = torch.nn.functional.avg_pool2d(standardized, 3, stride=3) * 3
    return 9 * torch.nn.functional.huber_loss(
        pooled, torch.zeros_like(pooled), reduction="none", delta=3.0
    ).sum((-2, -1))


def fit_joint(
    groups,
    *,
    field,
    grid,
    visits,
    detectors,
    device,
    epochs=20,
    batch_size=192,
    coherent=False,
):
    """Predict all reserved rows, using only calibration pixels in the fit."""
    if field not in {"mesh", "plane"} or epochs < 1 or batch_size < 1 or not groups:
        raise ValueError("invalid joint calibration")

    def features(key, rows):
        visit, chip = key
        # Within-detector coordinates, filter and visit. Separate exposures
        # of a given band share that band's indicator but have distinct states.
        loc = rows["xy"] / np.array([1024, 2048]) - 1
        bands = np.eye(4)["griz".index(visits[visit])]
        state = np.eye(len(visits))[list(visits).index(visit)]
        context = np.broadcast_to(
            np.r_[bands, state], (len(loc), len(bands) + len(state))
        )
        return np.column_stack((loc, context)), np.full(len(loc), detectors.index(chip))

    features_by_group = [features(key, value) for key, value in groups.items()]

    def stack(name):
        return np.concatenate([rows[name] for rows in groups.values()])

    def tensor(array):
        return torch.as_tensor(array, dtype=torch.float32, device=device)

    conditions = tensor(np.concatenate([x[0] for x in features_by_group]))
    detector = torch.as_tensor(
        np.concatenate([x[1] for x in features_by_group]),
        device=device,
        dtype=torch.long,
    )
    xy = stack("xy")
    phases = tensor(xy - np.rint(xy))
    held = stack("held")
    train = np.flatnonzero(~held)
    if not len(train) or not held.any():
        raise ValueError("nonempty star partitions required")
    data = tensor(
        np.concatenate([rows[field][~rows["held"]] for rows in groups.values()])
    )
    weights = tensor(
        np.concatenate([rows["weight"][~rows["held"]] for rows in groups.values()])
    )
    if not bool(
        torch.isfinite(data).all() & torch.isfinite(weights).all() & (weights > 0).all()
    ):
        raise ValueError("invalid calibration data")
    axes = (-2, -1)
    flux = data.sum(axes)
    if not bool((flux > 0).all()):
        raise ValueError("nonpositive training aperture flux")
    # A median stack limits the influence of crowded outliers. Use a
    # calibration-only estimate of the uncertainty in a typical stack pixel.
    normalized = data / flux[:, None, None]
    stack_noise = (weights.rsqrt().flatten(1).median(1).values / flux).median() / len(
        train
    ) ** 0.5
    profile = normalized.median(0).values.clamp_min(stack_noise)
    knots = 2 * (len(grid) - 1) + 1
    reference = torch.nn.functional.interpolate(
        profile[None, None], size=(knots, knots), mode="bilinear", align_corners=True
    )[0, 0]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(781)
        model = EmpiricalNeuralPSF(
            knot_shape=(knots, knots),
            oversampling=2,
            hidden_features=32,
            reference_mass_yx=reference.cpu(),
            condition_features=conditions.shape[1],
            detector_count=len(detectors),
        ).to(device)
    pixels = tensor(grid)

    def render(indices):
        return model.pixel_fractions(
            pixels,
            phases[indices, None, None, :],
            condition=conditions[indices, None, None, :],
            detector_index=detector[indices, None, None],
        )

    indices = torch.as_tensor(train, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0015)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    generator = torch.Generator().manual_seed(8091)
    losses = []
    for _ in range(epochs):
        total = data.new_zeros(())
        for batch in torch.randperm(len(train), generator=generator).split(batch_size):
            batch = batch.to(device)
            prediction = render(indices[batch])
            values = data[batch]
            precision = weights[batch]
            with torch.no_grad():
                # Refit the amplitude after downweighting companions and
                # defective pixels. Preserve the independent background.
                effective = precision
                for _ in range(3):
                    amplitude = (
                        (prediction * values * effective).sum(axes)
                        / (prediction.square() * effective).sum(axes)
                    ).clamp_min(0)
                    z = (
                        prediction * amplitude[:, None, None] - values
                    ) * precision.sqrt()
                    effective = precision * (3.0 / z.abs().clamp_min(3.0))
            residual = (
                prediction * amplitude[:, None, None] - values
            ) * precision.sqrt()
            # Equalize approximate signal power across exposures.
            cost = torch.nn.functional.huber_loss(
                residual, torch.zeros_like(residual), reduction="none", delta=3.0
            ).sum(axes)
            if coherent:
                # All training footprints have strictly positive weights.
                # The second scale is a loss term, not independent data.
                cost = cost + _coherent_cost(residual)
            loss = (cost / (values.square() * precision).sum(axes)).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(batch)
        decay.step()
        losses.append(float(total / len(train)))
    with torch.no_grad():
        predicted = torch.cat(
            [
                render(idx).cpu()
                for idx in torch.as_tensor(np.flatnonzero(held), device=device).split(
                    batch_size
                )
            ]
        ).numpy()
    if not np.isfinite(predicted).all() or not np.isfinite(losses).all():
        raise RuntimeError("nonfinite joint ePSF fit")
    ends = np.cumsum([int(row["held"].sum()) for row in groups.values()])
    return dict(zip(groups, np.split(predicted, ends[:-1]), strict=True)), dict(
        training=len(train),
        held=len(predicted),
        epochs=epochs,
        batch_size=batch_size,
        coherent=coherent,
        initial_epoch_loss=losses[0],
        final_epoch_loss=losses[-1],
        stack_noise=float(stack_noise),
    )
