"""Cross missing neighbors and PSF wings with sky sharing on controlled pixels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

from benchmarks.bench_psf_stellar_shape import pixels
from torchsky.map.operators.stellar_photometry import profile_scene_background
from torchsky_harness.subject import identify_subject, sha256


def experiment(data, scene, weight, visit, chip):
    """Same source templates, known corrections and weights in all sky fits."""

    def fit(matrix, y, root):
        return torch.linalg.lstsq(
            matrix * root[..., None], (root * y)[..., None], driver="gels"
        ).solution[..., 0]

    visits = torch.nn.functional.one_hot(visit).to(data)
    detectors = torch.nn.functional.one_hot(chip).to(data)
    shared = torch.cat((visits, detectors[:, 1:]), 1)
    root = weight.sqrt()
    ones = torch.ones_like(data)[..., None]

    def profile(x):
        result = profile_scene_background(
            data,
            scene,
            x[:, None, :].expand(-1, data.shape[1], -1),
            inverse_variance=weight,
        )
        return result.scene[:, 0], x @ result.background

    def flux(background):
        return fit(scene, data - background[:, None], root)[:, 0]

    # Estimate the sky from one source-subtracted image without projecting
    # the sky design. Refit fluxes once, as a control for incomplete iteration.
    initial = fit(scene, data, root)
    residual = data - (scene @ initial[..., None])[..., 0]
    info = weight.sum(1)
    estimate = (residual * weight).sum(1) / info
    naive = shared @ fit(shared, estimate, info.sqrt())
    local = fit(torch.cat((scene, ones), 2), data, root)
    independent = torch.einsum("bi,bj->bij", visits, detectors).flatten(1)
    return dict(
        per_patch=(local[:, 0], local[:, -1]),
        single_residual_pass=(flux(naive), naive),
        visit=profile(visits),
        detector_visit=profile(independent),
        visit_plus_detector=profile(shared),
    )


def learn_wings(data, core, weight, sky_design, templates):
    """Fit one wing fraction and scale, profiling all local fluxes and shared sky."""

    def solve(params):
        fraction, scale = params
        a = core + fraction * (templates(scale) - core)
        fit = profile_scene_background(data, a, sky_design, inverse_variance=weight)
        return fit, a

    def objective(params):
        fit, a = solve(params)
        # At the optimum in flux and sky their derivatives drop out of
        # d chi2. Only the two template derivatives remain.
        residual = (
            (a @ fit.scene[..., None]).squeeze(-1) + sky_design @ fit.background - data
        )
        fraction, scale = params
        step = np.cbrt(np.finfo(float).eps) * scale
        width = (templates(scale + step) - templates(scale - step)) / (2 * step)
        gradient = 2 * (weight * residual)[..., None] * fit.scene[:, None, :]
        jac = [
            (gradient * d).sum().item()
            for d in (templates(scale) - core, fraction * width)
        ]
        return fit.chi2.mean().item(), np.asarray(jac) / len(data)

    result = minimize(
        objective,
        [0.03, 2.0],
        jac=True,
        bounds=[(0.0, 1.0), (1.0, 8.0)],
        method="L-BFGS-B",
        options={"ftol": 1e-13, "gtol": 1e-8},
    )
    if not result.success:
        raise ValueError(result.message)
    fit, _ = solve(result.x)
    return result.x, fit.background, result.nfev


def locate_companion(data, center, sigma, primary):
    """Forced binary search, with one common offset across two ordered visits.

    Keep oracle weights out of discovery. Profile a free primary and constant
    sky per visit, and score a common positive secondary flux. The coarse
    grid covers the stamp interior. Refine only its best peak to 1/32 pixel.
    """
    pairs = len(center) // 2
    if len(center) != 2 * pairs:
        raise ValueError("expected two matching visits")
    q, _ = np.linalg.qr(np.stack((primary, np.ones_like(primary)), axis=2))
    residual = data - (q @ (q.transpose(0, 2, 1) @ data[..., None]))[..., 0]
    offset = np.zeros((pairs, 2))
    for level in range(6):
        radius = 8 if not level else 1
        grid = np.arange(-radius, radius + 1) / 2**level
        steps = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
        for start in range(0, pairs, 16):
            rows = np.arange(start, min(start + 16, pairs))
            both = np.r_[rows, rows + pairs]
            delta = offset[rows, None, :] + steps
            xy = center[both, None] + np.tile(delta, (2, 1, 1))
            widths = np.broadcast_to(sigma[both, None], xy.shape)
            p = pixels(xy.reshape(-1, 2), widths.reshape(-1, 2)).reshape(
                len(both), len(steps), -1
            )
            projection = p @ q[both]
            info = (p**2).sum(2) - (projection**2).sum(2)
            raw = (p @ residual[both, :, None])[..., 0]
            numerator = raw.reshape(2, len(rows), -1).sum(0)
            denom = info.reshape(2, len(rows), -1).sum(0)
            score = np.divide(
                numerator,
                np.sqrt(np.maximum(0.0, denom)),
                out=np.full_like(denom, -np.inf),
                where=(denom > 0) & np.any(delta != 0, axis=2),
            )
            offset[rows] = delta[np.arange(len(rows)), score.argmax(1)]
    return np.tile(offset, (2, 1))


def trial(seed=823592, per_detector=32):
    if per_detector < 2 or per_detector % 2:
        raise ValueError("expected equal calibration and validation halves")
    rng = np.random.default_rng(seed)
    n_ccd = 8
    distinct = per_detector * n_ccd
    n = 2 * distinct
    visit = torch.arange(2).repeat_interleave(distinct)
    chip = torch.arange(n_ccd).repeat_interleave(per_detector).repeat(2)
    # Repeat the stars with a dither. Each fitted flux stays independent.
    center = rng.uniform(-0.5, 0.5, (n, 2))
    angle = np.tile(rng.uniform(0, 2 * np.pi, distinct), 2)
    secondary = center + 5 * np.stack((np.cos(angle), np.sin(angle)), axis=1)
    sigma = rng.uniform(1.4, 2.1, (n, 2))

    def templates(scale, rows=slice(None), sources=2, companion=secondary):
        return torch.from_numpy(
            np.stack(
                [
                    pixels(xy[rows], sigma[rows] * scale).reshape(-1, 441)
                    for xy in (center, companion)[:sources]
                ],
                axis=2,
            )
        )

    core = templates(1)
    complete = 0.92 * core + 0.08 * templates(3)
    brightness = torch.from_numpy(
        np.tile(rng.permutation(np.repeat([5000.0, 500000.0], distinct // 2)), 2)
    )
    true_scene = torch.stack([brightness, 0.2 * brightness], dim=1)
    signal = (complete @ true_scene[..., None])[..., 0]
    y, x = np.mgrid[-10:11, -10:11]
    known = torch.from_numpy((400 + 0.4 * x - 0.3 * y).ravel())
    sky = (
        torch.tensor([18.0, 28.0], dtype=torch.float64)[visit]
        + torch.linspace(-6.0, 6.0, n_ccd, dtype=torch.float64)[chip]
    )
    mean = known + sky[:, None] + signal
    observed = torch.from_numpy(
        rng.poisson(mean.numpy()) + rng.normal(0, 5, mean.shape)
    )
    data = observed - known
    # Oracle variances isolate the design mismatch. All arms get identical
    # weights, including the companion photon noise, independent of noise draws.
    w = (mean + 25).reciprocal()
    summary = {}
    for name, model in (
        ("complete", complete),
        ("missing_wings", core),
        ("missing_neighbor", complete[:, :, :1]),
        ("missing_both", core[:, :, :1]),
    ):
        predictions = experiment(data, model, w, visit, chip)
        # Independent direct solve after subtraction of the true sky.
        oracle = [
            np.linalg.lstsq(a * b[:, None], z * b, rcond=None)[0][0]
            for a, b, z in zip(
                model.numpy(),
                w.sqrt().numpy(),
                (data - sky[:, None]).numpy(),
                strict=True,
            )
        ]
        predictions["known_sky"] = (torch.tensor(oracle), sky)
        scores = {}
        for policy, (fitted, background) in predictions.items():
            error = fitted / brightness - 1
            metrics = dict(
                sky_bias_electron=float((background - sky).mean()),
                sky_rms_electron=float((background - sky).square().mean().sqrt()),
            )
            for value in (5000, 500000):
                diff = error[brightness == value]
                metrics[str(value)] = dict(
                    count=len(diff),
                    bias_fraction=float(diff.mean()),
                    rms_fraction=float(diff.square().mean().sqrt()),
                )
            scores[policy] = metrics
        summary[name] = scores

    # Keep both visits to any given star on the same side of the split.
    train = np.arange(n) % 2 == 0
    test = ~train
    design = torch.cat(
        (torch.nn.functional.one_hot(visit), torch.nn.functional.one_hot(chip)[:, 1:]),
        dim=1,
    ).to(data)
    shared = design[train, None, :].expand(-1, data.shape[1], -1)
    transfer = {}
    found = center + locate_companion(
        data.numpy(), center, sigma, core[:, :, 0].numpy()
    )
    for key, sources, position in (
        ("with_neighbor", 2, secondary),
        ("missing_neighbor", 1, None),
        ("searched_neighbor", 2, found),
        ("searched_estimated_variance", 2, found),
    ):
        initial = templates(1, sources=sources, companion=position)
        weights = w
        if key == "searched_estimated_variance":
            # Fit each patch independently. Freeze model-based variances
            # before the shared fit, with no use of simulated expectations.
            preliminary = torch.cat((initial, torch.ones_like(initial[..., :1])), dim=2)
            estimates = torch.linalg.lstsq(
                preliminary, data[..., None], driver="gels"
            ).solution
            counts = known + (preliminary @ estimates).squeeze(-1)
            weights = (counts.clamp_min(0) + 25).reciprocal()
        params, learned_sky, evaluations = learn_wings(
            data[train],
            initial[train],
            weights[train],
            shared,
            lambda scale, count=sources, xy=position: templates(
                scale, train, count, xy
            ),
        )
        frac, scale = params
        learned = initial[test] + frac * (
            templates(scale, test, sources, position) - initial[test]
        )
        checks = {}
        for name, a in (
            ("core", initial),
            ("learned", None),
            (
                "true_psf",
                0.92 * initial
                + 0.08 * templates(3, sources=sources, companion=position),
            ),
        ):
            if a is None:
                model = learned
                coef = learned_sky
            else:
                model = a[test]
                coef = profile_scene_background(
                    data[train], a[train], shared, inverse_variance=weights[train]
                ).background
            background = design[test] @ coef
            root = weights[test].sqrt()
            fitted = torch.linalg.lstsq(
                model * root[..., None],
                ((data[test] - background[:, None]) * root)[..., None],
                driver="gels",
            ).solution[:, 0, 0]
            err = fitted / brightness[test] - 1
            checks[name] = dict(
                sky_rms_electron=float((background - sky[test]).square().mean().sqrt()),
                **{
                    str(value): dict(
                        count=int((brightness[test] == value).sum()),
                        rms_fraction=float(
                            err[brightness[test] == value].square().mean().sqrt()
                        ),
                        bias_fraction=float(err[brightness[test] == value].mean()),
                    )
                    for value in (5000, 500000)
                },
            )
        transfer[key] = dict(
            fraction=frac,
            width_ratio=scale,
            evaluations=evaluations,
            scores=checks,
        )
    distances = np.linalg.norm(found - secondary, axis=1)
    transfer["searched_neighbor"]["offset_error_pixel"] = {
        str(value): dict(median=float(np.median(d)), p90=float(np.quantile(d, 0.9)))
        for value in (5000, 500000)
        if (d := distances[test & (brightness.numpy() == value)]).size
    }
    return dict(
        seed=seed,
        detectors=n_ccd,
        visits=2,
        patches=n,
        per_detector=per_detector,
        scope="Simulated stress test with true primary geometry. All but searched_estimated_variance use oracle noise weights for flux and sky. Finite 21x21 flux convention. Independent fitted fluxes. Known sky plane removed in every fit. Remaining sky is additive in visit and detector.",
        psf="92% integrated Gaussian plus 8% three times wider, per component normalized on the stamp.",
        companion="20 percent of primary, five pixels from primary",
        scores=summary,
        transfer=transfer,
        split="Even-index stars for shared wing and sky calibration, odd for independent flux fits, both visits kept together. True PSF family and core supplied. Search assumes one companion per primary, only its position and flux are unknown.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    subject = identify_subject()
    source = Path(subject["import_path"]).parent / "map/operators/stellar_photometry.py"
    report = dict(
        subject=subject,
        script_sha256=sha256(Path(__file__)),
        pixels_sha256=sha256(Path(__file__).with_name("bench_psf_stellar_shape.py")),
        stellar_photometry_sha256=sha256(source),
        **trial(),
    )
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
