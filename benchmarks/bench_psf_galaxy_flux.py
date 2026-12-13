"""Compare a noise-aware empirical PSF calibration with PSFEx on galaxy flux."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from scipy.optimize import isotonic_regression
from scipy.stats import t
from torchsky.map.operators.empirical_psf import EmpiricalNeuralPSF
from torchsky.map.operators.epsf import _spline_axis

from benchmarks.bench_psf_galaxies import (
    GRID,
    NOISE,
    SEED,
    SIDE,
    SIZE,
    _calibrate,
    _galaxy_fit,
    _neural,
    _photocentres,
    _psf_diagnostics,
    _render,
    _scene,
    _write,
    render_psfex,
)
from torchsky_harness.subject import identify_subject, sha256

OVERSAMPLING = 2
KNOT_RADIUS_PX = 10
OPTIMIZER_ITERATIONS = 400
BLOCK_SIDE = 3
DEVELOPMENT = (SEED, *range(481104, 481112))
METHODS = ("oracle", "psfex", "torchsky_baseline", "torchsky_pooled_wings")
SCIENCE_COLUMNS = (
    "flux",
    "east_mas",
    "north_mas",
    "half_light_radius_arcsec",
    "e1",
    "e2",
)


def wing_reference(observed, noise, oversampling=OVERSAMPLING):
    """Pool faint wing pixels before taking logarithms of the reference mass.

    With fixed aperture flux weights, the variance of the stack is
    noise² / sum(star_flux²).
    One-pixel annuli provide a pooled estimate of the low-S/N radial trend.
    Retain the unsmoothed stack where the local signal supports asymmetry.
    """
    stamps = np.asarray(observed, dtype=float)
    if (
        stamps.ndim != 3
        or stamps.shape[-2:] != GRID.shape[:2]
        or stamps.shape[0] == 0
        or not np.isfinite(stamps).all()
        or not np.isfinite(noise)
        or noise <= 0
    ):
        raise ValueError("expected finite native star stamps and positive sky noise")
    fluxes = stamps.sum((1, 2))
    if np.any(fluxes <= 0):
        raise ValueError("training stars must have positive aperture flux")
    weight = np.dot(fluxes, fluxes)
    stack = np.einsum("i,iyx->yx", fluxes, stamps) / weight
    sigma = noise / np.sqrt(weight)
    radii = np.linalg.norm(GRID, axis=-1)
    annuli = np.rint(radii).astype(int).ravel()
    counts = np.bincount(annuli)
    populated = counts > 0
    counts = counts[populated]
    radius = np.bincount(annuli, weights=radii.ravel())[populated] / counts
    radial_mean = np.bincount(annuli, weights=stack.ravel())[populated] / counts
    radial_mean = isotonic_regression(radial_mean, weights=counts, increasing=False).x
    pooled = np.interp(radii, radius, radial_mean)
    pooled_sigma = np.interp(radii, radius, sigma / np.sqrt(counts))
    snr = np.maximum(0, gaussian_filter(stack, 1.0)) / sigma
    local_weight = snr**2 / (1 + snr**2)
    reference = local_weight * stack + (1 - local_weight) * pooled
    reference = np.maximum(reference, pooled_sigma)
    edge = GRID.shape[0] // 2 - KNOT_RADIUS_PX
    reference = torch.from_numpy(reference[edge:-edge, edge:-edge])
    side = 2 * KNOT_RADIUS_PX * oversampling + 1
    return torch.nn.functional.interpolate(
        reference[None, None], size=(side, side), mode="bilinear", align_corners=True
    )[0, 0]


def _rectangular_pixels(model, pixels, centres):
    """Apply the same tensor-product pixel integral on regular stamp axes."""
    mass = model._mass(centres, None, None).unflatten(-1, model.knot_shape)
    moment = model._moment(mass, model._knots_x, model._knots_y)
    offset = pixels - (centres - moment)[:, None, None, :]
    along_y, along_x = offset[:, :, 0, 1], offset[:, 0, :, 0]

    def weights(axis, size):
        index, weight = _spline_axis(axis, size, model.oversampling)
        return axis.new_zeros((*axis.shape, size)).scatter(-1, index, weight)

    wy = weights(along_y, model.knot_shape[0])
    wx = weights(along_x, model.knot_shape[1])
    return wy @ mass @ wx.transpose(-1, -2)


def fit_wing_reference(train, anchors):
    """Fit the existing torchsky spline field from a pooled wing reference."""
    observed = torch.from_numpy(train.images).double()
    reference = wing_reference(train.images, NOISE)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(469)
        model = EmpiricalNeuralPSF(
            knot_shape=reference.shape,
            oversampling=OVERSAMPLING,
            reference_mass_yx=reference,
            hidden_features=24,
            detector_bounds_xy=torch.tensor(
                [[0, 0], [SIDE, SIDE]], dtype=torch.float64
            ),
        )
    xy = torch.from_numpy(train.center_xy).double()
    pixels = torch.from_numpy(train.pixel_xy).double()
    correction = torch.zeros_like(xy, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [*model.parameters(), correction],
        max_iter=OPTIMIZER_ITERATIONS,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
    )
    history = []

    def closure():
        optimizer.zero_grad()
        psf = _rectangular_pixels(model, pixels, xy + correction)
        amplitude = (
            (psf * observed).sum((-2, -1)) / psf.square().sum((-2, -1))
        ).clamp_min(0)
        residual = psf * amplitude[:, None, None] - observed
        loss = residual.square().mean()
        # Each block mean has a standard error of NOISE / BLOCK_SIDE.
        # Keeping stellar amplitudes anchored to native pixels lets the
        # coarse residual constrain coherent wing errors in the shape fit.
        pooled = (
            torch.nn.functional.avg_pool2d(residual, BLOCK_SIDE, stride=BLOCK_SIDE)
            * BLOCK_SIDE
        )
        loss = loss + pooled.square().mean()
        loss = loss / NOISE**2
        history.append(float(loss.detach()))
        loss.backward()
        return loss

    optimizer.step(closure)
    if not np.isfinite(history).all() or history[-1] >= history[0]:
        raise RuntimeError("empirical PSF calibration failed")
    with torch.no_grad():
        locations = torch.from_numpy(anchors).double()[:, None, None, :]
        prediction = model.pixel_fractions(
            locations + torch.from_numpy(GRID), locations
        )
        return prediction.numpy(), dict(
            evaluations=len(history),
            initial_loss=history[0],
            final_loss=history[-1],
            calibration_shift_rms_px=float(correction.square().sum(-1).mean().sqrt()),
        )


def _script_digests():
    return {
        name: sha256(Path(__file__).with_name(name))
        for name in (
            "bench_psf_galaxy_flux.py",
            "bench_psf_galaxies.py",
            "bench_psf_wavediff_shear_control.py",
            "bench_psf_matched_shapes.py",
            "bench_psf_weak_lensing.py",
            "_psfex.py",
        )
    }


def freeze(path, seeds):
    """Record the subject, procedure and independent field roster before fitting."""
    if len(seeds) < 4 or len(set(seeds)) != len(seeds) or set(seeds) & set(DEVELOPMENT):
        raise ValueError(
            "expected at least four distinct held seeds outside development"
        )
    if path.exists():
        raise FileExistsError(path)
    _write(
        path,
        dict(
            seeds=seeds,
            development_seeds=DEVELOPMENT,
            methods=list(METHODS),
            scripts_sha256=_script_digests(),
            subject_package_sha256=identify_subject()["package_content_sha256"],
            calibration=dict(
                sky_subtraction="known shared flat sky",
                star_sky_noise_counts=NOISE,
                knot_radius_pixels=KNOT_RADIUS_PX,
                knots_per_pixel=OVERSAMPLING,
                field_features=24,
                wing_reference="monotone radial shrinkage of low-signal pixels in the empirical stack",
                objective="native residual plus noise-whitened 3x3 mean residual; equal weight; stellar amplitudes profiled on native pixels",
                optimizer=f"L-BFGS, strong Wolfe, {OPTIMIZER_ITERATIONS} iterations",
                baseline_optimizer="L-BFGS, strong Wolfe, 180 iterations",
                psfex=dict(sampling_pixels=1.0, recenter=True, spatial_degree=2),
            ),
            common_estimator="Gaussian galaxy with free centroid, size and ellipticity; variable projection of flux and constant sky",
            primary="pooled RMS of fractional flux error on all held galaxies",
            confidence="paired delete-one field jackknife of the RMS difference with Student t critical value",
            coverage="all 81 galaxies for every method in each field",
        ),
    )


def _run_block(directory, seed, extractor, psfex):
    stars, galaxies, anchors, truth = _scene(seed)
    train, model, psfex_info = _calibrate(
        directory, stars, galaxies, extractor=extractor, psfex=psfex
    )
    pixels = anchors[:, None, None, :] + GRID
    stamps = galaxies[pixels[..., 1], pixels[..., 0]]
    oracle = _render(anchors)
    measurements = {"reference": truth}
    info = {}
    for key, fit in (
        ("oracle", lambda: (oracle, {})),
        (
            "psfex",
            lambda: (render_psfex(model, anchors, anchors - SIZE // 2, SIZE), {}),
        ),
        (
            "torchsky_baseline",
            lambda: _neural(
                train,
                anchors,
                refine=True,
                conditioned=True,
                oversampling=OVERSAMPLING,
                fixed_sky=True,
            ),
        ),
        ("torchsky_pooled_wings", lambda: fit_wing_reference(train, anchors)),
    ):
        start = perf_counter()
        kernels, details = fit()
        psf_seconds = perf_counter() - start
        shift, diagnostics = _psf_diagnostics(kernels, oracle)
        start = perf_counter()
        rows = [
            _galaxy_fit(image, psf) for image, psf in zip(stamps, kernels, strict=True)
        ]
        seconds = perf_counter() - start
        measurements[key] = _photocentres(rows, shift)
        info[key] = dict(
            **details,
            **diagnostics,
            calibration_and_render_seconds=psf_seconds
            + (psfex_info["fit_seconds"] if key == "psfex" else 0.0),
            galaxy_fit_seconds=seconds,
        )
    return measurements, dict(
        seed=seed,
        psfex=psfex_info,
        models=info,
        input_sha256={
            name: sha256(directory / name)
            for name in (
                "stars.fits",
                "galaxies.fits",
                "stars.ldac",
                "psfex/training.psf",
            )
        },
        star_stamps_sha256=hashlib.sha256(train.images.tobytes()).hexdigest(),
        anchors=anchors.tolist(),
    )


def _errors(reference, rows):
    if len(reference) != len(rows) or not rows:
        raise ValueError("expected one measurement per reference galaxy")
    expected, measured = (
        np.array([[row[key] for key in SCIENCE_COLUMNS] for row in table])
        for table in (reference, rows)
    )
    if not np.isfinite(measured).all() or not np.isfinite(expected).all():
        raise ValueError("nonfinite galaxy measurement")
    delta = measured - expected
    delta[:, [0, 3]] /= expected[:, [0, 3]]
    return np.column_stack(
        (
            delta[:, 0],
            np.linalg.norm(delta[:, 1:3], axis=1),
            delta[:, 3],
            np.linalg.norm(delta[:, 4:6], axis=1),
        )
    )


def _metrics(errors):
    flux, center, radius, shape = np.sqrt(np.mean(errors**2, axis=0))
    return dict(
        count=len(errors),
        flux_rms_percent=float(100 * flux),
        flux_bias_percent=float(100 * errors[:, 0].mean()),
        centroid_rms_mas=float(center),
        radius_rms_percent=float(100 * radius),
        ellipticity_rms=float(shape),
    )


def _flux_comparison(left, right):
    """Paired estimates on independent equally sized fields."""
    a, b = np.asarray(left), np.asarray(right)
    if a.shape != b.shape or a.ndim != 2 or len(a) < 4 or a.shape[1] < 1:
        raise ValueError("expected matching galaxy errors in at least four fields")
    a, b = np.square(a).mean(axis=1), np.square(b).mean(axis=1)
    n = len(a)
    delta = 100 * (np.sqrt(a.mean()) - np.sqrt(b.mean()))
    leave_one = 100 * (
        np.sqrt((a.sum() - a) / (n - 1)) - np.sqrt((b.sum() - b) / (n - 1))
    )
    standard_error = np.sqrt(
        (n - 1) / n * np.square(leave_one - leave_one.mean()).sum()
    )
    margin = t.ppf(0.975, n - 1) * standard_error
    return dict(
        flux_rms_difference_percentage_points=float(delta),
        paired_field_jackknife_95_percentage_points=[
            float(delta - margin),
            float(delta + margin),
        ],
        fields_with_lower_flux_rms=int(np.count_nonzero(a < b)),
    )


def summarize(blocks):
    if any(len(block["reference"]) != 81 for block in blocks.values()):
        raise ValueError("held field is missing reference galaxies")
    field_errors = {
        name: [_errors(block["reference"], block[name]) for block in blocks.values()]
        for name in METHODS
    }
    field_strata = [
        np.array([row["stratum"] for row in block["reference"]])
        for block in blocks.values()
    ]
    all_strata = np.concatenate(field_strata)
    pooled = {name: np.concatenate(errors) for name, errors in field_errors.items()}
    return dict(
        fields={
            seed: {name: _metrics(field_errors[name][i]) for name in METHODS}
            for i, seed in enumerate(blocks)
        },
        pooled={name: _metrics(errors) for name, errors in pooled.items()},
        strata={
            stratum: {
                name: _metrics(errors[all_strata == stratum])
                for name, errors in pooled.items()
            }
            for stratum in sorted(set(all_strata))
        },
        torchsky_pooled_wings_minus_psfex=_flux_comparison(
            [errors[:, 0] for errors in field_errors["torchsky_pooled_wings"]],
            [errors[:, 0] for errors in field_errors["psfex"]],
        ),
        torchsky_pooled_wings_minus_baseline=_flux_comparison(
            [errors[:, 0] for errors in field_errors["torchsky_pooled_wings"]],
            [errors[:, 0] for errors in field_errors["torchsky_baseline"]],
        ),
    )


def run(work, out, protocol, *, extractor, psfex):
    import galsim
    import scipy
    import torchfits

    rules = json.loads(protocol.read_text())
    subject = identify_subject()
    if (
        rules["scripts_sha256"] != _script_digests()
        or rules["subject_package_sha256"] != subject["package_content_sha256"]
    ):
        raise ValueError("code or installed subject differs from the frozen protocol")
    work.mkdir(parents=True)
    blocks = {}
    records = []
    for seed in rules["seeds"]:
        measurements, record = _run_block(work / str(seed), seed, extractor, psfex)
        blocks[str(seed)] = measurements
        records.append(record)
        _write(
            work / str(seed) / "block.json",
            dict(records=record, measurements=measurements),
        )
        print(
            seed,
            {
                key: _metrics(_errors(measurements["reference"], measurements[key]))
                for key in METHODS
            },
            flush=True,
        )
    scores = summarize(blocks)
    _write(out / "measurements.json", blocks)
    _write(
        out / "provenance.json",
        dict(
            protocol_sha256=sha256(protocol),
            subject=subject,
            runtime=dict(
                torch=torch.__version__,
                numpy=np.__version__,
                scipy=scipy.__version__,
                galsim=galsim.__version__,
                torchfits=torchfits.__version__,
                torch_cpu_threads=torch.get_num_threads(),
            ),
            fields=records,
        ),
    )
    _write(out / "scores.json", scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze_command = commands.add_parser("freeze")
    freeze_command.add_argument("--protocol", type=Path, required=True)
    freeze_command.add_argument("--seeds", type=int, nargs="+", required=True)
    execute_command = commands.add_parser("run")
    execute_command.add_argument("--work", type=Path, required=True)
    execute_command.add_argument("--out", type=Path, required=True)
    execute_command.add_argument("--protocol", type=Path, required=True)
    execute_command.add_argument("--extractor", default="source-extractor")
    execute_command.add_argument("--psfex", default="psfex")
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.protocol, args.seeds)
    else:
        run(
            args.work,
            args.out,
            args.protocol,
            extractor=args.extractor,
            psfex=args.psfex,
        )
