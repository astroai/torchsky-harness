"""Single-band galaxy photometry, astrometry and morphology under PSF uncertainty.

Stars and galaxies occupy disjoint detector positions on two independent noise
realizations of the same spatial PSF. The galaxy fitter only receives the coarse
integer grid, a native ePSF and the pixels. An oracle run measures the residual
from sky noise, sampling, the finite stamp and evaluating at the grid point.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

import numpy as np
import torch
import torchfits

from benchmarks._psfex import fit_psfex, render_psfex
from benchmarks.bench_piff_reserved_stars import StarStamps
from benchmarks.bench_psf_matched_shapes import _gaussian_covariance
from benchmarks.bench_psf_weak_lensing import _pixel_integrals, _write

SIDE = 640
SIZE = 27
SCALE = 0.2
SKY = 100.0
NOISE = 3.0
SEED = 381942
AXIS = np.arange(SIZE) - SIZE // 2
GRID = np.stack(np.meshgrid(AXIS, AXIS), axis=-1)


def _field(axis):
    return np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)


def _render(centres, intrinsic=None):
    """Independent continuous convolution followed by square pixel integration."""
    x, y = (2 * centres / SIDE - 1).T
    core = _gaussian_covariance(
        1.22 + 0.11 * x - 0.07 * y + 0.06 * x * y,
        0.04 * x + 0.025 * y,
        -0.035 * y + 0.015 * x,
    )
    wing = _gaussian_covariance(2.8 + 0.25 * y, -0.07 * y, 0.065 * x)
    fraction = (0.13 + 0.04 * y + 0.02 * x * x)[:, None, None]
    separation = np.column_stack((0.75 + 0.45 * x, -0.52 + 0.35 * y))[:, None, None, :]
    offsets = GRID + (np.rint(centres) - centres)[:, None, None, :]
    if intrinsic is not None:
        core += intrinsic
        wing += intrinsic
    # The intensity-weighted photocentre is the supplied position.
    return (1 - fraction) * _pixel_integrals(
        offsets + fraction[..., None] * separation, core
    ) + fraction * _pixel_integrals(
        offsets - (1 - fraction[..., None]) * separation, wing
    )


def _measurements(flux, shift, covariance):
    xx, xy, yy = covariance[0, 0], covariance[0, 1], covariance[1, 1]
    return dict(
        flux=float(flux),
        east_mas=float(shift[0] * 1000 * SCALE),
        north_mas=float(shift[1] * 1000 * SCALE),
        half_light_radius_arcsec=float(
            np.sqrt(2 * np.log(2)) * np.linalg.det(covariance) ** 0.25 * SCALE
        ),
        e1=float((xx - yy) / (xx + yy)),
        e2=float(2 * xy / (xx + yy)),
    )


def _scene(seed):
    rng = np.random.default_rng(seed)
    stars = _field(np.arange(32, SIDE, 64))
    anchors = _field(np.arange(64, SIDE, 64))
    n = len(anchors)
    positions = stars + rng.uniform(-0.49, 0.49, stars.shape)
    shifts = rng.uniform(-0.49, 0.49, anchors.shape)
    sigma = rng.uniform(0.95, 2.65, n)
    angle = rng.uniform(-np.pi, np.pi, n)
    shear = rng.uniform(0.04, 0.32, n)
    intrinsic = _gaussian_covariance(
        sigma, shear * np.cos(angle), shear * np.sin(angle)
    )
    flux = rng.uniform(20000, 90000, n)
    truth = [
        dict(
            _measurements(f, d, c),
            stratum="compact" if s < 1.8 else "resolved",
            block=str(seed),
        )
        for f, d, c, s in zip(flux, shifts, intrinsic, sigma, strict=True)
    ]

    def expose(centres, signals):
        image = rng.normal(SKY, NOISE, (SIDE, SIDE))
        xy = centres[:, None, None, :] + GRID
        image[xy[..., 1], xy[..., 0]] += signals
        return image.astype("f4")

    calibration = expose(
        stars, _render(positions) * rng.uniform(30000, 95000, len(stars))[:, None, None]
    )
    science = expose(
        anchors, _render(anchors + shifts, intrinsic) * flux[:, None, None]
    )
    return calibration, science, anchors, truth


def _calibrate(work, calibration, science, *, extractor, psfex):
    work.mkdir(parents=True)
    wcs = dict(
        CTYPE1="RA---TAN",
        CTYPE2="DEC--TAN",
        CRVAL1=15.0,
        CRVAL2=0.0,
        CRPIX1=320.5,
        CRPIX2=320.5,
        CD1_1=SCALE / 3600,
        CD1_2=0.0,
        CD2_1=0.0,
        CD2_2=SCALE / 3600,
    )
    for name, data in (("stars", calibration), ("galaxies", science)):
        torchfits.write(str(work / f"{name}.fits"), torch.from_numpy(data), header=wcs)
    (work / "sex.param").write_text(
        "NUMBER\nX_IMAGE\nY_IMAGE\nFLUX_RADIUS\nSNR_WIN\nFLUX_APER(1)\nFLUXERR_APER(1)\nELONGATION\nFLAGS\n"
        f"VIGNET({SIZE},{SIZE})\n"
    )
    binary = shutil.which(extractor)
    if binary is None:
        raise FileNotFoundError(extractor)
    binary = str(Path(binary).resolve())
    command = [
        binary,
        "stars.fits",
        "-CATALOG_NAME",
        "stars.ldac",
        "-CATALOG_TYPE",
        "FITS_LDAC",
        "-PARAMETERS_NAME",
        "sex.param",
        "-FILTER",
        "N",
        "-DETECT_THRESH",
        "5",
        "-ANALYSIS_THRESH",
        "5",
        "-MASK_TYPE",
        "NONE",
        "-BACK_TYPE",
        "MANUAL",
        "-BACK_VALUE",
        str(SKY),
        "-PHOT_APERTURES",
        "24",
        "-SATUR_LEVEL",
        "65535",
        "-VERBOSE_TYPE",
        "QUIET",
    ]
    subprocess.run(command, cwd=work, check=True, capture_output=True)
    catalog = work / "stars.ldac"
    with torchfits.open(str(catalog)) as hdus:
        objects = hdus["LDAC_OBJECTS"].read(mmap=False)
    selected = np.asarray(objects["FLAGS"]) == 0
    xy = (
        np.column_stack((objects["X_IMAGE"], objects["Y_IMAGE"]))[selected].astype(
            float
        )
        - 1
    )
    pixels = np.rint(xy).astype(int)[:, None, None, :] + GRID
    stamps = (
        np.asarray(objects["VIGNET"])[selected].reshape(-1, SIZE, SIZE).astype(float)
    )
    if not np.isfinite(stamps).all() or not np.array_equal(
        stamps, calibration[pixels[..., 1], pixels[..., 0]] - SKY
    ):
        raise ValueError("LDAC pixels differ from the background-subtracted image")
    train = StarStamps(xy, pixels, stamps)
    start = perf_counter()
    model, info = fit_psfex(
        catalog,
        np.asarray(objects["NUMBER"])[selected],
        work / "psfex",
        executable=psfex,
        sampling=1.0,
        recenter=True,
    )
    info.update(
        fit_seconds=perf_counter() - start,
        extraction_command=command,
        extractor_version=subprocess.run(
            [binary, "-v"], text=True, capture_output=True, check=True
        ).stdout.strip(),
    )
    return train, model, info


def _neural(
    train, anchors, *, refine, conditioned=False, oversampling=1, fixed_sky=False
):
    """Fit the empirical spline field with optional per-calibrator recentering."""
    from torchsky.map.operators.empirical_psf import EmpiricalNeuralPSF

    side = 20 * oversampling + 1
    observed = torch.from_numpy(train.images).double()
    base = None
    if conditioned:
        # Start at a stacked empirical profile. Precondition changes in log
        # mass by the inverse root of the initial probability, floored at
        # the stack noise, to give the many faint wing knots useful steps.
        fluxes = observed.sum((-2, -1))
        floor = NOISE / fluxes.norm()
        stack = (observed[:, 3:-3, 3:-3] * fluxes[:, None, None]).sum(
            0
        ) / fluxes.square().sum()
        base = (
            torch.nn.functional.interpolate(
                stack[None, None],
                size=(side, side),
                mode="bilinear",
                align_corners=True,
            )
            .reshape(side, side)
            .clamp_min(floor)
        )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(469)
        model = EmpiricalNeuralPSF(
            knot_shape=(side, side),
            oversampling=oversampling,
            initial_core_sigma=None if conditioned else 2.0,
            reference_mass_yx=base,
            hidden_features=24,
            detector_bounds_xy=torch.tensor(
                [[0, 0], [SIDE, SIDE]], dtype=torch.float64
            ),
        )
    if not fixed_sky:
        observed = observed - observed.mean((-2, -1), keepdim=True)
    xy = torch.from_numpy(train.center_xy).double()
    pixels = torch.from_numpy(train.pixel_xy).double()
    params = list(model.parameters())
    correction = torch.zeros_like(xy, requires_grad=refine)
    if refine:
        params.append(correction)
    optimizer = torch.optim.LBFGS(
        params,
        max_iter=180,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
    )
    history = []

    def closure():
        optimizer.zero_grad()
        psf = model.pixel_fractions(pixels, (xy + correction)[:, None, None, :])
        if not fixed_sky:
            psf = psf - psf.mean((-2, -1), keepdim=True)
        amplitude = (
            (psf * observed).sum((-2, -1)) / psf.square().sum((-2, -1))
        ).clamp_min(0)
        loss = (psf * amplitude[:, None, None] - observed).square().mean() / NOISE**2
        history.append(float(loss.detach()))
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        locations = torch.from_numpy(anchors).double()[:, None, None, :]
        prediction = model.pixel_fractions(
            locations + torch.from_numpy(GRID), locations
        )
        if not np.isfinite(history).all() or history[-1] >= history[0]:
            raise RuntimeError("empirical PSF calibration failed")
        return prediction.numpy(), dict(
            evaluations=len(history),
            initial_loss=history[0],
            final_loss=history[-1],
            calibration_shift_rms_px=float(correction.square().sum(-1).mean().sqrt()),
        )


def _galaxy_fit(stamp, psf):
    """Variable projection of nonnegative flux and constant sky in each fit."""
    from scipy.optimize import least_squares
    from benchmarks.bench_psf_wavediff_shear_control import NativeGaussianModel

    psf = np.asarray(psf, dtype=float)
    if not np.isfinite(psf).all() or psf.sum() <= 0:
        raise ValueError("invalid PSF for galaxy fit")
    model = NativeGaussianModel(psf / psf.sum())
    data = np.asarray(stamp, dtype=float)
    data = data - data.mean()

    def profile(theta):
        template = model.render(theta[:3], theta[3:])
        template -= template.mean()
        flux = max(0.0, np.vdot(template, data) / np.vdot(template, template))
        return flux, (flux * template - data).ravel()

    result = least_squares(
        lambda theta: profile(theta)[1],
        [np.log(1.8), 0.0, np.log(1.8), 0.0, 0.0],
        bounds=(
            [np.log(0.4), -5.0, np.log(0.4), -3.0, -3.0],
            [np.log(6.0), 5.0, np.log(6.0), 3.0, 3.0],
        ),
    )
    flux, _ = profile(result.x)
    if not result.success or np.any(result.active_mask) or flux <= 0:
        raise RuntimeError("galaxy fit failed, reached a bound or returned zero flux")
    u, v, w = result.x[:3]
    factor = np.array([[np.exp(u), 0.0], [v, np.exp(w)]])
    return _measurements(flux, result.x[3:], factor @ factor.T)


def _piff(train, anchors):
    import galsim
    import piff
    from benchmarks.bench_psf_matched_shapes import _fit_piff

    targets = StarStamps(
        anchors.astype(float),
        anchors[:, None, None, :] + GRID,
        np.zeros((len(anchors), SIZE, SIZE)),
    )
    return _fit_piff(
        train,
        targets,
        "pixelgrid",
        piff,
        galsim,
        pitch=1.0,
        knots=21,
        order=2,
        trust_pos=False,
    )


TRACK = "single_band_galaxy_measurements"


def _psf_diagnostics(psfs, oracle):
    """Compare sampled kernels with a common convention for aperture flux."""

    def normalize(images):
        images = np.asarray(images, dtype=float)
        return images / images.sum((1, 2), keepdims=True)

    model = normalize(psfs)
    truth = normalize(oracle)
    delta = model - truth
    shift = (model[..., None] * GRID).sum((1, 2)) * 1000 * SCALE
    outer = np.square(GRID).sum(-1) > 5**2
    return shift, dict(
        relative_pixel_rms=float(np.linalg.norm(delta) / np.linalg.norm(truth)),
        wing_flux_rms=float(np.mean(delta[:, outer].sum(-1) ** 2) ** 0.5),
        first_moment_rms_mas=float(np.mean(np.square(shift).sum(-1)) ** 0.5),
    )


def _photocentres(rows, offsets_mas):
    """Convert fitted PSF origins to light centroids, preserving the raw fits."""
    return [
        dict(
            row,
            origin_east_mas=row["east_mas"],
            origin_north_mas=row["north_mas"],
            east_mas=row["east_mas"] + float(dx),
            north_mas=row["north_mas"] + float(dy),
        )
        for row, (dx, dy) in zip(rows, offsets_mas, strict=True)
    ]


def _run_block(work, seed, extractor, psfex, oversampling):
    calibration, science, anchors, truth = _scene(seed)
    train, model, info = _calibrate(
        work, calibration, science, extractor=extractor, psfex=psfex
    )
    xy = anchors[:, None, None, :] + GRID
    stamps = science[xy[..., 1], xy[..., 0]]
    oracle = _render(anchors)
    results = {"reference": truth}
    record = {"seed": seed, "psfex": info, "models": {}}
    for key, fit in (
        ("oracle", lambda: oracle),
        ("psfex", lambda: render_psfex(model, anchors, anchors - SIZE // 2, SIZE)),
        ("piff", lambda: _piff(train, anchors)),
        (
            "torchsky",
            lambda: _neural(
                train,
                anchors,
                refine=True,
                conditioned=True,
                oversampling=oversampling,
                fixed_sky=True,
            ),
        ),
    ):
        start = perf_counter()
        result = fit()
        duration = perf_counter() - start
        predictions, details = result if key == "torchsky" else (result, {})
        shift, diagnostics = _psf_diagnostics(predictions, oracle)
        start = perf_counter()
        rows = [
            _galaxy_fit(stamp, kernel)
            for stamp, kernel in zip(stamps, predictions, strict=True)
        ]
        fit_seconds = perf_counter() - start
        results[key] = _photocentres(rows, shift)
        # A displaced ePSF makes the fitted model origin and the total
        # photocentre differ. Keep the raw catalogue and audit both conventions.
        photocentre = (
            np.array(
                [
                    [
                        row["east_mas"] - ref["east_mas"],
                        row["north_mas"] - ref["north_mas"],
                    ]
                    for row, ref in zip(rows, truth, strict=True)
                ]
            )
            + shift
        )
        record["models"][key] = dict(
            **details,
            **diagnostics,
            total_photocentre_rms_mas=float(
                np.mean(np.square(photocentre).sum(-1)) ** 0.5
            ),
            psf_fit_and_render_seconds=duration
            + (info["fit_seconds"] if key == "psfex" else 0),
            galaxy_fit_seconds=fit_seconds,
        )
    # Freeze the common fits before the separately executable native pipeline.
    np.savetxt(work / "anchors.txt", anchors, fmt="%d")
    from torchsky_harness.subject import sha256

    record["input_sha256"] = {
        name: sha256(work / name)
        for name in ("stars.fits", "galaxies.fits", "anchors.txt", "psfex/training.psf")
    }
    record["star_pixels_sha256"] = hashlib.sha256(train.images.tobytes()).hexdigest()
    record["star_centres_sha256"] = hashlib.sha256(
        train.center_xy.tobytes()
    ).hexdigest()
    _write(work / "block.json", dict(record=record, results=results))
    print(seed, record["models"], flush=True)


def calibrate(work, *, extractor, psfex, seeds, oversampling):
    import galsim
    import piff
    import scipy
    from torchsky_harness.subject import identify_subject, sha256

    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("expected distinct calibration seeds")
    work.mkdir(parents=True)
    _write(
        work / "setup.json",
        dict(
            seeds=seeds,
            oversampling=oversampling,
            torchsky=identify_subject(),
            torch=torch.__version__,
            piff=dict(version=piff.__version__, source=piff.__file__),
            numpy=np.__version__,
            scipy=scipy.__version__,
            galsim=galsim.__version__,
            torch_cpu_threads=torch.get_num_threads(),
            scripts={
                name: sha256(Path(__file__).with_name(name))
                for name in (
                    "bench_psf_galaxies.py",
                    "bench_psf_wavediff_shear_control.py",
                    "bench_psf_matched_shapes.py",
                    "bench_psf_weak_lensing.py",
                    "_psfex.py",
                )
            },
        ),
    )
    for seed in seeds:
        _run_block(work / str(seed), seed, extractor, psfex, oversampling)


def _digest(payload):
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def score(work, out, *, sourcextractor):
    from benchmarks._psf_sourcextractor import fit_sourcextractor
    from benchmarks.score_psf_science import score_files
    from torchsky_harness.subject import sha256

    setup = json.loads((work / "setup.json").read_text())
    blocks = []
    products = {}
    for seed in setup["seeds"]:
        directory = work / str(seed)
        block = json.loads((directory / "block.json").read_text())
        data = block["results"]
        info = block["record"]
        if info["seed"] != seed or any(
            sha256(directory / name) != digest
            for name, digest in info["input_sha256"].items()
        ):
            raise ValueError("calibration and native pipeline inputs differ")
        anchors = np.loadtxt(directory / "anchors.txt")
        if sourcextractor:
            native, meta = fit_sourcextractor(
                directory / "galaxies.fits",
                directory / "psfex/training.psf",
                anchors,
                directory / "native",
                executable=sourcextractor,
            )
            info["sourcextractorpp"] = meta
            if any(row["status"] != "fit" for row in native):
                _write(
                    directory / "native" / "failure.json",
                    dict(rows=native, record=meta),
                )
                raise RuntimeError(
                    f"incomplete native fit for {seed}, missing coverage"
                )
            # The native pipeline consumes the same .psf. Use the same
            # anchor-based first-moment correction as the common PSFEx arm.
            shifts = [
                [
                    row["east_mas"] - row["origin_east_mas"],
                    row["north_mas"] - row["origin_north_mas"],
                ]
                for row in data["psfex"]
            ]
            data["sourcextractorpp"] = _photocentres(native, shifts)
        blocks.append(info)
        for tool, rows in data.items():
            if len(rows) != len(anchors):
                raise ValueError(f"incomplete results for {tool}")
            products.setdefault(tool, {}).update(
                {f"{seed}_{i:03}": r for i, r in enumerate(rows)}
            )
    out.mkdir(parents=True)
    provenance = {"setup": setup, "blocks": blocks}
    if sourcextractor:
        provenance["sourcextractor_adapter_sha256"] = sha256(
            Path(__file__).with_name("_psf_sourcextractor.py")
        )
    _write(out / "provenance.json", provenance)
    protocol = dict(
        case="extragalactic",
        track=TRACK,
        seeds=setup["seeds"],
        astrometry="Fitted origin plus first moment of each normalized ePSF at the anchor. Both PSFEx arms use the same shift. Raw origins retained.",
        scale_arcsec=SCALE,
        calibration="Source Extractor, manual sky, unmasked VIGNET, FLAGS=0",
        fixed_information="common integer anchors only, independent N(0,3^2) noise, sky 100 counts",
        psf="shifted asymmetric two-component Gaussian with a zero first moment, integrated on native pixels",
        torchsky=f"empirical neural spline, stack-initialized inverse root probability scaling, fitted centers, fixed calibration sky, oversampling {setup['oversampling']}",
        piff="PixelGrid, pitch 1, 21 knots, degree 2, fit centers",
        psfex="PSFEx polynomial degree 2, native sampling, recenter enabled",
        common_fit="27x27 pixels, finite normalized ePSF at anchor, free center and Cholesky covariance, profiled flux and sky",
        native_fit="SourceXtractor++ supplied the PSFEx model and integer anchors, fixed sky and Sersic n=0.5"
        if sourcextractor
        else None,
        uncertainty="independent calibration and science noise, star phases and galaxies per seed, same spatial PSF law",
    )
    _write(out / "protocol.json", protocol)
    split = [
        {
            "seed": r["seed"],
            "train_centres_sha256": r["star_centres_sha256"],
            "anchors_sha256": r["input_sha256"]["anchors.txt"],
        }
        for r in blocks
    ]
    _write(out / "split.json", split)
    header = dict(
        case="extragalactic",
        track=TRACK,
        split_sha256=sha256(out / "split.json"),
        protocol_sha256=sha256(out / "protocol.json"),
        input_sha256=_digest(
            [
                [
                    r["input_sha256"][name]
                    for name in ("stars.fits", "galaxies.fits", "anchors.txt")
                ]
                for r in blocks
            ]
        ),
    )
    identities = {
        "piff": setup["piff"],
        "torchsky": {
            "source": setup["torchsky"]["import_path"],
            "version": setup["torchsky"]["version"],
        },
        "oracle": {"source": str(Path(__file__).resolve()), "version": "analytic-v1"},
    }
    for tool in ("psfex", "sourcextractorpp"):
        if tool in products:
            identities[tool] = dict(
                source=blocks[0][tool]["executable"], version=blocks[0][tool]["version"]
            )
    for tool, rows in products.items():
        ids = {} if tool == "reference" else dict(tool=tool, **identities[tool])
        _write(out / f"{tool}.json", dict(**header, **ids, rows=rows))
    peers = [key for key in identities if key != "torchsky"]
    reports = {
        tool: score_files(
            out / "reference.json", out / "torchsky.json", out / f"{tool}.json", tool
        )
        for tool in peers
    }
    _write(out / "scores.json", reports)
    _write(
        out / "runs.json",
        dict(
            batches=[
                dict(
                    case="extragalactic",
                    track=TRACK,
                    reference="reference.json",
                    subject="torchsky.json",
                    comparators={
                        key: f"{key}.json" for key in peers if key != "oracle"
                    },
                )
            ]
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    actions = parser.add_subparsers(dest="action", required=True)
    prepare = actions.add_parser("calibrate")
    prepare.add_argument("--extractor", default="source-extractor")
    prepare.add_argument("--psfex", default="psfex")
    prepare.add_argument(
        "--seeds", type=int, nargs="+", default=[481104, 481105, 481106, 481107]
    )
    prepare.add_argument("--oversampling", type=int, default=2)
    measure = actions.add_parser("score")
    measure.add_argument("--out", type=Path, required=True)
    measure.add_argument("--sourcextractor", default="sourcextractor++")
    args = parser.parse_args()
    if args.action == "calibrate":
        calibrate(
            args.work,
            extractor=args.extractor,
            psfex=args.psfex,
            seeds=args.seeds,
            oversampling=args.oversampling,
        )
    else:
        score(args.work, args.out, sourcextractor=args.sourcextractor)


if __name__ == "__main__":
    main()
