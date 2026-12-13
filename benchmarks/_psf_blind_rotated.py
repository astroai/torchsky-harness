"""Calibrate a rotated torchsky PSF on the original blended training fields."""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.ndimage import map_coordinates, spline_filter
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from torchsky.map.operators.epsf import GaussianPixelResponse
from torchsky_harness.subject import identify_subject, sha256

from . import bench_psf_crowded as crowded

SCORECARDS = Path(__file__).parent / "scorecards"
PARENT_CALIBRATION = SCORECARDS / "20261128_crowded"
ROTATED_CALIBRATION_PATH = (
    SCORECARDS / "20261129_blind_calibration" / "calibration.json"
)
QUADRATURE_ORDER = 10
CORRELATION_LIMIT = 0.5
TABLE_SAMPLES_PER_PX = 32
TABLE_RADIUS_PX = 24
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(QUADRATURE_ORDER)


def _rotated_pixel_mass(offset_xy, shape):
    """Integrate the correlated normal in x and its conditional y interval."""
    sigma_x, sigma_y, halo_sigma, halo_fraction, correlation = shape.unbind()
    x, y = offset_xy.unbind(dim=-1)
    nodes = offset_xy.new_tensor(_NODES / 2)
    weights = offset_xy.new_tensor(_WEIGHTS / 2)
    x_normal = (x[..., None] + nodes) / sigma_x
    conditional_sigma = sigma_y * (1 - correlation.square()).sqrt()
    conditional_center = y[..., None] - correlation * sigma_y * x_normal
    reflected = -conditional_center.abs()
    scale = np.sqrt(2) * conditional_sigma
    # Reflect each conditional y interval to retain precision in both tails.
    cdf = 0.5 * (
        torch.erfc(-(reflected + 0.5) / scale) - torch.erfc(-(reflected - 0.5) / scale)
    )
    core = ((-0.5 * x_normal.square()).exp() * cdf) @ weights
    core = core / (np.sqrt(2 * np.pi) * sigma_x)
    halo = GaussianPixelResponse(halo_sigma)(offset_xy)
    return (1 - halo_fraction) * core + halo_fraction * halo


def _exact_response(shape):
    if shape[-1] == 0:
        return crowded._torchsky_response(shape[:-1])
    fit_shape = torch.as_tensor(shape, dtype=torch.float64)

    def evaluate(offsets):
        return _rotated_pixel_mass(torch.from_numpy(offsets), fit_shape).numpy()

    return evaluate


def _tabulated_response(shape):
    if shape[-1] == 0:
        return _exact_response(shape)
    exact = _exact_response(shape)
    center = TABLE_SAMPLES_PER_PX * TABLE_RADIUS_PX
    axis = np.arange(-center, center + 1, dtype=float) / TABLE_SAMPLES_PER_PX
    values = np.empty((len(axis), len(axis)), dtype=float)
    for start in range(0, len(axis), 32):
        segment = slice(start, start + 32)
        offsets = np.stack(np.meshgrid(axis, axis[segment]), axis=-1)
        values[segment] = exact(offsets)
    coefficients = spline_filter(values, order=3, mode="mirror")

    def evaluate(offsets):
        # map_coordinates expects y, x order and an explicit sample dimension.
        xy = np.asarray(offsets).reshape(-1, 2)
        coordinates = center + TABLE_SAMPLES_PER_PX * xy[:, ::-1].T
        mass = map_coordinates(
            coefficients, coordinates, order=3, prefilter=False, mode="constant"
        )
        return mass.reshape(np.shape(offsets)[:-1])

    return evaluate


def _shape(record):
    return np.array(
        [
            *record["core_sigma_xy_px"],
            record["halo_sigma_px"],
            record["halo_fraction"],
            record["core_rho_xy"],
        ],
        dtype=float,
    )


def rotated_profile(calibration_path=ROTATED_CALIBRATION_PATH):
    """Load the frozen rotated unit-flux PSF with the tested cubic evaluator."""
    archive = json.loads(Path(calibration_path).read_text())
    return _tabulated_response(_shape(archive["psf"]))


def _training_fields(calibration_directory):
    split = json.loads((calibration_directory / "split.json").read_text())
    expected = json.loads((calibration_directory / "input.json").read_text())[
        "pixel_arrays"
    ]
    fields = []
    training_records = {}
    for index, field_id in enumerate(split["calibration"]):
        pixels, _ = crowded.simulate_field("calibration", index)
        if crowded._array_record(pixels) != expected[field_id]:
            raise ValueError(f"{field_id} differs from the archived calibration pixels")
        train = pixels[: crowded.HELD_OUT_DITHER]
        fields.append(train)
        training_records[field_id] = crowded._array_record(train)
    if len(fields) != crowded.N_FIELDS["calibration"]:
        raise ValueError("archived calibration split has an unexpected field count")
    return np.stack(fields), training_records


def _fit_joint(fields, axis_shape):
    initial_fields = crowded._field_seeds(fields)
    shape = np.r_[axis_shape, 0.0]
    count, pixels_per_field = len(fields), fields[0].size
    shape_size, field_size = len(shape), len(initial_fields[0])
    shape_lo, shape_hi = crowded.SHAPE_BOUNDS
    field_lo, field_hi = crowded._bounds(2)
    bounds = (
        [*shape_lo, -CORRELATION_LIMIT, *field_lo * count],
        [*shape_hi, CORRELATION_LIMIT, *field_hi * count],
    )
    sparsity = lil_matrix(
        (count * pixels_per_field, shape_size + count * field_size), dtype=bool
    )
    sparsity[:, :shape_size] = True
    for index in range(count):
        start = shape_size + index * field_size
        pixels = slice(index * pixels_per_field, (index + 1) * pixels_per_field)
        sparsity[pixels, start : start + field_size] = True

    pixel_xy = torch.from_numpy(crowded.XY)
    dithers = torch.from_numpy(crowded.DITHERS[: crowded.HELD_OUT_DITHER])
    target = torch.from_numpy(fields)

    def residual(parameters):
        parameters = torch.from_numpy(parameters)
        nuisance = parameters[shape_size:].reshape(count, field_size)
        stars = nuisance[:, :-1].reshape(count, 2, 3)
        dithered = stars[:, None, :, :2] + dithers[None, :, None]
        offsets = pixel_xy - dithered[..., None, None, :]
        mass = _rotated_pixel_mass(offsets, parameters[:shape_size])
        predicted = (mass * stars[:, None, :, 2, None, None]).sum(dim=2)
        predicted += nuisance[:, -1, None, None, None]
        return ((predicted - target) / crowded.NOISE).numpy().ravel()

    fit = least_squares(
        residual,
        np.r_[shape, np.concatenate(initial_fields)],
        bounds=bounds,
        jac_sparsity=sparsity.tocsr(),
        x_scale="jac",
        ftol=1e-7,
        max_nfev=140,
    )
    if not fit.success:
        raise RuntimeError(f"rotated torchsky joint fit failed: {fit.message}")
    return fit


def _table_error(shape):
    exact = _exact_response(shape)
    table = _tabulated_response(shape)
    rng = np.random.default_rng(9060237)
    points = rng.uniform(-TABLE_RADIUS_PX, TABLE_RADIUS_PX, size=(50_000, 2))
    central = rng.uniform(-3, 3, size=(50_000, 2))
    points = np.concatenate((points, central))
    reference = exact(points)
    approximate = table(points)
    error = float(np.max(np.abs(reference - approximate)))
    if error > 5e-9:
        raise ValueError(
            f"rotated PSF table exceeds its pixel-mass error limit: {error}"
        )
    return {
        "interpolation": "Cubic B-spline with 2D prefilter and zero outside the table.",
        "radius_px": TABLE_RADIUS_PX,
        "samples_per_px": TABLE_SAMPLES_PER_PX,
        "spot_check_samples": len(points),
        "spot_check_max_pixel_mass_error": error,
    }


def calibrate(out, calibration_directory=PARENT_CALIBRATION):
    """Freeze the independent calibration and record exactly which pixels were fit."""
    directory = Path(calibration_directory)
    fields, training_records = _training_fields(directory)
    incumbent = json.loads((directory / "torchsky.json").read_text())["psf"]
    axis_shape = np.r_[
        incumbent["core_sigma_xy_px"],
        incumbent["halo_sigma_px"],
        incumbent["halo_fraction"],
    ]
    subject = identify_subject()
    if (subject["direct_url"] or {}).get("dir_info", {}).get("editable"):
        raise RuntimeError("install torchsky non-editably before calibration")
    start = perf_counter()
    fit = _fit_joint(fields, axis_shape)
    fit_seconds = perf_counter() - start
    shape = fit.x[:5]
    rms = float(crowded.NOISE * np.sqrt(np.mean(fit.fun**2)))
    covariance = shape[4] * shape[0] * shape[1]
    record = {
        "scope": "Only the 12 original two-source calibration fields and their first four dithers. Pixel-derived initial positions and fluxes. Neither calibration truth nor development or evaluation fields enter the fit.",
        "training": {
            "dither_indices": list(range(crowded.HELD_OUT_DITHER)),
            "array_encoding": "Little-endian float64 electrons in C order (dither, y, x).",
            "training_pixel_arrays": training_records,
            "training_pixel_stack": crowded._array_record(fields),
            "parent_input_sha256": sha256(directory / "input.json"),
            "parent_protocol_sha256": sha256(directory / "protocol.json"),
            "parent_split_sha256": sha256(directory / "split.json"),
            "initial_shape_product_sha256": sha256(directory / "torchsky.json"),
        },
        "psf": {
            "core_sigma_xy_px": shape[:2].tolist(),
            "core_rho_xy": float(shape[4]),
            "core_covariance_xy_px2": [
                [float(shape[0] ** 2), float(covariance)],
                [float(covariance), float(shape[1] ** 2)],
            ],
            "halo_sigma_px": float(shape[2]),
            "halo_fraction": float(shape[3]),
            **crowded._response_summary(_exact_response(shape)),
        },
        "fit": {
            "method": "Bounded joint least squares on native pixel residuals.",
            "quadrature_order": QUADRATURE_ORDER,
            "correlation_bounds": [-CORRELATION_LIMIT, CORRELATION_LIMIT],
            "incumbent_calibration_pixel_rms_electrons": incumbent[
                "calibration_pixel_rms_electrons"
            ],
            "calibration_pixel_rms_electrons": rms,
            "chi2": float(fit.fun @ fit.fun),
            "function_evaluations": fit.nfev,
            "status": fit.status,
            "message": fit.message,
            "seconds_including_pixel_initialization": fit_seconds,
        },
        "evaluation_profile": _table_error(shape),
        "software": {
            name: version(name) for name in ("numpy", "scipy", "torch", "torchsky")
        },
        "torch_cpu_threads": torch.get_num_threads(),
        "subject": subject,
        "fixture_code_sha256": sha256(Path(crowded.__file__)),
        "calibration_code_sha256": sha256(Path(__file__)),
    }
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as stream:
        json.dump(record, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROTATED_CALIBRATION_PATH)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = calibrate(args.out)
    print(json.dumps(result["fit"], indent=2))
