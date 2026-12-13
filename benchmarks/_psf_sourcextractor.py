"""Measure isolated galaxies with SourceXtractor++ and a native PSFEx model."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torchfits
from astropy.wcs import WCS

_PIXEL_SCALE_ARCSEC = 0.2
_SKY_COUNTS = 100.0
_NOISE_SIGMA_COUNTS = 3.0
_HALF_WIDTH_PX = 13
# SourceXtractor++ expands the ASSOC radius before constructing its window.
# Four pixels gives a native window close to the 27-pixel common fitter stamp.
_ASSOC_RADIUS_PX = 4

_MEASUREMENTS = """\
import numpy as np

from sourcextractor.config import (
    DependentParameter, FreeParameter, MeasurementGroup, Range, RangeType,
    SersicModel, Unbounded, add_model, add_output_column, load_fits_image,
    set_engine, set_max_iterations, set_modified_chi_squared_scale,
)

image = MeasurementGroup(load_fits_image(
    {image!r}, psf={psf!r}, image_hdu=0,
    constant_background={sky!r}, gain=0.0, flux_scale=1.0,
    weight_type='none',
))

position_range = Range(lambda value, source: (value - 4, value + 4), RangeType.LINEAR)
x = FreeParameter(lambda source: source.assoc_value_0, position_range)
y = FreeParameter(lambda source: source.assoc_value_1, position_range)
flux = FreeParameter(lambda source: source.assoc_value_3,
                     Range(lambda value, source: (0.001 * value, 1000 * value),
                           RangeType.EXPONENTIAL))
radius = FreeParameter(2.0, Range((0.05, 12.0), RangeType.EXPONENTIAL))

# Use Cartesian components of the log axis stretch so round sources have no
# unconstrained angle parameter. The fitted radius is circularized in pixels.
stretch_x = FreeParameter(0.0, Unbounded())
stretch_y = FreeParameter(0.0, Unbounded())
axis_ratio = DependentParameter(lambda u, v: np.exp(-2 * np.sqrt(u*u + v*v)),
                                stretch_x, stretch_y)
major_radius = DependentParameter(lambda r, q: r / np.sqrt(q), radius, axis_ratio)
angle = DependentParameter(lambda u, v: 0.5 * np.arctan2(v, u), stretch_x, stretch_y)

set_engine('levmar')
set_max_iterations(200)
# At this scale the modified residual approaches a Gaussian-noise residual.
set_modified_chi_squared_scale(1e8)
add_model(image, SersicModel(x, y, flux, major_radius, axis_ratio, angle, 0.5))
for name, parameter in (
    ('fit_x', x), ('fit_y', y), ('fit_flux', flux), ('fit_major_radius', major_radius),
    ('fit_axis_ratio', axis_ratio), ('fit_angle', angle),
):
    add_output_column(name, parameter)
"""


def _measurements(catalog: dict, anchors_xy: np.ndarray) -> list[dict]:
    """Align the native ASSOC output with the provided anchors and convert units."""
    # These bits are OUTSIDE, PARTIAL_FIT, INSUFFICIENT_DATA, ERROR, MEMORY,
    # and BAD_PROJECTION in the native SourceFlags definition.
    failure_mask = (1 << 5) | (1 << 6) | (1 << 7) | (1 << 10) | (1 << 11) | (1 << 12)
    rows = [
        {
            "status": "missing",
            "flux": None,
            "east_mas": None,
            "north_mas": None,
            "half_light_radius_arcsec": None,
            "e1": None,
            "e2": None,
            "flags": None,
        }
        for _ in anchors_xy
    ]
    matched = set()
    columns = (
        "fit_x",
        "fit_y",
        "fit_flux",
        "fit_major_radius",
        "fit_axis_ratio",
        "fit_angle",
    )
    for index, assoc in enumerate(catalog["assoc_values"]):
        row_id = int(assoc[2])
        if not 0 <= row_id < len(rows) or row_id != assoc[2] or row_id in matched:
            raise ValueError(
                f"invalid or duplicate SourceXtractor++ anchor ID {assoc[2]}"
            )
        matched.add(row_id)
        row = rows[row_id]
        flags = int(catalog["fmf_flags"][index])
        row["flags"] = flags
        values = [float(catalog[name][index]) for name in columns]
        x, y, flux, major, ratio, angle = values
        if (
            flags & failure_mask
            or not all(math.isfinite(value) for value in values)
            or flux <= 0
            or major <= 0
            or not 0 < ratio <= 1
        ):
            row["status"] = "fit_failed"
            continue
        # Positions passed through ASSOC retain the one-based FITS convention.
        x_anchor, y_anchor = anchors_xy[row_id] + 1
        distortion = (1 - ratio**2) / (1 + ratio**2)
        row.update(
            status="fit",
            flux=flux,
            east_mas=float((x - x_anchor) * _PIXEL_SCALE_ARCSEC * 1000),
            north_mas=float((y - y_anchor) * _PIXEL_SCALE_ARCSEC * 1000),
            half_light_radius_arcsec=major * math.sqrt(ratio) * _PIXEL_SCALE_ARCSEC,
            e1=distortion * math.cos(2 * angle),
            e2=distortion * math.sin(2 * angle),
        )
    return rows


def fit_sourcextractor(
    image_path: Path,
    psf_path: Path,
    anchors_xy: np.ndarray,
    output_dir: Path,
    *,
    executable: str,
) -> tuple[list[dict], dict]:
    """Measure a 0.2 arcsec/pixel fixture and return one row per nominal anchor."""
    anchors = np.asarray(anchors_xy, dtype=np.float64)
    if (
        anchors.ndim != 2
        or anchors.shape[1] != 2
        or not len(anchors)
        or not np.isfinite(anchors).all()
        or np.unique(anchors, axis=0).shape != anchors.shape
    ):
        raise ValueError("expected a nonempty array of distinct finite (x, y) anchors")
    binary = shutil.which(executable)
    if binary is None:
        raise FileNotFoundError(f"SourceXtractor++ executable not found: {executable}")
    binary = Path(binary).absolute()
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["PYTHONNOUSERSITE"] = "1"
    prefix = binary.parent.parent
    if (prefix / "conda-meta").is_dir():
        env["PYTHONHOME"] = str(prefix)
    version = subprocess.run(
        [str(binary), "--version"], capture_output=True, text=True, check=True, env=env
    ).stdout.strip()

    image_path = image_path.resolve(strict=True)
    psf_path = psf_path.resolve(strict=True)
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    image = np.asarray(torchfits.read(str(image_path)))
    if image.ndim != 2 or np.any(anchors < 0) or np.any(anchors >= image.shape[::-1]):
        raise ValueError("expected a 2D measurement image containing all anchors")
    # Initialize flux from the unweighted aperture sum in the common stamp.
    # The floor keeps the positive-flux parameter defined in a noise-only stamp.
    flux_guesses = []
    for x, y in np.rint(anchors).astype(int):
        stamp = image[
            max(y - _HALF_WIDTH_PX, 0) : y + _HALF_WIDTH_PX + 1,
            max(x - _HALF_WIDTH_PX, 0) : x + _HALF_WIDTH_PX + 1,
        ]
        flux_guesses.append(
            max(float(np.sum(stamp - _SKY_COUNTS)), _NOISE_SIGMA_COUNTS)
        )
    associations = output_dir / "anchors.txt"
    # ASSOC with a coordinate-only reference image requires sky coordinates.
    # Keep the original one-based pixels as separate metadata for initialization.
    world = WCS(dict(torchfits.read_header(str(image_path)))).all_pix2world(anchors, 0)
    # ASSOC infers types from the first row. An exactly integral first
    # aperture sum must not force all subsequent fluxes to be integers.
    np.savetxt(
        associations,
        np.column_stack((world, np.arange(len(anchors)), flux_guesses, anchors + 1)),
        fmt=("%.16e", "%.16e", "%d", "%.12e", "%.12e", "%.12e"),
    )

    config = output_dir / "measure.py"
    config.write_text(
        _MEASUREMENTS.format(image=str(image_path), psf=str(psf_path), sky=_SKY_COUNTS)
    )
    catalog = output_dir / "catalog.fits"
    catalog.unlink(missing_ok=True)
    log_path = output_dir / "sourcextractor.log"
    options = {
        "reference-image": str(image_path),
        "assoc-catalog": associations.name,
        "assoc-columns": "1,2",
        "assoc-copy": "5,6,3,4",
        "assoc-coord-type": "WORLD",
        "assoc-default-pixel-size": _ASSOC_RADIUS_PX,
        "segmentation-algorithm": "ASSOC",
        "grouping-algorithm": "NONE",
        "partition-multithreshold": "false",
        "python-config-file": config.name,
        "output-properties": "FlexibleModelFitting,AssocMode",
        "output-catalog-format": "FITS",
        "output-catalog-filename": catalog.name,
        "progress-bar": 0,
        "thread-count": 0,
    }
    command = [str(binary), *(f"--{key}={value}" for key, value in options.items())]
    fit_start = time.perf_counter()
    with log_path.open("w") as log:
        completed = subprocess.run(
            command,
            cwd=output_dir,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    native_seconds = time.perf_counter() - fit_start
    if completed.returncode or not catalog.is_file():
        raise RuntimeError(
            f"SourceXtractor++ did not produce a catalogue. See {log_path}"
        )
    with torchfits.open(str(catalog)) as hdus:
        native = hdus[1].read(mmap=False)
    rows = _measurements(native, anchors)
    windows = np.column_stack(
        (native["fmf_fitting_areas_x"], native["fmf_fitting_areas_y"])
    )
    return rows, {
        "executable": str(binary),
        "version": version,
        "command": command,
        "model": "PSFEx-convolved elliptical Sérsic with n=0.5",
        "weighting": "SourceXtractor++ constant variance estimated from the image",
        "native_window_sizes": np.unique(windows, axis=0).tolist(),
        "native_seconds": native_seconds,
        "end_to_end_seconds": time.perf_counter() - start,
        "requested_rows": len(anchors),
        "fit_rows": sum(row["status"] == "fit" for row in rows),
        "failed_rows": sum(row["status"] == "fit_failed" for row in rows),
        "missing_rows": sum(row["status"] == "missing" for row in rows),
        "measurement_config": str(config),
        "log": str(log_path),
        "catalog": str(catalog),
    }
