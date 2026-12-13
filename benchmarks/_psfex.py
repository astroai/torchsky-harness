"""Fit PSFEx on reserved-split Source Extractor catalogues, one CCD at a time."""

from __future__ import annotations

import math
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import torchfits


def _write_training_catalog(catalog, training_numbers, output):
    """Copy only the requested NUMBER rows and retain the FITS_LDAC image header."""
    numbers = np.asarray(tuple(training_numbers))
    if not numbers.size or numbers.ndim != 1 or numbers.dtype.kind not in "iu":
        raise ValueError("training NUMBERs must be a nonempty sequence of integers")
    if len(np.unique(numbers)) != len(numbers):
        raise ValueError("training NUMBERs must be unique")

    with torchfits.open(str(catalog)) as hdus:
        if len(hdus) != 3 or [hdus[i].header.get("EXTNAME") for i in (1, 2)] != [
            "LDAC_IMHEAD",
            "LDAC_OBJECTS",
        ]:
            raise ValueError(
                "expected one CCD in a Source Extractor FITS_LDAC catalogue"
            )
        objects = hdus["LDAC_OBJECTS"]
        rows = objects.read(mmap=False)
        source_numbers = np.asarray(rows["NUMBER"])
        if len(np.unique(source_numbers)) != len(source_numbers):
            raise ValueError("catalogue NUMBERs must be unique")
        if missing := np.setdiff1d(numbers, source_numbers).tolist():
            raise ValueError(f"training NUMBERs absent from catalogue: {missing}")
        keep = np.isin(source_numbers, numbers)
        size = math.isqrt(rows["VIGNET"].shape[-1])
        vignette_column = objects.columns.index("VIGNET") + 1
        dimensions = objects.header[f"TDIM{vignette_column}"].replace(" ", "")
        if dimensions != f"({size},{size})" or size < 3 or size % 2 == 0:
            raise ValueError("expected odd square Source Extractor vignettes")
        training = torchfits.TableHDU(
            {name: values[keep] for name, values in rows.items()},
            header=objects.header,
        )
        torchfits.HDUList([hdus[0], hdus[1], training]).write(str(output))
    return size


def fit_psfex(
    catalog,
    training_numbers,
    output_dir,
    *,
    executable="psfex",
    degree=2,
    sampling=None,
    recenter=False,
):
    """Fit the spatial PSF for one CCD and return its model path and fit metadata."""
    if not isinstance(degree, int) or degree < 1:
        raise ValueError("PSFEx spatial polynomial degree must be a positive integer")
    if sampling is not None and (not math.isfinite(sampling) or sampling <= 0):
        raise ValueError("PSFEx sampling must be positive and finite")
    binary = shutil.which(executable)
    if binary is None:
        raise FileNotFoundError(f"PSFEx executable not found: {executable}")
    binary = str(Path(binary).resolve())
    training_numbers = tuple(training_numbers)
    terms = math.comb(degree + 2, 2)
    if len(training_numbers) < terms:
        raise ValueError(
            f"at least {terms} training stars are needed for degree {degree}"
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True)
    catalog_name = "training.ldac"
    size = _write_training_catalog(catalog, training_numbers, output_dir / catalog_name)
    config = output_dir / "psfex.conf"
    settings = f"PSF_SAMPLING {sampling}\n" if sampling is not None else ""
    if recenter:
        settings += "PSF_RECENTER Y\n"
    config.write_text(
        f"{settings}"
        f"PSF_SIZE {size},{size}\n"
        f"PSFVAR_DEGREES {degree}\n"
        "PSFVAR_KEYS X_IMAGE,Y_IMAGE\n"
        "PSFVAR_GROUPS 1,1\n"
        "SAMPLE_AUTOSELECT Y\n"
        "CHECKPLOT_TYPE NONE\n"
        "CHECKIMAGE_TYPE NONE\n"
        "WRITE_XML N\n"
        "NTHREADS 1\n"
    )
    version = subprocess.run(
        [binary, "-v"], capture_output=True, text=True, check=True
    ).stdout.strip()
    log_path = output_dir / "psfex.log"
    with log_path.open("w") as log:
        completed = subprocess.run(
            [binary, catalog_name, "-c", config.name],
            cwd=output_dir,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    model = output_dir / "training.psf"
    if completed.returncode or not model.is_file():
        raise RuntimeError(f"PSFEx did not produce a model. See {log_path}")
    header = torchfits.read_header(str(model), hdu="PSF_DATA")
    if header.get("POLDEG1") != degree or header.get("ACCEPTED", 0) < terms:
        raise ValueError(
            f"PSFEx could not constrain the requested degree. See {log_path}"
        )
    return model, {
        "executable": binary,
        "version": version,
        "spatial_degree": degree,
        "training_rows": len(training_numbers),
        "loaded_rows": header["LOADED"],
        "accepted_rows": header["ACCEPTED"],
        "sample_scale_px": header["PSF_SAMP"],
        "recenter": recenter,
    }


def render_psfex(model_path, xy, stamp_origins, size):
    """Draw the ePSF at zero-based CCD coordinates into the specified odd stamps."""
    import galsim
    from galsim.des import DES_PSFEx

    xy = np.asarray(xy, dtype=np.float64)
    stamp_origins = np.asarray(stamp_origins)
    if xy.ndim != 2 or xy.shape[1] != 2 or xy.shape != stamp_origins.shape:
        raise ValueError("positions and stamp origins must have matching (n, 2) shapes")
    if not np.isfinite(xy).all() or stamp_origins.dtype.kind not in "iu":
        raise ValueError("expected finite positions and integer stamp origins")
    if not isinstance(size, int) or size <= 0 or size % 2 == 0:
        raise ValueError("stamp size must be a positive odd integer")

    with torchfits.open(str(model_path)) as hdus:
        model = hdus["PSF_DATA"]
        header = model.header
        basis = np.asarray(model.read(mmap=False)["PSF_MASK"]).reshape(
            1, header["PSFAXIS3"], header["PSFAXIS2"], header["PSFAXIS1"]
        )
    # GalSim accepts an HDU-like object. FITS reads stay in torchfits.
    data = SimpleNamespace(field={"PSF_MASK": basis}.__getitem__)
    psfex = DES_PSFEx(SimpleNamespace(header=header, data=data))
    predictions = np.empty((len(xy), size, size), dtype=np.float32)
    for index, (position, origin) in enumerate(zip(xy, stamp_origins, strict=True)):
        image_pos = galsim.PositionD(*(position + 1))
        offset = galsim.PositionD(*(position - origin - size // 2))
        psf = psfex.getPSF(image_pos)
        predictions[index] = psf.drawImage(
            nx=size, ny=size, scale=1, method="no_pixel", offset=offset
        ).array
    return predictions
