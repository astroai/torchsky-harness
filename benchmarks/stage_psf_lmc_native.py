"""Verify and extract native NIRCam pixels for the frozen LMC PSF pilot."""

from __future__ import annotations

import argparse
from functools import cache
from importlib.metadata import version
import json
from math import isclose, isfinite
from pathlib import Path

from astropy.wcs import WCS, NoConvergence
import numpy as np
import torchfits

from torchsky_harness.subject import sha256

PILOT = (
    Path(__file__).resolve().parents[1]
    / "campaigns/continuous_sky/protocol/in/psf_lmc_pilot.json"
)
PLANES = ("SCI", "ERR", "DQ", "AREA")
ARCSEC_PER_RADIAN = 3600 * 180 / np.pi


def _text(value) -> str:
    return str(value).strip()


def _check_header(header, expected) -> None:
    for key, value in expected.items():
        if _text(header.get(key)) != value:
            raise ValueError(f"{key}={header.get(key)!r}, expected {value!r}")


def _positive(header, key: str) -> float:
    value = float(header[key])
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{key} must be positive and finite")
    return value


def _pixel_area(header) -> tuple[float, float]:
    area_sr = _positive(header, "PIXAR_SR")
    area_a2 = _positive(header, "PIXAR_A2")
    if not isclose(area_sr * ARCSEC_PER_RADIAN**2, area_a2, rel_tol=1e-6):
        raise ValueError("PIXAR_SR and PIXAR_A2 disagree after unit conversion")
    return area_sr, area_a2


def _box_tangent(box):
    tangent = WCS(naxis=2)
    tangent.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    tangent.wcs.crval = [box["ra"], box["dec"]]
    tangent.wcs.crpix = [1, 1]
    tangent.wcs.cdelt = [1 / 3600, 1 / 3600]
    return tangent


class _RegisteredWCS:
    """Compose the native celestial WCS with a translation in the box plane."""

    def __init__(self, native, box, shift_east_north_mas):
        self.native = native
        self.tangent = _box_tangent(box)
        self.shift_arcsec = np.asarray(shift_east_north_mas, dtype=float) / 1000
        if self.shift_arcsec.shape != (2,) or not np.isfinite(self.shift_arcsec).all():
            raise ValueError("registration needs a finite east/north shift pair")

    def all_pix2world(self, pixels, origin):
        sky = self.native.all_pix2world(pixels, origin)
        offset = self.tangent.all_world2pix(sky, 0)
        return self.tangent.all_pix2world(offset + self.shift_arcsec, 0)

    def all_world2pix(self, sky, origin, **kwargs):
        offset = self.tangent.all_world2pix(sky, 0)
        unregistered = self.tangent.all_pix2world(offset - self.shift_arcsec, 0)
        return self.native.all_world2pix(unregistered, origin, **kwargs)


def _cutout_geometry(native, box, shape):
    """Sample the box boundary in its tangent plane and map native pixel centers."""
    tangent = _box_tangent(box)
    half = box["size_arcsec"] / 2
    side = np.linspace(-half, half, 129)
    edge = np.full_like(side, half)
    offsets = np.column_stack(
        [
            np.concatenate((side, side, -edge, edge, [0])),
            np.concatenate((-edge, edge, side, side, [0])),
        ]
    )
    world = tangent.all_pix2world(offsets, 0)
    pixels = native.all_world2pix(world, 0, tolerance=1e-8, maxiter=100)
    if (
        not np.isfinite(pixels).all()
        or np.any(pixels < -0.5)
        or np.any(pixels > np.asarray(shape[::-1]) - 0.5)
    ):
        raise ValueError("sampled box boundary is outside the native detector")
    recovered = tangent.all_world2pix(native.all_pix2world(pixels, 0), 0)
    roundtrip = float(np.max(np.linalg.norm(recovered - offsets, axis=1)))
    if not isfinite(roundtrip) or roundtrip > 1e-5:
        raise ValueError(f"WCS box round trip exceeded 1e-5 arcsec ({roundtrip})")
    lo = np.maximum(0, np.floor(pixels.min(axis=0)).astype(int) - 1)
    hi = np.minimum(shape[::-1], np.ceil(pixels.max(axis=0)).astype(int) + 2)
    x0, y0 = lo.tolist()
    x1, y1 = hi.tolist()
    yy, xx = np.mgrid[y0:y1, x0:x1]
    sky = native.all_pix2world(np.stack((xx, yy), axis=-1).reshape(-1, 2), 0)
    offset = tangent.all_world2pix(sky, 0)
    in_box = np.all(np.abs(offset) <= half, axis=1).reshape(yy.shape)
    if not np.isfinite(offset).all() or not in_box.any():
        raise ValueError("box contains no native pixel centers")
    return (x0, y0, x1, y1), in_box, pixels[-1].tolist(), roundtrip


def _read_planes(path: Path, bounds, shape):
    x0, y0, x1, y1 = bounds
    planes = {}
    checksums = {}
    for name in PLANES:
        _, dimensions = torchfits.read_shape(str(path), name)
        if dimensions != shape:
            raise ValueError(f"{name} dimensions {dimensions} differ from SCI {shape}")
        checksum = torchfits.verify_checksums(str(path), name)
        if not checksum["ok"]:
            raise ValueError(f"{name} FITS checksum failed ({checksum['status']})")
        checksums[name] = checksum["status"]
        cutout = torchfits.read_subset(str(path), name, *bounds).numpy()
        if cutout.shape != (y1 - y0, x1 - x0):
            raise ValueError(
                f"{name} subset dimensions disagree with its detector bounds"
            )
        # Compare the section reader against the ordinary HDU reader on three rows
        # and columns. This also checks the FITS unsigned DQ scaling path.
        iy = np.asarray([0, (y1 - y0) // 2, y1 - y0 - 1])
        ix = np.asarray([0, (x1 - x0) // 2, x1 - x0 - 1])
        samples = torchfits.read(str(path), hdu=name, use_cache=False).numpy()[
            np.ix_(y0 + iy, x0 + ix)
        ]
        if not np.array_equal(samples, cutout[np.ix_(iy, ix)], equal_nan=True):
            raise ValueError(f"{name} subset disagrees with full-HDU pixel probes")
        planes[name] = cutout
    if planes["DQ"].dtype.kind not in "iu" or np.any(planes["DQ"] < 0):
        raise ValueError("DQ must contain unsigned integer flag values")
    if any(planes[name].dtype.kind != "f" for name in ("SCI", "ERR", "AREA")):
        raise ValueError("SCI, ERR and AREA must contain floating-point pixels")
    return planes, checksums


def _file_identity(path: Path) -> dict:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def _registration(path, products, pilot):
    """Use the first selected fit exposure as the relative registration gauge."""
    if (
        not products
        or next(iter(products.values()))[0] != "fit"
        or any(phase not in ("fit", "development") for phase, _ in products.values())
    ):
        raise ValueError(
            "registration requires selected fit and/or development products with a fit anchor"
        )
    data = json.loads(path.read_bytes())
    if data["config"]["similarity"] is not False:
        raise ValueError("registration must contain translation-only corrections")
    shifts = {}
    component = None
    for name, (_, band) in products.items():
        row = data["exposures"].get(name, {})
        group = row.get("component")
        if (
            row.get("registered") is not True
            or row.get("band") != band
            or row.get("detector") != pilot["detector"]
            or type(group) is not int
            or group < 0
        ):
            raise ValueError(f"missing valid registration for {name}")
        if component is not None and group != component:
            raise ValueError(f"incompatible registration component for {name}")
        component = group
        shift = np.asarray(row.get("shift_mas"), dtype=float)
        if shift.shape != (2,) or not np.isfinite(shift).all():
            raise ValueError(f"invalid registration shift for {name}")
        shifts[name] = shift
    anchor = next(iter(shifts))
    reference = shifts[anchor]
    metadata = {
        "source": _file_identity(path.resolve()),
        "reference_archive_uri": pilot["product_uri_prefix"] + anchor,
        "reference_shift_mas_west_north": reference.tolist(),
        "component": component,
        "scope": "Calibration-conditioned diagnostic using external image registration",
    }
    corrections = {
        name: {
            "component": component,
            "source_shift_mas_west_north": shift.tolist(),
            "relative_shift_mas_east_north": ((shift - reference) * [-1, 1]).tolist(),
        }
        for name, shift in shifts.items()
    }
    return metadata, corrections


def _references(primary, ref_dirs, reference_identity):
    references = {}
    paths = {}
    for key, raw_value in primary.items():
        value = _text(raw_value)
        if not key.startswith("R_") or value in {"", "N/A", "NONE"}:
            continue
        name = value.removeprefix("crds://")
        if Path(name).name != name:
            raise ValueError(f"unexpected CRDS reference name in {key}: {value}")
        paths[key] = next((p / name for p in ref_dirs if (p / name).is_file()), None)
        references[key] = {"name": name, "status": "missing"}
        if paths[key] is not None:
            references[key].update(
                reference_identity(paths[key].resolve()), status="hashed"
            )
    return references, paths


def _photometric_reference_checks(primary, science, references, paths, bounds, planes):
    checks = {}
    for card, reftype in (("R_PHOTOM", "PHOTOM"), ("R_AREA", "AREA")):
        path = paths.get(card)
        if path is None:
            continue
        header = torchfits.read_header(str(path), 0)
        _check_header(
            header,
            {
                "REFTYPE": reftype,
                "DETECTOR": primary["DETECTOR"],
                "INSTRUME": primary["INSTRUME"],
                "TELESCOP": "JWST",
            },
        )
        area_sr, area_a2 = _pixel_area(header)
        if reftype == "PHOTOM":
            table = torchfits.read(str(path), hdu="PHOTOM")
            rows = zip(
                table["filter"],
                table["pupil"],
                table["subarray"],
                table["photmjsr"],
                strict=True,
            )
            target = tuple(
                _text(primary[key]) for key in ("FILTER", "PUPIL", "SUBARRAY")
            )
            matches = [
                float(factor)
                for band, pupil, subarray, factor in rows
                if tuple(
                    bytes(value.tolist()).decode("ascii").rstrip(" \0")
                    for value in (band, pupil, subarray)
                )
                == target
            ]
            if len(matches) != 1 or not isclose(
                matches[0], science["PHOTMJSR"], rel_tol=1e-6
            ):
                raise ValueError(
                    "SCI PHOTMJSR disagrees with the matched CRDS PHOTOM row"
                )
            checks["photom_mjysr_per_dn_per_second"] = matches[0]
            checks["photom_header_pixel_area_sr"] = area_sr
        else:
            for key, expected in (("PIXAR_SR", area_sr), ("PIXAR_A2", area_a2)):
                if not isclose(science[key], expected, rel_tol=1e-6):
                    raise ValueError(f"SCI {key} disagrees with CRDS AREA reference")
            x0, y0, x1, y1 = bounds
            dx, dy = (int(primary[key]) - 1 for key in ("SUBSTRT1", "SUBSTRT2"))
            ref = torchfits.read_subset(
                str(path), "SCI", x0 + dx, y0 + dy, x1 + dx, y1 + dy
            ).numpy()
            if not np.array_equal(ref, planes["AREA"], equal_nan=True):
                raise ValueError(
                    "native AREA pixels disagree with the matching CRDS AREA section"
                )
            checks["area_reference_pixels_matched"] = int(ref.size)
        references[card]["status"] = "matched"
    return checks


def _verify_product(
    path: Path,
    record: dict,
    pilot: dict,
    ref_dirs,
    reference_identity,
    output_dir: Path,
    *,
    expected=None,
) -> None:
    record["file"] = _file_identity(path.resolve())
    if expected is not None and any(
        record["file"][key] != expected[key] for key in ("bytes", "sha256")
    ):
        raise ValueError(
            "native FITS file does not match the frozen bytes and checksum"
        )
    primary = torchfits.read_header(str(path), 0)
    _check_header(
        primary,
        {
            "FILENAME": path.name,
            "TELESCOP": "JWST",
            "INSTRUME": "NIRCAM",
            "DETECTOR": pilot["detector"],
            "PUPIL": pilot["pupil"],
            "FILTER": record["filter"],
            "S_WCS": "COMPLETE",
            "S_PHOTOM": "COMPLETE",
        },
    )
    if expected is not None:
        _check_header(primary, expected["calibration"])
    science = torchfits.read_header(str(path), "SCI")
    error = torchfits.read_header(str(path), "ERR")
    for header in (science, error):
        _check_header(header, {"BUNIT": "MJy/sr"})
    area_sr, area_a2 = _pixel_area(science)
    photo = _positive(science, "PHOTMJSR")
    shape = (int(science["NAXIS2"]), int(science["NAXIS1"]))
    if shape != (int(primary["SUBSIZE2"]), int(primary["SUBSIZE1"])):
        raise ValueError("primary subarray size disagrees with SCI pixels")
    native_wcs = WCS(dict(science), fix=False).celestial
    mapping = native_wcs
    if (registration := record.get("registration")) is not None:
        mapping = _RegisteredWCS(
            native_wcs, pilot["box"], registration["relative_shift_mas_east_north"]
        )
    bounds, in_box, center, roundtrip = _cutout_geometry(mapping, pilot["box"], shape)
    planes, checksums = _read_planes(path, bounds, shape)
    valid = in_box & (planes["DQ"] == 0)
    for name in ("SCI", "ERR", "AREA"):
        valid &= np.isfinite(planes[name])
    valid &= (planes["ERR"] > 0) & (planes["AREA"] > 0)
    if not valid.any():
        raise ValueError(
            "no unflagged finite pixels with positive ERR and AREA in the sky box"
        )

    record["native_pixels"] = {
        "bounds_xyxy_zero_based_half_open": bounds,
        "detector_shape_yx": shape,
        "box_center_xy_zero_based": center,
        "array_dtype": {name: str(values.dtype) for name, values in planes.items()},
        "pixels_in_box": int(in_box.sum()),
        "pixels_valid": int(valid.sum()),
        "valid_fraction": float(valid.sum() / in_box.sum()),
        "dq_nonzero_in_box": int((in_box & (planes["DQ"] != 0)).sum()),
        "fits_checksums": checksums,
        "full_hdu_probes_per_plane": 9,
        "wcs": "FITS SCI celestial WCS sampled at 129 positions per box edge",
        "native_wcs_header": dict(native_wcs.to_header(relax=True)),
        "wcs_roundtrip_max_arcsec": roundtrip,
    }
    if registration is not None:
        record["native_pixels"]["wcs"] += " with relative tangent-plane registration"
    record["calibration"] = {
        "pipeline_version": _text(primary["CAL_VER"]),
        "crds_context": _text(primary["CRDS_CTX"]),
        "science_and_error_unit": "MJy/sr",
        "area_plane_unit": "relative to nominal pixel area",
        "pixel_area_sr": area_sr,
        "pixel_area_arcsec2": area_a2,
        "photom_mjysr_per_dn_per_second": photo,
    }
    references, ref_paths = _references(primary, ref_dirs, reference_identity)
    record["calibration"]["references"] = references
    record["calibration"]["independent_checks"] = _photometric_reference_checks(
        primary, science, references, ref_paths, bounds, planes
    )
    npz = output_dir / path.name.replace("_cal.fits", "_native.npz")
    np.savez_compressed(npz, **planes, in_box=in_box, valid=valid)
    record["cutout"] = _file_identity(npz.resolve())
    record["status"] = (
        "verified"
        if all(
            references.get(key, {}).get("status") == "matched"
            for key in ("R_PHOTOM", "R_AREA")
        )
        else "photometric_reference_missing"
    )


def stage(
    input_dirs: list[Path],
    ref_dirs: list[Path],
    output_dir: Path,
    selected: list[str] | None = None,
    *,
    registration: Path | None = None,
) -> dict:
    pilot = json.loads(PILOT.read_text(encoding="utf-8"))
    parent = PILOT.parent / pilot["parent_split"]
    if sha256(parent) != pilot["parent_sha256"]:
        raise ValueError("frozen LMC parent split checksum mismatch")
    products = {
        name: (phase, band)
        for phase, bands in pilot["products"].items()
        for band, names in bands.items()
        for name in names
    }
    if selected is not None and (unknown := set(selected) - products.keys()):
        raise ValueError(
            f"products outside the frozen pilot: {', '.join(sorted(unknown))}"
        )
    active = {
        name: info
        for name, info in products.items()
        if selected is None or name in selected
    }
    registration_info, corrections = None, {}
    if registration is not None:
        registration_info, corrections = _registration(registration, active, pilot)
    output_dir.mkdir(parents=True, exist_ok=False)
    reference_identity = cache(_file_identity)
    records = []
    for name, (phase, band) in active.items():
        record = {
            "archive_uri": pilot["product_uri_prefix"] + name,
            "phase": phase,
            "filter": band,
        }
        if name in corrections:
            record["registration"] = corrections[name]
        records.append(record)
        path = next((p / name for p in input_dirs if (p / name).is_file()), None)
        if path is None:
            record["status"] = "product_missing"
            continue
        try:
            _verify_product(
                path, record, pilot, ref_dirs, reference_identity, output_dir
            )
        except (OSError, KeyError, ValueError, RuntimeError, NoConvergence) as error:
            record.update(status="invalid", reason=str(error))
    report = {
        "scope": "Native pixels, FITS-header WCS coverage and CRDS PHOTOM/AREA agreement",
        "manifest_sha256": sha256(PILOT),
        "parent_split_sha256": pilot["parent_sha256"],
        "frozen_exposure_count": len(products),
        "selected_exposure_count": len(records),
        "verified_exposure_count": sum(
            record["status"] == "verified" for record in records
        ),
        "box": pilot["box"],
        "records": records,
        "versions": {name: version(name) for name in ("astropy", "numpy", "torchfits")},
    }
    if registration_info is not None:
        report["registration"] = registration_info
    (output_dir / "ingestion.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        action="append",
        required=True,
        help="Directory containing frozen archive basenames. Repeat for other roots.",
    )
    parser.add_argument(
        "--ref-dir",
        type=Path,
        action="append",
        default=[],
        help="Directory containing CRDS reference basenames. Repeat for other roots.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New directory for cutouts and the report.",
    )
    parser.add_argument(
        "--product",
        action="append",
        help="Verify only this manifest basename. Repeat to select additional products.",
    )
    parser.add_argument(
        "--registration",
        type=Path,
        help="Apply archived register_xcorr translations to selected fit/development products.",
    )
    args = parser.parse_args()
    report = stage(
        args.input_dir,
        args.ref_dir,
        args.out,
        args.product,
        registration=args.registration,
    )
    return int(report["verified_exposure_count"] != report["selected_exposure_count"])


if __name__ == "__main__":
    raise SystemExit(main())
