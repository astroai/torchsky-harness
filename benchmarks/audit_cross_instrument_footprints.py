"""Audit cross-instrument sky support from detector WCS headers.

Each side accepts FITS exposures or JSON bundles with a `frames` list. Frames
declare `frame_id` and `detectors`. Each detector declares its zero-based `hdu`
and a FITS `header` object, which may be null. Optional detector fields are
`detector_id` and one-based `pixel_bounds` in x-min, x-max, y-min, y-max order.
"""

from __future__ import annotations

import argparse
import json
import re
import warnings
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import product
from operator import index
from pathlib import Path

import numpy as np
import torchfits
from astropy.wcs import WCS, FITSFixedWarning, WcsError
from astropy.wcs.utils import pixel_to_skycoord

ARCMIN2_PER_SR = (60 * 180 / np.pi) ** 2
DATASEC = re.compile(r"\s*\[\s*(\d+)\s*:\s*(\d+)\s*,\s*(\d+)\s*:\s*(\d+)\s*\]\s*")


@dataclass
class Detector:
    hdu: int
    detector_id: str
    status: str = "invalid"
    reason: str | None = None
    pixel_bounds: tuple[float, ...] | None = None
    bounds_source: str | None = None
    wcs_warnings: list[str] = field(default_factory=list)
    sky: np.ndarray | None = None


@dataclass
class Frame:
    frame_id: str
    source: str
    detectors: list[Detector]
    reason: str | None = None


@dataclass
class Polygon:
    vertices: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    area_arcmin2: float


def _image_shape(header):
    prefix = "Z" if header.get("ZIMAGE") else ""
    if header.get(f"{prefix}NAXIS") != 2:
        raise ValueError("expected a two-axis science image")
    width, height = (index(header[f"{prefix}NAXIS{i}"]) for i in (1, 2))
    if min(width, height) < 1:
        raise ValueError("nonpositive image dimensions")
    return width, height


def _native_bounds(header, explicit):
    if explicit is not None:
        bounds = tuple(map(float, explicit))
        source = "explicit"
    elif "DATASEC" in header:
        section = DATASEC.fullmatch(str(header["DATASEC"]))
        if section is None:
            raise ValueError(f"invalid DATASEC {header['DATASEC']!r}")
        x1, x2, y1, y2 = map(int, section.groups())
        bounds = (
            min(x1, x2) - 0.5,
            max(x1, x2) + 0.5,
            min(y1, y2) - 0.5,
            max(y1, y2) + 0.5,
        )
        source = "DATASEC"
    else:
        width, height = _image_shape(header)
        bounds = (0.5, width + 0.5, 0.5, height + 0.5)
        source = "ZNAXIS" if header.get("ZIMAGE") else "NAXIS"
    x_min, x_max, y_min, y_max = bounds
    if not (
        np.isfinite(bounds).all() and 0.5 <= x_min < x_max and 0.5 <= y_min < y_max
    ):
        raise ValueError("invalid one-based pixel-edge bounds")
    if header.get("ZNAXIS" if header.get("ZIMAGE") else "NAXIS") is not None:
        width, height = _image_shape(header)
        if x_max > width + 0.5 or y_max > height + 0.5:
            raise ValueError("pixel bounds extend outside the science image")
    return bounds, source


def _detector(hdu, header, edge_samples, detector_id=None, pixel_bounds=None):
    name = header.get("EXTNAME") if isinstance(header, Mapping) else None
    detector_id = str(detector_id or name or hdu)
    result = Detector(hdu, detector_id)
    if header is None:
        result.status = "missing"
        result.reason = "detector header unavailable"
        return result
    if not isinstance(header, Mapping):
        result.reason = "detector header must be an object"
        return result
    try:
        bounds, result.bounds_source = _native_bounds(header, pixel_bounds)
        result.pixel_bounds = bounds
        x_min, x_max, y_min, y_max = bounds
        corners = np.array(
            [(x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max)]
        )
        t = np.arange(edge_samples)[:, None] / edge_samples
        edges = [
            start + t * (end - start)
            for start, end in zip(corners, np.roll(corners, -1, axis=0), strict=True)
        ]
        pixels = np.vstack([(corners[0] + corners[2]) / 2, *edges])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", FITSFixedWarning)
            wcs = WCS(header)
            if not wcs.has_celestial or wcs.pixel_n_dim != 2:
                raise ValueError("expected a two-dimensional celestial WCS")
            sky = pixel_to_skycoord(*pixels.T, wcs, origin=1, mode="all").icrs
        result.wcs_warnings = [str(w.message) for w in caught]
        vectors = sky.cartesian.xyz.value.T
        if not np.isfinite(vectors).all() or np.any(vectors[1:] @ vectors[0] <= 0):
            raise ValueError(
                "invalid celestial coordinates or footprint beyond tangent hemisphere"
            )
        result.sky = vectors
        result.status = "valid"
    except (KeyError, TypeError, ValueError, OverflowError, WcsError) as exc:
        result.reason = str(exc)
    return result


def _load_input(spec, edge_samples):
    label, sep, location = spec.partition("=")
    path = Path(location if sep else spec)
    if path.suffix.lower() == ".json":
        bundle = json.loads(path.read_text())
        if sep and len(bundle["frames"]) != 1:
            raise ValueError("FRAME_ID=path.json requires exactly one bundled frame")
        frames = []
        for item in bundle["frames"]:
            detectors = [
                _detector(
                    d["hdu"],
                    d.get("header"),
                    edge_samples,
                    d.get("detector_id"),
                    d.get("pixel_bounds"),
                )
                for d in item["detectors"]
            ]
            hdus = [d.hdu for d in detectors]
            if any(type(hdu) is not int or hdu < 0 for hdu in hdus) or len(
                set(hdus)
            ) != len(hdus):
                raise ValueError(
                    "detector HDUs must be unique, nonnegative integer indices"
                )
            frame_id = label if sep else item["frame_id"]
            if not isinstance(frame_id, str) or not frame_id:
                raise ValueError("each frame requires a nonempty frame_id")
            frames.append(
                Frame(
                    frame_id,
                    str(path),
                    detectors,
                    item.get("reason")
                    or (None if detectors else "no detector headers"),
                )
            )
        return frames

    frame_id = (
        label if sep else Path(path.name.removesuffix(".fz").removesuffix(".gz")).stem
    )
    if not frame_id:
        raise ValueError("empty frame ID")
    frame = Frame(frame_id, str(path), [])
    if not path.is_file():
        frame.reason = "FITS input unavailable"
        return [frame]
    try:
        with torchfits.open(str(path)) as hdus:
            for hdu, entry in enumerate(hdus):
                try:
                    header = entry.header
                except (OSError, ValueError, torchfits.TorchFitsError) as exc:
                    frame.detectors.append(Detector(hdu, str(hdu), "missing", str(exc)))
                    continue
                extension = str(header.get("XTENSION", "")).strip().upper()
                is_image = extension == "IMAGE" or (
                    hdu == 0 and header.get("NAXIS", 0) != 0
                )
                if is_image or header.get("ZIMAGE"):
                    frame.detectors.append(_detector(hdu, header, edge_samples))
    except (OSError, ValueError, torchfits.TorchFitsError) as exc:
        frame.reason = str(exc)
    if not frame.detectors and frame.reason is None:
        frame.reason = "no detector image HDUs"
    return [frame]


def _projection_center(detectors):
    directions = np.array([detector.sky[0] for detector in detectors])
    mean = directions.mean(axis=0)
    all_vertices = np.vstack([detector.sky[1:] for detector in detectors])
    candidates = np.vstack([np.eye(3), -np.eye(3)])
    if np.linalg.norm(mean) > np.finfo(float).eps:
        mean /= np.linalg.norm(mean)
        if np.all(all_vertices @ mean > 0):
            return mean
        candidates = np.vstack([mean, candidates])
    # Avoid the projection singularity if the supplied pointings span the sky.
    return candidates[np.argmax((all_vertices @ candidates.T).min(axis=0))]


def _project(sky, center):
    axis = np.eye(3)[np.argmin(np.abs(center))]
    east = np.cross(axis, center)
    east /= np.linalg.norm(east)
    north = np.cross(center, east)
    # Lambert azimuthal equal-area projection of unit ICRS vectors.
    denominator = 1 + sky[1:] @ center
    if np.any(denominator <= np.finfo(float).eps):
        raise ValueError("footprint crosses the equal-area projection singularity")
    points = (sky[1:] @ np.array([east, north]).T) * np.sqrt(2 / denominator[:, None])
    x, y = (points - points[0]).T
    area = abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2
    if not np.isfinite(area) or area <= 0:
        raise ValueError("degenerate projected footprint")
    return Polygon(
        points, points.min(axis=0), points.max(axis=0), float(area * ARCMIN2_PER_SR)
    )


def _ray_mask(vertices, x, y):
    a = vertices
    b = np.roll(vertices, -1, axis=0)
    lower = np.minimum(a[:, 1], b[:, 1])
    upper = np.maximum(a[:, 1], b[:, 1])
    # Half-open vertical edges give one crossing at each vertex.
    row, edge = np.nonzero((lower <= y[:, None]) & (y[:, None] < upper))
    start, end = a[edge], b[edge]
    crossing = start[:, 0] + ((y[row] - start[:, 1]) / (end[:, 1] - start[:, 1])) * (
        end[:, 0] - start[:, 0]
    )
    column = np.searchsorted(x, crossing, side="left")
    events = np.zeros((len(y), len(x) + 1), dtype=np.uint8)
    np.bitwise_xor.at(events, (row, column), 1)
    return np.bitwise_xor.accumulate(events[:, :-1], axis=1).astype(bool)


def _rasterize(left, right, candidates, lower, upper, shape_xy):
    nx, ny = shape_xy
    dx, dy = (upper - lower) / shape_xy
    x = lower[0] + (np.arange(nx) + 0.5) * dx
    y = lower[1] + (np.arange(ny) + 0.5) * dy
    left_masks = {
        i: _ray_mask(left[i].vertices, x, y) for i in {i for i, _ in candidates}
    }
    right_masks = {
        j: _ray_mask(right[j].vertices, x, y) for j in {j for _, j in candidates}
    }
    cell_area = float(dx * dy * ARCMIN2_PER_SR)
    pair_areas = {
        pair: np.count_nonzero(left_masks[pair[0]] & right_masks[pair[1]]) * cell_area
        for pair in candidates
    }
    left_union = np.logical_or.reduce(list(left_masks.values()))
    right_union = np.logical_or.reduce(list(right_masks.values()))
    union_area = np.count_nonzero(left_union & right_union) * cell_area
    return (
        pair_areas,
        union_area,
        {"shape_yx": [int(ny), int(nx)], "cell_arcmin2": cell_area},
    )


def _area_result(coarse, fine, status):
    return {
        "status": status,
        "overlap_arcmin2": fine,
        "coarse_overlap_arcmin2": coarse,
        "resolution_delta_arcmin2": None if fine is None else abs(fine - coarse),
    }


def _frame_pair(left_frame, right_frame, left, right, resolution, omit_disjoint):
    candidates = {}
    for (i, a), (j, b) in product(left.items(), right.items()):
        lower = np.maximum(a.lower, b.lower)
        upper = np.minimum(a.upper, b.upper)
        if np.all(upper > lower):
            candidates[i, j] = (lower, upper)

    if candidates:
        lower, upper = np.moveaxis(list(candidates.values()), 1, 0)
        lower, upper = lower.min(axis=0), upper.max(axis=0)
        span = upper - lower
        # Double both axes, including the narrow axis in a sliver of overlap.
        coarse_shape = np.maximum(1, np.ceil(resolution * (span / max(span)))).astype(
            int
        )
        coarse, union_coarse, coarse_grid = _rasterize(
            left, right, candidates, lower, upper, coarse_shape
        )
        fine, union_fine, fine_grid = _rasterize(
            left, right, candidates, lower, upper, 2 * coarse_shape
        )
    else:
        coarse, fine = {}, {}
        coarse_grid = fine_grid = None
        union_coarse = union_fine = 0.0

    counts = Counter(
        {"overlap": 0, "disjoint_bounds": 0, "unresolved_zero": 0, "unavailable": 0}
    )
    rows = []
    for a, b in product(left_frame.detectors, right_frame.detectors):
        key = a.hdu, b.hdu
        if a.hdu not in left or b.hdu not in right:
            metrics = _area_result(None, None, "unavailable")
        elif key in candidates:
            metrics = _area_result(
                coarse[key], fine[key], "overlap" if fine[key] else "unresolved_zero"
            )
        else:
            metrics = _area_result(0.0, 0.0, "disjoint_bounds")
        counts[metrics["status"]] += 1
        if not (omit_disjoint and metrics["status"] == "disjoint_bounds"):
            rows.append({"left_hdu": a.hdu, "right_hdu": b.hdu, **metrics})

    if left and right:
        status = (
            "complete"
            if len(left) == len(left_frame.detectors)
            and len(right) == len(right_frame.detectors)
            and left_frame.reason is None
            and right_frame.reason is None
            else "partial"
        )
        overlap_status = (
            "overlap"
            if union_fine
            else ("unresolved_zero" if candidates else "disjoint_bounds")
        )
    else:
        status = overlap_status = "unavailable"
        union_coarse = union_fine = None
    return {
        "left_frame_id": left_frame.frame_id,
        "right_frame_id": right_frame.frame_id,
        "geometry_status": status,
        "grids": {"coarse": coarse_grid, "fine": fine_grid},
        "known_union_overlap": _area_result(union_coarse, union_fine, overlap_status),
        "detector_pair_counts": dict(counts),
        "detector_pairs": rows,
    }


def audit(
    left_specs, right_specs, *, edge_samples=64, resolution=512, omit_disjoint=False
):
    if edge_samples < 2 or resolution < 2:
        raise ValueError("edge-samples and resolution must be at least 2")
    sides = [
        [frame for spec in specs for frame in _load_input(spec, edge_samples)]
        for specs in (left_specs, right_specs)
    ]
    for frames in sides:
        if not frames or len({f.frame_id for f in frames}) != len(frames):
            raise ValueError(
                "each side must have distinct frame IDs and at least one frame"
            )
    detectors = [
        d for frames in sides for f in frames for d in f.detectors if d.sky is not None
    ]
    center = _projection_center(detectors) if detectors else None
    projected = {}
    frame_rows = []
    for frames in sides:
        side_rows = []
        for frame in frames:
            polygons = projected[id(frame)] = {}
            detector_rows = []
            for detector in frame.detectors:
                if detector.sky is not None:
                    try:
                        polygons[detector.hdu] = _project(detector.sky, center)
                    except ValueError as exc:
                        detector.status, detector.reason = "invalid", str(exc)
                polygon = polygons.get(detector.hdu)
                detector_rows.append(
                    {
                        "hdu": detector.hdu,
                        "detector_id": detector.detector_id,
                        "status": detector.status,
                        "reason": detector.reason,
                        "pixel_bounds": detector.pixel_bounds,
                        "bounds_source": detector.bounds_source,
                        "wcs_warnings": detector.wcs_warnings,
                        "area_arcmin2": polygon.area_arcmin2 if polygon else None,
                    }
                )
            side_rows.append(
                {
                    "frame_id": frame.frame_id,
                    "source": frame.source,
                    "reason": frame.reason,
                    "detectors": detector_rows,
                }
            )
        frame_rows.append(side_rows)
    return {
        "schema_version": 1,
        "method": {
            "support": "native detector WCS and pixel bounds",
            "projection": "Lambert azimuthal equal-area, ICRS",
            "raster_inclusion": "even-odd point-in-polygon at cell centers",
            "projection_center_icrs_unit_vector": None
            if center is None
            else center.tolist(),
            "edge_samples_per_edge": edge_samples,
            "coarse_resolution_long_axis": resolution,
            "fine_resolution_long_axis": 2 * resolution,
            "omit_disjoint": omit_disjoint,
        },
        "left_frames": frame_rows[0],
        "right_frames": frame_rows[1],
        "exposure_pairs": [
            _frame_pair(
                lf, rf, projected[id(lf)], projected[id(rf)], resolution, omit_disjoint
            )
            for lf, rf in product(*sides)
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--left",
        action="append",
        required=True,
        metavar="[FRAME_ID=]PATH",
        help="FITS file or JSON frame bundle, repeatable",
    )
    parser.add_argument(
        "--right",
        action="append",
        required=True,
        metavar="[FRAME_ID=]PATH",
        help="FITS file or JSON frame bundle, repeatable",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="write the JSON report here"
    )
    parser.add_argument(
        "--edge-samples", type=int, default=64, help="samples per native edge"
    )
    parser.add_argument(
        "--resolution", type=int, default=512, help="coarse grid long-axis cells"
    )
    parser.add_argument(
        "--omit-disjoint", action="store_true", help="omit bounding-box disjoint rows"
    )
    args = parser.parse_args(argv)
    try:
        report = audit(
            args.left,
            args.right,
            edge_samples=args.edge_samples,
            resolution=args.resolution,
            omit_disjoint=args.omit_disjoint,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
