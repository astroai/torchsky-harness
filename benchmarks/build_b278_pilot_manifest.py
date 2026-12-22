"""Freeze the archive groups and evidence for a bounded WIRCam–VIRCAM pilot."""

from __future__ import annotations

import argparse
import csv
import json
import warnings
from pathlib import Path
from statistics import median
from urllib.parse import urlsplit
from xml.etree import ElementTree

import numpy as np
from astropy.wcs import WCS, FITSFixedWarning

from benchmarks.stage_eso_footprint_headers import WCS_PREFIXES
from torchsky_harness.subject import sha256

VOTABLE = {"v": "http://www.ivoa.net/xml/VOTable/v1.3"}


def data_links(path, product):
    table = ElementTree.parse(path).find(".//v:TABLE", VOTABLE)
    names = [field.attrib["name"] for field in table.findall("v:FIELD", VOTABLE)]
    rows = [
        dict(zip(names, (cell.text for cell in row), strict=True))
        for row in table.findall(".//v:TR", VOTABLE)
    ]

    def product_row(semantics, category):
        matches = [
            row
            for row in rows
            if row["ID"] == f"ivo://eso.org/ID?{product}"
            and row["semantics"] == semantics
            and row["eso_category"] == category
        ]
        if len(matches) != 1:
            raise ValueError(f"{product}: expected one {category} DataLink row")
        row = matches[0]
        url = urlsplit(row["access_url"])
        if url.scheme != "https" or url.netloc != "dataportal.eso.org":
            raise ValueError(f"{product}: unexpected ESO product URL")
        return {
            "eso_id": url.path.rsplit("/", 1)[-1],
            "url": row["access_url"],
            "archive_bytes": int(row["content_length"]),
            "original_filename": row["eso_origfile"],
        }

    science = product_row("#this", "SCIENCE.MEFIMAGE")
    if science["eso_id"] != product:
        raise ValueError(f"{product}: science identifier mismatch")
    return {
        "science": science,
        "confidence": product_row("#auxiliary", "ANCILLARY.WEIGHTMAP"),
        "datalink_response_sha256": sha256(path),
        "datalink_query": f"https://archive.eso.org/datalink/links?ID=ivo://eso.org/ID?{product}",
    }


def geometry_stats(rows):
    if any(row["geometry_status"] != "complete" for row in rows):
        raise ValueError("an exposure pair has unavailable detector geometry")
    area = [row["known_union_overlap"]["overlap_arcmin2"] for row in rows]
    delta = [row["known_union_overlap"]["resolution_delta_arcmin2"] for row in rows]
    return {
        "pairs": len(rows),
        "pairs_with_overlap": sum(v > 0 for v in area),
        "overlap_arcmin2_min_median_max": [min(area), median(area), max(area)],
        "max_resolution_delta_arcmin2": max(delta),
        "unresolved_detector_pair_zeros": sum(
            row["detector_pair_counts"]["unresolved_zero"] for row in rows
        ),
    }


def cutout_dither_support(reduced, native_audit, grid=64):
    """Count sampled support from each calibrated VIRCAM pawprint on the candidate crop."""
    crop = native_audit["vircam"]
    parents = [f for f in reduced if f["primary"]["ARCFILE"] == crop["science_parent"]]
    if len(parents) != 1:
        raise ValueError("candidate cutout parent not found")
    chosen = next(
        x for x in parents[0]["detectors"] if x["detector_id"] == crop["detector"]
    )
    height, width = crop["shape_yx"]
    u = (np.arange(grid) + 0.5) / grid
    x, y = np.meshgrid(u * width - 0.5, u * height - 0.5)
    origin = crop["same_cutout_origin_xy_zero_based_in_both_parents"]

    def original_wcs(header):
        cards = {
            key: value for key, value in header.items() if key.startswith(WCS_PREFIXES)
        }
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="RADECSYS=.*", category=FITSFixedWarning
            )
            return WCS(cards, fix=False).celestial

    sky = original_wcs(chosen["header"]).pixel_to_world(
        x.ravel() + origin[0], y.ravel() + origin[1]
    )
    rows = []
    for frame in reduced:
        covered = np.zeros(len(sky), dtype=bool)
        chips = []
        for detector in frame["detectors"]:
            h = detector["header"]
            vx, vy = original_wcs(h).world_to_pixel(sky)
            inside = (
                (vx >= -0.5)
                & (vx < h["NAXIS1"] - 0.5)
                & (vy >= -0.5)
                & (vy < h["NAXIS2"] - 0.5)
            )
            if np.any(inside):
                chips.append(detector["hdu"])
                covered |= inside
        rows.append(
            {
                "pawprint_id": frame["frame_id"],
                "detector_hdus": chips,
                "samples_inside": int(covered.sum()),
                "candidate_crop_samples": len(covered),
            }
        )
    return {
        "samples_per_axis": grid,
        "support": "header geometry only, before confidence and science masks",
        "pawprints": rows,
    }


def build(raw_roster, wircam_manifest, card, datalink_dir):
    with raw_roster.open() as f:
        selected = {
            row["dp_id"]: row for row in csv.DictReader(f) if row["filter_path"] == "H"
        }
    wircam = json.loads(wircam_manifest.read_text())
    inputs = {
        "raw_eso_header_bundle": card / "vircam_raw_headers.json",
        "reduced_eso_header_bundle": card / "vircam_reduced_headers.json",
        "raw_geometry": card / "raw_detector_overlap.json",
        "reduced_geometry": card / "reduced_detector_overlap.json",
        "pixel_and_anchor_check": card / "native_anchor_support.json",
    }
    decoded = {k: json.loads(v.read_text()) for k, v in inputs.items()}
    raw = decoded["raw_eso_header_bundle"]["frames"]
    reduced = decoded["reduced_eso_header_bundle"]["frames"]
    if set(selected) != {f["frame_id"] for f in raw}:
        raise ValueError("raw H-band header bundle changed the archive roster")
    for frame in [*raw, *reduced]:
        if len(frame["detectors"]) != 16 or frame["missing_vircam_image_extensions"]:
            raise ValueError(
                f"{frame['frame_id']}: expected complete 16-detector header support"
            )
    group_times = sorted({row["tpl_start"] for row in selected.values()})
    if len(group_times) != 2:
        raise ValueError("expected the two frozen raw H-band templates")
    groups = []
    for idx, start in enumerate(group_times):
        raw_ids = [key for key, row in selected.items() if row["tpl_start"] == start]
        visits, covered = [], []
        if sorted(int(selected[i]["tpl_expno"]) for i in raw_ids) != list(range(1, 13)):
            raise ValueError(f"{start}: incomplete raw dither numbers")
        for frame in reduced:
            if frame["primary"]["HIERARCH ESO TPL START"] != start:
                continue
            if (
                frame["primary"]["FILTER"] != "H"
                or frame["primary"]["PRODCATG"] != "SCIENCE.MEFIMAGE"
            ):
                raise ValueError(f"{frame['frame_id']}: incompatible reduced product")
            progenitors = [
                value.removesuffix(".fits")
                for key, value in frame["primary"].items()
                if key.startswith("PROV") and key[4:].isdigit()
            ]
            if len(progenitors) != 2:
                raise ValueError(
                    "expected two jitter exposures per calibrated pawprint"
                )
            covered.extend(progenitors)
            visits.append(
                {
                    "pawprint_id": frame["frame_id"],
                    "mjd_obs": frame["primary"]["MJD-OBS"],
                    "progenitors": progenitors,
                    **data_links(
                        datalink_dir / (frame["frame_id"] + ".xml"), frame["frame_id"]
                    ),
                }
            )
        if sorted(covered) != sorted(raw_ids) or len(visits) != 6:
            raise ValueError(
                f"{start}: reduced pawprints do not partition the complete template"
            )
        ids = {p["pawprint_id"] for p in visits}
        raw_pairs = [
            r
            for r in decoded["raw_geometry"]["exposure_pairs"]
            if r["right_frame_id"] in raw_ids
        ]
        reduced_pairs = [
            r
            for r in decoded["reduced_geometry"]["exposure_pairs"]
            if r["right_frame_id"] in ids
        ]
        if len(raw_pairs) != 12 or len(reduced_pairs) != len(wircam["pairs"]) * 6:
            raise ValueError(f"{start}: incomplete overlap comparison")
        groups.append(
            {
                "role": "reserved_motion_and_quality_gate"
                if idx == 0
                else "development_geometry_and_anchor_support",
                "template_start_utc": start,
                "raw_ids": raw_ids,
                "earliest_reduced_mjd_minus_first_wircam_days": (
                    min(p["mjd_obs"] for p in visits)
                    - wircam["pairs"][0]["mjd_utc_start"]
                ),
                "pawprints": sorted(visits, key=lambda p: p["mjd_obs"]),
                "raw_header_vs_first_wircam": geometry_stats(raw_pairs),
                "reduced_header_vs_all_wircam": geometry_stats(reduced_pairs),
            }
        )
    return {
        "schema_version": 1,
        "scope": "detector geometry and one development pixel cutout; no shared-sky fit",
        "wircam": {
            "night_utc": wircam["date_obs_utc"],
            "role": "development_previously_inspected",
            "detectors": wircam["detector_extnames"],
            "odometer_ids": [p["odometer"] for p in wircam["pairs"]],
            "native_product": "s, instrumental calibration with sky retained",
        },
        "vircam_h_templates": groups,
        "candidate_cutout_dither_support": cutout_dither_support(
            reduced, decoded["pixel_and_anchor_check"]
        ),
        "ahead_of_science_scoring": [
            "The 2010 VIRCAM template is reserved as a unit, pending independent motion/parallax support and usable overlap.",
            "The existing WIRCam night and 2015 VIRCAM template are development. Establish another independent holdout or report same-template conditioning.",
            "The VIRCAM cutout confidence is a support mask. Calibrate variance and reduction sky throughput separately.",
            "Freeze science and guide stars and sky regions before scoring; provisional peak pairs are not external astrometric standards.",
        ],
        "inputs": {
            **{k: {"filename": v.name, "sha256": sha256(v)} for k, v in inputs.items()},
            "raw_roster": {"filename": raw_roster.name, "sha256": sha256(raw_roster)},
            "wircam_manifest": {
                "filename": wircam_manifest.name,
                "sha256": sha256(wircam_manifest),
            },
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-roster", type=Path, required=True)
    parser.add_argument("--wircam-manifest", type=Path, required=True)
    parser.add_argument("--scorecard", type=Path, required=True)
    parser.add_argument("--datalink-dir", type=Path, required=True)
    args = parser.parse_args()
    result = build(
        args.raw_roster, args.wircam_manifest, args.scorecard, args.datalink_dir
    )
    with (args.scorecard / "pilot_manifest.json").open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
