"""Compare M92 fluxes and positions within the common native search patches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np

from benchmarks.score_psf_blind_catalog import match_sources
from torchsky_harness.subject import sha256


def _read_dolphot(catalogue: Path, columns: Path, *, forced=False):
    indices = {}
    for line in columns.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"\s*(\d+)\.\s+(.+?)\s*", line)
        if match is not None:
            indices[match[2]] = int(match[1]) - 1

    def column(prefix):
        hits = [index for name, index in indices.items() if name.startswith(prefix)]
        if len(hits) != 1:
            raise ValueError(f"expected one DOLPHOT column for {prefix!r}")
        return hits[0]

    data = np.loadtxt(catalogue, ndmin=2)
    if not len(data) or data.shape[1] != max(indices.values(), default=-1) + 1:
        raise ValueError("DOLPHOT catalogue does not match its column declaration")
    x = data[:, column("Object X position on reference image")]
    y = data[:, column("Object Y position on reference image")]
    extension = data[:, column("Extension (zero for base image)")]
    kind = data[:, column("Object type (")]
    flag = data[:, column("Photometry quality flag, NIRCAM_F277W")]
    abmag = data[:, column("Instrumental ABMAG magnitude, NIRCAM_F277W")]
    eligible = (
        (extension == 1)
        & ((kind == 1) | (kind == 2))
        & ((flag == 0) | forced)
        & np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(abmag)
        & (abmag < 90)
    )
    sources = [
        {
            "catalogue_row_zero_based": int(i),
            "x_px": float(x[i] - 0.5),
            "y_px": float(y[i] - 0.5),
            "flux_ujy": float(1e6 * 10 ** (-0.4 * (abmag[i] - 8.9))),
        }
        for i in np.flatnonzero(eligible)
    ]
    if any(not np.isfinite(source["flux_ujy"]) for source in sources):
        raise ValueError("nonfinite DOLPHOT AB flux")
    return len(data), sources


def compare(native: Path, catalogue: Path, columns: Path) -> dict:
    """Measure catalogue agreement on shared exposures and search domains."""
    report = json.loads(native.read_bytes())
    dol_count, dol_stars = _read_dolphot(catalogue, columns)
    native_count, common_dol_count = 0, 0
    pairs = {radius: [] for radius in (0.5, 1.0)}
    for patch in report["patches"]:
        x0, y0 = patch["regions_by_dither"][0]["native_center_xy_zero_based"]
        # The matched M92 discovery grid spans ±6 reference pixels per axis.
        peer = [
            row
            for row in dol_stars
            if abs(row["x_px"] - x0) <= 6 and abs(row["y_px"] - y0) <= 6
        ]
        batch = []
        for star in patch["sources"]:
            x, y = star["native_xy_zero_based_by_dither"][0]
            batch.append({**star, "x_px": x, "y_px": y})
        common_dol_count += len(peer)
        native_count += len(batch)
        for radius, matches in pairs.items():
            left, right = match_sources(batch, peer, radius)
            for i, j in zip(left, right, strict=True):
                actual, baseline = batch[i], peer[j]
                dx = actual["x_px"] - baseline["x_px"]
                dy = actual["y_px"] - baseline["y_px"]
                matches.append(
                    {
                        "patch_index": patch["patch_index"],
                        "torchsky_source": actual["source_index"],
                        "dolphot_row": baseline["catalogue_row_zero_based"],
                        "dx_px": dx,
                        "dy_px": dy,
                        "separation_px": float(np.hypot(dx, dy)),
                        "torchsky_flux_ujy": actual["flux_ujy"],
                        "dolphot_flux_ujy": baseline["flux_ujy"],
                    }
                )

    matched = {}
    for radius, rows in pairs.items():
        stats = {"match_count": len(rows), "pairs": rows}
        if rows:
            values = [p["torchsky_flux_ujy"] / p["dolphot_flux_ujy"] for p in rows]
            stats.update(
                median_separation_px=float(
                    np.median([p["separation_px"] for p in rows])
                ),
                median_xy_difference_px=[
                    float(np.median([p[key] for p in rows]))
                    for key in ("dx_px", "dy_px")
                ],
                median_torchsky_over_dolphot_flux=float(np.median(values)),
                torchsky_over_dolphot_flux_p16_p84=np.percentile(
                    values, [16, 84]
                ).tolist(),
            )
        matched[str(radius)] = stats
    return {
        "scope": "Catalogue agreement on two shared M92 F277W fit exposures. No independent source truth.",
        "matching": "One-to-one first-exposure native pixel matches in the union of the 12 torchsky discovery boxes, with maximum cardinality then minimum separation.",
        "dolphot_selection": "SCI extension, stellar object classes 1 or 2, F277W quality flag 0, and finite AB magnitude below the missing-value sentinel.",
        "dolphot_units": "First pixel centre at 0.5; AB flux uses the upstream magnitude convention 8.9 at 1 Jy.",
        "dolphot_regional_detections": dol_count,
        "dolphot_regional_stars_passing_selection": len(dol_stars),
        "dolphot_stars_in_common_search_boxes": common_dol_count,
        "torchsky_sources_in_common_search_boxes": native_count,
        "matches_by_radius_px": matched,
        "input_sha256": {
            "torchsky": sha256(native),
            "dolphot": sha256(catalogue),
            "columns": sha256(columns),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torchsky", required=True, type=Path)
    parser.add_argument("--dolphot", required=True, type=Path)
    parser.add_argument("--columns", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(
            compare(args.torchsky, args.dolphot, args.columns),
            stream,
            indent=2,
            allow_nan=False,
        )
        stream.write("\n")


if __name__ == "__main__":
    main()
