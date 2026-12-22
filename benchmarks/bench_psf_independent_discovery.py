"""Measure native blind discovery against Photutils StarFinder on common simulations."""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import warnings

import numpy as np
import photutils
from photutils.detection import StarFinder
from photutils.utils.exceptions import NoDetectionsWarning
from scipy.special import ndtr
import torch

from benchmarks.score_psf_blind_catalog import match_sources
from torchsky.catalogs import CrowdedFieldExposure, fit_crowded_field
from torchsky.map.operators.epsf import GaussianPixelResponse, native_pixel_stamp
from torchsky_harness.subject import identify_subject, sha256


SIZE = 13
KERNEL_RADIUS = 3
SIGMA_XY = (0.85, 0.90)
SOURCE_CAP = 3
BLANK_COUNT = 20
FIELDS_PER_STRATUM = 8
MAX_FALSE_PER_BLANK = 0.10
THRESHOLDS = (2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 8.0)
MATCH_RADIUS = 0.5
FLUX = 300.0
SEEDS = {"development": 17031, "evaluation": 18523}
STRATA = {"single": 0.0, "close_pair": 0.65, "wide_pair": 1.5}
METHODS = ("torchsky_topology", "photutils_starfinder")


def _grid(start, stop):
    axis = np.arange(start, stop)
    x, y = np.meshgrid(axis, axis, indexing="xy")
    return np.stack((x, y), axis=-1)


def _pixel_fractions(offsets):
    return np.prod(
        ndtr((offsets + 0.5) / SIGMA_XY) - ndtr((offsets - 0.5) / SIGMA_XY),
        axis=-1,
    )


class _Finders:
    def __init__(self):
        search_upper = SIZE - KERNEL_RADIUS - 1
        axis = torch.arange(KERNEL_RADIUS, search_upper + 0.5, 0.5, dtype=torch.float64)
        self.search_xy = torch.cartesian_prod(axis, axis)
        self.response = GaussianPixelResponse(
            torch.tensor(SIGMA_XY, dtype=torch.float64)
        )
        self.kernel = _pixel_fractions(_grid(-KERNEL_RADIUS, KERNEL_RADIUS + 1))
        normalized = self.kernel / self.kernel.max()
        # StarFinder's zero-mean filter scales by the inverse squared norm.
        self.peak_filter_noise_std = 1.0 / np.linalg.norm(
            normalized - normalized.mean()
        )

    def run(self, method, image, threshold):
        if method == "photutils_starfinder":
            finder = StarFinder(
                threshold * self.peak_filter_noise_std,
                kernel=self.kernel,
                min_separation=1,
                exclude_border=True,
                n_brightest=SOURCE_CAP,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", NoDetectionsWarning)
                table = finder(image)
            positions = (
                np.empty((0, 2))
                if table is None
                else np.column_stack((table["x_centroid"], table["y_centroid"]))
            )
            return positions, ()

        data = torch.from_numpy(image)
        stamp = native_pixel_stamp(
            data, torch.ones_like(data), x_slice=slice(0, SIZE), y_slice=slice(0, SIZE)
        )
        result = fit_crowded_field(
            [CrowdedFieldExposure(stamp, self.response)],
            self.search_xy,
            min_delta_chi2=threshold**2,
            max_sources=SOURCE_CAP,
            max_topology_steps=2,
        )
        return result.positions_xy.numpy(), result.topology_moves


def _calibrate(finders, method, blanks):
    rows = []
    for threshold in THRESHOLDS:
        total = sum(len(finders.run(method, image, threshold)[0]) for image in blanks)
        false_rate = total / len(blanks)
        rows.append(
            {
                "threshold": threshold,
                "false_sources": total,
                "false_per_blank": false_rate,
            }
        )
        if false_rate <= MAX_FALSE_PER_BLANK:
            return threshold, rows
    raise RuntimeError(f"{method} failed the blank-calibration target")


def _field(rng, separation):
    truth = rng.uniform(5.5, 6.5, size=(1, 2))
    if separation:
        angle = rng.uniform(0, 2 * np.pi)
        offset = separation * np.array([np.cos(angle), np.sin(angle)]) / 2
        truth = np.concatenate((truth - offset, truth + offset))
    pixels = _grid(0, SIZE)
    signal = FLUX * _pixel_fractions(pixels[..., None, :] - truth).sum(axis=-1)
    return signal + rng.normal(size=(SIZE, SIZE)), truth


def _score(truth, detected):
    def catalogue(xy):
        return [{"x_px": float(x), "y_px": float(y)} for x, y in xy]

    before, after = match_sources(catalogue(truth), catalogue(detected), MATCH_RADIUS)
    squared_error = np.square(detected[after] - truth[before]).sum()
    return {
        "truth_sources": len(truth),
        "matched_sources": len(before),
        "false_sources": len(detected) - len(after),
        "squared_centroid_error_px2": float(squared_error),
    }


def _summary(fields):
    scores = {}
    for stratum in ("blank", *STRATA):
        scores[stratum] = {}
        for method in METHODS:
            rows = [field[method] for field in fields if field["stratum"] == stratum]
            truth = sum(row["truth_sources"] for row in rows)
            matched = sum(row["matched_sources"] for row in rows)
            squared_error = sum(row["squared_centroid_error_px2"] for row in rows)
            false = sum(row["false_sources"] for row in rows)
            scores[stratum][method] = {
                "fields": len(rows),
                "truth_sources": truth,
                "matched_sources": matched,
                "false_sources": false,
                "false_sources_per_field": false / len(rows),
                "centroid_rmse_px": float(np.sqrt(squared_error / matched))
                if matched
                else None,
            }
    return scores


def measure():
    finders = _Finders()
    rng = np.random.default_rng(SEEDS["development"])
    blanks = rng.normal(size=(BLANK_COUNT, SIZE, SIZE))
    calibration = {method: _calibrate(finders, method, blanks) for method in METHODS}
    rng = np.random.default_rng(SEEDS["evaluation"])
    empty = np.empty((0, 2))
    images = [
        ("blank", image, empty) for image in rng.normal(size=(BLANK_COUNT, SIZE, SIZE))
    ]
    images.extend(
        (stratum, *_field(rng, separation))
        for stratum, separation in STRATA.items()
        for _ in range(FIELDS_PER_STRATUM)
    )
    fields = []
    for stratum, image, truth in images:
        record = {"stratum": stratum, "truth_xy": truth.tolist()}
        for method in METHODS:
            found, moves = finders.run(method, image, calibration[method][0])
            record[method] = {
                **_score(truth, found),
                "detected_xy": found.tolist(),
                "topology_moves": list(moves),
            }
        fields.append(record)
    return {
        "scope": "Synthetic single-exposure detection with a known stationary Gaussian pixel response and independent unit-variance Gaussian errors. Photutils uses the supplied ePSF as its finite convolution kernel and supplies its native moment centroids.",
        "subject": identify_subject(),
        "photutils": {
            "version": version("photutils"),
            "import_path": photutils.__file__,
        },
        "source_sha256": sha256(Path(__file__)),
        "setup": {
            "size": SIZE,
            "psf_sigma_xy_px": list(SIGMA_XY),
            "kernel_radius_px": KERNEL_RADIUS,
            "flux_per_source": FLUX,
            "max_candidate_sources": SOURCE_CAP,
            "seeds": SEEDS,
            "target_false_sources_per_development_blank": MAX_FALSE_PER_BLANK,
            "development_blank_count": BLANK_COUNT,
            "match_radius_px": MATCH_RADIUS,
            "pair_separations_px": STRATA,
            "threshold_grid": list(THRESHOLDS),
        },
        "calibration": {
            method: {"selected_threshold": threshold, "attempts": rows}
            for method, (threshold, rows) in calibration.items()
        },
        "score": _summary(fields),
        "fields": fields,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = measure()
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
