"""Run the unknown-count crowded-field comparison using two measured PSF calibrations.

Only training pixels generate catalogues. An independent dither selects each
field's catalogue. A fifth dither tests the selected prediction without fitting.
Development and evaluation can be run in separate processes with --phase.
"""

from __future__ import annotations

import argparse
from importlib import metadata
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from torchsky_harness.runner import write_record
from torchsky_harness.subject import identify_subject, sha256

from . import _psf_blind_fixture as fixture
from . import _psf_blind_rotated as rotated
from . import _psf_blind_search as search
from . import bench_psf_crowded as calibration
from . import score_psf_blind_catalog as scoring
from .score_psf_campaign import read_json

PEER = "photutils_epsf"
METHODS = ("torchsky", PEER)
CASE = "crowded_field"
TRACK = "blind_source_search"
MATCH_RADIUS = 0.8
FP_LIMIT = 0.1
# Nonnegative differences in held-out chi-square, per added source.
PENALTIES = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096, 16384, 1e9)


def operating_points(paths, truth):
    """Choose a penalty on development fields alone; retain every attempted value."""
    n_blank = sum(row["stratum"] == "blank" for row in truth.values())
    n_single = sum(row["stratum"] == "asymmetric_single" for row in truth.values())
    if not (n_blank and n_single):
        raise ValueError(
            "development requires blank and asymmetric single-star controls"
        )
    curve = []
    for penalty in PENALTIES:
        tp = fp = blank_fp = single_fp = 0
        squared_position_error = 0.0
        for field, path in paths.items():
            predicted = search.select_scene(path, penalty)["sources"]
            row = truth[field]
            matches, detected = scoring.match_sources(
                row["sources"], predicted, MATCH_RADIUS
            )
            for i, j in zip(matches, detected, strict=True):
                squared_position_error += sum(
                    (row["sources"][i][axis] - predicted[j][axis]) ** 2
                    for axis in ("x_px", "y_px")
                )
            extra = len(predicted) - len(matches)
            tp += len(matches)
            fp += extra
            if row["stratum"] == "blank":
                blank_fp += extra
            if row["stratum"] == "asymmetric_single":
                single_fp += extra
        curve.append(
            {
                "penalty": penalty,
                "matched_sources": tp,
                "centroid_rmse_px": float(np.sqrt(squared_position_error / tp))
                if tp
                else None,
                "false_sources": fp,
                "blank_false_sources": blank_fp,
                "asymmetric_single_false_sources": single_fp,
                "eligible": max(
                    fp / len(truth), blank_fp / n_blank, single_fp / n_single
                )
                <= FP_LIMIT,
            }
        )
    eligible = [row for row in curve if row["eligible"]]
    if not eligible:
        raise ValueError(
            "no development operating point met the frozen false-source budgets"
        )
    best = min(
        eligible,
        key=lambda r: (-r["matched_sources"], r["false_sources"], r["penalty"]),
    )
    return {"threshold": best["penalty"], "selected": best, "curve": curve}


def choose_psf(points):
    def rank(model):
        row = points[model]["selected"]
        error = row["centroid_rmse_px"]
        return (
            -row["matched_sources"],
            row["false_sources"],
            float("inf") if error is None else error,
        )

    return min(("axis_aligned", "rotated"), key=rank)


def identities():
    files = [
        Path(__file__),
        Path(fixture.__file__),
        Path(rotated.__file__),
        Path(search.__file__),
        Path(calibration.__file__),
        Path(scoring.__file__),
    ]
    caldir = fixture.CALIBRATION_DIR
    subject = identify_subject()
    if (subject["direct_url"] or {}).get("dir_info", {}).get("editable"):
        raise ValueError("the comparison requires an installed non-editable torchsky")
    return {
        "code_sha256": {p.name: sha256(p) for p in files},
        "rotated_calibration_sha256": sha256(rotated.ROTATED_CALIBRATION_PATH),
        "calibration_sha256": {
            p.name: sha256(p)
            for p in (
                caldir / name
                for name in ("torchsky.json", f"{PEER}.json", "reference.json")
            )
        },
        "software": {
            name: metadata.version(name)
            for name in ("torchsky", "photutils", "torch", "scipy", "numpy", "astropy")
        },
        "subject": subject,
    }


def measure(partition, models, thresholds=None):
    truth, inputs, paths = {}, {}, {tool: {} for tool in models}
    timings = dict.fromkeys(models, 0.0)
    banks = {
        tool: search.build_bank(
            profile, fixture.DITHERS[:3], (fixture.SIZE, fixture.SIZE)
        )
        for tool, profile in models.items()
    }
    for i in range(fixture.N_FIELDS[partition]):
        pixels, reference = fixture.simulate(partition, i)
        field = f"{partition}-{i:03d}"
        truth[field] = reference
        inputs[field] = calibration._array_record(pixels)
        for tool, profile in models.items():
            start = perf_counter()
            path = search.search_path(
                pixels[:4], fixture.DITHERS[:4], profile, banks[tool], fixture.NOISE
            )
            if thresholds is None:
                paths[tool][field] = path
            else:
                selected = search.select_scene(path, thresholds[tool])
                prediction = search.predict_scene(
                    selected, fixture.DITHERS[4:], profile, pixels.shape[1:]
                )
                rms = float(np.sqrt(np.mean((prediction[0] - pixels[4]) ** 2)))
                paths[tool][field] = {
                    **selected,
                    "fifth_dither_rms_e": rms,
                    "candidate_path": [
                        {
                            "count": len(s["sources"]),
                            "proposal": s["proposal"],
                            "selection_chi2": s["selection_chi2"],
                        }
                        for s in path
                    ],
                }
            timings[tool] += perf_counter() - start
    return truth, inputs, paths, timings


def develop(out, models, identity):
    out.mkdir(parents=True, exist_ok=False)
    truth, hashes, paths, times = measure("development", models)
    calibration_results = {
        tool: operating_points(paths[tool], truth) for tool in models
    }
    chosen = choose_psf(calibration_results)
    record = {
        "case": CASE,
        "track": TRACK,
        "fixture": fixture.fixture_protocol(),
        "pixel_roles": [
            "parameter fit",
            "parameter fit",
            "parameter fit",
            "catalogue selection",
            "withheld prediction only",
        ],
        "selection_objective": "minimize selection_dither_chi2 + penalty * source_count",
        "penalties": list(PENALTIES),
        "count_cap": search.MAX_SOURCES,
        "search": {
            "footprint": "from first to last pixel centre in each image axis, including both ends",
            "grid_step_px": search.GRID_STEP_PX,
            "training_residual_screen_sigma": search.TRAIN_SCREEN_SIGMA,
            "split_separation_px": search.SPLIT_SEPARATION_PX,
            "split_directions": search.SPLIT_DIRECTIONS,
            "merge_radius_px": search.MERGE_RADIUS_PX,
            "max_fit_evaluations": search.MAX_FIT_EVALUATIONS,
            "shared_fitter": "fit positions, nonnegative fluxes and a constant background on native pixels using Gaussian least squares",
            "flux_error": "local covariance conditional on the selected scene and frozen PSF; unidentified or boundary uncertainties are null",
        },
        "calibration": "Axis-aligned and rotated core plus halo, and Photutils empirical PSF fitted on the same 12 blended two-star calibration fields. New evaluation fields supply no counts or positions.",
        "torchsky_psf": chosen,
        "torchsky_psf_selection_rule": "Compare the eligible operating point of each calibration on development: most true matches, fewest spurious, least matched centroid RMSE, then axis-aligned for an exact tie.",
        "threshold_rule": "Maximize matched development sources subject to <=0.10 false sources per field overall, on blanks and on asymmetric single stars. Break ties by fewer false sources, then lower penalty.",
        "match_radius_px": MATCH_RADIUS,
        "false_sources_per_field_limit": FP_LIMIT,
        "thresholds": {
            "torchsky": calibration_results[chosen]["threshold"],
            PEER: calibration_results[PEER]["threshold"],
        },
        "method_versions": {
            "torchsky": identity["software"]["torchsky"],
            PEER: identity["software"]["photutils"],
        },
        "runtime": identity,
        "encircled_energy_reference": "nominal calibrated optical profile before any singleton stress perturbation",
    }
    write_record(
        out / "development.json",
        {
            "operating_points": calibration_results,
            "input_arrays": hashes,
            "search_seconds": times,
            "truth_by_field": truth,
        },
    )
    record["development_sha256"] = sha256(out / "development.json")
    # The evaluation generator has never been called in this stage.
    write_record(out / "protocol.json", record)


def energy_curve(values):
    radii = sorted(values, key=float)
    return {"radii_px": [float(r) for r in radii], "values": [values[r] for r in radii]}


def evaluate(out, models, identity):
    if (out / "scores.json").exists():
        raise FileExistsError(
            f"completed evaluation at {out}; use a fresh output directory"
        )
    protocol = read_json(out / "protocol.json")
    if (
        protocol["development_sha256"] != sha256(out / "development.json")
        or protocol["runtime"] != identity
    ):
        raise ValueError(
            "development evidence, code, or software changed after calibration"
        )
    development = read_json(out / "development.json")
    points = development["operating_points"]
    chosen = choose_psf(points)
    thresholds = {
        "torchsky": points[chosen]["threshold"],
        PEER: points[PEER]["threshold"],
    }
    if chosen != protocol["torchsky_psf"] or thresholds != protocol["thresholds"]:
        raise ValueError("protocol thresholds disagree with development evidence")
    finalists = {"torchsky": models[chosen], PEER: models[PEER]}
    truth, hashes, rows, times = measure("evaluation", finalists, thresholds)
    split = {
        "development": list(development["input_arrays"]),
        "evaluation": list(hashes),
    }
    write_record(
        out / "input.json",
        {
            "encoding": "C-order little-endian float64 electrons (dither,y,x)",
            "pixel_arrays": {**development["input_arrays"], **hashes},
        },
    )
    write_record(out / "split.json", split)
    common = {
        "case": CASE,
        "track": TRACK,
        **{
            name + "_sha256": sha256(out / f"{name}.json")
            for name in ("input", "split", "protocol")
        },
    }
    reference = out / "reference.json"
    write_record(
        reference,
        {
            **common,
            "match_radius_px": MATCH_RADIUS,
            "false_sources_per_field_limit": FP_LIMIT,
            "thresholds": thresholds,
            "encircled_energy": energy_curve(
                read_json(fixture.CALIBRATION_DIR / "reference.json")["psf"][
                    "encircled_energy"
                ]
            ),
            "rows": truth,
        },
    )
    product_paths = {tool: out / f"{tool}.json" for tool in METHODS}
    for tool, path in product_paths.items():
        measured_model = read_json(fixture.CALIBRATION_DIR / path.name)
        write_record(
            path,
            {
                **common,
                "tool": tool,
                "version": measured_model["version"],
                "source": measured_model["source"],
                "source_count_prior": "unknown",
                "source_initialization": "pixels",
                "threshold": thresholds[tool],
                "psf_model": chosen if tool == "torchsky" else PEER,
                "encircled_energy": energy_curve(
                    calibration._response_summary(finalists[tool])["encircled_energy"]
                ),
                "rows": rows[tool],
            },
        )
    score = scoring.score_catalogs(
        reference, product_paths["torchsky"], product_paths[PEER], PEER
    )
    for key in ("reference", "subject", "comparator"):
        if key in score and "path" in score[key]:
            score[key]["path"] = Path(score[key]["path"]).name
    write_record(
        out / "execution.json",
        {
            **common,
            "evaluation_search_seconds": times,
            "reference_sha256": sha256(reference),
            "product_sha256": {
                tool: sha256(path) for tool, path in product_paths.items()
            },
        },
    )
    write_record(
        out / "runs.json",
        {
            "batches": [
                {
                    "case": CASE,
                    "track": TRACK,
                    "reference": reference.name,
                    "subject": product_paths["torchsky"].name,
                    "comparators": {PEER: product_paths[PEER].name},
                }
            ]
        },
    )
    write_record(out / "scores.json", score)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--phase", choices=("development", "evaluation", "all"), default="all"
    )
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    identity = identities()
    models = fixture.profiles()
    models["axis_aligned"] = models.pop("torchsky")
    models["rotated"] = rotated.rotated_profile()
    if args.phase != "evaluation":
        develop(args.out, models, identity)
        print(
            f"Frozen development thresholds at {args.out / 'protocol.json'}", flush=True
        )
    if args.phase != "development":
        evaluate(args.out, models, identity)
        print(f"Scored blind catalogues at {args.out / 'scores.json'}")


if __name__ == "__main__":
    main()
