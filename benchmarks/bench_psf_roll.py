"""Compare fixed and diverse roll at equal exposure time, on paired synthetic fields.

Run --phase development first, then --phase evaluation against the frozen
protocol. The same three native exposures generate one set of candidate
catalogues for both observing strategies. The fourth selects a catalogue; the
fifth independently measures its prediction. Torchsky and Photutils each
use the same previously calibrated PSF in both arms.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from torchsky_harness.runner import write_record
from torchsky_harness.subject import sha256

from . import _psf_roll_fixture as fixture
from . import _psf_roll_search as search
from . import bench_psf_blind as blind
from . import score_psf_roll as paired
from .score_psf_campaign import read_json

ARMS = ("fixed", "roll90")
MODELS = blind.METHODS
OLD = Path(__file__).parent / "scorecards/20261129_blind_crowded"


def runtime():
    frozen = blind.identities()
    frozen["code_sha256"].update(
        {
            p.name: sha256(p)
            for p in map(Path, (__file__, fixture.__file__, search.__file__))
        }
    )
    frozen["previous_protocol_sha256"] = sha256(OLD / "protocol.json")
    return frozen


def models():
    # Keep the previous development choice fixed throughout this experiment.
    if read_json(OLD / "protocol.json")["torchsky_psf"] != "rotated":
        raise ValueError("expected the frozen rotated torchsky calibration")
    return {
        "torchsky": blind.rotated.rotated_profile(),
        blind.PEER: blind.fixture.profiles()[blind.PEER],
    }


def common_penalty_counts(rows, truth):
    totals = dict(
        faint_secondaries=0,
        faint_secondaries_matched=0,
        matched=0,
        missed=0,
        spurious=0,
    )
    for key, sources in rows.items():
        expected = truth[key]["sources"]
        matches, _ = blind.scoring.match_sources(expected, sources, blind.MATCH_RADIUS)
        totals["matched"] += len(matches)
        totals["missed"] += len(expected) - len(matches)
        totals["spurious"] += len(sources) - len(matches)
        if truth[key]["stratum"] in ("close_faint", "wide_faint"):
            totals["faint_secondaries"] += 1
            totals["faint_secondaries_matched"] += int(
                np.argmin([s["flux"] for s in expected]) in matches
            )
    return totals


def measure(partition, profiles, thresholds=None):
    n = fixture.N_FIELDS[partition]
    start = perf_counter()
    shape = (fixture.SIZE, fixture.SIZE)
    banks = {
        m: blind.search.build_bank(prof, fixture.DITHERS[:3], shape)
        for m, prof in profiles.items()
    }
    sky_profiles = {
        a: {
            m: fixture.rotated_response(p, fixture.ROLLS_DEG[a][3])
            for m, p in profiles.items()
        }
        for a in ARMS
    }
    truth, hashes = {}, {a: {} for a in ARMS}
    rows = {a: {m: {} for m in MODELS} for a in ARMS}
    audit = {a: {m: {} for m in MODELS} for a in ARMS}
    for i in range(n):
        field = f"{partition}-{i:03d}"
        frames, t = fixture.simulate(partition, i)
        if not np.array_equal(frames["fixed"][:3], frames["roll90"][:3]):
            raise ValueError("training exposures differ between observing arms")
        truth[field] = t
        for a in ARMS:
            hashes[a][field] = blind.calibration._array_record(frames[a])
        for m, p in profiles.items():
            path = search.candidate_path(
                frames["fixed"][:3], fixture.DITHERS[:3], p, banks[m], fixture.NOISE
            )
            for a in ARMS:
                ranked = search.ranked_path(
                    path,
                    frames[a][3],
                    fixture.DITHERS[3],
                    sky_profiles[a][m],
                    shape,
                    fixture.NOISE,
                )
                if thresholds is None:
                    rows[a][m][field] = ranked
                else:
                    winning = blind.search.select_scene(ranked, thresholds[a][m])
                    pred = blind.search.predict_scene(
                        winning, fixture.DITHERS[4:], sky_profiles[a][m], shape
                    )[0]
                    rows[a][m][field] = {
                        **winning,
                        "fifth_dither_rms_e": float(
                            np.sqrt(np.mean((pred - frames[a][4]) ** 2))
                        ),
                    }
                    audit[a][m][field] = blind.search.select_scene(
                        ranked, thresholds["fixed"][m]
                    )["sources"]
        if (i + 1) % 16 == 0:
            print(f"{partition}: {i + 1}/{n} paired fields", flush=True)
    return truth, hashes, rows, audit, perf_counter() - start


def develop(out, profiles, identity):
    out.mkdir(parents=True, exist_ok=False)
    truth, hashes, rows, _, seconds = measure("development", profiles)
    points = {
        a: {m: blind.operating_points(rows[a][m], truth) for m in MODELS} for a in ARMS
    }
    write_record(
        out / "development.json",
        {
            "operating_points": points,
            "input_arrays": hashes,
            "truth_by_field": truth,
            "seconds": seconds,
        },
    )
    write_record(
        out / "protocol.json",
        {
            "case": blind.CASE,
            "track": blind.TRACK,
            "phase": "eval",
            "fields": fixture.N_FIELDS["evaluation"],
            "target": "Difference in fainter-member recovery (roll90 minus fixed) pooled over close_faint and wide_faint, at the frozen false-source operating points. Require the observed false-source budgets to be satisfied before interpreting sensitivity at that budget.",
            "secondary": "Overall recovery; false companions; matched flux, centroid and uncertainty coverage; fifth-image RMS. Reapply each model's fixed-arm penalty to both arms as a diagnostic of roll at identical penalties.",
            "penalties": blind.PENALTIES,
            "threshold_rule": read_json(OLD / "protocol.json")["threshold_rule"],
            "thresholds": {
                a: {m: points[a][m]["threshold"] for m in MODELS} for a in ARMS
            },
            "fixture": fixture.fixture_protocol(),
            "match_radius_px": blind.MATCH_RADIUS,
            "false_sources_per_field_limit": blind.FP_LIMIT,
            "model_versions": identity["software"],
            "subject_calibration": "frozen rotated core plus halo",
            "peer_calibration": "frozen Photutils ImagePSF",
            "assumptions": "Synthetic quarter-turn of a square-pixel detector, known pointing and rotation. Same integration time, flux scale and Gaussian noise variance in all exposures. Reuse common noise draws across arms. This study estimates performance on this simulated distribution.",
            "development_sha256": sha256(out / "development.json"),
            "runtime": identity,
        },
    )


def evaluate(out, profiles, identity):
    if (out / "scores.json").exists():
        raise FileExistsError(f"result already exists at {out}")
    protocol = read_json(out / "protocol.json")
    dev = read_json(out / "development.json")
    thresholds = {
        a: {m: dev["operating_points"][a][m]["threshold"] for m in MODELS} for a in ARMS
    }
    if (
        thresholds != protocol["thresholds"]
        or sha256(out / "development.json") != protocol["development_sha256"]
        or identity != protocol["runtime"]
    ):
        raise ValueError(
            "development inputs, thresholds, calibration or code have changed"
        )
    truth, hashes, rows, audit, seconds = measure("evaluation", profiles, thresholds)
    split = {"development": list(dev["truth_by_field"]), "evaluation": list(truth)}
    write_record(out / "split.json", split)
    product_hashes = {}
    for a in ARMS:
        arm = out / a
        arm.mkdir(exist_ok=True)
        write_record(
            arm / "input.json",
            {
                "array_encoding": "C-order float64 little-endian sky-ordered native electrons (dither,y,x)",
                "pixel_arrays": {**dev["input_arrays"][a], **hashes[a]},
            },
        )
        header = {
            "case": blind.CASE,
            "track": blind.TRACK,
            "arm": a,
            "input_sha256": sha256(arm / "input.json"),
            "protocol_sha256": sha256(out / "protocol.json"),
            "split_sha256": sha256(out / "split.json"),
        }
        oldref = read_json(OLD / "reference.json")
        write_record(
            arm / "reference.json",
            {
                **header,
                "match_radius_px": blind.MATCH_RADIUS,
                "false_sources_per_field_limit": blind.FP_LIMIT,
                "thresholds": thresholds[a],
                "encircled_energy": oldref["encircled_energy"],
                "rows": truth,
            },
        )
        for m in MODELS:
            old = read_json(OLD / f"{m}.json")
            write_record(
                arm / f"{m}.json",
                {
                    **header,
                    **{
                        k: old[k]
                        for k in (
                            "tool",
                            "version",
                            "source",
                            "source_count_prior",
                            "source_initialization",
                            "encircled_energy",
                            "psf_model",
                        )
                    },
                    "threshold": thresholds[a][m],
                    "rows": rows[a][m],
                },
            )
        write_record(
            arm / "runs.json",
            {
                "batches": [
                    {
                        "case": blind.CASE,
                        "track": blind.TRACK,
                        "reference": "reference.json",
                        "subject": "torchsky.json",
                        "comparators": {blind.PEER: f"{blind.PEER}.json"},
                    }
                ]
            },
        )
        product_hashes[a] = {
            name: sha256(arm / f"{name}.json")
            for name in ("reference", *MODELS, "input")
        }
    write_record(
        out / "execution.json",
        {
            "seconds": seconds,
            "product_sha256": product_hashes,
            "paired_scorer_sha256": sha256(Path(paired.__file__)),
            "common_penalty": thresholds["fixed"],
            "common_penalty_results": {
                a: {m: common_penalty_counts(audit[a][m], truth) for m in MODELS}
                for a in ARMS
            },
            "common_penalty_catalogues": audit,
        },
    )
    write_record(out / "scores.json", paired.score_rolls(out))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--phase", choices=("development", "evaluation", "all"), default="all"
    )
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    identity = runtime()
    profiles = models()
    if args.phase != "evaluation":
        develop(args.out, profiles, identity)
        print("Development operating points frozen", flush=True)
    if args.phase != "development":
        evaluate(args.out, profiles, identity)
        print(f"Paired results at {args.out / 'scores.json'}", flush=True)


if __name__ == "__main__":
    main()
