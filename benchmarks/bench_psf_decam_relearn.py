"""Separate adaptive subtraction during DECam calibration and measurement."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from benchmarks import bench_psf_decam_sky_cadence as experiment
from benchmarks.bench_psf_decam_residual_sky import ARMS, repeat, scene, tensor
from benchmarks.diagnose_psf_decam_repeats import delta, pair_rows
from torchsky.map.operators.background import learn_background_templates
from torchsky.map.operators.stellar_photometry import fit_iterative_stellar_scene
from torchsky_harness.subject import identify_subject, sha256

TIMES = {k: experiment.SCHEDULES[k] for k in ("every", "third")}


def refit(y, w, a, basis, steps, neighbors):
    z = (
        experiment.shift_bank(a[..., 0])[0]
        if neighbors
        else torch.zeros_like(a[..., :1])
    )
    return fit_iterative_stellar_scene(
        y,
        a,
        z,
        basis.expand(len(y), -1, -1),
        inverse_variance=w,
        iterations=9,
        background_updates=steps,
        min_delta_chi2=25.0,
        cauchy_scale=2.0,
    )


def training(stars, profiles, initial, steps):
    """Refine the provisional scene, then retain everything except stellar light."""
    use = (~stars["held"]) & (stars["weight"] > 0).all((1, 2))
    if not use.any():
        raise ValueError("empty training CCD")
    y = tensor(stars["mesh"][use]).flatten(1)
    w = tensor(stars["weight"][use]).flatten(1)
    a = scene(profiles[use], True)
    for start in range(0, len(y), 24):
        s = slice(start, start + 24)
        fit = refit(y[s], w[s], a[s], initial, steps, True)
        yield fit.stellar_residual.reshape(-1, 1, 21, 21)


def learn(groups, mesh, keys):
    initial = learn_background_templates(
        (experiment.original.residuals(groups[k], mesh[k]) for k in keys),
        rank=experiment.RANK,
    ).reshape(441, -1)
    yield "initial", initial
    for key, steps in TIMES.items():
        batches = (
            batch
            for k in keys
            for batch in training(groups[k], mesh[k], initial, steps)
        )
        yield (
            key,
            learn_background_templates(batches, rank=experiment.RANK).reshape(441, -1),
        )


def run(work, archive, cache, previous, control, out):
    groups, profiles, pairs, indices, mesh, ref = experiment.load(
        work, archive, cache, previous
    )
    chips = np.column_stack([pairs[k][:, 0] for k in ("first", "second")])
    record = json.loads((control / "scores.json").read_text())
    if record["matched_sha256"] != sha256(control / "matched.json.gz") or record[
        "parent_sha256"
    ] != sha256(previous / "scores.json"):
        raise ValueError("changed cadence control")
    parent = json.loads(gzip.decompress((control / "matched.json.gz").read_bytes()))
    for k in ("first", "second"):
        np.testing.assert_array_equal(parent[k], pairs[k])

    def extract(name):
        return tensor(
            pair_rows(
                groups, indices, {k: s[name][s["held"]] for k, s in groups.items()}
            )
        ).flatten(2)

    data, weights = extract("mesh"), extract("weight")
    training_counts = {
        f"{k[0]}/{k[1]}": int(((~s["held"]) & (s["weight"] > 0).all((1, 2))).sum())
        for k, s in groups.items()
    }
    if (
        training_counts
        != json.loads((previous / "scores.json").read_text())["training"]
    ):
        raise ValueError("changed training sample")
    flux = {}
    for j, visit in enumerate(repeat.VISITS):
        keys = [k for k in sorted(groups) if k[0] == visit]
        for learned, basis in learn(groups, mesh, keys):
            print(visit, learned, flush=True)
            for arm in ARMS:
                p = pair_rows(
                    groups, indices, {k: v[arm] for k, v in profiles.items()}
                )[:, j]
                a = scene(p, True)
                for timing, steps in TIMES.items():
                    for use in (False, True):
                        key = f"{learned}_{timing}_" + (
                            "neighbors" if use else "central"
                        )
                        amps = []
                        for start in range(0, len(a), 24):
                            s = slice(start, start + 24)
                            fitted = refit(
                                data[s, j], weights[s, j], a[s], basis, steps, use
                            )
                            amps.extend(fitted.scene[:, 0].tolist())
                        if learned == "initial" and use:
                            np.testing.assert_allclose(
                                amps,
                                np.asarray(parent["flux"]["modes_" + timing][arm])[
                                    :, j
                                ],
                                rtol=1e-9,
                                atol=1e-9,
                            )
                        flux.setdefault(key, {}).setdefault(arm, []).append(amps)

    scores = {}
    for key, methods in flux.items():
        scores[key] = {}
        _, timing, selection = key.split("_")
        for arm, values in methods.items():
            counts = np.asarray(values).T
            valid = (counts > 0).all(1)
            flux[key][arm] = counts.tolist()
            score = dict(positive_pairs=int(valid.sum()))
            if valid.all():
                diff = delta(counts)
                score.update(repeat._summary(diff, chips))
                # Same evaluation cadence and neighbour treatment, change only training.
                controls = dict(
                    mesh=ref["flux"]["mesh"][arm],
                    initial=flux[f"initial_{timing}_{selection}"][arm],
                )
                for label, baseline in controls.items():
                    if (np.asarray(baseline) > 0).all():
                        score["minus_" + label] = repeat._difference(
                            diff, delta(np.asarray(baseline)), chips[:, 0]
                        )
            scores[key][arm] = score
    subject = identify_subject()
    root = Path(subject["import_path"]).parent / "map/operators"
    out.mkdir(exist_ok=False, parents=True)
    digest = repeat._write_gzip(
        out / "matched.json.gz", dict(**repeat._json_ready(pairs), flux=flux)
    )
    result = dict(
        subject=subject,
        training=training_counts,
        script_sha256=sha256(Path(__file__)),
        parent_sha256=sha256(control / "scores.json"),
        inputs={
            p.name: sha256(p)
            for p in (
                Path(experiment.__file__),
                Path(experiment.original.__file__),
                root / "background.py",
                root / "stellar_photometry.py",
            )
        },
        matched_sha256=digest,
        schedules=TIMES,
        scope="CPU. Keys give training cadence, measurement cadence, then whether measurement included trial neighbors. Initial uses parent training. Subsequent training uses a single adaptive pass on calibration stars only. No visit flux tie or clipping.",
        scores=scores,
    )
    (out / "scores.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "archive", "cache", "previous", "control", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
