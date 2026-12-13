"""Measure transfer of added light into a real star on frozen native stamps."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import grid_sample

from benchmarks import bench_psf_decam_relearn as adaptive
from benchmarks import bench_psf_decam_sky_cadence as experiment
from benchmarks.bench_psf_decam_residual_sky import ARMS, repeat, scene, tensor
from benchmarks.diagnose_psf_decam_repeats import pair_rows
from torchsky_harness.subject import identify_subject, sha256


def shift(p, offsets):
    """Translate nonnegative, unit-sum pixels as piecewise constant squares."""
    k = torch.arange(-10, 11, dtype=p.dtype)
    y, x = torch.meshgrid(k, k, indexing="ij")
    grid = torch.stack([x, y], -1) - offsets[:, None, None, :]
    source = p.reshape(-1, 1, 21, 21).clamp_min(0)
    source = source / source.sum((2, 3), keepdim=True)
    return grid_sample(
        source, grid / 10, mode="bilinear", padding_mode="zeros", align_corners=True
    ).flatten(1)


def transfer(change):
    if change.shape != (301, 2) or not np.isfinite(change).all():
        raise ValueError("incomplete differential response")
    return dict(
        rms=float(np.mean(change**2) ** 0.5),
        mean=float(change.mean()),
        median_abs=float(np.median(abs(change))),
        p90_abs=float(np.quantile(abs(change), 0.9)),
    )


def run(work, archive, cache, previous, control, out, seed=741938):
    groups, profiles, pairs, indices, mesh, ref = experiment.load(
        work, archive, cache, previous
    )
    audit = json.loads((control / "scores.json").read_text())
    if audit["matched_sha256"] != sha256(control / "matched.json.gz") or audit[
        "parent_sha256"
    ] != sha256(previous / "scores.json"):
        raise ValueError("changed parent files")
    parent = json.loads(gzip.decompress((control / "matched.json.gz").read_bytes()))
    for k in ("first", "second"):
        np.testing.assert_array_equal(pairs[k], parent[k])

    def extract(name):
        return tensor(
            pair_rows(
                groups, indices, {k: s[name][s["held"]] for k, s in groups.items()}
            )
        ).flatten(2)

    y, w = extract("mesh"), extract("weight")
    rng = np.random.default_rng(seed)
    angle = rng.uniform(0, 2 * np.pi, size=y.shape[:2])
    radius = np.sqrt(rng.uniform(4**2, 8**2, size=y.shape[:2]))
    offsets = tensor(np.stack([radius * np.cos(angle), radius * np.sin(angle)], -1))
    scale = 0.1 * tensor(ref["flux"]["mesh"]["torchsky_mesh"])
    if not (scale > 0).all():
        raise ValueError("invalid injection scale")
    design = {
        arm: scene(
            pair_rows(
                groups, indices, {k: v[arm] for k, v in profiles.items()}
            ).reshape(-1, 21, 21),
            True,
        ).reshape(*y.shape, 6)
        for arm in ARMS
    }
    schedules = dict(
        frozen=(),
        modes_every=adaptive.TIMES["every"],
        modes_third=adaptive.TIMES["third"],
    )
    changes = {}
    retained = {}
    for j, visit in enumerate(repeat.VISITS):
        keys = [k for k in sorted(groups) if k[0] == visit]
        _, basis = next(adaptive.learn(groups, mesh, keys))
        for renderer in ("psfex", "piff"):
            print(visit, renderer, flush=True)
            image = shift(design[renderer][:, j, :, 0], offsets[:, j])
            retained.setdefault(renderer, []).append(image.sum(1).tolist())
            data = y[:, j] + scale[:, j, None] * image
            for arm in ARMS:
                a = design[arm][:, j]

                def record(key, after, control_flux):
                    diff = (after - tensor(control_flux)[:, j]) / scale[:, j]
                    changes.setdefault(renderer, {}).setdefault(key, {}).setdefault(
                        arm, []
                    ).append(diff.tolist())

                record(
                    "mesh",
                    experiment.original.solve(a, data, w[:, j])[:, 0],
                    ref["flux"]["mesh"][arm],
                )
                for key, steps in schedules.items():
                    result = []
                    for start in range(0, len(y), 24):
                        s = slice(start, start + 24)
                        fit = adaptive.refit(data[s], w[s, j], a[s], basis, steps, True)
                        result.append(fit.scene[:, 0])
                    record(key, torch.cat(result), parent["flux"][key][arm])
    scores = {}
    for renderer, methods in changes.items():
        scores[renderer] = {}
        for key, arms in methods.items():
            scores[renderer][key] = {}
            for arm, values in arms.items():
                response = np.asarray(values).T
                scores[renderer][key][arm] = transfer(response)
                arms[arm] = response.tolist()
    subject = identify_subject()
    root = Path(subject["import_path"]).parent / "map/operators"
    out.mkdir(exist_ok=False, parents=True)
    digest = repeat._write_gzip(
        out / "responses.json.gz",
        dict(
            **repeat._json_ready(pairs),
            offsets=offsets.tolist(),
            scale=scale.tolist(),
            retained={k: np.asarray(v).T.tolist() for k, v in retained.items()},
            changes=changes,
        ),
    )
    result = dict(
        subject=subject,
        script_sha256=sha256(Path(__file__)),
        inputs={
            p.name: sha256(p)
            for p in (
                Path(adaptive.__file__),
                Path(experiment.__file__),
                Path(experiment.original.__file__),
                root / "background.py",
                root / "stellar_photometry.py",
            )
        },
        parent_sha256=sha256(control / "scores.json"),
        responses_sha256=digest,
        seed=seed,
        scope="Fixed pixels, weights, mesh, primary position, templates and noise realization. Add 10 percent of pre-injection Torchsky mesh flux at random detector offsets uniform in area at 4 to 8 pixels. Divide target flux change by injected flux before boundary losses. No synthetic shot noise. Self-rendering controls are not independent.",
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
