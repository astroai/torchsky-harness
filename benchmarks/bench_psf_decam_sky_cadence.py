"""Control when the sky is estimated on two complete DECam visits."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from benchmarks import bench_psf_decam_learned_background as original
from benchmarks.bench_psf_decam_residual_sky import ARMS, repeat, scene, tensor
from benchmarks.diagnose_psf_decam_repeats import delta, load_primary, pair_rows
from torchsky.map.operators.background import learn_background_templates
from torchsky.map.operators.stellar_photometry import fit_iterative_stellar_scene
from torchsky_harness.subject import identify_subject, sha256

SCHEDULES = dict(
    every=tuple(range(1, 10)),
    early=(1, 4, 7),
    third=(3, 6, 9),
    warmup=tuple(range(3, 10)),
    last=(9,),
)
RANK = 6


def shift_bank(p):
    """Place a local copy of the central profile at integer trial offsets."""
    y, x = torch.meshgrid(torch.arange(21), torch.arange(21), indexing="ij")
    r2 = (y - 10) ** 2 + (x - 10) ** 2
    allowed = (r2 >= 4**2) & (r2 <= 10**2)
    dx, dy = x[allowed] - 10, y[allowed] - 10
    xx = x.flatten()[:, None] - dx
    yy = y.flatten()[:, None] - dy
    valid = (xx >= 0) & (xx < 21) & (yy >= 0) & (yy < 21)
    return p[:, (21 * yy + xx).clamp(0, 440)] * valid, r2.flatten() >= 7**2


def compare(data, weights, psf, modes):
    """Use the same initial condition and nine scene passes in every arm."""
    chunks = {}
    for start in range(0, len(data), 24):
        rows = slice(start, start + 24)
        y, w, a = data[rows], weights[rows], psf[rows]
        z, outer = shift_bank(a[..., 0])
        level = torch.ones_like(a[..., :1])
        designs = dict(
            annulus=(level, outer.expand_as(y)),
            modes=(modes.expand(len(y), -1, -1), None),
        )
        for family, (columns, mask) in designs.items():
            for schedule, steps in (
                {"frozen": (), **SCHEDULES} if family == "annulus" else SCHEDULES
            ).items():
                key = "frozen" if not steps else f"{family}_{schedule}"
                fit = fit_iterative_stellar_scene(
                    y,
                    a,
                    z,
                    columns,
                    inverse_variance=w,
                    iterations=9,
                    background_updates=steps,
                    min_delta_chi2=25.0,
                    background_mask=mask,
                    cauchy_scale=2.0,
                )
                chunks.setdefault(key, []).append(
                    torch.stack(
                        [fit.scene[:, 0], (fit.neighbors > 0).sum(1), fit.chi2], 1
                    ).numpy()
                )
    return {key: np.concatenate(seq) for key, seq in chunks.items()}


def load(work, archive, cache, previous):
    groups, profiles, _, _, _ = load_primary(work, archive)
    groups, profiles, extra = repeat._supplement(work, groups, profiles)
    supplement, _, _, _ = original.sky.audit(archive, supplement=True)
    if not extra or {str(k): v for k, v in extra.items()} != supplement["extra"]:
        raise ValueError("changed supplementary stamps")
    pairs, indices = repeat.match(groups)
    parent = json.loads((previous / "scores.json").read_text())
    if parent["cache_sha256"] != sha256(cache) or parent["matched_sha256"] != sha256(
        previous / "matched.json.gz"
    ):
        raise ValueError("changed basis input or baseline flux")
    ref = json.loads(gzip.decompress((previous / "matched.json.gz").read_bytes()))
    for field in ("first", "second"):
        np.testing.assert_array_equal(pairs[field], ref[field])
        if set(pairs[field][:, 0]) != set(repeat.pilot.CHIPS):
            raise ValueError("incomplete matched plane")
    with np.load(cache, allow_pickle=False) as f:
        mesh = {(v, c): f[f"{v}/{c}"] for v, c in groups}
    for k, s in groups.items():
        profiles[k]["torchsky_mesh"] = mesh[k][s["held"]]
    return groups, profiles, pairs, indices, mesh, ref


def run(work, archive, cache, previous, out):
    groups, profiles, pairs, indices, mesh, ref = load(work, archive, cache, previous)
    chips = np.stack([pairs[k][:, 0] for k in ("first", "second")], 1)

    def extract(name):
        return tensor(
            pair_rows(
                groups, indices, {k: s[name][s["held"]] for k, s in groups.items()}
            )
        ).flatten(2)

    data, weights = extract("mesh"), extract("weight")
    measured = {}
    for j, visit in enumerate(repeat.VISITS):
        training = (
            original.residuals(groups[k], mesh[k])
            for k in sorted(groups)
            if k[0] == visit
        )
        basis = learn_background_templates(training, rank=RANK).reshape(441, RANK)
        for arm in ARMS:
            p = pair_rows(
                groups, indices, {k: values[arm] for k, values in profiles.items()}
            )[:, j]
            design = scene(p, True)
            fixed = original.solve(design, data[:, j], weights[:, j])[:, 0]
            np.testing.assert_allclose(
                fixed, np.asarray(ref["flux"]["mesh"][arm])[:, j], rtol=1e-9, atol=1e-9
            )
            fit = compare(data[:, j], weights[:, j], design, basis)
            for k, values in fit.items():
                measured.setdefault(k, {}).setdefault(arm, []).append(values)
            print(visit, arm, flush=True)

    scores = {}
    fluxes = {}
    for key, profiles_by_arm in measured.items():
        scores[key] = {}
        fluxes[key] = {}
        for arm, per_visit in profiles_by_arm.items():
            values = np.stack(per_visit, axis=1)
            if not np.isfinite(values).all():
                raise ValueError("nonfinite fit")
            counts = values[:, :, 0]
            fluxes[key][arm] = counts.tolist()
            info = dict(
                positive_pairs=int((counts > 0).all(1).sum()),
                mean_active=float(values[:, :, 1].mean()),
                median_chi2=float(np.median(values[:, :, 2])),
            )
            if info["positive_pairs"] == len(chips):
                diff = delta(counts)
                info.update(repeat._summary(diff, chips))
                controls = {
                    "mesh": np.asarray(ref["flux"]["mesh"][arm]),
                    "frozen": np.stack(measured["frozen"][arm], axis=1)[:, :, 0],
                }
                if key != "frozen":
                    family = key.split("_")[0]
                    controls["every"] = np.stack(
                        measured[family + "_every"][arm], axis=1
                    )[:, :, 0]
                for tag, control in controls.items():
                    if (control > 0).all():
                        info["minus_" + tag] = repeat._difference(
                            diff, delta(control), chips[:, 0]
                        )
            scores[key][arm] = info
    subject = identify_subject()
    root = Path(subject["import_path"]).parent
    out.mkdir(exist_ok=False, parents=True)
    digest = repeat._write_gzip(
        out / "matched.json.gz", dict(**repeat._json_ready(pairs), flux=fluxes)
    )
    result = dict(
        subject=subject,
        script_sha256=sha256(Path(__file__)),
        parent_sha256=sha256(previous / "scores.json"),
        learner_sha256=sha256(Path(original.__file__)),
        matched_sha256=digest,
        sources={
            f: sha256(root / "map/operators" / f)
            for f in ("background.py", "stellar_photometry.py")
        },
        schedules=SCHEDULES,
        rank=RANK,
        pairs=len(chips),
        scores=scores,
        scope="CPU development replay. Original mesh and five shape modes. Independent visit fluxes. Nine source coordinate steps, threshold 25, shifted finite stamps at radii 4 to 10. Robust sky scale two. Annulus r>=7 or six learned templates across full stamp.",
    )
    (out / "scores.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "archive", "cache", "previous", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    run(**vars(args))
