"""Stress the assumption that residual power on calibration stars is faint sky."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from benchmarks import bench_psf_decam_unresolved as replay
from benchmarks.bench_psf_decam_residual_sky import scene, tensor
from torchsky.map.operators.stellar_photometry import fit_iterative_stellar_scene
from torchsky_harness.subject import identify_subject, sha256


def diagnose(stars, profiles):
    use = (~stars["held"]) & (stars["weight"] > 0).all((1, 2))
    p = profiles[use]
    y = tensor(stars["mesh"][use]).flatten(1)
    w = tensor(stars["weight"][use]).flatten(1)
    a = scene(p, True)
    level = torch.ones_like(a[..., :1])
    design = torch.cat((a, level), 2)
    root = w.sqrt()
    q, r = torch.linalg.qr(design * root[..., None], mode="reduced")
    b = y * root
    coef = torch.linalg.solve_triangular(r, q.mT @ b[..., None], upper=True)
    before = (b - (q @ (q.mT @ b[..., None])).squeeze(-1)).square().sum(1)
    denom = replay.trace_response(a[..., 0].reshape(-1, 21, 21), root, q)
    dof = b.shape[1] - design.shape[2]
    after = []
    for start in range(0, len(w), 24):
        s = slice(start, start + 24)
        trial, _ = replay.cadence.shift_bank(a[s, :, 0])
        fit = fit_iterative_stellar_scene(
            y[s],
            design[s],
            trial,
            level[s],
            inverse_variance=w[s],
            iterations=9,
            background_updates=(),
            min_delta_chi2=25.0,
        )
        after.append(fit.chi2)
    power = ((before - dof) / denom).numpy()
    diagnostic = ((torch.cat(after) - dof) / denom).numpy()
    flux = coef[:, 0, 0].numpy()
    bins = np.array_split(np.argsort(flux), 4)
    return dict(
        count=len(flux),
        power=float(np.median(power)),
        after=float(np.median(diagnostic)),
        brightness=[
            dict(
                count=len(i),
                flux=float(np.median(flux[i])),
                power=float(np.median(power[i])),
                after=float(np.median(diagnostic[i])),
            )
            for i in bins
        ],
    )


def run(work, archive, cache, previous, control, out):
    groups, _, _, _, mesh, _ = replay.cadence.load(work, archive, cache, previous)
    record = json.loads((control / "scores.json").read_text())
    if record["parent_sha256"] != sha256(previous / "scores.json"):
        raise ValueError("changed calibration input")
    per_chip = {}
    for key, stars in sorted(groups.items()):
        label = f"{key[0]}/{key[1]}"
        values = diagnose(stars, mesh[key])
        np.testing.assert_allclose(
            max(0, values["power"]), record["training"][label]["power"], rtol=1e-10
        )
        per_chip[label] = values
        if len(per_chip) % 30 == 0:
            print("processed", len(per_chip), flush=True)
    summary = {}
    for field in ("power", "after"):
        relative = [
            v["brightness"][-1][field] / v["brightness"][0][field]
            for v in per_chip.values()
        ]
        summary[field] = dict(
            median_bright_to_faint=float(np.median(relative)),
            brighter_higher=int((np.asarray(relative) > 1).sum()),
        )
    summary["median_after_to_before"] = float(
        np.median([v["after"] / v["power"] for v in per_chip.values()])
    )
    subject = identify_subject()
    root = Path(subject["import_path"]).parent
    report = dict(
        subject=subject,
        script_sha256=sha256(Path(__file__)),
        parent_sha256=sha256(control / "scores.json"),
        inputs={
            p.name: sha256(p)
            for p in (
                Path(replay.__file__),
                Path(replay.cadence.__file__),
                root / "map/operators/stellar_photometry.py",
            )
        },
        summary=summary,
        detectors=per_chip,
        scope="Quartiles of fitted flux within each CCD and visit. After nine adaptive neighbor steps, use identical normalization and degrees of freedom for a sensitivity check only. Selection lowers residuals even in noise.",
    )
    with out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "archive", "cache", "previous", "control", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
