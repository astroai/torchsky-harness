"""Sensitivity to calibration stars at fixed test fields, using native stamp QR."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torchsky_harness.subject import identify_subject, sha256

from benchmarks import bench_psf_cross_camera as camera

DRAWS = 8


def train(blocks, foreign):
    """Keep all visits of a selected star. The other camera stays fixed."""
    other = foreign.flatten(0, 1) / np.sqrt(foreign.shape[0] * foreign.shape[1])
    shared = camera.fit(other)
    out = {"base": torch.zeros_like(shared)}
    for draw in range(DRAWS):
        order = np.random.default_rng(camera.SEED + draw).permutation(len(blocks))
        for n in camera.BUDGETS:
            if n > len(order):
                raise ValueError("insufficient training sample")
            part = blocks[order[:n]].flatten(0, 1) / np.sqrt(n * blocks.shape[1])
            out[f"local_{n}_{draw}"] = camera.fit(part)
            out[f"adapt_{n}_{draw}"] = camera.fit(part, shared)
            out[f"pooled_{n}_{draw}"] = camera.fit(torch.cat((part, other)))
    return out


def stellar(blocks, theta):
    """The triangular factor is sufficient to refit all stellar parameters."""
    data = blocks.flatten(0, 1)
    out = []
    for block in data.split(512):
        a = block[:, :, :6].clone()
        a[:, :, :3] += block[:, :, 6:-1].unflatten(-1, (3, 5)) @ theta
        fit = torch.linalg.lstsq(a, block[:, :, -1:], driver="gelsy")
        if not torch.all(fit.rank == 6):
            raise ValueError("rank-deficient local fit")
        coefficients = fit.solution[:, :, 0]
        flux = coefficients[:, :1]
        shift = coefficients[:, 1:3] / flux
        out.append(torch.cat((flux, shift), 1))
    return torch.cat(out).reshape(*blocks.shape[:2], 3).numpy()


def score(batch, blocks, parameters, work=None):
    """Recompute one common support across all draws and response families."""
    values = {name: stellar(blocks, theta) for name, theta in parameters.items()}
    if not all(np.isfinite(x).all() for x in values.values()):
        raise ValueError("nonfinite parameters")
    ok = {k: (v[:, :, 0] > 0).all(1) for k, v in values.items()}
    valid = np.logical_and.reduce(list(ok.values()))
    good = {
        k: ok[k] & (np.linalg.norm(v[:, :, 1:], axis=-1) <= 1).all(1)
        for k, v in values.items()
    }
    keep = np.logical_and.reduce(list(good.values()))
    chips = batch["chip"]
    if set(chips[valid]) != set(chips) or not np.any(keep):
        raise ValueError("no common support")
    # The parent scorer expects an extra column for pixel error. These
    # full-stamp fits measure stellar repeatability only.
    padded = {k: np.pad(v, ((0, 0), (0, 0), (1, 0))) for k, v in values.items()}
    if work is not None:
        camera.reference_offsets(batch, padded, work)
    results = {}
    for name, v in padded.items():
        results[name] = dict(
            positive=camera.wir.metrics(camera.paired(v[valid])),
            quality=camera.wir.metrics(camera.paired(v[keep])),
            accepted=int(ok[name].sum()),
            retained=int(good[name].sum()),
        )
    return dict(
        rows=results, missing_quality_chips=np.setdiff1d(chips, chips[keep]).tolist()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decam", type=Path, required=True)
    parser.add_argument("--wircam", type=Path, required=True)
    parser.add_argument("--complete", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    parent = json.loads(args.complete.read_text())
    if parent["step"] is None or parent["sources"][
        Path(camera.__file__).name
    ] != sha256(Path(camera.__file__)):
        raise ValueError("expected complete derivative run from the same code")
    out = dict(
        subject=identify_subject(),
        draws=DRAWS,
        code=sha256(Path(__file__)),
        seed=camera.SEED,
        parent=sha256(args.complete),
    )
    inputs = dict(decam=camera.decam(args.decam), wircam=camera.wircam(args.wircam))
    tables = {
        name: camera.compress(group[0], parent["step"])
        for name, group in inputs.items()
    }
    for name, other in (("decam", "wircam"), ("wircam", "decam")):
        _, held, meta = inputs[name]
        if any(
            meta[key] != parent[name][key] for key in ("counts", "visits", "manifest")
        ):
            raise ValueError("changed inputs")
        parameters = train(tables[name], tables[other])
        for key, theta in parameters.items():
            if key.endswith("_0"):
                np.testing.assert_allclose(
                    theta.numpy(), parent[name]["parameters"][key[:-2]], atol=1e-10
                )
        print(name, "calibrations", len(parameters), flush=True)
        blocks = camera.compress(held, parent["step"])
        out[name] = score(
            held, blocks, parameters, args.decam if name == "decam" else None
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
