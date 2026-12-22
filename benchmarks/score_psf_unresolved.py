"""Paired uncertainty and equal observed false-positive diagnostics on saved trials."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from torchsky_harness.subject import sha256


def point(draws, method, target, background, max_false):
    null = np.asarray(draws["null"][method])[background]
    cut = np.partition(null, -max_false - 1, axis=-1)[..., -max_false - 1, None]
    rows = draws["signal"][method]
    gain = np.asarray([v["gain"] for v in rows])[target]
    within = np.asarray(
        [v["distance"] is not None and v["distance"] <= 0.75 for v in rows]
    )[target]
    return ((gain > cut) & within).sum(-1), (null > cut).sum(-1)


def paired(report, size=2000, seed=78125):
    rng = np.random.default_rng(seed)
    n = report["per_split"]
    i = np.arange(n)
    targets = rng.integers(n, size=(size, n))
    nulls = rng.integers(n, size=(size, n))
    results = {}
    draws = report["draws"]
    for family in ("core", "wings"):
        left, right = family + "_independent", family + "_shared"

        def rms(method):
            err = (
                np.asarray([r["forced_flux"] for r in draws["signal"][method]])
                / report["flux"]
                - 1
            )
            return np.sqrt(np.mean(err[targets] ** 2, axis=1))

        changes = rms(right) - rms(left)
        curve = []
        for allowed in (1, 3, 5, 6, 12):
            a, fa = point(draws, left, i, i, allowed)
            b, fb = point(draws, right, i, i, allowed)
            if fa != allowed or fb != allowed:
                raise ValueError("tied null scores require a different comparison")
            shifted = (
                point(draws, right, targets, nulls, allowed)[0]
                - point(draws, left, targets, nulls, allowed)[0]
            )
            curve.append(
                dict(
                    false=allowed,
                    independent=int(a),
                    shared=int(b),
                    change=int(b - a),
                    change_percentile95=np.quantile(shifted, [0.025, 0.975]).tolist(),
                )
            )
        results[family] = dict(
            rms_change=report["scores"][right]["forced_rms"]
            - report["scores"][left]["forced_rms"],
            rms_change_percentile95=np.quantile(changes, [0.025, 0.975]).tolist(),
            empirical_curve=curve,
        )
    return dict(
        seed=seed,
        replicates=size,
        results=results,
        scope="Diagnostic only. Set cut on the evaluation null scores to match observed false alarms. Percentile intervals resample paired signal and paired null patches independently at fixed PSF and population calibration, with strict thresholding for ties.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    payload = dict(
        parent_sha256=sha256(args.inputs),
        script_sha256=sha256(Path(__file__)),
        **paired(json.loads(args.inputs.read_text())),
    )
    with args.out.open("x") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")
