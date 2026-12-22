"""Transfer DECam residual filters to independent simulations and bootstrap the real pairs."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from benchmarks import bench_psf_decam_residual_flux as photometry
from benchmarks import bench_psf_detector_injections as synth
from benchmarks.diagnose_psf_decam_repeats import delta
from torchsky_harness.subject import identify_subject, sha256

SEED = 861330
DRAWS = 5000


def resample(held, estimators):
    """Percentile intervals on differences, recomputing each median in the sampled field."""
    ccd = np.asarray(held["first"])[:, 0]
    np.testing.assert_array_equal(ccd, np.asarray(held["second"])[:, 0])
    groups = [np.flatnonzero(ccd == chip) for chip in np.unique(ccd)]
    arms = [
        ("unit_huber", "guarded"),
        ("unit_huber", "single"),
        ("torchsky_mesh", "single"),
        ("psfex", "single"),
        ("piff", "single"),
        ("piff", "guarded"),
        ("psfex", "guarded"),
        ("unit_huber", "learned"),
        ("unit_huber", "aperture"),
    ]
    values = np.stack(
        [
            1000 * delta(np.asarray(held["x"][name]) @ estimators[est])
            for name, est in arms
        ]
    )

    def compare(v):
        r = np.abs(v - np.median(v, axis=1, keepdims=True))
        metrics = np.stack(
            [
                np.sqrt((r**2).mean(1)),
                np.median(r, axis=1),
                np.quantile(r, 0.9, axis=1),
            ],
            axis=1,
        )
        return metrics[0] - metrics[1:]

    point = compare(values)
    rng = np.random.default_rng(SEED)
    measurements = []
    for idx in rng.integers(0, len(groups), (DRAWS, len(groups))):
        sample = np.concatenate([groups[j] for j in idx])
        measurements.append(compare(values[:, sample]))
    low, high = np.quantile(measurements, [0.025, 0.975], axis=0)
    return {
        f"{name}/{est}": dict(
            zip(
                ("rms", "median_abs", "p90_abs"),
                np.column_stack((point[i], low[i], high[i])).tolist(),
                strict=True,
            )
        )
        for i, (name, est) in enumerate(arms[1:])
    }


def transfer(estimators):
    groups, truth = synth.simulate(seed=SEED)
    keys = sorted(groups)

    def gather(label):
        return np.concatenate([truth[k][label] for k in keys])

    xy = np.concatenate([groups[k]["xy"][groups[k]["held"]] for k in keys])
    results = {}
    for arm in ("true_profile", "unit_huber", "joint"):
        if arm == "true_profile":
            p = gather("aligned")
        else:
            pred, _ = synth.study.response.train(groups, **synth.study.CONFIGS[arm])
            p = np.concatenate([pred[k] for k in keys])
        results[arm] = {}
        for key in ("clean", "blended"):
            y = synth.study.tensor(gather(key)).flatten(1)
            w = synth.study.tensor(gather(key + "_w")).flatten(1)
            dual = torch.cat(
                [
                    photometry.filters(p[i : i + 64], w[i : i + 64], xy[i : i + 64])
                    for i in range(0, len(y), 64)
                ]
            )
            stats = {}
            x = (dual.mT @ y[..., None]).squeeze(-1).numpy()
            for label, coef in estimators.items():
                err = x @ coef / gather("flux") - 1
                stats[label] = dict(
                    rms=float(np.mean(err**2) ** 0.5),
                    median_abs=float(np.median(abs(err))),
                    bias=float(err.mean()),
                )
            results[arm][key] = stats
    return results


def run(root):
    path = root / "flux/scores.json"
    control = json.loads(path.read_text())
    sample = root / "flux/matched.json.gz"
    if (
        sha256(sample) != control["matched_sha256"]
        or sha256(Path(photometry.__file__))
        != control["hashes"][Path(photometry.__file__).name]
    ):
        raise ValueError("changed filter experiment")
    rows = json.loads(gzip.decompress(sample.read_bytes()))
    coefficients = {k: np.asarray(v) for k, v in control["coefficients"].items()}
    paired = resample(rows["held"], coefficients)
    print(paired["piff/single"], flush=True)
    result = dict(
        subject=identify_subject(),
        seed=SEED,
        draws=DRAWS,
        difference_mmag=paired,
        transfer=transfer(coefficients),
        parent_sha256=sha256(path),
        script_sha256=sha256(Path(__file__)),
        simulation_sha256=sha256(Path(synth.__file__)),
    )
    with (root / "audit.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    run(**vars(parser.parse_args()))
