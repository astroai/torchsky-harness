"""Replay DECam repeat photometry with common, flux-preserving local PSF modes."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from torchsky.map.operators.stellar_photometry import (
    fit_stellar_fluxes,
    stellar_shape_modes,
)

from benchmarks import bench_psf_decam_repeats as repeat
from benchmarks.diagnose_psf_decam_repeats import load_primary
from benchmarks.plot_psf_decam_repeats import audit
from torchsky_harness.subject import identify_subject, sha256


def measure(stars, profiles):
    """Same sky prior, data, weight map and allowed shape freedom for every PSF."""
    held = stars["held"]
    data = torch.as_tensor(stars["plane"][held], dtype=torch.float64)
    weights = torch.as_tensor(stars["weight"][held], dtype=data.dtype)
    covariance = torch.as_tensor(stars["sky_covariance"][held], dtype=data.dtype)
    stack = torch.as_tensor(
        np.stack([profiles[k] for k in repeat.pilot.ARMS]), dtype=data.dtype
    )
    count, n_stars = stack.shape[:2]
    p = stack.flatten(0, 1)
    p = p / p.sum((-2, -1), keepdim=True)
    modes = stellar_shape_modes(p)
    variants = {
        "fixed": None,
        "shift": modes[:, :2],
        "shift_width": torch.cat(
            (modes[:, :2], modes[:, 2:4].sum(1, keepdim=True)), dim=1
        ),
        "shift_shape": modes,
    }
    answers = {}
    variances = {}
    for name, templates in variants.items():
        fit = fit_stellar_fluxes(
            data.repeat(count, 1, 1),
            p,
            profile_modes=templates,
            inverse_variance=weights.repeat(count, 1, 1),
            sky_covariance=covariance.repeat(count, 1, 1),
        )
        if not bool((torch.isfinite(fit.flux) & (fit.flux > 0)).all()):
            raise ValueError("nonpositive or missing fitted flux")
        values = fit.flux.reshape(count, n_stars).numpy()
        answers[name] = dict(
            zip(repeat.pilot.ARMS, values, strict=True),
            stamp_sum=data.sum((-2, -1)).numpy(),
        )
        variances[name] = fit.flux_variance.reshape(count, n_stars).numpy()
    return answers, variances


def compare(groups, measurements, directory, output):
    pairs, indices = repeat.match(groups)
    original = json.loads(gzip.decompress((directory / "matched.json.gz").read_bytes()))
    for key in ("first", "second"):
        np.testing.assert_array_equal(pairs[key], original[key])
    summary = {}
    aligned = {}
    for fit, rows in measurements.items():
        retained = {}
        for key, stars in groups.items():
            count = int(stars["held"].sum())
            retained[key] = {k: v[:count] for k, v in rows[key].items()}
        aligned[fit] = repeat._matched_fluxes(retained, indices)
        summary[fit] = repeat.score_pairs(pairs, aligned[fit])
    for name in repeat.ALL:
        np.testing.assert_allclose(
            aligned["fixed"][name],
            original["flux"]["gaussian"][name],
            rtol=1e-9,
            atol=1e-9,
        )
    chips = pairs["first"][:, 0]

    def delta(f):
        return -2.5 * np.log10(f[:, 1] / f[:, 0])

    for name, table in aligned.items():
        if name != "fixed":
            summary[name]["minus_fixed"] = {
                arm: repeat._difference(
                    delta(table[arm]), delta(aligned["fixed"][arm]), chips
                )
                for arm in repeat.pilot.ARMS
            }
    digest = repeat._write_gzip(
        output,
        dict(
            visits=repeat.VISITS,
            **repeat._json_ready(pairs),
            flux={fit: repeat._json_ready(table) for fit, table in aligned.items()},
        ),
    )
    return dict(
        pairs=len(chips),
        matched_sha256=digest,
        scores=summary,
        original_sha256=sha256(directory / "scores.json"),
    )


def run(work, directory, out):
    groups, profiles, _, _, _ = load_primary(work, directory)
    expanded, predicted, extra = repeat._supplement(work, groups, profiles)
    if extra:
        supplement, _, _, _ = audit(directory, supplement=True)
        if {str(k): v for k, v in extra.items()} != supplement["extra"]:
            raise ValueError("supplement does not match the archived inputs")
    baseline = json.loads((directory / "cpu/scores.json").read_text())
    subject = identify_subject()
    module = Path(subject["import_path"]).parent / "map/operators"
    for file, digest in baseline["common_module_sha256"].items():
        if sha256(module / file) != digest:
            raise ValueError(f"changed PSF calibration source {file}")
    if sha256(Path(repeat.__file__)) != baseline["script_sha256"]:
        raise ValueError("original repeat code changed")
    out.mkdir(exist_ok=False, parents=True)
    joint = repeat._train(expanded, predicted, "cpu")
    measurements = {}
    ratios = []
    for key, stars in expanded.items():
        fits, variance = measure(stars, predicted[key])
        for name, answer in fits.items():
            measurements.setdefault(name, {})[key] = answer
        n = int(groups[key]["held"].sum())
        ratios.append(
            np.sqrt(variance["shift_shape"][:, :n] / variance["fixed"][:, :n])
        )
    result = dict(
        scope="Exploratory paired replay on the same visits. Cases and models selected after viewing the primary scores.",
        subject=subject,
        joint=joint,
        device="cpu",
        torch=torch.__version__,
        threads=torch.get_num_threads(),
        script_sha256=sha256(Path(__file__)),
        stellar_photometry_sha256=sha256(module / "stellar_photometry.py"),
        primary=compare(
            groups, measurements, directory / "cpu", out / "matched.json.gz"
        ),
        primary_held_count=int(sum(s["held"].sum() for s in groups.values())),
        median_formal_flux_sigma_ratio_shape_to_fixed=dict(
            zip(
                repeat.pilot.ARMS,
                np.median(np.concatenate(ratios, axis=1), axis=1).tolist(),
                strict=True,
            )
        ),
    )
    if extra:
        result["supplement"] = compare(
            expanded,
            measurements,
            directory / "cpu/supplement",
            out / "supplement.json.gz",
        )
    (out / "scores.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--scorecard", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.work, args.scorecard, args.out)
