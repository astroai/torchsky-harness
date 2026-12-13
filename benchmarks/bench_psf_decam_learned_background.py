"""Frozen two-visit DECam replay with a residual basis learned per exposure."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from benchmarks import bench_psf_decam_residual_sky as sky
from benchmarks.bench_psf_decam_residual_sky import ARMS, repeat, scene, tensor
from benchmarks.diagnose_psf_decam_repeats import delta, load_primary, pair_rows
from torchsky.map.operators.background import learn_background_templates
from torchsky_harness.subject import identify_subject, sha256


def solve(a, data, weight):
    root = weight.sqrt()
    return torch.linalg.lstsq(
        a * root[..., None], (data * root)[..., None], driver="gels"
    ).solution[..., 0]


def residuals(stars, profiles):
    """Use complete training stamps only, after subtracting fitted central light."""
    use = (~stars["held"]) & (stars["weight"] > 0).all((1, 2))
    if not use.any():
        raise ValueError("no complete training stamps on a detector")
    a = scene(profiles[use], True)
    values = tensor(stars["mesh"][use]).flatten(1)
    weights = tensor(stars["weight"][use]).flatten(1)
    coeff = solve(torch.cat([a, torch.ones_like(a[..., :1])], dim=-1), values, weights)
    return (values - (a @ coeff[:, :-1, None])[..., 0]).reshape(-1, 1, 21, 21)


def flux_weights(design, weight):
    """Return the linear flux estimator and its whitened noise response."""
    root = weight.sqrt()
    q, r = torch.linalg.qr(design * root[..., None], mode="reduced")
    e = design.new_zeros((len(design), design.shape[2], 1))
    e[:, 0] = 1
    vector = torch.linalg.solve_triangular(r.mT, e, upper=False)
    response = (q @ vector).squeeze(-1)
    return response * root, response


def fit(stars, profiles, modes):
    held = stars["held"]
    values = tensor(stars["mesh"][held]).flatten(1)
    weights = tensor(stars["weight"][held]).flatten(1)
    a = scene(profiles, True)
    level = torch.ones_like(a[..., :1])
    shape = modes.flatten(0, 2).expand(len(values), -1, -1)
    designs = dict(
        mesh=a,
        local_level=torch.cat((a, level), dim=2),
        residual=torch.cat((a, shape), dim=2),
        residual_level=torch.cat((a, level, shape), dim=2),
    )
    flux, sensitivity = {}, {}
    for name, design in designs.items():
        value = solve(design, values, weights)[:, 0]
        row, noise = flux_weights(design, weights)
        torch.testing.assert_close((row * values).sum(1), value, rtol=1e-9, atol=1e-9)
        flux[name] = value.numpy()
        sensitivity[name] = noise
    mesh = sensitivity["mesh"]
    diagnostics = {}
    for name, v in sensitivity.items():
        # With the same weights and nested nuisance spaces, the difference
        # in conditional flux variances equals the noise variance of the change.
        extra = (v - mesh).square().sum(1)
        torch.testing.assert_close(v.square().sum(1), mesh.square().sum(1) + extra)
        diagnostics[name] = (v.norm(dim=1) / mesh.norm(dim=1)).numpy()
    return flux, diagnostics


def run(work, scorecard, cache, out):
    groups, profiles, _, _, _ = load_primary(work, scorecard)
    groups, profiles, extras = repeat._supplement(work, groups, profiles)
    receipt, _, _, _ = sky.audit(scorecard, supplement=True)
    if not extras or receipt["extra"] != {str(k): v for k, v in extras.items()}:
        raise ValueError("supplement changed")
    pairs, indices = repeat.match(groups)
    chips = np.stack([pairs[k][:, 0] for k in ("first", "second")], axis=1)
    if any(set(c) != set(repeat.pilot.CHIPS) for c in chips.T):
        raise ValueError("missing detector")
    location = scorecard / "sky/supplement"
    ref = json.loads((location / "scores.json").read_text())
    if (
        sha256(cache) != ref["calibration"]["sha256"]
        or sha256(location / "matched.json.gz") != ref["matched_sha256"]
    ):
        raise ValueError("changed parent data")
    parent = json.loads(gzip.decompress((location / "matched.json.gz").read_bytes()))
    for k in ("first", "second"):
        np.testing.assert_array_equal(parent[k], pairs[k])
    with np.load(cache, allow_pickle=False) as saved:
        mesh = {(v, c): saved[f"{v}/{c}"] for v, c in groups}
    counts = {}

    def batches(visit):
        for key, stars in sorted(groups.items()):
            if key[0] == visit:
                value = residuals(stars, mesh[key])
                counts[f"{key[0]}/{key[1]}"] = len(value)
                yield value

    bases = {
        visit: learn_background_templates(batches(visit), rank=6)
        for visit in repeat.VISITS
    }
    results = {}
    sensitivities = {}
    for key, stars in sorted(groups.items()):
        profiles[key]["torchsky_mesh"] = mesh[key][stars["held"]]
        for arm in ARMS:
            measured, diagnostics = fit(stars, profiles[key][arm], bases[key[0]])
            for method, flux in measured.items():
                results.setdefault(method, {}).setdefault(arm, {})[key] = flux
                sensitivities.setdefault(method, {}).setdefault(arm, {})[key] = (
                    diagnostics[method]
                )

    matched = {}
    scores = {}
    for method, comparisons in results.items():
        matched[method], scores[method] = {}, {}
        for arm, rows in comparisons.items():
            values = pair_rows(groups, indices, rows)
            if method in ("mesh", "local_level"):
                np.testing.assert_allclose(
                    values,
                    parent["flux"]["shift_shape"][method][arm],
                    atol=1e-9,
                    rtol=1e-9,
                )
            matched[method][arm] = values.tolist()
            if not np.isfinite(values).all():
                raise ValueError("nonfinite matched flux")
            invalid = int((values <= 0).any(1).sum())
            if invalid:
                scores[method][arm] = dict(nonpositive_pairs=invalid, rms_mag=None)
                continue
            diff = delta(values)
            info = repeat._summary(diff, chips)
            ratios = pair_rows(groups, indices, sensitivities[method][arm])
            info["formal_flux_sigma_ratio_to_mesh"] = dict(
                count=ratios.size,
                median=float(np.median(ratios)),
                p90=float(np.quantile(ratios, 0.9)),
                maximum=float(ratios.max()),
            )
            baseline = np.asarray(parent["flux"]["shift_shape"]["mesh"][arm])
            info["minus_mesh"] = repeat._difference(diff, delta(baseline), chips[:, 0])
            scores[method][arm] = info
    subject = identify_subject()
    source = Path(subject["import_path"]).parent
    out.mkdir(exist_ok=False, parents=True)
    digest = repeat._write_gzip(
        out / "matched.json.gz", dict(**repeat._json_ready(pairs), flux=matched)
    )
    report = dict(
        subject=subject,
        script_sha256=sha256(Path(__file__)),
        sky_script_sha256=sha256(Path(sky.__file__)),
        source_sha256={
            f: sha256(source / f)
            for f in (
                "map/operators/background.py",
                "map/operators/stellar_photometry.py",
            )
        },
        parent_sha256=sha256(location / "scores.json"),
        cache_sha256=sha256(cache),
        matched_sha256=digest,
        training=counts,
        training_count=sum(counts.values()),
        pairs=len(chips),
        visits=list(repeat.VISITS),
        rank=6,
        scores=scores,
        scope="Two-visit r-band extended sample. Mesh-subtracted native patches, one shared six-mode residual basis per visit from training stars only. Independent test amplitudes, positions supplied, five shape modes for every arm.",
    )
    (out / "scores.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "scorecard", "cache", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    run(**vars(args))
