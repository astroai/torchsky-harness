"""Learn a constrained photometric measurement from independent calibration repeats."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch

from benchmarks import bench_psf_decam_detector_response as study
from benchmarks import bench_psf_decam_companions as peers
from benchmarks import bench_psf_decam_neighbor_injection as injection
from benchmarks.diagnose_psf_decam_repeats import delta, pair_rows
from torchsky_harness.subject import identify_subject, sha256


def filters(p, w, xy):
    """Return dual flux weights and projected residual integrals [stamps, pixels, terms]."""
    a = study.scene(p, True)
    root = study.tensor(w).flatten(1).sqrt()
    if not bool((torch.isfinite(root) & (root > 0)).all()):
        raise ValueError("need positive finite weights")
    q, r = torch.linalg.qr(a * root[..., None], mode="reduced")
    unit = a.new_zeros((len(a), 6, 1))
    unit[:, 0] = 1
    base = q @ torch.linalg.solve_triangular(r.mT, unit, upper=False)
    centers = study.tensor(xy)
    pixels = study.tensor(study.repeat.pilot.GRID).reshape(1, -1, 2)
    radius = torch.linalg.vector_norm(
        pixels - (centers - centers.round())[:, None, :], dim=-1
    )
    knots = torch.arange(11, device=a.device, dtype=a.dtype)
    hats = (1 - (radius.clamp_max(10)[..., None] - knots).abs()).clamp_min(0)
    maps = hats / root[..., None]
    projected = maps - q @ (q.mT @ maps)
    rows = torch.cat((base, projected), dim=2) * root[..., None]
    # Response is one to primary amplitude and zero to every fitted nuisance.
    target = torch.zeros_like(rows.mT @ a)
    target[:, 0, 0] = 1
    torch.testing.assert_close(rows.mT @ a, target, atol=3e-11, rtol=0)
    return rows


def contrast(x, scale):
    d = x[:, 1] / scale - x[:, 0]
    return d / (0.5 * (x[:, 1, :1] / scale + x[:, 0, :1]))


def leakage_gram(p, dual, *, draws=16):
    """Average outer products for shifted calibration sources in the 4–8 px annulus."""
    rng = np.random.default_rng(392108)
    moment = np.zeros((12, 12))
    for _ in range(draws):
        theta = rng.uniform(0, 2 * np.pi, len(p))
        radius = np.sqrt(rng.uniform(4**2, 8**2, len(p)))
        offset = np.column_stack((np.cos(theta), np.sin(theta))) * radius[:, None]
        companion = injection.shift(study.tensor(p), study.tensor(offset))
        v = (dual.mT @ companion[..., None]).squeeze(-1).numpy()
        moment += v.T @ v
    return moment / (draws * len(p))


def constrained(x, record, gram):
    """Same ridge fit subject to no increase of mean squared calibration leakage."""
    reg = record["ridge"][record["selected"]]
    base = np.eye(12)[0]
    if reg is None:
        return base
    d = contrast(x, record["scale"])
    d -= d.mean(0)
    k = d.T @ d / len(x)
    k[1:, 1:] += reg * np.trace(k[1:, 1:]) / 11 * np.eye(11)

    def solution(multiplier):
        matrix = k + multiplier * gram
        return np.r_[
            1.0, np.linalg.lstsq(matrix[1:, 1:], -matrix[1:, 0], rcond=None)[0]
        ]

    def feasible(v):
        return v @ gram @ v <= gram[0, 0]

    candidate = solution(0.0)
    if feasible(candidate):
        return candidate
    if not np.any(gram[0, 1:]):
        return base
    lo, hi = 0.0, 1.0
    for _ in range(64):
        if feasible(solution(hi)):
            break
        hi *= 2
    else:
        raise ValueError("failed to bracket leakage constraint")
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if feasible(solution(mid)):
            hi = mid
        else:
            lo = mid
    return solution(hi)


def calibrate(x, chips):
    """Choose shrinkage using held detector groups within the training partition."""
    if (
        x.ndim != 3
        or x.shape[1:] != (2, 12)
        or not np.isfinite(x).all()
        or (x[..., 0] <= 0).any()
        or chips.shape != (len(x),)
    ):
        raise ValueError("invalid repeat observables")
    folds = chips % 5
    # Include the minimum-norm fit and the unmodified profile measurement.
    ridge = [0.0, *np.logspace(-5, 3, 9), None]

    def fit(data):
        scale = np.median(data[:, 1, 0] / data[:, 0, 0])
        d = contrast(data, scale)
        d -= d.mean(0)
        u, s, v = np.linalg.svd(d[:, 1:], full_matrices=False)
        projections = u.T @ -d[:, 0]
        keep = s > np.finfo(float).eps * max(d.shape) * s[0]
        power = (s @ s) / d[:, 1:].shape[1]

        def coefficients(reg):
            if reg is None:
                return np.zeros(len(s))
            f = np.divide(s, s**2 + reg * power, out=np.zeros_like(s), where=keep)
            return v.T @ (projections * f)

        return np.stack([np.r_[1.0, coefficients(reg)] for reg in ridge]), scale

    costs = []
    for j in range(5):
        mask = folds == j
        if not mask.any() or (~mask).sum() < 11:
            raise ValueError("empty calibration fold")
        trial, scale = fit(x[~mask])
        scores = contrast(x[mask], scale) @ trial.T
        costs.append((scores**2).sum(0))
    cv = np.sqrt(np.sum(costs, axis=0) / len(x))
    best = int(np.argmin(cv))
    table, scale = fit(x)
    return table[best], dict(
        scale=float(scale), ridge=ridge, validation_rms=cv.tolist(), selected=best
    )


def collect(rows, index, profiles):
    def extract(name):
        return pair_rows(rows, index, {k: s[name][s["held"]] for k, s in rows.items()})

    p = pair_rows(rows, index, profiles).reshape(-1, 21, 21)
    xy = extract("xy").reshape(-1, 2)
    y = study.tensor(extract("mesh")).reshape(-1, 441)
    w = study.tensor(extract("weight")).reshape(-1, 441)
    dual = torch.cat(
        [
            filters(p[i : i + 64], w[i : i + 64], xy[i : i + 64])
            for i in range(0, len(y), 64)
        ]
    )
    x = (dual.mT @ y[..., None]).squeeze(-1).numpy().reshape(-1, 2, 12)
    np.testing.assert_allclose(x.sum(-1), y.sum(1).numpy().reshape(-1, 2), rtol=1e-9)
    return x, dual, w


def run(work, archive, cache, previous, fits, study_dir, out):
    groups, profiles, pairs, indices, mesh, ref = study.load(
        work, archive, cache, previous
    )
    tr = {k: dict(s, held=~s["held"]) for k, s in groups.items()}
    train, rows = study.repeat.match(tr)
    separation = []
    for j, v in enumerate(study.repeat.VISITS):

        def vectors(partition):
            return study.repeat.pilot._coordinates(
                np.concatenate(
                    [
                        s["world"][s["held"]]
                        for k, s in sorted(partition.items())
                        if k[0] == v
                    ]
                )
            )

        dist = cKDTree(vectors(groups)).query(vectors(tr)[rows[j]])[0].min()
        separation.append(float(7200 * np.rad2deg(np.arcsin(dist / 2))))
    if min(separation) <= 0.5:
        raise ValueError("training star also in the held partition")
    train_p = {k: mesh[k][s["held"]] for k, s in tr.items()}
    cal, weights, _ = collect(tr, rows, train_p)
    beta, record = calibrate(cal, train["first"][:, 0])
    gram = leakage_gram(pair_rows(tr, rows, train_p).reshape(-1, 21, 21), weights)
    protected = constrained(cal, record, gram)
    estimators = dict(
        single=np.eye(12)[0], learned=beta, guarded=protected, aperture=np.ones(12)
    )
    parent = json.loads((study_dir / "scores.json").read_text())
    table = study_dir / "matched.json.gz"
    subject = identify_subject()
    if (
        sha256(table) != parent["matched_sha256"]
        or subject["package_content_sha256"]
        != parent["subject"]["package_content_sha256"]
    ):
        raise ValueError("changed detector controls")
    reference = json.loads(gzip.decompress(table.read_bytes()))
    for k in ("first", "second"):
        np.testing.assert_array_equal(reference[k], pairs[k])
    chips = np.column_stack([pairs[k][:, 0] for k in ("first", "second")])
    rng = np.random.default_rng(741938)
    angle = rng.uniform(0, 2 * np.pi, size=chips.shape)
    radius = np.sqrt(rng.uniform(4**2, 8**2, size=chips.shape))
    offsets = study.tensor(
        np.stack([radius * np.cos(angle), radius * np.sin(angle)], -1).reshape(-1, 2)
    )
    blobs = {
        name: injection.shift(
            study.tensor(
                pair_rows(
                    groups, indices, {k: s[name] for k, s in profiles.items()}
                ).reshape(-1, 21, 21)
            ),
            offsets,
        )
        for name in ("piff", "psfex")
    }
    summary, held = {}, {}
    for arm in peers.ARMS:
        if arm in study.ARMS:
            predictions = {k: s[arm] for k, s in profiles.items()}
        else:
            path = fits / f"{arm}.npz"
            if sha256(path) != parent["fits"][arm]["prediction_sha256"]:
                raise ValueError("cached ePSF has changed")
            with np.load(path, allow_pickle=False) as f:
                predictions = {(v, c): f[f"{v}/{c}"] for v, c in groups}
        x, dual, w = collect(groups, indices, predictions)
        np.testing.assert_allclose(
            x[..., 0], reference["methods"][arm]["shape"], rtol=1e-9
        )
        held[arm] = x.tolist()
        summary[arm] = {}
        std = (dual[:, :, 0].square() / w).sum(1).sqrt()
        for label, coeff in estimators.items():
            linear = dual @ study.tensor(coeff.copy())
            noise = (linear.square() / w).sum(1).sqrt() / std
            leak = {
                k: float(((linear * v).sum(1).square().mean()).sqrt())
                for k, v in blobs.items()
            }
            d = delta(x @ coeff)
            row = dict(
                **study.repeat._summary(d, chips),
                median_formal_noise_ratio=float(noise.median()),
                neighbor_leakage_rms=leak,
                median_area_px=float(linear.sum(1).median()),
                minus_single=study.repeat._difference(d, delta(x[..., 0]), chips[:, 0]),
                minus_piff=study.repeat._difference(
                    d, delta(np.asarray(ref["flux"]["mesh"]["piff"])), chips[:, 0]
                ),
            )
            summary[arm][label] = row
        print(
            arm,
            [
                (
                    round(r["rms_mag"] * 1000, 3),
                    round(r["median_abs_mag"] * 1000, 3),
                    round(r["median_formal_noise_ratio"], 3),
                    round(r["neighbor_leakage_rms"]["piff"], 3),
                )
                for r in summary[arm].values()
            ],
        )
    for arm in peers.ARMS:
        for label, coeff in estimators.items():
            row = summary[arm][label]
            row["minus_piff_same_filter"] = study.repeat._difference(
                delta(np.asarray(held[arm]) @ coeff),
                delta(np.asarray(held["piff"]) @ coeff),
                chips[:, 0],
            )
    out.mkdir(exist_ok=False, parents=True)
    digest = study.repeat._write_gzip(
        out / "matched.json.gz",
        dict(
            calibration=dict(**study.repeat._json_ready(train), x=cal.tolist()),
            held=dict(**study.repeat._json_ready(pairs), x=held),
        ),
    )
    report = dict(
        subject=subject,
        score=summary,
        record=record,
        coefficients=study.repeat._json_ready(estimators),
        gram=gram.tolist(),
        min_separation_arcsec=separation,
        matched_sha256=digest,
        parent_sha256=sha256(study_dir / "scores.json"),
        hashes={
            p.name: sha256(p)
            for p in (
                Path(__file__),
                Path(study.__file__),
                Path(peers.__file__),
                Path(injection.__file__),
            )
        },
    )
    (out / "scores.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "archive", "cache", "previous", "fits", "study-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
