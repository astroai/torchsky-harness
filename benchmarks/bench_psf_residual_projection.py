"""Prevent the learned residual correction from responding to a fitted companion."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from benchmarks import bench_psf_decam_residual_flux as flux
from benchmarks import bench_psf_detector_injections as synth
from benchmarks.diagnose_psf_decam_repeats import delta, pair_rows
from torchsky_harness.subject import identify_subject, sha256

SEED = 5718243


def project(a, root, correction, peaks):
    """Project the change in the flux filter off both stars' tangent spaces."""
    rows = torch.arange(21)
    x = rows - peaks[:, 0:1].long()
    y = rows - peaks[:, 1:2].long()
    kept = ((x >= 0) & (x < 21))[:, None, :] & ((y >= 0) & (y < 21))[:, :, None]
    pos = (21 * y[:, :, None] + x[:, None, :]).flatten(1).clamp(0, 440)
    b = a[torch.arange(len(a))[:, None], pos] * kept.flatten(1)[..., None]
    design = torch.cat((a, b), -1)
    q, r = torch.linalg.qr(root[..., None] * design, mode="reduced")
    if not bool(
        (
            r.diagonal(dim1=-2, dim2=-1).abs()
            > torch.finfo(a.dtype).eps * 441 * r.norm(dim=1)
        ).all()
    ):
        raise ValueError("singular projected design")
    v = (correction / root)[..., None]
    updated = (v - q @ (q.mT @ v)).squeeze(-1) * root
    effect = design.mT @ updated[..., None]
    torch.testing.assert_close(effect, torch.zeros_like(effect), atol=1e-10, rtol=0)
    return updated


def apply(y, w, p, xy, beta):
    out = []
    for i in range(0, len(y), 16):
        s = slice(i, i + 16)
        data = flux.study.tensor(y[s]).flatten(1)
        precision = flux.study.tensor(w[s]).flatten(1)
        found = flux.peers.companions.search(y[s], p[s], inverse_variance=w[s])
        a = flux.study.scene(p[s], True)
        dual = flux.filters(p[s], precision, xy[s])
        q = dual[:, :, 0]
        diff = dual @ flux.study.tensor(beta) - q
        revised = project(a, precision.sqrt(), diff, torch.from_numpy(found[:, 5:7]))
        use = torch.from_numpy(found[:, 0] > flux.peers.MIN_GAIN)
        adj = torch.where(use[:, None], revised, diff)
        single = (q * data).sum(1)
        torch.testing.assert_close(single, torch.from_numpy(found[:, 1]))
        pair = flux.study.tensor(np.where(found[:, 4] > 0, found[:, 3], found[:, 2]))
        pair = torch.where(use, pair, single)
        noise = (
            ((q + adj).square() / precision).sum(1) / (q.square() / precision).sum(1)
        ).sqrt()
        correction = (adj * data).sum(1)
        out.append(
            torch.stack(
                (
                    single,
                    single + (diff * data).sum(1),
                    single + correction,
                    pair,
                    pair + correction,
                    use.to(q),
                    noise,
                ),
                dim=1,
            ).numpy()
        )
    return np.concatenate(out)


METHODS = ("single", "guarded", "projected", "pair", "pair_projected")


def simulate(beta):
    groups, truth = synth.simulate(seed=SEED)
    keys = sorted(groups)
    xy = np.concatenate([groups[k]["xy"][groups[k]["held"]] for k in keys])

    def gather(name):
        return np.concatenate([truth[k][name] for k in keys])

    result = {}
    for arm in ("true_profile", "joint", "unit_huber"):
        if arm == "true_profile":
            p = gather("aligned")
        else:
            pred, _ = flux.study.response.train(groups, **flux.study.CONFIGS[arm])
            p = np.concatenate([pred[k] for k in keys])
        result[arm] = {}
        for case in ("clean", "blended"):
            y = gather(case)
            # No oracle precision or source coordinates for the secondary.
            w = 1 / (185 + np.maximum(y, 0))
            table = apply(y, w, p, xy, beta)
            stats = dict(selected=int(table[:, 5].sum()), n=len(table))
            for i, key in enumerate(METHODS):
                errors = table[:, i] / gather("flux") - 1
                stats[key] = dict(
                    rms=float(np.mean(errors**2) ** 0.5), bias=float(np.mean(errors))
                )
            result[arm][case] = stats
        print(arm, result[arm]["blended"], flush=True)
    return result


def run(work, archive, cache, previous, fits, study_dir, out):
    groups, profiles, pairs, indices, _, _ = flux.study.load(
        work, archive, cache, previous
    )
    meta = json.loads((study_dir / "scores.json").read_text())
    parent = study_dir / "flux/scores.json"
    controls = json.loads(parent.read_text())
    path = study_dir / "flux/matched.json.gz"
    subject = identify_subject()
    if (
        sha256(path) != controls["matched_sha256"]
        or sha256(study_dir / "scores.json") != controls["parent_sha256"]
        or subject["package_content_sha256"]
        != meta["subject"]["package_content_sha256"]
    ):
        raise ValueError("filter controls changed")
    original = json.loads(gzip.decompress(path.read_bytes()))["held"]
    for k in ("first", "second"):
        np.testing.assert_array_equal(original[k], pairs[k])

    def extract(label):
        return pair_rows(
            groups, indices, {k: s[label][s["held"]] for k, s in groups.items()}
        )

    y, w = (extract(label).reshape(-1, 21, 21) for label in ("mesh", "weight"))
    xy = extract("xy").reshape(-1, 2)
    chips = np.column_stack([pairs[k][:, 0] for k in ("first", "second")])
    beta = np.asarray(controls["coefficients"]["guarded"])
    results, aligned = {}, {}
    for arm in flux.peers.ARMS:
        if arm in flux.study.ARMS:
            predictions = {k: s[arm] for k, s in profiles.items()}
        else:
            file = fits / f"{arm}.npz"
            if sha256(file) != meta["fits"][arm]["prediction_sha256"]:
                raise ValueError("changed profile")
            with np.load(file, allow_pickle=False) as f:
                predictions = {(v, c): f[f"{v}/{c}"] for v, c in groups}
        p = pair_rows(groups, indices, predictions).reshape(-1, 21, 21)
        tbl = apply(y, w, p, xy, beta).reshape(-1, 2, 7)
        np.testing.assert_allclose(
            tbl[:, :, 1], np.asarray(original["x"][arm]) @ beta, rtol=1e-9
        )
        aligned[arm] = tbl.tolist()
        scores = dict(median_frozen_noise_ratio=float(np.median(tbl[:, :, 6])))
        for i, name in enumerate(METHODS):
            d = delta(tbl[:, :, i])
            scores[name] = dict(
                **flux.study.repeat._summary(d, chips),
                minus_single=flux.study.repeat._difference(
                    d, delta(tbl[:, :, 0]), chips[:, 0]
                ),
            )
        results[arm] = scores
        print(
            arm,
            [
                (
                    round(scores[k]["rms_mag"] * 1000, 3),
                    round(scores[k]["median_abs_mag"] * 1000, 3),
                )
                for k in METHODS
            ],
            flush=True,
        )
    sim = simulate(beta)
    out.mkdir(parents=True, exist_ok=False)
    digest = flux.study.repeat._write_gzip(
        out / "matched.json.gz",
        dict(**flux.study.repeat._json_ready(pairs), raw=aligned),
    )
    report = dict(
        subject=subject,
        methods=list(METHODS),
        measurements=results,
        synthetic=sim,
        seed=SEED,
        parent_sha256=sha256(parent),
        matched_sha256=digest,
        hashes={
            p.name: sha256(p)
            for p in (
                Path(__file__),
                Path(flux.__file__),
                Path(synth.__file__),
                Path(flux.peers.companions.__file__),
            )
        },
    )
    (out / "scores.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "archive", "cache", "previous", "fits", "study-dir", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
