"""One response per visit with shared neural shape modes and local detector gradients."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torchsky_harness.subject import identify_subject, sha256

from benchmarks import _psf_detector_response as response
from benchmarks.bench_psf_decam_learned_background import solve
from benchmarks.bench_psf_decam_residual_sky import ARMS, repeat, scene, tensor
from benchmarks.bench_psf_decam_sky_cadence import load
from benchmarks.diagnose_psf_decam_repeats import delta, pair_rows

CONFIGS = {
    "shared": dict(local=False, refine=False),
    "centres": dict(local=False, refine=True),
    "local": dict(local=True, refine=False),
    "joint": dict(local=True, refine=True),
    "uniform": dict(local=True, refine=True, uniform=True, robust=False),
    "unit_fixed": dict(local=True, refine=False, uniform=True, robust=False),
    "unit_huber": dict(local=True, refine=True, uniform=True),
    "native_l2": dict(local=True, refine=True, robust=False),
    "tapered": dict(local=True, refine=True, uniform=True, robust=False, taper=True),
}


def input_hash(groups):
    digest = hashlib.sha256()
    for key, rows in sorted(groups.items()):
        digest.update(str(key).encode())
        for name in ("held", "number", "xy", "mesh", "weight"):
            value = rows[name]
            if name in ("mesh", "weight"):
                value = value[~rows["held"]]
            digest.update(str((name, value.shape, value.dtype)).encode())
            digest.update(value.tobytes())
    return digest.hexdigest()


def fit(groups, cache):
    cache.mkdir(parents=True, exist_ok=False)
    subject = identify_subject()
    inputs = input_hash(groups)
    module = Path(subject["import_path"]).parent / "map/operators"
    digests = {
        p.name: sha256(p)
        for p in (
            Path(response.__file__),
            module / "empirical_psf.py",
            module / "epsf.py",
            module / "stellar_photometry.py",
        )
    }
    for label, kwargs in CONFIGS.items():
        print("Training", label, flush=True)
        pred, meta = response.train(groups, **kwargs)
        path = cache / f"{label}.npz"
        np.savez(path, **{f"{v}/{c}": p for (v, c), p in pred.items()})
        info = dict(
            subject=subject,
            data_sha256=inputs,
            torch=torch.__version__,
            threads=torch.get_num_threads(),
            source_sha256=digests,
            prediction_sha256=sha256(path),
            fit=meta,
        )
        path.with_suffix(".json").write_text(
            json.dumps(info, indent=2, allow_nan=False) + "\n"
        )
        print(label, meta, flush=True)


def measure(p, data, weight):
    """Use exactly the same fixed-position profile or five nuisance modes on each arm."""
    a = scene(p, True)
    y = tensor(data).flatten(1)
    w = tensor(weight).flatten(1)
    result = {}
    for label, width in (("fixed", 1), ("shift", 3), ("shape", 6)):
        design = a[:, :, :width]
        solution = solve(design, y, w)
        result[label] = solution[:, 0].numpy()
        resid = (design @ solution[..., None]).squeeze(-1) - y
        relative = ((resid.square() * w).sum(1) / (y.square() * w).sum(1)).sqrt()
        result[label + "_error"] = relative.numpy()
        if label == "shift":
            result["shift_xy"] = (solution[:, 1:] / solution[:, :1]).numpy()
    if not all(np.isfinite(value).all() for value in result.values()):
        raise ValueError("invalid flux or residual")
    return result


def evaluate(groups, profiles, pairs, indices, ref):
    chips = np.column_stack([pairs[k][:, 0] for k in ("first", "second")])
    scores, matched, diagnostics = {}, {}, {}
    for arm in (*ARMS, *CONFIGS):
        rows = {}
        for k, stars in sorted(groups.items()):
            held = stars["held"]
            rows[k] = measure(
                profiles[k][arm], stars["mesh"][held], stars["weight"][held]
            )
        fields = next(iter(rows.values()))
        data = {key: {k: r[key] for k, r in rows.items()} for key in fields}
        aligned = {key: pair_rows(groups, indices, v) for key, v in data.items()}
        if arm in ARMS:
            np.testing.assert_allclose(
                aligned["shape"], ref["flux"]["mesh"][arm], rtol=1e-9
            )
        matched[arm] = aligned
        by_visit = {}
        for v in repeat.VISITS:
            subset = [k for k in rows if k[0] == v]
            by_visit[str(v)] = dict(
                n=sum(len(data["fixed"][k]) for k in subset),
                median_displacement_px=float(
                    np.median(
                        np.linalg.norm(
                            np.concatenate([data["shift_xy"][k] for k in subset]),
                            axis=1,
                        )
                    )
                ),
            )
        scores[arm] = dict(by_visit=by_visit)
        diagnostics[arm] = {}
        for mode in ("fixed", "shift", "shape"):
            errors = data[mode + "_error"]
            allerr = np.concatenate(list(errors.values()))
            scores[arm][mode] = dict(
                all_stamps=len(allerr),
                median_fractional_error=float(np.median(allerr)),
                rms_fractional_error=float(np.sqrt(np.mean(allerr**2))),
                p90_fractional_error=float(np.quantile(allerr, 0.9)),
                **repeat._summary(delta(aligned[mode]), chips),
            )
            diagnostics[arm][mode] = {
                f"{v}/{c}": float(np.median(e)) for (v, c), e in errors.items()
            }
    for name in scores:
        for mode in ("fixed", "shift", "shape"):
            row = scores[name][mode]
            row["differences"] = {}
            for baseline in (
                "torchsky_mesh",
                "shared",
                "piff",
                "psfex",
                "joint",
                "local",
                "uniform",
            ):
                row["differences"][baseline] = repeat._difference(
                    delta(matched[name][mode]),
                    delta(matched[baseline][mode]),
                    chips[:, 0],
                )
    return scores, {k: repeat._json_ready(r) for k, r in matched.items()}, diagnostics


def run(work, archive, cache, previous, fits, out, train):
    groups, profiles, pairs, indices, _, ref = load(work, archive, cache, previous)
    if train:
        fit(groups, fits)
    evidence = {}
    inputs = input_hash(groups)
    subject = identify_subject()
    module = Path(subject["import_path"]).parent / "map/operators"
    for name, cfg in CONFIGS.items():
        path = fits / f"{name}.npz"
        info = json.loads(path.with_suffix(".json").read_text())
        for file in (
            Path(response.__file__),
            module / "empirical_psf.py",
            module / "epsf.py",
            module / "stellar_photometry.py",
        ):
            if info["source_sha256"][file.name] != sha256(file):
                raise ValueError("changed response source")
        if (
            info["data_sha256"] != inputs
            or info["prediction_sha256"] != sha256(path)
            or info["subject"]["package_content_sha256"]
            != subject["package_content_sha256"]
            or any(info["fit"][k] != value for k, value in cfg.items())
            or info["fit"]["training"]
            != sum(int((~s["held"]).sum()) for s in groups.values())
            or info["fit"]["held"] != sum(int(s["held"].sum()) for s in groups.values())
        ):
            raise ValueError("invalid cached predictions")
        with np.load(path, allow_pickle=False) as f:
            if set(f.files) != {f"{v}/{c}" for v, c in groups}:
                raise ValueError("detector roster changed")
            for key, s in groups.items():
                p = f[f"{key[0]}/{key[1]}"]
                if p.shape != s["mesh"][s["held"]].shape or not (
                    np.isfinite(p).all() and (p >= 0).all()
                ):
                    raise ValueError("invalid profile")
                profiles[key][name] = p
        evidence[name] = info
    scores, matched, diagnostics = evaluate(groups, profiles, pairs, indices, ref)
    out.mkdir(exist_ok=False, parents=True)
    digest = repeat._write_gzip(
        out / "matched.json.gz",
        dict(**repeat._json_ready(pairs), methods=matched, median_errors=diagnostics),
    )
    record = dict(
        subject=subject,
        fits=evidence,
        scores=scores,
        script_sha256=sha256(Path(__file__)),
        matched_sha256=digest,
        parent_sha256=sha256(previous / "scores.json"),
        protocol_sha256=sha256(archive / "protocol.json"),
        device="cpu",
        torch=torch.__version__,
        threads=torch.get_num_threads(),
    )
    (out / "scores.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )
    for name, row in scores.items():
        print(
            name,
            [
                [
                    round(row[m][k] * 1000, 3)
                    for k in ("rms_mag", "median_abs_mag", "median_fractional_error")
                ]
                for m in ("fixed", "shift", "shape")
            ],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "archive", "cache", "previous", "fits", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--train", action="store_true")
    run(**vars(parser.parse_args()))
