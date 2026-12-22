"""Estimate unresolved power away from the repeat targets, then test their fluxes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from benchmarks import bench_psf_decam_sky_cadence as cadence
from benchmarks.bench_psf_decam_residual_sky import ARMS, repeat, scene, tensor
from benchmarks.diagnose_psf_decam_repeats import delta, pair_rows
from torchsky.catalogs import CrowdedFieldExposure, profile_crowded_field
from torchsky.map.operators.epsf import NativePixelStamp
from torchsky_harness.subject import identify_subject, sha256


def grid(radius):
    k = torch.arange(-radius, radius + 1, dtype=torch.float64)
    y, x = torch.meshgrid(k, k, indexing="ij")
    return torch.stack((x, y), -1)


PIXELS = grid(10)
CELLS = grid(20).flatten(0, 1)
ORIGIN = torch.zeros((1, 2), dtype=torch.float64)


def trace_response(profile, root, q):
    """Trace of PSF covariance after whitening and projecting out the scene."""
    # Each pixel sees every tap once. Compute the low-rank correction as
    # full, zero-padded correlations of the weighted Q columns with the PSF.
    total = root.square().sum(1) * profile.square().sum((1, 2))
    vectors = (root[..., None] * q).mT.reshape(len(root), -1, 21, 21)
    shape = (41, 41)
    cross = (
        torch.fft.rfft2(vectors, s=shape)
        * torch.fft.rfft2(profile[:, None], s=shape).conj()
    )
    removed = torch.fft.irfft2(cross, s=shape).square().sum((1, 2, 3))
    return total - removed


def calibrate(stars, profiles):
    """Matched moments on non-evaluation stars, no access to held fluxes."""
    use = (~stars["held"]) & (stars["weight"] > 0).all((1, 2))
    if not use.any():
        raise ValueError("empty calibration CCD")
    w = tensor(stars["weight"][use]).flatten(1)
    y = tensor(stars["mesh"][use]).flatten(1)
    a = scene(profiles[use], True)
    a = torch.cat((a, torch.ones_like(a[..., :1])), 2)
    root = w.sqrt()
    q, _ = torch.linalg.qr(a * root[..., None], mode="reduced")
    b = y * root
    residual = b - (q @ (q.mT @ b[..., None])).squeeze(-1)
    tail = residual.square().sum(1) - (b.shape[1] - a.shape[2])
    response = trace_response(a[..., 0].reshape(-1, 21, 21), root, q)
    if not bool((torch.isfinite(response) & (response > 0)).all()):
        raise ValueError("invalid calibration response")
    moments = (tail / response).numpy()
    return dict(
        count=len(b),
        power=max(0.0, float(np.median(moments))),
        pooled=max(0.0, float(tail.sum() / response.sum())),
    )


class ShiftedProfile:
    """Translation by integer cells on a finite local PSF, with zero exterior."""

    def __init__(self, p):
        self.values = torch.nn.functional.pad(p, (1, 1, 1, 1))

    def __call__(self, offset):
        xx, yy = (offset.long() + 11).clamp(0, 22).unbind(-1)
        return self.values[yy, xx]


def measure(y, w, profile, power):
    stamp = NativePixelStamp(y, torch.where(w > 0, w, 1).reciprocal(), PIXELS, w > 0)
    basis = scene(profile[None], True)[0].reshape(21, 21, -1)
    exposure = CrowdedFieldExposure(
        stamp, ShiftedProfile(basis[..., 0]), background_templates=basis[..., 1:]
    )
    options = (
        {}
        if power == 0
        else dict(
            unresolved_xy=CELLS,
            unresolved_variance=CELLS.new_full((len(CELLS),), power),
            source_chunk_size=512,
        )
    )
    fit = profile_crowded_field(
        [exposure], ORIGIN, return_flux_covariance=True, **options
    )
    return float(fit.flux[0]), float(fit.flux_covariance[0, 0].sqrt())


def run(work, archive, cache, previous, out):
    groups, profiles, pairs, indices, mesh, reference = cadence.load(
        work, archive, cache, previous
    )
    chips = np.column_stack([pairs[k][:, 0] for k in ("first", "second")])
    training = {k: calibrate(s, mesh[k]) for k, s in groups.items()}
    print("chip calibration complete", flush=True)

    def extract(name):
        return tensor(
            pair_rows(
                groups, indices, {k: s[name][s["held"]] for k, s in groups.items()}
            )
        )

    data, weight = extract("mesh"), extract("weight")
    outputs = {}
    scores = {}
    for arm in ARMS:
        p = pair_rows(groups, indices, {k: v[arm] for k, v in profiles.items()})
        # Physical response contract requires nonnegative PSFs. Keep this
        # preprocessing identical across noise models within each arm.
        p = p.clip(min=0.0)
        for strategy in ("independent", "population"):
            values = np.empty((*chips.shape, 2))
            for j, visit in enumerate(repeat.VISITS):
                for i, chip in enumerate(chips[:, j]):
                    v = (
                        training[visit, chip]["power"]
                        if strategy == "population"
                        else 0.0
                    )
                    values[i, j] = measure(data[i, j], weight[i, j], p[i, j], v)
            if not np.isfinite(values).all():
                raise ValueError("invalid flux or error")
            if arm == "torchsky_mesh" and strategy == "independent":
                np.testing.assert_allclose(
                    values[:, :, 0],
                    reference["flux"]["local_level"][arm],
                    rtol=1e-9,
                    atol=1e-8,
                )
            outputs.setdefault(arm, {})[strategy] = values
            flux, sigma = values[:, :, 0], values[:, :, 1]
            summary = dict(
                positive_pairs=int((flux > 0).all(1).sum()),
                median_sigma=float(np.median(sigma)),
            )
            if (flux > 0).all():
                d = delta(flux)
                summary.update(repeat._summary(d, chips))
                base = outputs[arm]["independent"][:, :, 0]
                if (base > 0).all():
                    summary["minus_independent"] = repeat._difference(
                        d, delta(base), chips[:, 0]
                    )
                summary["minus_original_mesh"] = repeat._difference(
                    d, delta(np.asarray(reference["flux"]["mesh"][arm])), chips[:, 0]
                )
            scores.setdefault(arm, {})[strategy] = summary
            print(arm, strategy, summary.get("rms_mag"), flush=True)
    subject = identify_subject()
    root = Path(subject["import_path"]).parent
    out.mkdir(exist_ok=False, parents=True)
    digest = repeat._write_gzip(
        out / "matched.json.gz",
        dict(
            **repeat._json_ready(pairs),
            measurements={
                k: {m: v.tolist() for m, v in values.items()}
                for k, values in outputs.items()
            },
        ),
    )
    report = dict(
        subject=subject,
        script_sha256=sha256(Path(__file__)),
        parent_sha256=sha256(previous / "scores.json"),
        inputs={
            p.name: sha256(p)
            for p in (
                Path(cadence.__file__),
                Path(cadence.original.__file__),
                Path(cadence.original.sky.__file__),
                root / "catalogs/crowded.py",
            )
        },
        matched_sha256=digest,
        training={f"{v}/{c}": v0 for (v, c), v0 in training.items()},
        scope="Independent visits, fixed primary positions, one fitted level and five shape modes. Measurement axis [flux,conditional sigma]. Compare independent measurement weights with additional unresolved covariance from a per-CCD median moment. No detection or inter-visit tying.",
        scores=scores,
    )
    (out / "scores.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "archive", "cache", "previous", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    run(**vars(parser.parse_args()))
