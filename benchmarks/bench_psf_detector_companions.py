"""Test if explicit secondary-source fitting recovers the blended primary flux."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torchsky.map.operators.stellar_photometry import fit_iterative_stellar_scene
from torchsky_harness.subject import identify_subject, sha256

from benchmarks import bench_psf_detector_injections as injections
from benchmarks import bench_psf_decam_sky_cadence as cadence
from benchmarks.bench_psf_decam_detector_response import (
    CONFIGS,
    response,
    scene,
    solve,
    tensor,
)


def search(data, profile, *, inverse_variance=None):
    """Select one residual peak, then refit both local shape expansions together."""
    a = scene(profile, True)
    y = tensor(data).flatten(1)
    if inverse_variance is None:
        # The simulation has 160 sky electrons plus 25 read variance.
        w = (185 + y.clamp_min(0)).reciprocal()
    else:
        if inverse_variance.shape != data.shape:
            raise ValueError("weights and stamps must have matching dimensions")
        w = tensor(inverse_variance).flatten(1)
    if not bool((torch.isfinite(w) & (w > 0)).all()):
        raise ValueError("positive finite weights required for this replay")
    primary = solve(a, y, w)
    null = ((y - (a @ primary[..., None])[..., 0]).square() * w).sum(1)
    bank, _ = cadence.shift_bank(a[..., 0])
    pair = fit_iterative_stellar_scene(
        y,
        a,
        bank,
        torch.ones_like(y)[..., None],
        inverse_variance=w,
        iterations=1,
        background_updates=(),
        min_delta_chi2=0.0,
    )
    gain = (null - pair.chi2).clamp_min(0)
    row = torch.arange(len(y))
    ix = pair.neighbors.argmax(1)
    offset = torch.arange(-10, 11)
    dy, dx = torch.meshgrid(offset, offset, indexing="ij")
    allowed = (dx.square() + dy.square() >= 16) & (dx.square() + dy.square() <= 100)
    dx, dy = dx[allowed][ix], dy[allowed][ix]
    r = torch.arange(21)
    xx, yy = r - dx[:, None], r - dy[:, None]
    index = 21 * yy[:, :, None] + xx[:, None, :]
    valid = ((xx >= 0) & (xx < 21))[:, None, :] & ((yy >= 0) & (yy < 21))[:, :, None]
    b = a[row[:, None], index.flatten(1).clamp(0, 440)] * valid.flatten(1)[..., None]
    torch.testing.assert_close(b[..., 0], bank[row, :, ix])
    refit = solve(torch.cat((a, b), dim=2), y, w)
    result = torch.stack(
        (gain, primary[:, 0], pair.scene[:, 0], refit[:, 0], refit[:, 6], dx, dy), dim=1
    )
    if not bool(torch.isfinite(result).all()):
        raise ValueError("nonfinite companion fit")
    return result.numpy()


def score(prediction, truth):
    keys = sorted(truth)

    def get(label):
        return np.concatenate([truth[k][label] for k in keys])

    p = np.concatenate([prediction[k] for k in keys])
    rows = np.arange(len(p))
    # Split every CCD in half. Null cutoffs use only the first half.
    calibration = np.concatenate(
        [np.arange(len(truth[k]["flux"])) % 2 == 0 for k in keys]
    )

    def fit(label, indices):
        images = get(label)
        return np.concatenate(
            [
                search(images[i], p[i])
                for i in np.array_split(indices, (len(indices) + 15) // 16)
            ]
        )

    clean = fit("clean", rows)
    training = clean[calibration, 0]
    threshold = np.sort(training)[int(np.ceil(0.95 * (1 + len(training)))) - 1]
    use = ~calibration
    blended = fit("blended", rows[use])
    # A held diagnostic of the added component. No noiseless signal,
    # position, count or variance enters the peak selection or flux fit.
    extra = (1 / get("blended_w") - 1 / get("clean_w"))[use]
    peak_y, peak_x = np.unravel_index(
        extra.reshape(len(blended), -1).argmax(1), (21, 21)
    )
    phase = np.array([np.unravel_index(q.argmax(), (21, 21)) for q in p[use]])
    distance = np.hypot(
        peak_x - phase[:, 1] - blended[:, 5], peak_y - phase[:, 0] - blended[:, 6]
    )
    scores = dict(
        null_calibration=len(training),
        cutoff=float(threshold),
        peak_within_one_pixel=int(
            ((distance <= 1) & (blended[:, 0] > threshold)).sum()
        ),
    )
    for label, result in (("clean", clean[use]), ("blended", blended)):
        selected = result[:, 0] > threshold
        item = dict(
            n=len(result),
            selected=int(selected.sum()),
            negative_secondary=int((selected & (result[:, 4] <= 0)).sum()),
        )
        for i, mode in enumerate(("alone", "integer", "refined"), start=1):
            value = np.where(selected, result[:, i], result[:, 1])
            frac = value / get("flux")[use] - 1
            item[mode] = dict(
                rms=float(np.mean(frac**2) ** 0.5), bias=float(frac.mean())
            )
        scores[label] = item
    return scores


def run(path):
    groups, truth = injections.simulate()
    scores = {"true_profile": score({k: v["aligned"] for k, v in truth.items()}, truth)}
    for arm in ("shared", "joint", "uniform"):
        p, _ = response.train(groups, **CONFIGS[arm])
        check = injections.assess(p, truth)
        ref = json.loads(path.with_name("injections.json").read_text())["scores"][arm]
        np.testing.assert_allclose(check["psf_rms"], ref["psf_rms"], rtol=1e-6)
        scores[arm] = score(p, truth)
        print(arm, scores[arm]["blended"], flush=True)
    result = dict(
        subject=identify_subject(),
        scores=scores,
        torch=torch.__version__,
        hashes={
            p.name: sha256(p)
            for p in (
                Path(__file__),
                Path(injections.__file__),
                Path(response.__file__),
                Path(cadence.__file__),
                path.with_name("injections.json"),
            )
        },
    )
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, required=True)
    run(**vars(parser.parse_args()))
