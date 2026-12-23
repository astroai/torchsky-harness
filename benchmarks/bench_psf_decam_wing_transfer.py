"""Measure annular prediction and cross-detector transfer on two archived visits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from benchmarks import bench_psf_decam_detector_response as parent
from benchmarks.bench_psf_decam_residual_sky import GRID, scene, tensor
from torchsky_harness.subject import identify_subject, sha256

# Native pixel centres about the integer stamp origin, common to all methods.
RADIUS = GRID.norm(dim=-1)
TRAIN = (RADIUS < 4) | (RADIUS >= 9)
RINGS = torch.stack([(RADIUS >= r) & (RADIUS < r + 1) for r in (5, 6, 7)])
TEST = RINGS.any(0)
ARMS = ("piff", "psfex", "torchsky_mesh", "unit_huber")


def fit_wings(data, precision, profiles, *, plane):
    """Fit on core and outskirts only. Return prediction and stamp flux."""
    design = scene(profiles, True)[..., :3]  # profile and two linear shifts
    if plane:
        sky = torch.cat((torch.ones_like(GRID[:, :1]), GRID), dim=1)
        design = torch.cat((design, sky.expand(len(design), -1, -1)), dim=2)
    if (
        not torch.isfinite(design).all()
        or not torch.isfinite(precision).all()
        or (precision < 0).any()
        or not torch.isfinite(data[precision > 0]).all()
    ):
        raise ValueError("invalid stamp, weight or template")
    scale = precision[:, TRAIN].sqrt()
    x = design[:, TRAIN] * scale[..., None]
    y = torch.where(scale > 0, data[:, TRAIN], 0) * scale
    if (torch.linalg.matrix_rank(x) != x.shape[-1]).any():
        raise ValueError("singular core and sky design")
    coef = torch.linalg.lstsq(x, y[..., None], driver="gels").solution
    if not torch.isfinite(coef).all() or (coef[:, 0, 0] <= 0).any():
        raise ValueError("nonpositive fitted stamp flux or nonfinite fit")
    return (design @ coef).squeeze(-1), coef[:, 0, 0]


def leave_chip_out(residual, precision, flux, chips):
    """One visit only. Learn three relative surface-brightness corrections."""
    rings = RINGS.double()
    support = precision @ rings.mT
    if (support <= 0).any():
        raise ValueError("missing ring")
    weighted = torch.where(precision > 0, residual, 0) * precision
    level = (weighted @ rings.mT) / (support * flux[:, None])
    chips = torch.as_tensor(chips)
    if len(chips) != len(residual) or torch.unique(chips).numel() < 2:
        raise ValueError("need at least two distinct CCDs")
    transfer = torch.empty_like(level)
    for chip in torch.unique(chips):
        selected = chips == chip
        transfer[selected] = torch.quantile(level[~selected], 0.5, dim=0)
    return (transfer @ rings) * flux[:, None]


def metrics(residual, precision, flux):
    w = precision[:, TEST]
    n = (w > 0).sum(1)
    if (n == 0).any():
        raise ValueError("empty evaluation annulus")
    r = torch.where(w > 0, residual[:, TEST], 0)
    return torch.stack(
        (((w * r.square()).sum(1) / n).sqrt(), r.sum(1) / flux), dim=1
    ).numpy()


def summary(rows, chips):
    rms, fraction = rows.T
    stats = dict(
        median_rms=float(np.median(rms)),
        p90_rms=float(np.quantile(rms, 0.9)),
        median_signed_fraction=float(np.median(fraction)),
        median_absolute_fraction=float(np.median(np.abs(fraction))),
    )
    by_ccd = {str(c): float(np.median(rms[chips == c])) for c in np.unique(chips)}
    return dict(**stats, ccd_median_rms=by_ccd)


def evaluate(data, precision, profiles, chips):
    """A held CCD contributes no annular measurements to its own correction."""
    reports = {}
    for plane in (False, True):
        name = "plane" if plane else "mesh"
        predicted, flux = fit_wings(data, precision, profiles, plane=plane)
        residual = data - predicted
        adjusted = residual - leave_chip_out(residual, precision, flux, chips)
        raw = metrics(residual, precision, flux)
        corrected = metrics(adjusted, precision, flux)
        reports[name] = summary(raw, chips)
        reports[name + "_transfer"] = summary(corrected, chips)
        delta = raw[:, 0] - corrected[:, 0]
        reports[name + "_transfer"]["ccd_improved"] = sum(
            int(np.median(delta[chips == c]) > 0) for c in np.unique(chips)
        )
    return reports


def run(work, cache, fits, cards):
    groups, kernels, *_ = parent.load(
        work,
        cards / "20261211_decam_r_repeat",
        cache,
        cards / "20261212_psf_residual_learning/decam",
    )
    parent_path = cards / "20261212_psf_detector_response/scores.json"
    record = json.loads(parent_path.read_text())["fits"]["unit_huber"]
    model = fits / "unit_huber.npz"
    if record["prediction_sha256"] != sha256(model) or record[
        "data_sha256"
    ] != parent.input_hash(groups):
        raise ValueError("changed calibration inputs or archived profiles")
    with np.load(model, allow_pickle=False) as f:
        for v, c in groups:
            kernels[v, c]["unit_huber"] = f[f"{v}/{c}"]
    results = {}
    for visit in parent.repeat.VISITS:
        keys = sorted(k for k in groups if k[0] == visit)
        chips = np.concatenate([np.full(groups[k]["held"].sum(), k[1]) for k in keys])
        if set(chips) != set(parent.repeat.pilot.CHIPS):
            raise ValueError("incomplete focal plane")

        def extract(key):
            return tensor(
                np.concatenate([groups[k][key][groups[k]["held"]] for k in keys])
            ).flatten(1)

        data, precision = extract("mesh"), extract("weight")
        reports = {}
        for arm in ARMS:
            profiles = np.concatenate([kernels[k][arm] for k in keys])
            reports[arm] = evaluate(data, precision, profiles, chips)
        results[str(visit)] = dict(
            stars=len(chips),
            detectors=len(np.unique(chips)),
            test_pixels=int((precision[:, TEST] > 0).sum()),
            scores=reports,
        )
    return dict(
        subject=identify_subject(),
        parent_sha256=sha256(parent_path),
        script_sha256=sha256(Path(__file__)),
        unit_huber_sha256=sha256(model),
        mesh_sha256=sha256(cache),
        visits=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("work", "cache", "fits", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--cards", type=Path, default=Path("benchmarks/scorecards"))
    args = parser.parse_args()
    result = run(args.work, args.cache, args.fits, args.cards)
    payload = json.dumps(result, allow_nan=False, indent=2) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        stream.write(payload)
