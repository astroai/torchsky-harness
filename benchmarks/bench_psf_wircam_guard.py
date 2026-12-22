"""Explore transient protection using robust joint sky fitting on WIRCam."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from torchsky.map.operators.background import fit_local_background_planes
from torchsky.map.operators.stellar_photometry import profile_scene_background
from torchsky_harness.subject import identify_subject, sha256

from benchmarks import bench_psf_wircam_bulge as w


def contrasts(residual):
    """Robust variation about the visit median, using only fit cells."""
    live = torch.isfinite(residual)
    med = torch.nanquantile(residual, 0.5, dim=1, keepdim=True)
    delta = residual - med
    scale = 1.4826 * delta.abs().nanmedian(dim=0).values.clamp_min(1.0)
    u = delta / (4.685 * scale)
    weight = torch.where(live, (1 - u.square()).clamp_min(0).square(), 0)
    enough = (weight > 0).sum(1) >= 2
    total = weight.sum(1, keepdim=True)
    level = (weight * torch.nan_to_num(residual)).sum(1, keepdim=True) / torch.where(
        total > 0, total, 1
    )
    return residual - level, torch.where(enough[:, None], weight, 0)


def local(residual, weight, guard):
    """A masked local plane with an optional central clearance in cells."""
    from torch.nn.functional import pad

    radius = 3 + guard
    width = 2 * radius + 1
    axis = torch.arange(-radius, radius + 1)
    keep = axis[:, None].square() + axis[None, :].square() > guard**2

    def neighbors(data):
        grid = data.T.reshape(-1, *w.Y.shape)
        tiles = pad(grid, (radius,) * 4).unfold(1, width, 1).unfold(2, width, 1)
        return tiles[:, w.HELD].reshape(-1, width, width)

    patches = neighbors(residual)
    precision = neighbors(weight)
    fit = fit_local_background_planes(
        patches, (precision > 0) & keep, inverse_variance=precision
    )
    result = torch.zeros_like(residual)
    result[w.HELD.ravel()] = (
        torch.where(fit.valid, fit.coeffs[:, 0], 0).reshape(residual.shape[1], -1).T
    )
    return result


def adaptive_weight(residual):
    """Give coherent visit changes the wider clearance without reading the target."""
    from torch.nn.functional import pad

    # Only the four axial neighbours of a reserved cell are fit cells.
    # Estimate a separate amplitude distribution per visit from those
    # predictions. No held measurement is used to choose between fits.
    valid = torch.isfinite(residual).sum(1) >= 2
    change = residual - torch.nanquantile(residual, 0.5, dim=1, keepdim=True)
    grid = torch.where(valid[:, None], change, torch.nan).T.reshape(-1, *w.Y.shape)
    x = pad(grid, (1, 1, 1, 1), value=torch.nan)
    near = torch.stack(
        (x[:, :-2, 1:-1], x[:, 2:, 1:-1], x[:, 1:-1, :-2], x[:, 1:-1, 2:]), -1
    )
    neighbors = near[:, w.HELD]
    centers = torch.nanquantile(neighbors, 0.5, dim=-1)
    centers = centers.masked_fill(torch.isfinite(neighbors).sum(-1) < 2, torch.nan)
    deviation = (centers - centers.nanmedian(dim=1, keepdim=True).values).abs()
    scale = 1.4826 * deviation.nanmedian(dim=1, keepdim=True).values.clamp_min(1.0)
    u = deviation / (4.685 * scale)
    weight = torch.zeros_like(grid)
    weight[:, w.HELD] = torch.nan_to_num(1 - (1 - u.square()).clamp_min(0).square())
    return weight.numpy()


def scene_contrasts(donor):
    """Allow small changes correlated with brightness in earlier images."""
    centered = donor - donor.nanmedian(dim=0, keepdim=True).values
    intensity = centered.nanmedian(dim=1).values.nan_to_num()
    contrasts = torch.eye(w.N_TEST, dtype=donor.dtype)[:, :-1]
    contrasts[-1] = -1
    return intensity[:, None, None] * contrasts


def fit_variants(values, data, matrix):
    """Fit a common sky cell and update transient weights and sky twice."""
    initial = matrix @ w.fit(data, matrix)

    def field(prediction):
        return prediction.T.reshape(w.N_TEST, *w.Y.shape).numpy()

    results = {
        "repeat_protected": field(initial)
        + w.local_adjustment(values[w.TRAIN :], field(initial), protect=True)
    }
    current = initial
    for _ in range(2):
        _, weight = contrasts(data - current)
        fit = weight.sum(1) > 0
        updated = profile_scene_background(
            data[fit],
            torch.ones_like(data[fit])[..., None],
            matrix[fit],
            inverse_variance=weight[fit],
        )
        current = matrix @ updated.background
    delta, weight = contrasts(data - current)
    results["robust_global"] = field(current)
    for guard in (0, 2):
        results[f"clearance_{guard * w.CELL}px"] = field(
            current + local(delta, weight, guard)
        )
    narrow = results["repeat_protected"]
    results["adaptive"] = narrow + adaptive_weight(data - current) * (
        results["clearance_64px"] - narrow
    )
    return results


def models(values, visit):
    z = torch.as_tensor(values.reshape(len(values), -1).T, dtype=torch.float64)
    donor = z[:, : w.TRAIN]
    template = w.repeat_template(donor)
    data = z[:, w.TRAIN :].masked_fill(
        torch.from_numpy(w.HELD.ravel())[:, None], torch.nan
    )
    matrix = torch.cat([visit, template[..., None]], dim=-1)
    variants = fit_variants(values, data, matrix)
    coupled = torch.cat((matrix, scene_contrasts(donor)), dim=-1)
    variants.update(
        {f"scene_{k}": v for k, v in fit_variants(values, data, coupled).items()}
    )
    return variants


def evaluate(data):
    w.validate_offsets(data["offset"])
    visit, _ = w.modes(data["offset"][w.TRAIN :], 2, 1)
    base = models(data["base"], visit)
    static = models(data["injected"], visit)
    single = {k: np.empty_like(v) for k, v in base.items()}
    for i in range(w.N_TEST):
        single_data = data["base"].copy()
        single_data[w.TRAIN + i] = data["injected"][w.TRAIN + i]
        for k, value in models(single_data, visit).items():
            single[k][i] = value[i]
    errors = {"unsubtracted": w.differences(data["unsubtracted"])}
    terms = {}
    for key, sky in base.items():
        if not np.isfinite(sky).all():
            raise ValueError("invalid sky prediction")
        errors[key] = w.differences(data["unsubtracted"] - sky)
        terms[key] = {}
        for kind in ("stars", "diffuse"):
            norm = data["sextractor_" + kind][:, 1].sum()
            for prefix, pred in [("", static), ("single_", single)]:
                terms[key][prefix + kind] = np.array(
                    [((pred[key] - sky) * data[kind]).sum(), norm]
                )
    return errors, terms


def score(sequences):
    reference = (
        Path(w.__file__).with_name("scorecards")
        / "20261213_psf_wircam_bulge"
        / "scores.json"
    )
    frozen = json.loads(reference.read_text())
    if frozen["manifest_sha256"] != sha256(w.MANIFEST) or frozen[
        "benchmark_sha256"
    ] != sha256(Path(w.__file__)):
        raise ValueError("mismatched original experiment")
    out = {
        "subject": identify_subject(),
        "reference_sha256": sha256(reference),
        "script_sha256": sha256(Path(__file__)),
        "status": "exploratory, both passes previously inspected",
    }
    for key, start in [("development", 0), ("later", w.N_TEST)]:
        by_chip = {}
        errors = defaultdict(list)
        terms = defaultdict(lambda: defaultdict(list))
        for chip, sequence in zip(w.DETECTORS, sequences, strict=True):
            data = w.window(sequence, start)
            e, t = evaluate(data)
            row = w.summarize_scores(e, t)
            parent = frozen[key]["detectors"][chip]
            if (
                row["paired_cells"] != parent["paired_cells"]
                or data["offset"].tolist() != parent["dy_dx_pixels"]
            ):
                raise ValueError("different evaluation cells or registration")
            for metric, value in row["methods"]["repeat_protected"].items():
                if not np.isclose(
                    value,
                    parent["methods"]["torchsky_repeat_protected"][metric],
                    rtol=1e-8,
                    atol=1e-10,
                ):
                    raise ValueError(f"failed to reproduce original {chip} {metric}")
            by_chip[chip] = row
            for name, d in e.items():
                errors[name].append(d)
            for name, m in t.items():
                for kind, pair in m.items():
                    terms[name][kind].append(pair)
            print(key, chip, flush=True)
        pooled = w.summarize_scores(
            {k: np.concatenate(v) for k, v in errors.items()},
            {
                m: {k: np.sum(v, axis=0) for k, v in fields.items()}
                for m, fields in terms.items()
            },
        )
        out[key] = {"detectors": by_chip, "pooled": pooled}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--extractor", type=Path, required=True)
    args = parser.parse_args()
    pairs = w.verified_pairs(args.root)
    sequences = [
        w.measure(
            pairs,
            i,
            str(args.extractor.resolve()),
            w.spectrum(*w.read_chip(pairs[0][1], i)),
        )
        for i in range(1, len(w.DETECTORS) + 1)
    ]
    result = score(sequences)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
