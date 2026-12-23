"""Test empirical sky corrections on real WIRCam repeats and disjoint pixel samples."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import conv2d
from torchsky.map.operators.background import split_background_gain
from torchsky.map.operators.stellar_photometry import profile_scene_background
from torchsky_harness.subject import identify_subject, sha256

from benchmarks import bench_psf_wircam_bulge as w
from benchmarks import bench_psf_wircam_guard as g


def split_cells(image, valid, offset):
    """Interleave pixels in registered coordinates, splitting every 2 by 2 square."""
    sel, values = w.blocks(image, offset)
    _, masks = w.blocks(valid, offset)
    y, x = np.indices((w.CELL, w.CELL))
    out = np.full((2, *w.Y.shape), np.nan)
    for i in range(2):
        mask = masks[..., (y + x) % 2 == i]
        samples = values[..., (y + x) % 2 == i]
        ok = mask.sum(-1) >= w.CELL**2 // 4
        target = np.full(ok.shape, np.nan)
        target[ok] = np.nanmedian(np.where(mask[ok], samples[ok], np.nan), axis=1)
        out[i][sel] = target
    return out


def contrast(y):
    live = torch.isfinite(y)
    count = live.sum(0)
    mean = torch.where(live, y, 0).sum(0) / count.clamp_min(1)
    return torch.where(live & (count >= 2), y - mean, torch.nan)


def robust_scale(x, fit):
    return 1.4826 * x[:, fit].abs().nanmedian(1).values.clamp_min(1)[:, None, None]


def bisquare(z):
    return (1 - (z / 4.685).square()).clamp_min(0).square().nan_to_num()


def neighborhood(d, fit):
    """Leave the evaluation colour out of every spatial prediction."""
    m = torch.arange(-3, 4, device=d.device)
    dist = m[:, None].square() + m[None, :].square()
    kernel = (dist > 0).to(d.dtype)[None, None]

    def average(x, k):
        return conv2d(x[:, None], k, padding=k.shape[-1] // 2).squeeze(1)

    precision = fit * bisquare(d / robust_scale(d, fit))
    support = average(precision, kernel)
    mean = average(precision * d.nan_to_num(), kernel)
    narrow = mean / torch.where(support > 0, support, 1)
    return narrow


def models(stack, halves, offsets):
    """Return per-cell maps, with held-cell and separate pixel prediction controls."""
    w.validate_offsets(offsets)
    visit, _ = w.modes(offsets[w.TRAIN :], 2, 1)
    z = torch.as_tensor(stack.reshape(len(stack), -1).T, dtype=torch.float64)
    earlier = z[:, : w.TRAIN]
    design = torch.cat(
        (visit, w.repeat_template(earlier)[..., None], g.scene_contrasts(earlier)),
        dim=-1,
    )
    data = z[:, w.TRAIN :]
    field = (design @ w.fit(data, design)).T.reshape(w.N_TEST, *w.Y.shape)
    held = torch.from_numpy(w.HELD)
    fit = ~held
    raw = torch.as_tensor(stack[w.TRAIN :], dtype=field.dtype)
    relative = contrast(raw - field)
    small = neighborhood(relative, fit)
    # Use the original protected plane on the evaluation checkerboard,
    # fitted on the opposite colour. Complete the rest of the image for
    # the stellar experiment with the masked local mean.
    plane = w.local_adjustment(stack[w.TRAIN :], field.numpy(), protect=True)
    small[:, held] = torch.from_numpy(plane)[:, held]
    # A larger coherent change in surrounding fit cells downweights the
    # spatial adjustment. Gate the test cells using only the opposite colour.
    gate = torch.from_numpy(
        g.adaptive_weight(
            (data - field.flatten(1).T).masked_fill(held.flatten()[:, None], torch.nan)
        )
    )
    supported = data.masked_fill(held.flatten()[:, None], torch.nan)
    global_sky = field.flatten(1).T
    for _ in range(2):
        _, precision = g.contrasts(supported - global_sky)
        keep = precision.sum(1) > 0
        update = profile_scene_background(
            supported[keep],
            torch.ones_like(supported[keep])[..., None],
            design[keep],
            inverse_variance=precision[keep],
        )
        global_sky = design @ update.background
    robust = global_sky.T.reshape_as(field)
    prior = (field + small) * (1 - gate) + robust * gate
    split = torch.as_tensor(halves, dtype=field.dtype)
    a, b = [contrast(side - prior) for side in split.unbind(1)]
    scale_a, scale_b = robust_scale(a, fit), robust_scale(b, fit)
    confidence = bisquare(a / scale_a) * bisquare(b / scale_b)
    args = (a[:, fit], b[:, fit], confidence[:, fit])
    gain = split_background_gain(*args)
    pooled = split_background_gain(*args, averaged=True)
    mean = (a + b) / 2
    # Evaluate both directions without using a value from the predicted
    # half of a held cell to choose a weight or fit the global model.
    maps = {"held": prior}
    for key, res, scale, coef in (
        ("from_even", a, scale_a, gain),
        ("from_odd", b, scale_b, gain),
        ("pooled", mean, robust_scale(mean, fit), pooled),
    ):
        maps[key] = (
            prior
            + (1 - gate)
            * coef[:, None, None]
            * bisquare(res / scale)
            * res.nan_to_num()
        )
    # If either a coherent local change or an unusual central contrast
    # indicates variable light, use the global fit for that location.
    central = bisquare(mean / robust_scale(mean, fit))
    maps["protected"] = robust + central * (maps["pooled"] - robust)
    return {k: v.numpy() for k, v in maps.items()}, gain.tolist()


def measure(pairs, chip):
    out = defaultdict(list)
    reference = None
    for obs, path, reduced in pairs:
        x, live = w.read_chip(path, chip)
        spec = w.spectrum(x, live)
        if reference is None:
            reference = spec
        dyx = w.shift(reference, spec)
        out["offset"].append(dyx)
        templates = w.injection(dyx)
        perturbed = x + (templates["stars"] + templates["diffuse"])
        out["base"].append(w.summarize(x, live, dyx))
        out["injected"].append(w.summarize(perturbed, live, dyx))
        if obs in w.IDS[: w.TRAIN]:
            continue
        _, good = w.read_chip(reduced, chip)
        common = good & live
        out["halves"].append(split_cells(x, live, dyx))
        out["aug"].append(split_cells(perturbed, live, dyx))
        out["test"].append(split_cells(x, common, dyx))
        out["unsubtracted"].append(w.summarize(x, common, dyx))
        for k, (_, norm) in w.moments(np.zeros_like(x), templates, common, dyx).items():
            out[k].append(w.signal_weights(templates[k], common, dyx))
            out[k + "_norm"].append(norm)
    return {k: np.stack(v) for k, v in out.items()}


def evaluate(d):
    base, gain = models(d["base"], d["halves"], d["offset"])
    static, _ = models(d["injected"], d["aug"], d["offset"])
    single = {k: np.empty_like(v) for k, v in base.items()}
    for i in range(w.N_TEST):
        stack, halves = d["base"].copy(), d["halves"].copy()
        stack[w.TRAIN + i] = d["injected"][w.TRAIN + i]
        halves[i] = d["aug"][i]
        injected, _ = models(stack, halves, d["offset"])
        for k in single:
            single[k][i] = injected[k][i]
    errors = {"unsubtracted": w.differences(d["unsubtracted"])}
    terms = {}
    for key in ("pooled", "held", "protected"):
        errors[key] = w.differences(d["unsubtracted"] - base[key])
        terms[key] = {}
        for prefix, altered in (("", static), ("single_", single)):
            for kind in ("stars", "diffuse"):
                terms[key][prefix + kind] = np.array(
                    [
                        ((altered[key] - base[key]) * d[kind]).sum(),
                        d[kind + "_norm"].sum(),
                    ]
                )
    return errors, terms, gain, paired_pixels(d["test"], base)


def paired_pixels(test, maps):
    """Score each pixel colour from the other, separately from full-frame errors."""
    errors = {}
    for name, sky in (
        ("held", [maps["held"]] * 2),
        ("cross", [maps["from_odd"], maps["from_even"]]),
    ):
        errors[name] = np.concatenate(
            [w.differences(test[:, i] - sky[i]) for i in range(2)]
        )
    return errors


def percentiles(values):
    return dict(
        zip(
            ("median", "p90", "p99"),
            np.percentile(np.abs(values), [50, 90, 99]).tolist(),
            strict=True,
        )
    )


def score(sequences):
    folder = Path(__file__).with_name("scorecards")
    prior = folder / "20261213_psf_wircam_bulge" / "scores.json"
    casu = folder / "20261213_psf_wircam_nebuliser" / "casu.json"
    parent = json.loads(prior.read_text())
    if (
        sha256(w.MANIFEST) != parent["manifest_sha256"]
        or sha256(Path(w.__file__)) != parent["benchmark_sha256"]
        or json.loads(casu.read_text())["reference_sha256"] != sha256(prior)
    ):
        raise ValueError("mismatched controls")
    result = {
        "subject": identify_subject(),
        "source": sha256(Path(__file__)),
        "guard": sha256(Path(g.__file__)),
        "parent": sha256(prior),
        "casu": sha256(casu),
    }
    for stage, start in (("development", 0), ("later", w.N_TEST)):
        errors = defaultdict(list)
        terms = defaultdict(lambda: defaultdict(list))
        split = defaultdict(list)
        rows = {}
        for name, seq in zip(w.DETECTORS, sequences, strict=True):
            d = w.window(seq, start)
            diff, moments, gain, pixel = evaluate(d)
            row = w.summarize_scores(diff, moments)
            control = parent[stage]["detectors"][name]
            if (
                row["paired_cells"] != control["paired_cells"]
                or d["offset"].tolist() != control["dy_dx_pixels"]
                or row["methods"]["unsubtracted"] != control["methods"]["unsubtracted"]
            ):
                raise ValueError("invalid WIRCam comparison")
            rows[name] = {
                **row,
                "gain": gain,
                "pixels": {k: percentiles(v) for k, v in pixel.items()},
            }
            for k, v in diff.items():
                errors[k].append(v)
            for k, v in pixel.items():
                split[k].append(v)
            for k, m in moments.items():
                for kind, value in m.items():
                    terms[k][kind].append(value)
            print(stage, name, gain, row["methods"]["pooled"], flush=True)
        pooled = w.summarize_scores(
            {k: np.concatenate(v) for k, v in errors.items()},
            {
                k: {kind: np.sum(values, axis=0) for kind, values in m.items()}
                for k, m in terms.items()
            },
        )
        result[stage] = {
            "detectors": rows,
            "pooled": pooled,
            "pixels": {k: percentiles(np.concatenate(v)) for k, v in split.items()},
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    pairs = w.verified_pairs(args.root)
    out = score([measure(pairs, i) for i in range(1, 5)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
