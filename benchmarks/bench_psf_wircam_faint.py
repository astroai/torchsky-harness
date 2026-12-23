"""Transfer test on faint, slanted, off-centre extended emission on the later pass."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from torchsky_harness.subject import identify_subject, sha256

from benchmarks import bench_psf_wircam_bulge as w
from benchmarks import bench_psf_wircam_predictive as p


def signal(offset):
    """40 ADU peak, 90 by 30 pixel Gaussian scales, no additional compact sources."""
    dy, dx = offset
    axis = np.arange(w.SIDE, dtype=np.float32)
    x = ((axis - dx - 129 + 320) % 640 - 320)[None, :]
    y = ((axis - dy - 208 + 320) % 640 - 320)[:, None]
    r2 = ((0.8 * x + 0.6 * y) / 90) ** 2 + ((0.6 * x - 0.8 * y) / 30) ** 2
    return np.where(r2 <= 9, 40 * np.exp(-0.5 * r2), 0.0)


def measure(pairs, chip):
    reference = None
    offsets = []
    clean = []
    augmented = []
    split = []
    altered = []
    weight = []
    power = 0.0
    for oid, path, reduced in pairs:
        x, live = w.read_chip(path, chip)
        fft = w.spectrum(x, live)
        if reference is None:
            reference = fft
        off = w.shift(reference, fft)
        offsets.append(off)
        light = signal(off)
        clean.append(w.summarize(x, live, off))
        augmented.append(w.summarize(x + light, live, off))
        if oid in w.IDS[: w.TRAIN]:
            continue
        split.append(p.split_cells(x, live, off))
        altered.append(p.split_cells(x + light, live, off))
        _, good = w.read_chip(reduced, chip)
        common = live & good
        weight.append(w.signal_weights(light, common, off))
        power += w.moments(np.zeros_like(x), {"faint": light}, common, off)["faint"][1]
    base, inject, even_odd, shifted, offsets = map(
        np.stack, (clean, augmented, split, altered, offsets)
    )
    ref, _ = p.models(base, even_odd, offsets)
    static, _ = p.models(inject, shifted, offsets)
    keys = ("held", "pooled", "protected")
    single = {k: np.empty_like(ref[k]) for k in keys}
    for j in range(w.N_TEST):
        v, s = base.copy(), even_odd.copy()
        v[w.TRAIN + j] = inject[w.TRAIN + j]
        s[j] = shifted[j]
        trial, _ = p.models(v, s, offsets)
        for k in keys:
            single[k][j] = trial[k][j]
    if not np.isfinite(power) or power <= 0:
        raise ValueError("invalid injection support")
    return {
        "power": power,
        **{
            k: {
                label: float(
                    1 - ((probes[k] - ref[k]) * np.stack(weight)).sum() / power
                )
                for label, probes in (("static", static), ("single", single))
            }
            for k in keys
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pairs = [
        row
        for row in w.verified_pairs(args.root)
        if row[0] in (*w.IDS[: w.TRAIN], *w.IDS[-w.N_TEST :])
    ]
    rows = {}
    for i, name in enumerate(w.DETECTORS, 1):
        rows[name] = measure(pairs, i)
        print(name, rows[name], flush=True)
    norm = sum(row["power"] for row in rows.values())
    pooled = {
        k: {
            stat: sum(row["power"] * row[k][stat] for row in rows.values()) / norm
            for stat in ("static", "single")
        }
        for k in ("held", "pooled", "protected")
    }
    out = {
        "manifest": sha256(w.MANIFEST),
        "subject": identify_subject(),
        "benchmark": sha256(Path(__file__)),
        "estimator": sha256(Path(p.__file__)),
        "detectors": rows,
        "pooled": pooled,
    }
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
