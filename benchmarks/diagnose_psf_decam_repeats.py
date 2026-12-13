"""Post-hoc diagnostics on the locked primary pairs of the DECam r comparison."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from benchmarks import bench_psf_decam_repeats as repeat
from benchmarks.plot_psf_decam_repeats import audit
from torchsky_harness.subject import sha256


def load_primary(work, directory):
    """Verify every detector hash against the original and re-match by sky."""
    report, _, _, _ = audit(directory)
    cpu = directory / "cpu"
    rules = json.loads((directory / "protocol.json").read_text())
    _, groups, profiles, reports = repeat._load(work, rules)
    archive = json.loads(gzip.decompress((cpu / "matched.json.gz").read_bytes()))
    chips = json.loads(gzip.decompress((cpu / "detectors.json.gz").read_bytes()))
    if (
        not report["coverage"]["complete"]
        or not repeat._coverage(groups, reports)["complete"]
        or {f"{v}/{c}": row for (v, c), row in reports.items()} != chips
    ):
        raise ValueError("changed detector measurements")
    pairs, indices = repeat.match(groups)
    for label in ("first", "second"):
        np.testing.assert_array_equal(pairs[label], archive[label])
    flux = {k: np.asarray(v) for k, v in archive["flux"]["gaussian"].items()}
    return groups, profiles, pairs, indices, flux


def pair_rows(groups, indices, values):
    """Join arbitrary held-only arrays in the same order as the reference fluxes."""
    return np.stack(
        [
            np.concatenate([values[k] for k in sorted(groups) if k[0] == visit])[index]
            for visit, index in zip(repeat.VISITS, indices, strict=True)
        ],
        axis=1,
    )


def delta(counts):
    if (
        counts.ndim != 2
        or counts.shape[1] != 2
        or not (np.isfinite(counts) & (counts > 0)).all()
    ):
        raise ValueError("need positive finite two-visit fluxes")
    return -2.5 * np.log10(counts[:, 1] / counts[:, 0])


def aperture(pixels, width):
    """Square integer-pixel windows centered at the original rounded detection."""
    if pixels.shape[-2:] != (21, 21) or not 1 <= width <= 21 or width % 2 != 1:
        raise ValueError("expected odd width and 21 by 21 cutouts")
    edge = (21 - width) // 2
    return pixels[..., edge : 21 - edge, edge : 21 - edge].sum(
        axis=(-2, -1), dtype=np.float64
    )


def diagnose(pixels, flux, chips):
    full = flux["stamp_sum"]
    np.testing.assert_allclose(aperture(pixels["plane"], 21), full, rtol=1e-12)
    base = delta(full)
    curves = {}
    for sky, data in pixels.items():
        curves[sky] = {
            str(width): repeat._summary(delta(aperture(data, width)), chips)
            for width in range(3, 22, 2)
        }
    # Shared cutoff defined by the largest stamp-sum discrepancy. Never
    # discard any pair from the benchmark or choose different rows by method.
    largest = int(np.argmax(abs(base - np.median(base))))
    other = np.arange(len(base)) != largest
    core_change = delta(aperture(pixels["plane"], 5)) - base
    diagnostics = {}
    for name, amplitude in flux.items():
        difference = delta(amplitude)
        residual = difference - np.median(difference)
        power = residual @ residual
        item = dict(
            largest_aperture_pair_residual_mag=float(residual[largest]),
            largest_aperture_pair_share_of_squared_residual=(
                float(residual[largest] ** 2 / power) if power else None
            ),
            omit_largest_aperture_pair=repeat._summary(difference[other], chips[other]),
        )
        if name != "stamp_sum":
            drift = difference - base
            item["relative_to_stamp"] = repeat._summary(drift, chips)
            item["correlation_with_core_fraction_change"] = (
                float(np.corrcoef(drift, core_change)[0, 1])
                if drift.std() and core_change.std()
                else None
            )
        diagnostics[name] = item
    return dict(
        scope="Exploratory only. Identical primary stars. No model was tuned. Offsets refitted for each diagnostic.",
        aperture_width_pixels=curves,
        methods=diagnostics,
        largest_aperture_pair_index=largest,
        pair_count=len(base),
    )


def run(work, directory):
    groups, _, pairs, indices, flux = load_primary(work, directory)
    chips = np.column_stack([pairs[k][:, 0] for k in ("first", "second")])
    pixels = {
        field: pair_rows(
            groups, indices, {k: v[field][v["held"]] for k, v in groups.items()}
        )
        for field in ("plane", "mesh")
    }
    result = diagnose(pixels, flux, chips)
    result["primary_sha256"] = sha256(directory / "cpu/scores.json")
    result["script_sha256"] = sha256(Path(__file__))
    index = result["largest_aperture_pair_index"]
    result["largest_aperture_pair_ids"] = [
        pairs[key][index].tolist() for key in ("first", "second")
    ]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--scorecard", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    data = run(args.work, args.scorecard)
    with args.out.open("x") as stream:
        json.dump(data, stream, allow_nan=False, indent=2)
        stream.write("\n")
