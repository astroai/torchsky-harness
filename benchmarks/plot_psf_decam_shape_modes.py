"""Recalculate the paired DECam shape-fit scores and plot the primary sample."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from benchmarks.bench_psf_decam_repeats import ALL, score_pairs, sha256
from benchmarks.plot_psf_decam_repeats import STYLE, audit, draw

STEPS = {
    "fixed": "Fixed PSF",
    "shift": "Shift",
    "shift_width": "Shift and\nwidth",
    "shift_shape": "Shift and\nfull shape",
}
ARMS = ("torchsky_mesh", "psfex", "piff")


def _check_summary(actual, expected):
    if isinstance(actual, dict):
        if actual.keys() != expected.keys():
            raise ValueError("inconsistent score fields")
        for key, value in actual.items():
            _check_summary(value, expected[key])
    else:
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)


def check(directory):
    folder = directory / "shape"
    result = json.loads((folder / "scores.json").read_text())
    growth = json.loads((directory / "growth.json").read_text())
    if growth["primary_sha256"] != result["primary"]["original_sha256"]:
        raise ValueError("growth curves belong to a different sample")
    for key, filename in (
        ("primary", "matched.json.gz"),
        ("supplement", "supplement.json.gz"),
    ):
        if key == "supplement" and key not in result:
            continue
        report, layout, chips, _ = audit(directory, supplement=key == "supplement")
        original = directory / "cpu"
        if key == "supplement":
            original /= "supplement"
        path = folder / filename
        table = result[key]
        if table["matched_sha256"] != sha256(path) or table[
            "original_sha256"
        ] != sha256(original / "scores.json"):
            raise ValueError("changed pair table or primary score")
        raw = json.loads(gzip.decompress(path.read_bytes()))
        baseline = json.loads(
            gzip.decompress((original / "matched.json.gz").read_bytes())
        )
        pairs = {k: np.asarray(raw[k]) for k in ("first", "second")}
        if len(chips) != table["pairs"] or raw["visits"] != baseline["visits"]:
            raise ValueError("wrong pair count or visits")
        for label in pairs:
            np.testing.assert_array_equal(pairs[label], baseline[label])
        for method in ALL:
            np.testing.assert_allclose(
                raw["flux"]["fixed"][method],
                baseline["flux"]["gaussian"][method],
                rtol=1e-9,
                atol=1e-9,
            )
        for step in STEPS:
            flux = {name: np.asarray(v) for name, v in raw["flux"][step].items()}
            measured = score_pairs(pairs, flux)
            for section in ("methods", "minus_psfex"):
                _check_summary(measured[section], table["scores"][step][section])
        residuals = {}
        for method, values in raw["flux"]["shift_shape"].items():
            diff = -2500 * np.diff(np.log10(values), axis=1).ravel()
            residuals[method] = diff - np.median(diff)
        draw(
            {**report, "scores": table["scores"]},
            layout,
            chips,
            residuals,
            folder / f"{key}.png",
        )
    return result["primary"], growth


def plot(directory):
    import matplotlib.pyplot as plt

    result, growth = check(directory)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.35))
    fig.subplots_adjust(left=0.08, right=0.965, bottom=0.24, top=0.70, wspace=0.21)
    ink = "#152d42"
    grey = "#526a7c"
    fig.text(
        0.058,
        0.91,
        "How much does local PSF flexibility help?",
        fontsize=19,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.06,
        0.84,
        f"DECaPS-East   /   r band   /   {result['pairs']} repeated stars   /   March 2021 and March 2023",
        color=grey,
        fontsize=11,
    )
    for ax, title in zip(
        axes, ("Common flux fit", "Square aperture sums"), strict=True
    ):
        ax.set_title(
            title, loc="left", fontsize=12.5, color=ink, fontweight="bold", pad=12
        )
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e9ed")
        ax.tick_params(length=0, labelsize=9, colors=grey, pad=6)
    ax, curve = axes
    ax.set_ylabel("Repeat RMS (mmag)  ·  lower is better", color=grey, fontsize=10)
    reference = 1000 * result["scores"]["fixed"]["methods"]["stamp_sum"]["rms_mag"]
    ax.axhline(reference, ls=":", color=grey, linewidth=1.6)
    ax.text(
        0.02,
        reference - 0.29,
        f"21 × 21 sum with local plane   {reference:.2f}",
        color=grey,
        va="top",
        fontsize=9,
    )
    for arm in ARMS:
        label, color = STYLE[arm]
        values = [1000 * result["scores"][k]["methods"][arm]["rms_mag"] for k in STEPS]
        ax.plot(
            range(len(values)), values, marker="o", color=color, label=label, lw=2, ms=5
        )
    ax.set_xticks(range(len(STEPS)), STEPS.values())
    ax.set_ylim(reference - 1.7, None)
    for sky, color, label in (
        ("plane", "#69468a", "Local plane"),
        ("mesh", "#b5680b", "Extractor mesh"),
    ):
        entries = growth["aperture_width_pixels"][sky]
        widths = sorted(map(int, entries))
        curve.plot(
            widths,
            [1000 * entries[str(w)]["rms_mag"] for w in widths],
            marker="o",
            lw=1.8,
            ms=4,
            color=color,
            label=label,
        )
    curve.set_xticks(widths)
    curve.set_xlabel("Window width (pixels)", color=grey, fontsize=10)
    curve.set_ylabel("Repeat RMS (mmag)", color=grey, fontsize=10)
    for ax, ncol in zip(axes, (3, 2), strict=True):
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.19),
            ncol=ncol,
            frameon=False,
            fontsize=9,
            handlelength=1.6,
        )
    fig.text(
        0.058,
        0.026,
        "Exploratory replay on the same stars. Each series has its own median offset removed. No stars clipped.",
        color=grey,
        fontsize=9,
    )
    fig.savefig(directory / "shape-fit.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scorecard", type=Path)
    plot(parser.parse_args().scorecard)
