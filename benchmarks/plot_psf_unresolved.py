"""Plot matched false alarms, forced galaxy error and real repeatability."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from benchmarks.score_psf_unresolved import point
from torchsky_harness.subject import sha256


def plot(root: Path, out: Path):
    def read(name):
        return json.loads((root / name).read_text())

    galaxy = read("galaxies.json")
    search = read("hybrid.json")
    if search["parent_sha256"] != sha256(root / "galaxies.json"):
        raise ValueError("changed calibration")
    real = read("decam/scores.json")["scores"]
    arms = ("independent", "shared", "empirical", "hybrid")
    colors = ("#68768A", "#3763AF", "#AE6717", "#00816A")
    labels = ("Independent noise", "Physical covariance", "Empirical + noise", "Hybrid")
    ink = "#132F43"
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.edgecolor": "#AEC2CB",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14, 5.65))
    fig.subplots_adjust(left=0.065, right=0.982, bottom=0.235, top=0.704, wspace=0.32)
    fig.text(0.046, 0.91, "Unresolved light in PSF fitting", fontsize=21, weight="bold")
    fig.text(
        0.046, 0.852, "Simulated structured backgrounds", fontsize=13, weight="bold"
    )
    fig.text(0.722, 0.852, "Observed DECam repeats", fontsize=13, weight="bold")
    idx = np.arange(search["per_split"])
    for i, (key, name, color) in enumerate(zip(arms, labels, colors, strict=True)):
        curve = [point(search["draws"], key, idx, idx, k)[0] for k in range(13)]
        a.step(
            np.arange(13), curve, where="post", label=name, color=color, linewidth=2.4
        )
        values = [
            100 * galaxy["scores"]["extra_structure"][s][key]["rms"]
            for s in ("compact", "resolved")
        ]
        b.bar(np.arange(2) + 0.19 * (i - 1.5), values, 0.17, color=color)
    fig.legend(
        *a.get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.04, 0.841),
        frameon=False,
        ncols=4,
        fontsize=9,
        handlelength=1.4,
        columnspacing=1.4,
    )
    a.set(
        xlim=(0, 12),
        ylim=(0, 90),
        xticks=np.arange(0, 13, 3),
        xlabel="False alarms per 128 target-free fields",
    )
    b.set(
        xticks=[0, 1],
        xticklabels=["Compact", "Resolved"],
        ylim=(0, 22),
        xlabel="Given galaxy position and shape",
    )
    for tag, label, offset, color in (
        ("independent", "Local sky", -0.17, colors[0]),
        ("population", "Bright-star variance proxy", 0.17, "#BF473B"),
    ):
        values = [
            1000 * real[k][tag]["rms_mag"] for k in ("torchsky_mesh", "psfex", "piff")
        ]
        rect = c.bar(np.arange(3) + offset, values, 0.32, label=label, color=color)
        c.bar_label(rect, fmt="%.1f", padding=2, fontsize=9)
    c.set(
        xticks=np.arange(3),
        xticklabels=["Torchsky", "PSFEx", "Piff"],
        ylim=(0, 90),
        xlabel="PSF profile with common fitter",
    )
    fig.legend(
        *c.get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.715, 0.841),
        frameon=False,
        ncols=2,
        fontsize=9,
        handlelength=1.4,
        columnspacing=1.4,
    )
    for ax, title in zip(
        (a, b, c),
        (
            "Correct detections out of 128",
            "Galaxy flux RMS (%)",
            "Repeat scatter (mmag)",
        ),
        strict=True,
    ):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DDE6EA")
        ax.tick_params(length=0, pad=5)
        ax.set_title(title, loc="left", weight="bold", fontsize=11, pad=10, color=ink)
        ax.xaxis.labelpad = 8
    fig.text(
        0.046,
        0.073,
        "Detection cuts matched retrospectively. Galaxy fits use 192 fields per shape.",
        fontsize=9.5,
    )
    fig.text(
        0.706, 0.073, "301 stars across two visits and 61 active CCDs.", fontsize=9.5
    )
    fig.savefig(out, dpi=145, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plot(args.root, args.out)
