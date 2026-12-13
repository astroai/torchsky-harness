"""Paired repeatability intervals and the independent blend challenge."""

import argparse
import json
from pathlib import Path

import numpy as np


def plot(root):
    import matplotlib.pyplot as plt

    audit = json.loads((root / "audit.json").read_text())["difference_mmag"]
    probe = json.loads((root / "projection/scores.json").read_text())
    ink, muted, grid = "#142E44", "#435E71", "#DDE6EA"
    teal, rust = "#007975", "#B34E23"
    plt.rcParams.update(
        {
            "font.size": 10,
            "font.family": "DejaVu Sans",
            "text.color": ink,
            "axes.labelcolor": muted,
            "xtick.color": muted,
            "ytick.color": ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    )
    fig = plt.figure(figsize=(12.5, 7.9), facecolor="white")

    def text(x, y, s, **kw):
        fig.text(x, y, s, **kw)

    text(
        0.035,
        0.94,
        "Better repeatability can hide blended light",
        size=21,
        weight="bold",
    )
    text(
        0.035,
        0.895,
        "DECaPS-East   /   301 bright star pairs across 61 CCDs   •   Two r visits   •   Lower is better",
        color=muted,
        size=12,
    )
    text(0.035, 0.818, "01   Real data", weight="bold", size=13, color=teal)
    text(
        0.205,
        0.818,
        "Torchsky with the leakage constraint minus each reference, in millimagnitudes",
        size=11,
    )
    names = ["Original Torchsky", "PSFEx", "Piff", "Piff, same filter", "Stamp sum"]
    groups = [
        "torchsky_mesh/single",
        "psfex/single",
        "piff/single",
        "piff/guarded",
        "unit_huber/aperture",
    ]
    for j, (key, title, limits) in enumerate(
        [
            ("median_abs", "Median absolute difference", (-5.65, 1.45)),
            ("rms", "RMS difference", (-3.05, 1.65)),
        ]
    ):
        ax = fig.add_axes([0.195 + 0.413 * j, 0.522, 0.342, 0.22])
        ax.set_title(title, loc="left", weight="bold", size=11, pad=7, color=ink)
        ax.set_yticks(range(5), names if not j else [""] * 5)
        ax.set_xlim(*limits)
        ax.set_ylim(4.6, -0.6)
        ax.grid(axis="x", color=grid, lw=0.8)
        ax.axvline(0, lw=1.1, color=ink)
        for n, k in enumerate(groups):
            v, lo, hi = audit[k][key]
            ax.plot([lo, hi], [n, n], color=teal, lw=2.6, solid_capstyle="round")
            ax.scatter([v], [n], s=51, c=teal, edgecolors="white", zorder=4)
            ax.text(
                1.014,
                n,
                f"{v:+.2f}",
                transform=ax.get_yaxis_transform(),
                va="center",
                size=9,
            )
        ax.tick_params(length=0, pad=7)
    text(
        0.195,
        0.446,
        "Bars show 95% paired CCD bootstrap intervals. They exclude uncertainty across nights, fields and model choices.",
        color=muted,
        size=9.6,
    )
    text(0.035, 0.375, "02   Known flux", weight="bold", size=13, color=rust)
    text(
        0.205,
        0.375,
        "A second source carrying 20% of the primary flux lies 4–8 pixels away in each simulated blend.",
        size=11,
    )
    keys = ["single", "guarded", "projected", "pair"]
    labels = [
        "One-star fit",
        "Leakage constraint",
        "Projected correction",
        "Two-star fit",
    ]
    for j, (sample, title) in enumerate(
        [("clean", "Isolated primary"), ("blended", "Blended primary")]
    ):
        ax = fig.add_axes([0.195 + 0.413 * j, 0.112, 0.342, 0.2])
        values = np.array(
            [probe["synthetic"]["unit_huber"][sample][k]["rms"] * 100 for k in keys]
        )
        ax.barh(np.arange(4), values, color=[muted, rust, teal, ink], height=0.54)
        ax.set_title(
            title + "   /   flux RMS (%)",
            loc="left",
            size=11,
            weight="bold",
            pad=7,
            color=ink,
        )
        ax.set_yticks(range(4), labels if not j else [""] * 4)
        ax.set_xlim(0, values.max() * 1.21)
        ax.set_ylim(3.6, -0.6)
        ax.tick_params(length=0, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=grid, lw=0.8)
        for n, v in enumerate(values):
            ax.text(v + 0.02 * values.max(), n, f"{v:.2f}", va="center", size=9)
    text(
        0.035,
        0.028,
        "512 simulated primaries per panel. Same noise in the primary. Separate horizontal scales. The two-star search uses a fixed gain threshold.",
        size=9.7,
        color=muted,
    )
    fig.savefig(root / "comparison.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    plot(**vars(parser.parse_args()))
