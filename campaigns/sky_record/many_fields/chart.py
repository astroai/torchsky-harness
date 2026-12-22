"""The main result as one picture: the final sky against the best classical one, for every filter of every test field.

A point is one filter of one field in one class of brightness. Its height is the squared error of the final sky over that
of the best classical sky there, which is picked afterwards among all coadds and positive fits.

usage: chart.py OUT.png SCORES.json [SCORES.json ...]
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from summary import CLASSES, best, error2, ratio, read

SKY = "rule, last solve"
LOW, HIGH = 0.04, 6.0  # points outside are drawn at the border
INK, SOFT, POINT = "#1a1a1a", "#6b6b6b", "#1f6fb2"


def main() -> None:
    out, *paths = map(Path, sys.argv[1:])
    scores = read(paths)
    counts = sorted({given for _, _, given in scores})
    fields = len({field for field, _, _ in scores})
    plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.8, "text.color": INK})
    figure, axes = plt.subplots(
        1, len(counts), figsize=(7.2, 3.3), sharey=True, squeeze=False
    )
    rng = np.random.default_rng(0)
    for ax, given in zip(axes[0], counts, strict=True):
        rows = np.array(
            [
                ratio(error2(s, SKY), best(s, "coadd", "positive"))
                for key, s in scores.items()
                if key[2] == given
            ]
        )
        ax.axhline(1, color=SOFT, lw=0.8, zorder=1)
        for k, column in enumerate(rows.T):
            values = column[np.isfinite(column)]
            if len(values) < 5:
                continue
            shown = values.clip(LOW * 1.08, HIGH / 1.08)
            x = k + rng.uniform(-0.22, 0.22, len(values))
            inside = shown == values
            ax.scatter(x[inside], shown[inside], s=9, c=POINT, alpha=0.45, lw=0)
            ax.scatter(
                x[~inside], shown[~inside], s=9, facecolors="none", edgecolors=POINT
            )
            middle = np.median(values)
            ax.plot([k - 0.32, k + 0.32], [middle] * 2, color=INK, lw=2, zorder=3)
            won = f"{(values < 1).sum()} of {len(values)}"
            ax.text(k, HIGH * 1.12, won, ha="center", va="bottom", fontsize=7)
        ax.set_yscale("log")
        ax.set_ylim(LOW, HIGH)
        ax.set_yticks([0.05, 0.1, 0.2, 0.5, 1, 2, 5])
        ax.set_yticklabels(["1/20", "1/10", "1/5", "1/2", "1", "2", "5"])
        ax.minorticks_off()
        ax.set_xticks(range(len(CLASSES)))
        ax.set_xticklabels([c.replace(" to ", "–") for c in CLASSES], fontsize=7)
        ax.set_xlabel("Signal to noise over one blur")
        ax.spines[["top", "right"]].set_visible(False)
        number = {1: "One exposure"}.get(given, f"{given} exposures")
        ax.set_title(f"{number} per filter", loc="left", fontsize=9, pad=16)
    axes[0, 0].set_ylabel("Squared error over that of\nthe best classical sky")
    figure.tight_layout(w_pad=1.5)
    figure.savefig(out, dpi=200)
    print(fields, "fields,", len(scores) // len(counts), "filters of them")


if __name__ == "__main__":
    main()
