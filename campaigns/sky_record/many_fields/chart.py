"""The main result as one picture: the final sky against the best classical one, for every filter of every test field.

A point is one filter of one field in one class of brightness. Its height is the squared error of the final sky over that
of the best classical sky there, which is picked afterwards among all coadds and positive fits. Circles are filters of
JWST, triangles filters of Hubble. The classes go by the light there is, or with --shown by what the exposures given show
(see score.py).

usage: chart.py [--shown] OUT.png SCORES.json [SCORES.json ...]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from filters import is_hubble
from summary import CLASSES, SHOWN, best, error2, ratio, read

SKY = "rule, last solve"
LOW, HIGH = 0.04, 6.0  # points outside are drawn at the border
INK, SOFT = "#1a1a1a", "#6b6b6b"
TELESCOPES = {False: ("JWST", "o", "#1f6fb2"), True: ("Hubble", "^", "#c2571a")}


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("out", type=Path)
    p.add_argument("scores", type=Path, nargs="+")
    p.add_argument("--shown", action="store_true")
    a = p.parse_args()
    scores = read(a.scores, SHOWN if a.shown else "")
    told = "in the exposures given" if a.shown else "in all exposures together"
    counts = sorted({given for _, _, given in scores})
    fields = len({field for field, _, _ in scores})
    plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.8, "text.color": INK})
    figure, axes = plt.subplots(
        1, len(counts), figsize=(7.2, 3.3), sharey=True, squeeze=False
    )
    rng = np.random.default_rng(0)
    for ax, given in zip(axes[0], counts, strict=True):
        mine = {key: s for key, s in scores.items() if key[2] == given}
        hubble = np.array([is_hubble(band) for _, band, _ in mine])
        rows = np.array(
            [ratio(error2(s, SKY), best(s, "coadd", "positive")) for s in mine.values()]
        )
        ax.axhline(1, color=SOFT, lw=0.8, zorder=1)
        for k, column in enumerate(rows.T):
            there = np.isfinite(column)
            values = column[there]
            if len(values) < 5:
                continue
            shown = values.clip(LOW * 1.08, HIGH / 1.08)
            x = k + rng.uniform(-0.22, 0.22, len(values))
            for which, (_, marker, colour) in TELESCOPES.items():
                for inside in (True, False):
                    these = (hubble[there] == which) & ((shown == values) == inside)
                    face = colour if inside else "none"
                    ax.scatter(
                        x[these],
                        shown[these],
                        s=10,
                        marker=marker,
                        facecolors=face,
                        edgecolors="none" if inside else colour,
                        alpha=0.5 if inside else 1,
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
        ax.set_xlim(-0.6, len(CLASSES) - 0.4)
        ax.spines[["top", "right"]].set_visible(False)
        number = {1: "One exposure"}.get(given, f"{given} exposures")
        ax.set_title(f"{number} per filter", loc="left", fontsize=9, pad=16)
    axes[0, 0].set_ylabel("Squared error over that of\nthe best classical sky")
    axes[0, 0].text(-0.75, HIGH * 1.12, "Lower in", ha="right", va="bottom", fontsize=7)
    if len({is_hubble(band) for _, band, _ in scores}) == 2:
        marks = [
            axes[0, 0].scatter([], [], s=14, marker=m, color=c, label=name)
            for name, m, c in TELESCOPES.values()
        ]
        axes[0, 0].legend(
            handles=marks,
            loc="lower left",
            frameon=False,
            fontsize=7,
            handletextpad=0.2,
        )
    figure.supxlabel(f"Signal to noise over one blur, {told}", fontsize=9)
    figure.tight_layout(w_pad=1.5)
    figure.savefig(a.out, dpi=200)
    print(fields, "fields,", len(scores) // len(counts), "filters of them")


if __name__ == "__main__":
    main()
