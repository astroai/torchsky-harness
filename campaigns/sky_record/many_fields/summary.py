"""The scores of all test fields in a few short tables.

The unit of comparison is one filter of one field, because pixels of one field share their mistakes. In every class of
brightness, the squared error of a sky is divided by that of the best classical sky there: the best of all coadds and
positive fits, picked afterwards for that filter, field and class. A ratio below one means that the rule wins.

usage: summary.py SCORES.json [SCORES.json ...]
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from filters import is_hubble

CLASSES = "below 1", "1 to 3", "3 to 10", "10 to 50", "50 to 200", "above 200"
LEAST = 200  # pixels of a class that a filter of a field needs to count
OURS = "rule, one filter", "rule, one telescope", "rule", "rule, last solve"
LAWS = "power law", "best constant"
Sums = dict[str, np.ndarray]  # by sky: (pixels, squared error, stated, squared light)


def read(paths: list[Path]) -> dict[tuple[str, str, int], Sums]:
    """By field, filter and number of exposures given: the sums over all squares."""
    out: dict = defaultdict(lambda: defaultdict(lambda: np.zeros((4, 6))))
    for path in paths:
        for r in json.loads(path.read_text()):
            rows = r["pixels"], r["error2"], r["stated"], r["light2"]
            out[r["field"], r["band"], r["given"]][r["sky"]] += np.array(rows)
    return out


def error2(sums: Sums, sky: str) -> np.ndarray:
    pixels, error = sums[sky][:2]
    return np.where(pixels >= LEAST, error / np.maximum(pixels, 1), np.nan)


def ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a / b``, or nothing where ``b``, a squared error freed of its noise, came out at zero or below."""
    return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def best(sums: Sums, *kinds: str) -> np.ndarray:
    """The least squared error in every class, over all skies of these kinds."""
    names = [k for k in sums if k.split()[0] in kinds and "not given" not in k]
    return np.min([error2(sums, k) for k in names], axis=0)


def relative(sums: Sums, sky: str) -> np.ndarray:
    """Root of the squared error over the root of the squared light, for a filter without an exposure."""
    if (
        sky == "best constant"
    ):  # the error is a square in the constant: three values give its least
        zero, one, two = (sums[f"constant {c}, filter not given"][1] for c in (0, 1, 2))
        bend = (two - 2 * one + zero) / 2
        slope = one - zero - bend
        error = zero - slope**2 / (4 * np.where(bend > 0, bend, np.inf))
    else:
        error = sums[f"{sky}, filter not given"][1]
    pixels, light = sums["rule, filter not given"][[0, 3]]
    good = (pixels >= LEAST) & (light > 0)
    return np.sqrt(np.where(good, error / np.where(good, light, 1), np.nan).clip(min=0))


def middle(rows: list[np.ndarray]) -> list[str]:
    """The median over the filters of all fields, and the range that holds the middle two thirds of them."""
    out = []
    for column in np.array(rows).T:
        values = column[np.isfinite(column)]
        if len(values) < 5:
            out.append("")
            continue
        low, mid, high = np.quantile(values, [1 / 6, 1 / 2, 5 / 6])
        out.append(f"{mid:.2f} ({low:.2f} to {high:.2f})")
    return out


def table(title: str, first: list[str], rows: list[list[str]]) -> None:
    head = [*first, *CLASSES]
    print(f"\n{title}\n")
    print("| " + " | ".join(head) + " |")
    print("| " + " | ".join(["---"] * len(head)) + " |")
    for row in rows:
        print("| " + " | ".join(row) + " |")


def main() -> None:
    scores = read([Path(p) for p in sys.argv[1:]])
    counts = sorted({given for _, _, given in scores})
    fields = {field for field, _, _ in scores}
    print(f"{len(fields)} fields, {len({key[:2] for key in scores})} filters of them")

    def every(given: int) -> list[Sums]:
        return [s for key, s in scores.items() if key[2] == given]

    ratios = {
        (n, k): [
            ratio(error2(s, k), best(s, "coadd", "positive"))
            for s in every(n)
            if k in s
        ]
        for n in counts
        for k in OURS
        if any(k in s for s in every(n))
    }
    table(
        "Squared error over that of the best classical sky",
        ["Exposures", "Sky"],
        [[str(n), k, *middle(rows)] for (n, k), rows in ratios.items()],
    )
    wins = []
    for (n, k), rows in ratios.items():
        rows = np.array(rows)
        won, all_ = (rows < 1).sum(0), np.isfinite(rows).sum(0)
        wins.append([str(n), k, *(f"{a} of {b}" for a, b in zip(won, all_))])
    table("Filters where the rule has the smaller error", ["Exposures", "Sky"], wins)
    company = []
    for n in counts:
        for name, which in (("JWST", False), ("Hubble", True)):
            rows = [
                ratio(error2(s, "rule"), error2(s, "rule, one telescope"))
                for (_, band, given), s in scores.items()
                if given == n
                and is_hubble(band) == which
                and "rule, one telescope" in s
            ]
            if rows:
                company.append([str(n), name, *middle(rows)])
    if company:
        table(
            "Squared error of the rule with both telescopes over that with one",
            ["Exposures", "Telescope"],
            company,
        )
    stated = []
    for n in counts:
        for k in ("rule", "rule, last solve"):
            rows = [
                np.where(s[k][0] >= LEAST, ratio(s[k][2], s[k][1]), np.nan)
                for s in every(n)
            ]
            stated.append([str(n), k, *middle(rows)])
    table("Stated over real squared error", ["Exposures", "Sky"], stated)
    absent = []
    for n in counts:
        for k in ("rule", *LAWS):
            name = "constant 0" if k == "best constant" else k
            rows = [
                relative(s, k) for s in every(n) if f"{name}, filter not given" in s
            ]
            if rows:
                absent.append([str(n), k, *middle(rows)])
    table(
        "A filter with no exposure, from the others: error over light",
        ["Exposures of the others", "Sky"],
        absent,
    )


if __name__ == "__main__":
    main()
