"""The scores of all test fields in a few short tables.

The unit of comparison is one filter of one field, because pixels of one field share their mistakes. In every class of
brightness, the squared error of a sky is divided by that of the best classical sky there: the best of all coadds and
positive fits, picked afterwards for that filter, field and class. A ratio below one means that the rule wins.

Classes go by the light there is, unless a title says that they go by what the exposures given show (see score.py).

usage: summary.py SCORES.json [SCORES.json ...] [--keep OUT.json]
where OUT.json gets the numbers behind the tables, one row for every filter, field, number of exposures and way to sort.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from filters import is_hubble

CLASSES = "below 1", "1 to 3", "3 to 10", "10 to 50", "50 to 200", "above 200"
LEAST = 200  # pixels of a class that a filter of a field needs to count
OURS = "rule, one filter", "rule, one telescope", "rule", "rule, last solve"
LAWS = "power law", "best constant"
SHOWN = ", by what is shown"  # as in score.py, which needs torchsky
ROWS = "pixels", "error2", "stated", "light2", "light", "kept"
Sums = dict[str, np.ndarray]  # by sky: one row each


def read(paths: list[Path], way: str = "") -> dict[tuple[str, str, int], Sums]:
    """By field, filter and number of exposures given: the sums over all squares, in classes of one way to sort pixels."""
    out: dict = defaultdict(lambda: defaultdict(lambda: np.zeros((6, 6))))
    for path in paths:
        for r in json.loads(path.read_text()):
            rows = np.array([r[k + way] for k in ROWS])
            out[r["field"], r["band"], r["given"]][r["sky"]] += rows
    return out


def error2(sums: Sums, sky: str) -> np.ndarray:
    pixels, error = sums[sky][:2]
    return np.where(pixels >= LEAST, error / np.maximum(pixels, 1), np.nan)


def ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a / b``, or nothing where ``b``, a squared error freed of its noise, came out at zero or below."""
    return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def those(sums: Sums, *kinds: str) -> list[str]:
    """The skies of these kinds."""
    return [k for k in sums if k.split()[0] in kinds and "not given" not in k]


def best(sums: Sums, *kinds: str) -> np.ndarray:
    """The least squared error in every class, over all skies of these kinds."""
    return np.min([error2(sums, k) for k in those(sums, *kinds)], axis=0)


def kept(sums: Sums, *skies: str) -> np.ndarray:
    """The share of the light that a sky keeps: of several, the one with the least squared error in the class."""
    pixels, light = sums[skies[0]][[0, 4]]
    which = np.argmin([sums[k][1] for k in skies], axis=0)
    has = np.array([sums[k][5] for k in skies])[which, np.arange(len(CLASSES))]
    return np.where(pixels >= LEAST, ratio(has, light), np.nan)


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


def again(rows: list[np.ndarray], fields: list[str], draws: int = 2000) -> list[str]:
    """How far the median could be off, if other fields of the same kind had been picked: 68% interval, from drawing
    whole fields again and again."""
    rows, names = np.array(rows), sorted(set(fields))
    of = [np.flatnonzero(np.array(fields) == name) for name in names]
    pick = np.random.default_rng(0)
    medians = []
    for _ in range(draws):
        drawn = pick.integers(len(of), size=len(of))
        some = rows[np.concatenate([of[i] for i in drawn])]
        medians.append(
            [
                np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else np.nan
                for c in some.T
            ]
        )
    out = []
    for column, values in zip(rows.T, np.array(medians).T, strict=True):
        if np.isfinite(column).sum() < 5:
            out.append("")
            continue
        low, high = np.nanquantile(values, [0.16, 0.84])
        out.append(f"{low:.2f} to {high:.2f}")
    return out


def won(rows: list[np.ndarray]) -> list[str]:
    """In how many filters the ratio is below one, of those that have it."""
    rows = np.array(rows)
    return [
        f"{a} of {b}"
        for a, b in zip((rows < 1).sum(0), np.isfinite(rows).sum(0), strict=True)
    ]


def table(title: str, first: list[str], rows: list[list[str]]) -> None:
    head = [*first, *CLASSES]
    print(f"\n{title}\n")
    print("| " + " | ".join(head) + " |")
    print("| " + " | ".join(["---"] * len(head)) + " |")
    for row in rows:
        print("| " + " | ".join(row) + " |")


def against(scores: dict[tuple[str, str, int], Sums], way: str) -> None:
    """Every sky of ours against the best classical one."""
    ratios: dict[tuple[str, str], list[np.ndarray]] = {}
    fields: dict[tuple[str, str], list[str]] = {}
    for (field, _, given), s in sorted(scores.items(), key=lambda i: i[0][2]):
        for k in OURS:
            if k in s:
                row = ratio(error2(s, k), best(s, "coadd", "positive"))
                ratios.setdefault((str(given), k), []).append(row)
                fields.setdefault((str(given), k), []).append(field)
    first = ["Exposures", "Sky"]
    rows = [[*key, *middle(r)] for key, r in ratios.items()]
    table(f"Squared error over that of the best classical sky{way}", first, rows)
    rows = [[*key, *again(r, fields[key])] for key, r in ratios.items()]
    table(f"The same medians, if other fields had been picked{way}", first, rows)
    rows = [[*key, *won(r)] for key, r in ratios.items()]
    table(f"Filters where the rule has the smaller error{way}", first, rows)


def behind(paths: list[Path]) -> list[dict]:
    """The squared errors that the tables are made of, with three digits; nothing where a class has too few pixels."""

    def short(values: np.ndarray) -> list[float | None]:
        return [float(f"{v:.3g}") if np.isfinite(v) else None for v in values]

    out = []
    for way, name in (("", "light there is"), (SHOWN, "light shown")):
        for (field, band, given), s in sorted(read(paths, way).items()):
            row = {"field": field, "filter": band, "exposures": given, "classes": name}
            row["pixels"] = s["rule"][0].astype(int).tolist()
            for sky in OURS:
                if sky in s:
                    row[sky] = short(error2(s, sky))
            for kind, what in (("coadd", "best coadd"), ("positive", "best positive")):
                row[what] = short(best(s, kind))
            last = s[OURS[-1]]
            enough = last[0] >= LEAST
            row["stated of the last solve"] = short(
                np.where(enough, last[2] / np.maximum(last[0], 1), np.nan)
            )
            out.append(row)
    return out


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("scores", type=Path, nargs="+")
    p.add_argument("--keep", type=Path)
    a = p.parse_args()
    paths = a.scores
    if a.keep:
        rows = ",\n ".join(json.dumps(row) for row in behind(paths))
        a.keep.write_text(f"[{rows}]\n")
    scores = read(paths)
    counts = sorted({given for _, _, given in scores})
    fields = {field for field, _, _ in scores}
    print(f"{len(fields)} fields, {len({key[:2] for key in scores})} filters of them")

    def every(given: int) -> list[Sums]:
        return [s for key, s in scores.items() if key[2] == given]

    against(scores, "")
    against(read(paths, SHOWN), SHOWN)
    apart, company = [], []
    for n in counts:
        for name, which in (("JWST", False), ("Hubble", True)):
            rows = [
                ratio(error2(s, "rule, last solve"), best(s, "coadd", "positive"))
                for (_, band, given), s in scores.items()
                if given == n and is_hubble(band) == which
            ]
            if rows:
                apart.append([str(n), name, "ratio", *middle(rows)])
                apart.append([str(n), name, "smaller in", *won(rows)])
            for alone in OURS[:2]:
                rows = [
                    ratio(error2(s, "rule"), error2(s, alone))
                    for (_, band, given), s in scores.items()
                    if given == n and is_hubble(band) == which and alone in s
                ]
                if rows:
                    company.append([str(n), name, alone, *middle(rows)])
    table(
        "The rule and the last solve, by telescope",
        ["Exposures", "Telescope", "Error against the best classical sky"],
        apart,
    )
    table(
        "Squared error of the rule with all filters over that with fewer",
        ["Exposures", "Telescope", "Fewer"],
        company,
    )
    shares = []
    for n in counts:
        rows = [kept(s, *those(s, "coadd", "positive")) for s in every(n)]
        shares.append([str(n), "best classical sky", *middle(rows)])
        for k in ("rule", "rule, last solve"):
            shares.append([str(n), k, *middle([kept(s, k) for s in every(n)])])
    table("Share of the light that the sky keeps", ["Exposures", "Sky"], shares)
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
