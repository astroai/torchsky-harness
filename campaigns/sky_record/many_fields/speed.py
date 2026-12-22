"""How fast every step from exposures to the final sky is on one processor core, in cells of one filter per second.

Three filters of a field are solved together: the sharpest, the middle one and the widest. Two exposures of each are given.

usage: speed.py FIELD.pt RULE.pt SCRATCH_DIR [--size 20]
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import torch
from learned import complete, load, wrong
from score import SHARP, alone, covering, open_field, rule_for, square
from torchsky.experimental.record import Around, gather, infer


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("field", "rule", "scratch"):
        p.add_argument(name, type=Path)
    p.add_argument("--size", type=float, default=20.0, help="side of a square, arcsec")
    a = p.parse_args()
    torch.set_num_threads(1)
    about, field = open_field(a.field, a.scratch, "cpu")
    names = sorted(field, key=lambda b: field[b].fwhm)
    names = [names[0], names[len(names) // 2], names[-1]]
    field = {b: field[b] for b in names}
    cell = min(f.fwhm for f in field.values()) / SHARP
    target = square(about, cell, a.size, (0.0, 0.0))
    exposures = [
        field[b].exposures[k] for b in names for k in covering(field[b], target)[:2]
    ]
    rule = rule_for(load(a.rule), field)
    cells = target.shape[0] * target.shape[1]
    out: dict[str, float | list[str]] = {"filters": names}

    def timed(name: str, work: float, step: Callable):
        start = time.perf_counter()
        made = step()
        out[name] = round(work / (time.perf_counter() - start) / 1e6, 3)
        return made

    record = gather(exposures, target)
    one = alone(record, names[1])
    timed("rule, one filter alone", cells, lambda: rule.look(one))
    seen = timed("rule, three filters", 3 * cells, lambda: rule.look(record))
    first = timed("one sharp image", 3 * cells, lambda: complete(seen, record))
    prior = replace(first, variance=wrong(first))
    record = gather(exposures, target, sky=prior)
    last = Around(prior, start=prior, iterations=20)
    timed("last solve, one of two passes", 3 * cells, lambda: infer(record, last))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
