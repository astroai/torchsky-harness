"""How sure the final sky is: a small network that states its variance after the last solve.

It learns as the rule's own errors do: the product of what the final sky leaves in two halves of the exposures that it
was not given has the squared error of the sky as its expectation, and ``log V + e1 e2 / V`` is least at the expected
product. The places come from the training fields.

usage: sure.py collect FIELDS_DIR RULE.pt ROWS.pt SCRATCH_DIR [--draws 400] [--seed 0] [--device cuda]
       sure.py learn OUT.pt ROWS.pt [ROWS.pt ...]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from filters import FILTERS
from learned import NUMBERS, Sure, evidence, finish, load
from one_rule import ABOUT
from score import SHARP, Check, choose, empty, only, open_field, rule_for, square

SIZE = 12.0  # arcsec, side of a square
MOST = 1000  # pixels of a class that a filter of a draw gives
STEPS, PER_CLASS = 4000, 4000


def collect(a: argparse.Namespace) -> None:
    rng = np.random.default_rng(a.seed)
    net, rows, start = load(a.rule, a.device), [], time.time()
    learn = [
        q.stem
        for q in sorted(a.fields.glob("*.json"))
        if not json.loads(q.read_text())["test"]
    ]
    for draw in range(a.draws):
        if draw % 4 == 0:  # opening a field takes longer than a square
            name = learn[rng.integers(len(learn))]
            about, field = open_field(a.fields / f"{name}.pt", a.scratch, a.device)
        names = choose(field, 5, 4)
        if not names:
            continue
        count = int(rng.integers(1, len(names) + 1))
        names = sorted(
            rng.choice(names, count, replace=False), key=lambda b: FILTERS[b][0]
        )
        cell = min(field[b].fwhm for b in names) / SHARP
        middle = rng.uniform(-(72 - SIZE) / 2, (72 - SIZE) / 2, 2)
        target = square(about, cell, SIZE, tuple(middle))
        made, checks = {}, {}
        for b in names:
            order = rng.permutation(len(field[b].exposures)).tolist()
            given = int(rng.integers(1, len(order) - 1))
            made[b] = order[:given]
            checks[b] = Check(
                field[b], order[given:], target, field[b].one / given**0.5
            )
        part = {b: field[b] for b in names}
        exposures = [part[b].exposures[k] for b, ks in made.items() for k in ks]
        blurs = [empty(e) for b in names for e in part[b].exposures]
        _, final, record, seen = finish(exposures, blurs, target, rule_for(net, part))
        for b in names:
            c = checks[b]
            found = c.compare(only(final, b))
            row, column = found["bin"] // c.count, found["bin"] % c.count
            step = target.header["CDELT2"] * 3600
            y, x = (
                ((m + 0.5) * c.pixel / step).long().clamp(max=target.shape[0] - 1)
                for m in (row, column)
            )
            scale = c.unit / float(
                seen.unit[final.bands.index(b)]
            )  # to the unit of the record
            for k in range(6):
                some = torch.nonzero(found["class"] == k)[:, 0]
                some = some[torch.randperm(len(some), device=some.device)[:MOST]]
                if not len(some):
                    continue
                cells = y[some] * target.shape[1] + x[some]
                told, least = evidence(seen, final, record, final.bands.index(b), cells)
                rows.append(
                    {
                        "told": told.half().cpu(),
                        "least": least.cpu(),
                        "error2": (found["error2"][some] * scale**2).float().cpu(),
                        "information": (found["information"][:, some] / scale**2)
                        .float()
                        .cpu(),
                        "class": k,
                    }
                )
        if draw % 20 == 19 or draw == a.draws - 1:
            torch.save(rows, a.out)
            print(
                draw + 1,
                "draws",
                sum(len(r["least"]) for r in rows),
                "pixels",
                round(time.time() - start),
                "s",
                flush=True,
            )


def learn(a: argparse.Namespace) -> None:
    torch.manual_seed(0)
    rows = [r for p in a.rows for r in torch.load(p, weights_only=True)]
    told, least, error2 = (
        torch.cat([r[k] for r in rows]) for k in ("told", "least", "error2")
    )
    w1, w2 = torch.cat([r["information"] for r in rows], 1)
    kind = torch.cat([torch.full((len(r["least"]),), r["class"]) for r in rows])
    classes = [i for k in range(6) if len(i := torch.nonzero(kind == k)[:, 0]) > 500]
    net = Sure(told.shape[1] - NUMBERS - ABOUT)
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-4)
    mean = {k: v.clone() for k, v in net.state_dict().items()}
    for step in range(STEPS):
        some = torch.cat([i[torch.randint(len(i), (PER_CLASS,))] for i in classes])
        v = net(told[some].float(), least[some])
        t1, t2 = w1[some] * v.detach(), w2[some] * v.detach()
        trust = (t1 * t2 / ((0.5 + t1) * (0.5 + t2) + t1 * t2)).sqrt()
        loss = (trust * (torch.log(v) + error2[some] / v)).sum() / trust.sum()
        for g in opt.param_groups:
            g["lr"] = (
                3e-3
                * min(1, step / 50)
                * (0.02 + 0.49 * (1 + math.cos(math.pi * step / STEPS)))
            )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for k, v in net.state_dict().items():
                mean[k].lerp_(v, max(0.01, 1 / (step + 1)))
    net.load_state_dict(mean)
    torch.save({"hidden": told.shape[1] - NUMBERS - ABOUT, "net": mean}, a.out)
    with torch.no_grad():
        stated = torch.cat(
            [
                net(t.float(), v)
                for t, v in zip(told.split(1 << 18), least.split(1 << 18), strict=True)
            ]
        )
    for name, v in (("formula", least), ("learned", stated)):
        ratio = [float(v[kind == k].sum() / error2[kind == k].sum()) for k in range(6)]
        print(f"{name}: stated over actual", " ".join(f"{r:.2f}" for r in ratio))


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    what = p.add_subparsers(required=True)
    q = what.add_parser("collect")
    q.set_defaults(run=collect)
    for name in ("fields", "rule", "out", "scratch"):
        q.add_argument(name, type=Path)
    q.add_argument("--draws", type=int, default=400)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    q = what.add_parser("learn")
    q.set_defaults(run=learn)
    q.add_argument("out", type=Path)
    q.add_argument("rows", type=Path, nargs="+")
    a = p.parse_args()
    if "scratch" in a:
        a.scratch.mkdir(parents=True, exist_ok=True)
    a.run(a)


if __name__ == "__main__":
    main()
