"""Train one rule on many fields: predict the exposures that it was not given.

The loss has three parts.

1. The sky, against every pixel to predict. A pixel of variance ``v`` where the rule states the variance ``V`` for its sky
   counts ``1 / sqrt(v (v + V))``: between the likelihood (``1 / (v + V)``), which soon ignores what is hard, and least
   squares (``1 / v``), which sees nothing but bright stars. The sum over a patch is divided by the squared error that
   the rule states or, if that is more, makes there, so that a crowded place weighs no more than a blank one.
2. The mean and variance of every level, by the likelihood of the same exposures summed over the cells of that level.
3. The stated variance of the sky, against the product of the mean residuals of two halves of the exposures over one
   pixel: its expectation is the squared error of the sky, without noise. The loss ``log V + e1 e2 / V`` is least at the
   expected product.

The fields may still be coming in: a thread reads those that are ready and adds new ones until ``--all`` of them are there.

Several trainings can work on one rule: with the same ``--team`` folder and a ``--member`` number each, they draw their
own samples, and now and then take the mean of all their weights.

usage: train.py FIELDS_DIR OUT.pt [--hours 6] [--width 32] [--device cuda] [--team FOLDER --member 0]
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import threading
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from batches import (
    Blocks,
    Draw,
    Field,
    Fields,
    Laid,
    add,
    cubic,
    knots,
    lay,
    linear,
    nodes,
    spline,
)
from one_rule import OneRule, down
from torch import Tensor
from torch.nn import functional as F

EDGE = 24  # cells along the border that are not scored
CLASSES = torch.tensor([1.0, 3.0, 10.0, 50.0, 200.0])  # signal to noise over one blur
FLOOR = 0.1  # of the variance of a pixel, in what the rule expects its loss to be


def read(maps: Tensor, index: Tensor, weight: Tensor) -> Tensor:
    return (maps.reshape(-1)[index] * weight).sum(1)


def products(
    residual: Tensor,
    value: Tensor,
    stated: Tensor,
    laid: Laid,
    known: Tensor,
    pixel: Tensor,
    size: int,
):
    """The mean residuals of the two halves in bins of one pixel, for the bins that both see.

    Returns ``(product, value, sky, variance, information 1, information 2, one of the pixels)``, one row per bin."""
    pitch = pixel[laid.slot]
    bin_ = (laid.slot * size + (laid.y / pitch).long()) * size + (laid.x / pitch).long()
    bins, at = torch.unique(bin_, return_inverse=True)
    first = laid.half == 1
    w1, w2 = known * first, known * ~first
    values = (w1, w2, w1 * residual, w2 * residual, known * value, known * stated)
    sums = torch.stack(
        [torch.zeros(len(bins), device=at.device).index_add(0, at, v) for v in values]
    )
    both = (sums[0] > 0) & (sums[1] > 0)
    some = torch.zeros(len(bins), dtype=torch.long, device=at.device).index_copy(
        0, at, torch.arange(len(at), device=at.device)
    )
    w1, w2, r1, r2, light, v = sums[:, both]
    light, left, v = (m / (w1 + w2) for m in (light, r1 + r2, v))
    return r1 / w1 * r2 / w2, light, light - left, v, w1, w2, some[both]


def score(net: OneRule, b: Blocks, levels: int = 7) -> tuple[Tensor, dict[str, Tensor]]:
    laid = lay(b)
    n, bands = b.unit.shape
    size, count = b.size, n * bands * b.size**2
    sky, stated, found = net(laid.data, laid.weight, b.about, levels)
    light = b.about.light.flatten()
    v = (1 + light[laid.slot] * laid.sky.clamp(min=0)) / laid.known

    # the sky, pixel by pixel
    inner = (
        (laid.x > EDGE)
        & (laid.x < size - 1 - EDGE)
        & (laid.y > EDGE)
        & (laid.y < size - 1 - EDGE)
    )
    part = Laid(
        laid.data,
        laid.weight,
        *(
            m[inner]
            for m in (
                laid.x,
                laid.y,
                laid.slot,
                laid.value,
                laid.known,
                laid.sky,
                laid.half,
            )
        ),
    )
    index, share = nodes(part.x, part.y, part.slot, size, spline)
    seen = read(knots(sky), index, share)
    index, share = nodes(part.x, part.y, part.slot, size, linear)
    variance = read(stated, index, share)
    residual, noise, state = part.value - seen, v[inner], variance.detach()
    g = 1 / (noise * (noise + state)).sqrt()

    def per_band(x: Tensor) -> Tensor:
        return torch.zeros(n * bands, device=x.device).index_add(0, part.slot, x)

    on = per_band(torch.ones_like(g)) > 200
    found2, expected = per_band(g * residual**2), per_band(g * (state + FLOOR * noise))
    excess = (found2.detach() - per_band(g * noise)).clamp(
        min=0
    )  # the squared error, if it is more than stated
    ratio = found2 / (expected + excess).clamp(min=1e-6)
    fit = (ratio * on).sum() / on.sum().clamp(min=1)  # a small batch may have none

    # every level, against the sums of the pixels over its cells
    index, share = nodes(laid.x, laid.y, laid.slot, size, cubic)
    w = 1 / v
    d, w = add(torch.stack([w * laid.value, w]), index, share, count).view(
        2, n, bands, size, size
    )
    levels_loss = sky.new_zeros(())
    for level, mean, spread in reversed(found):
        ok = w > 0.05 * w.mean((2, 3), keepdim=True).clamp(min=1e-6)
        y, information = d / w.clamp(min=1e-6), w.clamp(min=1e-6)
        total = 1 / information + spread + (0.03 * mean) ** 2
        nll = 3 * torch.log1p((y - mean) ** 2 / (5 * total)) + 0.5 * torch.log(
            total * information
        )
        k = max(1, EDGE >> level)
        ok[..., :k, :], ok[..., -k:, :], ok[..., :k], ok[..., -k:] = (
            False,
            False,
            False,
            False,
        )
        levels_loss = levels_loss + torch.where(ok, nll, 0.0).sum() / ok.sum().clamp(
            min=1
        )
        if level < levels - 1:
            d, w = down(d), down(w)

    # the stated error
    pitch = (b.pixel / b.about.cell).clamp(min=1).flatten()
    e2, light, kept, state, w1, w2, some = products(
        residual.detach(), part.value, variance, part, 1 / noise, pitch, size
    )
    now = state.detach()
    t1, t2 = w1 * now, w2 * now
    trust = (t1 * t2 / ((0.5 + t1) * (0.5 + t2) + t1 * t2)).sqrt()
    errors = (trust * (torch.log(state) + e2 / state)).sum() / max(1, len(e2))

    loss = fit + 0.1 * levels_loss + errors
    with torch.no_grad():
        information = 1 / (1 / w1 + 1 / w2)
        report = {
            "fit": fit.detach(),
            "levels": levels_loss.detach(),
            "errors": errors.detach(),
            "e2": e2,
            "stated": now,
            "light": light,
            "kept": kept,
            "information": information,
            "class": torch.bucketize(part.sky[some], CLASSES.to(sky.device)),
            "slot": part.slot[some],
        }
    return loss, report


# ------------------------------------------------------------------ how well it does
def smooth(maps: Tensor, width: float) -> Tensor:
    size = maps.shape[-2:]
    wide = F.pad(maps, [16] * 4)
    y = torch.fft.fftfreq(wide.shape[-2], device=maps.device) * 2 * math.pi
    x = torch.fft.rfftfreq(wide.shape[-1], device=maps.device) * 2 * math.pi
    gain = torch.exp(-(width**2) / 2 * (y[:, None] ** 2 + x**2))
    out = torch.fft.irfft2(torch.fft.rfft2(wide) * gain, s=wide.shape[-2:])
    return out[..., 16 : 16 + size[0], 16 : 16 + size[1]]


class Table:
    """Sums over the bins of a class of brightness: their number, squared error, stated variance, light and sky."""

    def __init__(self) -> None:
        self.sums: dict[str, Tensor] = {}
        self.places: dict[str, Tensor] = {}  # the first two, by field and filter

    def add(self, name: str, report: dict[str, Tensor], b: Blocks) -> None:
        places = report["slot"] * 6 + report["class"]
        for j, one in enumerate(
            torch.stack([torch.ones_like(report["e2"]), report["e2"]]).double()
        ):
            sums = torch.zeros(6 * len(b.names), dtype=one.dtype, device=one.device)
            sums = sums.index_add(0, places, one).view(-1, 6).cpu()
            for slot, place in enumerate(b.names):
                key = (
                    f"{name}, {'some' if b.given.flatten()[slot] else 'none'}: {place}"
                )
                self.places.setdefault(key, sums.new_zeros(2, 6))[j] += sums[slot]
        given = b.given.flatten()[report["slot"]]
        for group, mine in (("none", given == 0), ("some", given > 0)):
            if not bool(mine.any()):
                continue
            c = report["class"][mine]
            rows = [report[k] for k in ("e2", "stated", "light", "kept")]
            rows = torch.stack([torch.ones_like(rows[0]), *rows])[:, mine].double()
            sums = torch.zeros(5, 6, dtype=torch.float64, device=c.device).index_add(
                1, c, rows
            )
            key = f"{name}, {group}"
            self.sums[key] = self.sums.get(key, 0) + sums.cpu()

    def rows(self) -> dict[str, dict[str, list[float]]]:
        out = {}
        for key, s in self.sums.items():
            out[key] = {
                "error2": (s[1] / s[0]).tolist(),
                "stated_over_actual": (s[2] / s[1]).tolist(),
                "light_kept": (s[4] / s[3]).tolist(),
                "bins": s[0].tolist(),
            }
        return out


@torch.no_grad()
def check(net: OneRule, sets: list[tuple[str, list[Blocks]]], device: str) -> Table:
    """The noise-free squared error of the rule, or of a coadd, on fixed batches."""
    table = Table()
    for name, blocks in sets:
        for b in blocks:
            b = b.to(device)
            _, report = score(net, b)
            table.add(name, report, b)
    return table


def worst(mine: Table, coadds: list[Table], count: int = 6) -> str:
    """Where the rule is furthest behind the best coadd, over 50 bins or more: filter, class and both squared errors."""
    found = []
    for key, (bins, error) in mine.places.items():
        if "none" in key:
            continue
        best = torch.stack([t.places[key][1] for t in coadds]).amin(0)
        for c in torch.nonzero((bins >= 50) & (best > 0))[:, 0].tolist():
            a, b = float(error[c] / bins[c]), float(best[c] / bins[c])
            found.append((a / b, f"{key} class {c}: {a:.3g} against {b:.3g}"))
    return "; ".join(text for _, text in sorted(found, reverse=True)[:count])


class Coadd(torch.nn.Module):
    """The given exposures, averaged with a Gaussian window: what the rule has to beat."""

    def __init__(self, width: float) -> None:
        super().__init__()
        self.width = width

    def forward(self, data, weight, bands, levels):
        d, w = smooth(data, self.width), smooth(weight, self.width)
        sky = torch.where(w > 1e-3, d / w.clamp(min=1e-3), 0.0)
        return sky, torch.ones_like(sky), []


# ------------------------------------------------------------------ the loop
def some(folder: Path, aside: set[str]) -> list[str]:
    """The training fields in an order drawn once and for all, so that a few are always part of many."""
    about = (json.loads(p.read_text()) for p in sorted(folder.glob("*.json")))
    names = [f["name"] for f in about if not f["test"] and f["name"] not in aside]
    return [names[i] for i in np.random.default_rng(0).permutation(len(names))]


class Growing(Fields):
    """The training fields of a folder, read by a thread of their own while the training goes on."""

    def __init__(self, folder: Path, aside: set[str], everything: int) -> None:
        super().__init__([])
        self.folder, self.aside, self.everything = folder, aside, everything
        self.seen: set[str] = set()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        while len(self.seen) < self.everything:
            for path in sorted(self.folder.glob("*.pt")):
                if path.stem in self.seen:
                    continue
                self.seen.add(path.stem)
                about = json.loads(path.with_suffix(".json").read_text())
                if not about["test"] and path.stem not in self.aside:
                    field = Field(path)
                    if field.bands:
                        self.fields.append(field)
            time.sleep(30)

    def wait(self, least: int) -> None:
        while len(self.fields) < least and len(self.seen) < self.everything:
            time.sleep(1)


class Team:
    """Trainings of one rule that meet in a folder. None waits for another, and one that stopped is soon left out."""

    PATIENCE = (
        300.0  # seconds after which the weights of another member no longer count
    )

    def __init__(self, folder: Path, member: int) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.folder, self.name = folder, f"{member}.pt"

    def others(self, device: str) -> list[dict[str, Tensor]]:
        found = []
        for path in sorted(self.folder.glob("*.pt")):
            if path.name == self.name:
                continue
            try:
                saved = torch.load(path, map_location=device, weights_only=True)
            except (OSError, RuntimeError, EOFError):  # it is being replaced
                continue
            if time.time() - saved["time"] < self.PATIENCE:
                found.append(saved["net"])
        return found

    @torch.no_grad()
    def meet(self, net: OneRule, device: str) -> int:
        """Leave these weights for the others, and go on from the mean of all."""
        mine = net.state_dict()
        part = self.folder / f"{self.name}.part"
        torch.save({"net": mine, "time": time.time()}, part)
        part.rename(self.folder / self.name)
        everyone = [mine, *self.others(device)]
        net.load_state_dict(
            {k: torch.stack([m[k] for m in everyone]).mean(0) for k in mine}
        )
        return len(everyone)


def feed(
    fields: Fields, draw: Draw, seed: list[int], threads: int, pin: bool
) -> queue.Queue:
    """Batches made by threads of their own."""
    ready: queue.Queue = queue.Queue(maxsize=2 * threads)

    def work(number: int) -> None:
        rng = np.random.default_rng([*seed, number])
        while True:
            b = fields.batch(rng, draw)
            if pin:
                for name in (
                    "data",
                    "weight",
                    "sky",
                    "scale",
                    "corners",
                    "slot",
                    "role",
                ):
                    setattr(b, name, getattr(b, name).pin_memory())
            ready.put(b)

    for number in range(threads):
        threading.Thread(target=work, args=(number,), daemon=True).start()
    return ready


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("fields", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--hours", type=float, default=6.0)
    p.add_argument("--steps", type=int, default=10**9, help="at most, for a trial")
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--rate", type=float, default=2e-3)
    p.add_argument("--cells", type=int, default=Draw.cells)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--dev",
        default="",
        help="names of fields kept aside to follow the training, separated by commas",
    )
    p.add_argument(
        "--only",
        type=int,
        help="train on so many fields, the first of an order drawn once and for all",
    )
    p.add_argument(
        "--begin", type=Path, help="start from the weights of another training"
    )
    p.add_argument("--every", type=int, default=2000)
    p.add_argument("--all", type=int, default=0, help="fields to wait for, in all")
    p.add_argument("--least", type=int, default=30, help="fields to start with")
    p.add_argument("--team", type=Path, help="folder where several trainings meet")
    p.add_argument("--member", type=int, default=0)
    p.add_argument("--meet", type=int, default=40, help="steps between two meetings")
    a = p.parse_args()
    print(*(f"{k}={v}" for k, v in vars(a).items()), flush=True)
    torch.manual_seed(a.seed)
    aside = set(filter(None, a.dev.split(",")))
    start = time.time()
    left = set(some(a.fields, aside)[a.only :]) if a.only else set()
    everything = a.all or len(list(a.fields.glob("*.pt")))
    fields = Growing(a.fields, aside | left, everything)
    fields.wait(a.least)
    dev = Fields([a.fields / f"{n}.pt" for n in sorted(aside)]) if aside else fields
    print(len(fields.fields), "fields in", round(time.time() - start), "s", flush=True)
    draw = Draw(cells=a.cells)
    rng = np.random.default_rng(12345)
    fixed = replace(draw, sizes=(256,), messy=0.0)
    counts = [k for k in (1, 3, 5) if k <= max(len(f.bands) for f in dev.fields)]
    sets = [
        (f"{k} filters, {g} given", [dev.batch(rng, fixed, k, g) for _ in range(4)])
        for k in counts
        for g in (1, 3)
    ]

    net = OneRule(a.width).to(a.device)
    if a.begin:
        saved = torch.load(a.begin, map_location=a.device, weights_only=True)
        net.load_state_dict(saved["mean"])
    print("weights", sum(q.numel() for q in net.parameters()), flush=True)
    opt = torch.optim.AdamW(
        net.parameters(), lr=a.rate, weight_decay=1e-4, betas=(0.9, 0.98)
    )
    mean = {k: v.detach().clone() for k, v in net.state_dict().items()}
    step, spent, history = 0, 0.0, []
    coadds = [check(Coadd(w), sets, a.device) for w in (0.7, 1.0, 1.5, 2.0, 3.0, 4.0)]
    if a.out.exists():  # go on after an interruption
        saved = torch.load(a.out, map_location=a.device, weights_only=True)
        net.load_state_dict(saved["net"])
        opt.load_state_dict(saved["opt"])
        mean, step, history = saved["mean"], saved["step"], saved["history"]
        spent = saved["seconds"]
        print("going on from step", step, flush=True)
    else:
        base = {}
        for table in coadds:
            for key, row in table.rows().items():
                best = base.setdefault(key, [math.inf] * 6)
                base[key] = [
                    min(x, y) for x, y in zip(best, row["error2"], strict=True)
                ]
        history.append({"step": 0, "best coadd": base})
        print(json.dumps(history[-1]), flush=True)

    team = Team(a.team, a.member) if a.team else None
    if team and step == 0 and (ahead := team.others(a.device)):
        net.load_state_dict(ahead[0])
        mean = {k: v.detach().clone() for k, v in net.state_dict().items()}

    def save() -> None:
        part = a.out.with_suffix(".part")
        state = {
            "net": net.state_dict(),
            "mean": mean,
            "opt": opt.state_dict(),
            "step": step,
            "seconds": spent + time.time() - start,
            "history": history,
        }
        torch.save(
            state | {"width": a.width, "fields": [f.name for f in fields.fields]}, part
        )
        part.rename(a.out)

    seed = [a.seed, a.member, step]
    ready = feed(fields, draw, seed, a.threads, a.device != "cpu")
    start = clock = time.time()
    seen, waited, skipped, done, members = [], 0.0, 0, 0.0, 1
    while done < 1:
        t = time.time()
        b = ready.get()
        waited += time.time() - t
        for group in opt.param_groups:
            group["lr"] = (
                a.rate
                * min(1.0, (step + 1) / 300)
                * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * done)))
            )
        loss, report = score(net, b.to(a.device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        size = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        step += 1
        done = max(step / a.steps, (spent + time.time() - start) / 3600 / a.hours)
        if bool(torch.isfinite(size)):
            opt.step()
        else:  # about one in 2,000; the first ones are kept, to see why
            skipped += 1
            if skipped <= 3:
                torch.save(asdict(b), a.out.with_suffix(f".skipped-{step}"))
        if team and step % a.meet == 0:
            members = team.meet(net, a.device)
        keep = min(0.999, step / (step + 10))
        with torch.no_grad():
            for k, v in net.state_dict().items():
                mean[k].lerp_(v, 1 - keep) if v.is_floating_point() else mean[k].copy_(
                    v
                )
        seen.append(
            torch.stack([report["fit"], report["levels"], report["errors"], size])
        )
        if step % min(100, a.every) == 0:
            r = torch.stack(seen).median(0).values.tolist()
            pace = len(seen) / (time.time() - clock)
            print(
                f"{step} fit {r[0]:.3f} levels {r[1]:.3f} errors {r[2]:.3f} gradient {r[3]:.2f}; {pace:.2f} steps/s, waited {waited / len(seen) * 1000:.0f} ms, skipped {skipped}, {len(fields.fields)} fields, {members} at work",
                flush=True,
            )
            clock, seen, waited = time.time(), [], 0.0
        if step % a.every == 0 or done >= 1:
            held = {k: v.detach().clone() for k, v in net.state_dict().items()}
            net.load_state_dict(mean)
            table = check(net, sets, a.device)
            history.append({"step": step, "rule": table.rows()})
            net.load_state_dict(held)
            print(json.dumps(history[-1]), flush=True)
            print("worst:", worst(table, coadds), flush=True)
            save()
            clock = time.time()


if __name__ == "__main__":
    main()
