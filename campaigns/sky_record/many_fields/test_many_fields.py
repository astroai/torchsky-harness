"""Checks of the training on many fields, on a small made-up field. Run with an environment that has torchsky installed."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest
import torch
import train
from batches import Draw, Fields, knots, lay, nodes, spline
from one_rule import OneRule, walk, widen
from prepare import FULL, Prepared, grid, pack
from torchsky.experimental.record import Exposure, Response, Sky, gather
from torchsky.experimental.render import PSFModes

RA, DEC, SIZE = 40.0, -30.0, 24.0


def table(fwhm_pixels: float) -> PSFModes:
    o = (torch.arange(81) - 40.0) / 4
    g = torch.exp(-4 * math.log(2) * (o[:, None] ** 2 + o**2) / fwhm_pixels**2)
    return PSFModes(g[None] / g.sum(), oversample=4, pixel_integrated=True)


def wcs(pixel: float, angle: float, dx: float, dy: float, n: int) -> dict:
    c, s = math.cos(angle), math.sin(angle)
    cd = {
        "CD1_1": -pixel * c,
        "CD1_2": pixel * s,
        "CD2_1": pixel * s,
        "CD2_2": pixel * c,
    }
    header = {k: v / 3600 for k, v in cd.items()}
    header |= {
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CRPIX1": (n + 1) / 2 + dx,
        "CRPIX2": (n + 1) / 2 + dy,
    }
    return header | {"CRVAL1": RA, "CRVAL2": DEC, "NAXIS": 2, "NAXIS1": n, "NAXIS2": n}


@pytest.fixture(scope="module")
def field(tmp_path_factory):
    """Two filters, six exposures each, of some stars; written as ``prepare.py`` writes a field."""
    torch.manual_seed(0)
    stars = torch.cat(
        [24 * torch.rand(60, 2) - 12, torch.exp(1.5 * torch.randn(60, 1) + 1)], 1
    )
    folder, bands, exposures = tmp_path_factory.mktemp("fields"), {}, {}
    for band, pixel, fwhm in (("F150W", 0.031, 2.2), ("F277W", 0.063, 1.9)):
        n = 768 if pixel < 0.05 else 384
        target = grid(RA, DEC, pixel / 2, SIZE)
        truth = torch.zeros(1, 1, *target.shape)
        cells = target.shape[0]
        for x, y, f in stars.tolist():
            f *= 1.5 if band == "F277W" else 1.0
            r = [
                (torch.arange(cells) - (cells - 1) / 2) * SIZE / cells - c
                for c in (x, y)
            ]
            truth[0, 0] += f * torch.exp(
                -4
                * math.log(2)
                * (r[1][:, None] ** 2 + r[0] ** 2)
                / (fwhm * pixel) ** 2
            )
        clean, raw = {}, {}
        for k in range(6):
            shift = torch.rand(2) * 7
            header = wcs(pixel, 0.3, float(shift[0]), float(shift[1]), n)
            e = Exposure(
                torch.zeros(n, n),
                torch.full((n, n), 0.04),
                header,
                Response(table(fwhm)),
                band,
            )
            x, y = _positions(e, target, cells)
            model = _spline_read(truth[0, 0], x, y)
            e = replace(
                e, data=model + 0.2 * torch.randn(n, n), mask=torch.rand(n, n) > 0.01
            )
            clean[f"{band}{k}"] = raw[f"{band}{k}"] = e
        sky = Sky(target, (band,), truth, None, None)
        exposures[band] = target, clean, truth[0, 0]
        one = dict.fromkeys(clean, 0.0)
        bands[band] = pack(
            Prepared(sky, raw, clean, one, one, fwhm * pixel, {}),
            torch.zeros(3, 2).double(),
            SIZE,
        )
    about = {"name": "made", "kind": "stars", "test": False}
    seen = {"moved_arcsec": [0.0] * 6, "moved_again_arcsec": {}, "noise": [1.0] * 6}
    torch.save({"about": about, "size": SIZE, "bands": bands}, folder / "made.pt")
    (folder / "made.json").write_text(
        json.dumps(about | {"report": dict.fromkeys(bands, seen)})
    )
    return folder, exposures


def _positions(e, target, cells):
    from torchsky.wcs import WCS

    v, u = torch.meshgrid(
        *(torch.arange(n, dtype=torch.float64) for n in e.data.shape), indexing="ij"
    )
    return target.wcs.world_to_pixel(*WCS(dict(e.wcs)).pixel_to_world(u, v))


def _spline_read(image, x, y):
    size = image.shape[-1]
    x, y = (p.clamp(2, size - 4).float().flatten() for p in (x, y))
    index, share = nodes(x, y, torch.zeros(len(x), dtype=torch.long), size, spline)
    return (
        (knots(image[None]).flatten()[index] * share)
        .sum(1)
        .view(*(int(math.sqrt(len(x))),) * 2)
    )


def test_the_walk_is_kriging_with_an_unknown_mean():
    torch.manual_seed(1)
    b = 5
    y, known, step = (
        torch.randn(1, b, 1, 1),
        5 * torch.rand(1, b, 1, 1),
        torch.rand(1, b - 1),
    )
    guess, info = walk(y[:, None].expand(1, b, b, 1, 1), known, step)
    place = torch.cat([torch.zeros(1), step[0].cumsum(0)]).double()
    gamma = -0.5 * (place[:, None] - place).abs()
    for k in range(b):
        o = [j for j in range(b) if j != k]
        m = torch.ones(b, b, dtype=torch.float64)
        m[:-1, :-1] = gamma[o][:, o] + torch.diag(1 / known[0, o, 0, 0]).double()
        m[-1, -1] = 0
        right = torch.cat([gamma[k, o], torch.ones(1, dtype=torch.float64)])
        z = torch.linalg.solve(m, right)
        assert float(guess[0, k]) == pytest.approx(
            float((z[:-1] * y[0, o, 0, 0]).sum()), abs=1e-5
        )
        assert float(1 / info[0, k]) == pytest.approx(
            float(-(z * right).sum()), rel=1e-5
        )


def test_widen_adds_its_variance():
    image = torch.zeros(1, 1, 64, 64)
    image[0, 0, 30, 33] = 1.0
    for spread in (0.05, 0.7, 6.0):
        out = widen(image, torch.tensor([[[spread]]]))[0, 0, 0].double()
        o = torch.arange(64.0, dtype=torch.float64)
        mean = (out.sum(0) * o).sum()
        assert float(out.sum()) == pytest.approx(1, abs=1e-4)
        assert float((out.sum(0) * (o - mean) ** 2).sum()) == pytest.approx(
            spread, rel=1e-2
        )


def _middle(folder, band, target, size):
    """A patch whose cells are those in the middle of ``target``, and where they are there."""
    fields, cell = Fields([folder / "made.pt"]), SIZE / target.shape[0]
    f = fields.fields[0]
    b = f.bands[band]
    near, _ = b.near(np.zeros(2), np.eye(2), size * cell / 2)

    def sample(rng, count, size, draw, given=None):
        role = np.array([0, 0, 0, 0, 1, 2])[b.owner[near]]
        return f, np.zeros(2), np.eye(2), cell, [(band, b, near, role, 4)]

    fields.sample = sample
    draw = Draw(cells=size**2, sizes=(size,), messy=0.0)
    batch = fields.batch(np.random.default_rng(3), draw, count=1)
    batch.level[:] = 0
    first = target.shape[0] // 2 - size // 2
    return batch, slice(first, first + size), b.sigma * float(batch.unit)


def test_a_batch_adds_exposures_as_the_library_does(field):
    folder, exposures = field
    for band, (target, clean, _) in exposures.items():
        batch, middle, unit = _middle(folder, band, target, 256)
        laid = lay(batch)
        record = gather(list(clean.values())[:4], target)
        inner = slice(8, -8)
        w = record.weight[0, 0, 0, middle, middle] * unit**2
        d = record.data[0, 0, middle, middle] * unit
        for mine, theirs in ((laid.weight, w), (laid.data, d)):
            off = (mine[0, 0] - theirs)[inner, inner].abs().max()
            assert float(off) < 0.02 * float(theirs[inner, inner].abs().max())


@pytest.mark.parametrize("band", ["F150W", "F277W"])
def test_the_loss_is_least_at_the_true_sky_and_the_true_error(field, band):
    folder, exposures = field
    target, _, truth = exposures[band]
    batch, middle, unit = _middle(folder, band, target, 256)
    sky = truth[None, None, middle, middle] / unit

    def slopes(off: float, stated: float) -> tuple[float, float, float]:
        a = torch.tensor(off, requires_grad=True)
        v = torch.tensor(math.log(stated), requires_grad=True)

        def rule(data, weight, bands, levels):
            return sky + a, v.exp().expand_as(sky), []

        loss, report = train.score(rule, batch)
        loss.backward()
        return a.grad.item(), v.grad.item(), report["e2"].mean().item()

    (left, _, below), (flat, _, at), (right, _, above) = (
        slopes(off, 1.0) for off in (-1.0, 0.0, 1.0)
    )
    assert left < 0 < right and abs(flat) < 0.1 * right
    assert (below + above) / 2 - at == pytest.approx(1, abs=1e-3)  # without noise
    assert slopes(1.0, 0.5)[1] < 0 < slopes(1.0, 2.0)[1]


def test_every_weight_learns(field):
    torch.manual_seed(0)
    fields, net = Fields([field[0] / "made.pt"]), OneRule(8)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    draw = Draw(cells=4 * 128**2, sizes=(128,))
    rng = np.random.default_rng(0)
    for _ in range(3):  # the last layers of the small nets start at zero
        loss, _ = train.score(net, fields.batch(rng, draw, count=2), levels=6)
        opt.zero_grad()
        loss.backward()
        opt.step()
    for name, p in net.named_parameters():
        assert bool(torch.isfinite(p.grad).all()) and bool(p.grad.any()), name


def test_the_stored_weights_keep_their_scale(field):
    folder, _ = field
    d = torch.load(folder / "made.pt", weights_only=True)["bands"]["F277W"]
    assert int(d["weight"].max()) == FULL
    assert float((d["scale"] * FULL).min()) == pytest.approx(1, rel=1e-3)
