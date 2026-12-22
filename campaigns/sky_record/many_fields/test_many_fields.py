"""Checks of the training on many fields, on a small made-up field. Run with an environment that has torchsky installed."""

import argparse
import json
import math
from dataclasses import replace
from types import SimpleNamespace

import hubble
import numpy as np
import pytest
import score
import summary
import sure
import torch
import torchfits
import train
from archive import Opened
from batches import Draw, Fields, knots, lay, loose, nodes, spline
from learned import NUMBERS, Seen, complete, finish, load_sure, wrong
from one_rule import ABOUT, Bands, OneRule, update, walk, widen
from prepare import (
    FRAME,
    FULL,
    Prepared,
    between,
    confirmed,
    grid,
    lattice,
    moved,
    pack,
)
from torchsky.experimental.record import Exposure, Record, Response, Sky, gather
from torchsky.experimental.render import PSFModes
from train import Team

RA, DEC, SIZE = 40.0, -30.0, 24.0
FILTERS = {"F150W": (0.031, 2.2), "F277W": (0.063, 1.9)}  # arcsec per pixel, pixels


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
    for band, (pixel, fwhm) in FILTERS.items():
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
    about |= {"ra": RA, "dec": DEC, "detector": "NRCB1"}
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


def three_bands() -> tuple[OneRule, dict]:
    one = torch.ones(1, 3)
    bands = Bands(
        torch.tensor([[1.6, 1.9, 2.1]]), 0.2 * one, 0.1 * one, 0.03 * one, one, 0 * one
    )
    net = OneRule(8)
    return net, net._bands(bands)


def test_light_of_one_band_alone_stays_there():
    """An emission line, or a galaxy that is dark below some wavelength: no other band may take it away or copy it."""
    net, told = three_bands()
    sky = torch.zeros(1, 3, 8, 8)
    sky[0, 1] = 300.0
    blank = torch.zeros_like(sky)
    heard = net._hear(sky, blank + 1, blank, blank, told["spread"], told, None)[0]
    assert (heard - sky).abs().max() < 3


def test_a_colour_found_on_coarse_cells_serves_the_fine_ones():
    """A line that is 100 times brighter than its neighbours, seen in coarse cells only, then told from the others."""
    net, told = three_bands()
    sky, blank = torch.full((1, 3, 8, 8), 10.0), torch.zeros(1, 3, 8, 8)
    sky[0, 1] = 1000.0
    colour = net._hear(sky, blank + 1, blank, blank, told["spread"], told, None)[2]
    assert (colour[0][0, 1] - math.log(100)).abs().max() < 0.1
    fine, unseen = sky * 0.5, blank + 0.1
    fine[0, 1], unseen[0, 1] = 0.0, 1e8
    heard = net._hear(fine, unseen, blank, blank, told["spread"], told, colour)[0]
    assert (heard[0, 1] / 500 - 1).abs().max() < 0.1


def test_the_variance_of_a_colour_stays_above_zero():
    """However bright the band is: rounding once took it below, and the next level divided by it."""
    torch.manual_seed(5)
    net, told = three_bands()
    sky, blank = 10 ** (8 * torch.rand(1, 3, 64, 64)), torch.zeros(1, 3, 64, 64)
    colour = net._hear(sky, blank + 1, blank, blank, told["spread"], told, None)[2]
    assert float(colour[1].detach().min()) > 0


def test_the_update_is_exact():
    """Against the known formulas of two Gaussians, for two priors: the posterior, and what the data say of the two."""
    torch.manual_seed(2)
    w, r = torch.tensor([3.0, 0.2, 0.0, 40.0]), torch.tensor([5.0, -0.3, 0.0, 9.0])
    seen, odds = w > 0, []
    for scale in (0.2, 3.0):
        shift, own = scale * torch.randn(4), (scale * (0.5 + torch.rand(4))) ** 2
        mean, variance, evidence = update(shift, own, r, w)
        torch.testing.assert_close(1 / variance, 1 / own + w)
        torch.testing.assert_close(mean / variance, shift / own + r)
        noise = (1 / w[seen] + own[seen]).sqrt()
        data = torch.distributions.Normal(shift[seen], noise).log_prob((r / w)[seen])
        odds.append((float(evidence.sum()), float(data.sum())))
    (e1, p1), (e2, p2) = odds
    assert e2 - e1 == pytest.approx(p2 - p1, abs=1e-3)


def test_the_last_filter_keeps_the_light():
    torch.manual_seed(4)
    net, one = OneRule(8), torch.ones(2, 3)
    with torch.no_grad():
        net.one[2].weight.normal_()
    bands = Bands(one * torch.tensor([1.0, 2, 4]), *(one,) * 5)
    last = net._bands(bands)["last"].detach()
    assert last.shape == (6, 1, 7, 7) and float(last.abs().amax()) > 0.1
    left = last.sum((-1, -2)).abs() / last.abs().sum((-1, -2))
    assert float(left.amax()) < 1e-6


def test_a_star_shows_on_a_quiet_sky_and_noise_does_not():
    """Before any training: the data alone tell a sky that is quiet from one that is not."""
    torch.manual_seed(3)
    size, one = 128, torch.ones(1, 1)
    bands = Bands(1.5 * one, 0.3 * one, 0.06 * one, 0.015 * one, 0.01 * one, 0.0 * one)
    weight = torch.full((1, 1, size, size), 1 / (1.133 * 4**2))  # noise 1 over a blur
    noise = torch.randn(1, 1, size, size) * weight.sqrt()
    o = torch.arange(size) - 64.0
    star = torch.exp(-4 * math.log(2) * (o[:, None] ** 2 + o**2) / 4**2)
    net = OneRule(8)
    with torch.no_grad():
        quiet, seen = (
            net(noise + weight * s * star, weight, bands)[0] for s in (0, 20)
        )
    kept = float(((seen - quiet) * star).sum() / (star**2).sum()) / 20
    assert kept > 0.7
    assert float(quiet.std()) < 0.3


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


def test_positions_between_the_corners_are_exact_enough(field):
    _, exposures = field
    target, clean, _ = exposures["F277W"]
    e = next(iter(clean.values()))
    place = lattice(e, target, SIZE)
    x, y = _positions(e, target, target.shape[0])
    cells = target.shape[0]
    middle = (
        place[:, :-1, :-1] + place[:, 1:, 1:] + place[:, :-1, 1:] + place[:, 1:, :-1]
    )
    for p, q in zip((x, y), middle / 4, strict=True):
        exact = (p - (cells - 1) / 2) * SIZE / cells
        block = exact.unfold(0, 32, 32).unfold(1, 32, 32).mean((-1, -2))
        assert float((block - q).abs().max()) < 1e-3 * 0.063


@pytest.mark.parametrize("dx, dy", [(0.05, -0.02), (2.6, -2.1), (-19.0, 8.0)])  # arcsec
def test_a_filter_finds_its_place_on_another_however_far_it_is_off(dx, dy):
    n = round(40 / FRAME)
    generator = torch.Generator().manual_seed(5)
    x, y = torch.rand(2, 1500, generator=generator) * n
    flux = 30 / torch.rand(1500, generator=generator).clamp(min=0.05)

    def seen(x: torch.Tensor, y: torch.Tensor, width: float) -> SimpleNamespace:
        cells = torch.arange(n, dtype=torch.float32)
        across, along = (
            torch.exp(-(((cells - m[:, None]) / width) ** 2) / 2) for m in (x, y)
        )
        image = torch.einsum("k,kv,ku->vu", flux / width**2, along, across)
        image += torch.randn(n, n, generator=generator)
        return SimpleNamespace(mean=image[None, None])

    turn = 5e-4  # radian
    u = x + dx / FRAME + turn * (y - n / 2)
    fit, frame = between(seen(x, y, 1.0), seen(u, y + dy / FRAME, 2.0), n * FRAME)
    assert frame["tiles"] > 20
    want = torch.tensor([[dx, dy], [0.0, 0.0], [turn, 0.0]], dtype=torch.float64)
    torch.testing.assert_close(fit[0], want[0], atol=4e-3, rtol=0)
    torch.testing.assert_close(fit[1:], want[1:], atol=2e-4, rtol=0)


def test_a_filter_is_kept_if_its_place_is_known_to_an_eighth_of_its_blur():
    def row(tiles: int, scatter: float, width: float, **more) -> dict:
        frame = {"tiles": tiles, "scatter_arcsec": scatter} | more
        return {"fwhm_arcsec": width, "frame": frame}

    assert not loose({"fwhm_arcsec": 0.05})  # the others are put on this one
    assert not loose(row(64, 0.06, 0.13))  # known to 9 milliarcseconds
    assert loose(row(64, 0.06, 0.05))
    assert loose(row(8, 0.001, 0.13))
    # with the error of the filter that it is put on
    assert loose(row(64, 0.06, 0.13, error_arcsec=0.02))


def test_a_square_knows_how_much_of_it_an_exposure_covers(field):
    """Also when it is smaller than a block, as with the large pixels of Hubble's infrared camera."""
    band = Fields([field[0] / "made.pt"]).fields[0].bands["F277W"]
    turn = np.array([[math.cos(0.5), -math.sin(0.5)], [math.sin(0.5), math.cos(0.5)]])
    for half in (0.4, 2.0):
        for place in ((0.3, 0.2), (1.1, -0.7), (-2.0, 1.4)):
            assert band.near(np.array(place), turn, half)[1] == pytest.approx(
                1, abs=0.1
            )
    # the exposures reach 12 arcsec from the middle, turned by 0.3
    edge = 12.1 * np.array([math.cos(0.3), math.sin(0.3)])
    share = band.near(edge, np.array([[1.0, 0.0], [0.0, 1.0]]), 1.0)[1]
    assert (share > 0.2).all() and (share < 0.8).all()


# ------------------------------------------------------------------ Hubble
def chip(path, rows: int, columns: int) -> tuple[torch.Tensor, dict]:
    """A file with one chip, as Hubble's pipeline writes it, and what one electron of it is worth in MJy/sr."""
    pixel, seconds, level, read = 0.04, 400.0, 60.0, 3.0
    torch.manual_seed(1)
    light = torch.full((rows, columns), level)
    light[40:60, 50:70] += 3000.0
    data = light + (light + read**2).sqrt() * torch.randn(rows, columns)
    error = (data.clamp(min=0) + read**2).sqrt()
    flags = torch.zeros(rows, columns, dtype=torch.int16)
    flags[3, 5], flags[4, 6], flags[7, 8] = 64, 4, 4096 + 4
    header = wcs(pixel, 0.3, 0.0, 0.0, columns) | {"CRPIX2": (rows + 1) / 2}
    header |= {"EXTNAME": "SCI", "EXTVER": 1, "BUNIT": "ELECTRONS"}
    header |= {"PHOTPLAM": 8039.0, "PHOTFLAM": 1.5e-19}
    header |= {"CPDIS1": "LOOKUP", "DP1": "EXTVER: 1.0"}
    table = {"EXTNAME": "WCSDVARR", "EXTVER": 1}
    table |= {f"CRPIX{k}": 1.0 for k in (1, 2)} | {f"CRVAL{k}": 1.0 for k in (1, 2)}
    table |= {"CDELT1": columns - 1.0, "CDELT2": rows - 1.0}
    parts = [
        torchfits.TensorHDU(
            torch.zeros(1), {"NEXTEND": 4, "EXPTIME": seconds, "EXPSTART": 59000.0}
        ),
        torchfits.TensorHDU(data, header),
        torchfits.TensorHDU(error, {"EXTNAME": "ERR", "EXTVER": 1}),
        torchfits.TensorHDU(flags, {"EXTNAME": "DQ", "EXTVER": 1}),
        torchfits.TensorHDU(torch.full((2, 2), 0.5), table),
    ]
    torchfits.write(str(path), torchfits.HDUList(parts))
    jansky = 1.5e-19 * 8039.0**2 / 2.99792458e18 * 1e23 / seconds
    return data * jansky / 1e6 / (pixel / 206264.806) ** 2, header


def test_a_chip_of_hubble_is_opened_as_a_blank_sky_would_be(tmp_path):
    path, response = tmp_path / "iabc01aaq_flc.fits", Response(table(2.0))
    data, header = chip(path, 130, 160)
    ((name, x),) = hubble.open_exposure(path, "UVIS F814W", response).items()
    e = x.exposure
    assert name == "iabc01aaq_flc.fits[1]" and e.data.shape == (128, 160)
    assert [bool(e.keep[p]) for p in ((3, 5), (4, 6), (7, 8))] == [True, False, False]
    assert torch.allclose((e.data + x.level)[e.keep], data[:128][e.keep], rtol=1e-5)
    # one variance for the whole chip, bright or dark: that of 60 electrons and a reading noise of 3
    one = float(data[0, 0] / (e.data[0, 0] + x.level)) * x.light
    assert e.variance[e.keep] / one**2 == pytest.approx(69, rel=0.02)
    with pytest.raises(ValueError, match="not taken in UVIS F555W"):
        hubble.open_exposure(path, "UVIS F555W", response)
    # the lookup table moves every pixel by half of one, and a new pointing keeps it
    target = grid(RA, DEC, 0.02, SIZE)
    plain = lattice(replace(e, wcs=header), target, SIZE)
    place = lattice(e, target, SIZE)
    assert (place - plain).norm(dim=0) == pytest.approx(0.02, abs=1e-4)
    there = lattice(moved(e, 0.3, -0.2), target, SIZE)
    assert (there - place)[0] == pytest.approx(0.3, abs=1e-4)
    assert (there - place)[1] == pytest.approx(-0.2, abs=1e-4)


def test_cosmic_rays_go_and_stars_stay(field):
    target, clean, _ = field[1]["F150W"]
    torch.manual_seed(5)
    opened, exposures, hits = {}, {}, {}
    for name, e in zip(("a", "b", "c"), clean.values(), strict=False):
        hit = torch.rand(e.data.shape) < 0.01
        # 15 to 165 times the noise
        data = e.data + hit * (3 + 30 * torch.rand(e.data.shape))
        name = f"iabc01{name}aq_flc.fits[1]"
        exposures[name] = replace(e, data=data, band="UVIS F814W")
        opened[name], hits[name] = Opened(exposures[name], 0.0, 0.0, 0.0), hit
    kept = confirmed(opened, exposures, target)
    middle = slice(100, -100), slice(100, -100)
    for name, e in exposures.items():
        k, h, before = (m[middle] for m in (kept[name].keep, hits[name], e.keep))
        bright = before & ~h & (e.data[middle] > 1)
        assert float((k & h).sum() / (before & h).sum()) < 0.02
        assert float(k[before & ~h].float().mean()) > 0.97
        assert int(bright.sum()) > 100 and float(k[bright].float().mean()) > 0.9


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


def test_a_batch_with_nothing_to_predict_does_no_harm(field):
    draw = Draw(cells=128**2, sizes=(128,))
    b = Fields([field[0] / "made.pt"]).batch(np.random.default_rng(0), draw, count=1)
    net = OneRule(8)
    loss, _ = train.score(net, replace(b, role=torch.zeros_like(b.role)), levels=6)
    loss.backward()
    assert float(loss.detach()) == 0
    assert all(
        p.grad is None or bool(torch.isfinite(p.grad).all()) for p in net.parameters()
    )


def test_the_stored_weights_keep_their_scale(field):
    folder, _ = field
    d = torch.load(folder / "made.pt", weights_only=True)["bands"]["F277W"]
    assert int(d["weight"].max()) == FULL
    assert float((d["scale"] * FULL).min()) == pytest.approx(1, rel=1e-3)


@pytest.fixture
def opened(field, monkeypatch):
    """The made field as ``score.py`` opens it, with the blur that its exposures have."""
    monkeypatch.setattr(score, "blur", lambda b, *_: Response(table(FILTERS[b][1])))
    return score.open_field(field[0] / "made.pt", None, "cpu")


def test_the_check_finds_the_true_error(field, opened):
    _, filters = opened
    for band, (target, _, truth) in field[1].items():
        f = filters[band]
        off, stated, unit = 0.1, 0.03, 0.05
        sky = Sky(
            target,
            (band,),
            truth[None, None] + off,
            torch.full((1, *target.shape), stated),
            gather(f.exposures, target).kernel,
        )
        found = score.Check(f, [4, 5], target, unit).compare(sky)
        noise = float(found["error2"].std()) / len(found["error2"]) ** 0.5
        real = float(found["error2"].mean())
        assert real == pytest.approx((off / unit) ** 2, abs=4 * noise)
        assert noise < 0.05 * real
        assert float(found["stated"].mean()) == pytest.approx(stated / unit**2)
        more = float((found["kept"] - found["light"]).mean())
        assert more == pytest.approx(off / unit, rel=0.05)


def test_a_stated_error_is_read_at_the_pixel_and_never_below_zero(opened):
    about, filters = opened
    f, target = filters["F277W"], score.square(about, 0.03, 4.0, (1.0, -2.0))
    check, n = score.Check(f, [4, 5], target, 1.0), target.shape[0]
    kernel = gather([score.empty(e) for e in f.exposures], target).kernel
    sky = Sky(target, ("F277W",), torch.zeros(1, 1, n, n), None, kernel)
    slope = ((torch.arange(n) + 0.5) / n).expand(1, n, n)
    for variance, place in (
        (slope, lambda bins: bins % check.count),
        (slope.mT, lambda bins: bins // check.count),
    ):
        found = check.compare(replace(sky, variance=variance))
        middle = (place(found["bin"]) + 0.5) * check.pixel / check.side
        assert float((found["stated"] - middle).abs().max()) < check.pixel / check.side
    peak = torch.zeros(1, n, n)
    peak[0, n // 2, n // 2] = 1
    found = check.compare(replace(sky, variance=peak))
    assert float(found["stated"].min()) >= 0 < float(found["stated"].max())


def test_pixels_are_also_sorted_by_what_the_exposures_show(field, opened):
    _, filters = opened
    target, _, truth = field[1]["F277W"]
    f, unit = filters["F277W"], 0.05
    kernel = gather(f.exposures, target).kernel
    check = score.Check(f, [4, 5], target, unit)
    sky = Sky(target, ("F277W",), truth[None, None], None, kernel)
    before = check(sky)
    assert not any(score.SHOWN in k for k in before)
    # a sky with 5 units in the upper half and nothing in the lower one
    flat = torch.zeros_like(sky.mean)
    flat[..., target.shape[0] // 2 :, :] = 5 * unit
    check.show(replace(sky, mean=flat))
    after = check(sky)
    assert {k: v for k, v in after.items() if score.SHOWN not in k} == before
    pixels = after["pixels" + score.SHOWN]
    assert sum(pixels) == sum(before["pixels"])
    assert pixels[0] == pytest.approx(pixels[2], rel=0.05)
    assert pixels[1] < 0.05 * pixels[0] and not any(pixels[3:])


def test_a_few_training_fields_are_always_the_same(tmp_path):
    for k in range(12):
        about = {"name": f"f{k:03d}", "test": k % 4 == 0}
        (tmp_path / f"f{k:03d}.json").write_text(json.dumps(about))
    names = train.some(tmp_path, {"f001"})
    left = {f"f{k:03d}" for k in range(12) if k % 4} - {"f001"}
    assert set(names) == left and len(names) == len(left)
    assert names == train.some(tmp_path, {"f001"}) != sorted(names)


def test_a_team_takes_the_mean_and_leaves_out_who_stopped(tmp_path, monkeypatch):
    nets = [OneRule(8) for _ in range(3)]
    team = [Team(tmp_path, i) for i in range(3)]
    first = [n.out.bias.detach().clone() for n in nets]
    with torch.no_grad():
        for i, b in enumerate(first):
            nets[i].out.bias.copy_(b.fill_(float(i)))
    assert [t.meet(n, "cpu") for t, n in zip(team, nets, strict=True)] == [1, 2, 3]
    # each goes on from the mean of its own weights and the last ones that the others left
    assert [n.out.bias[0].item() for n in nets] == [0.0, 0.5, 1.0]
    now = train.time.time()
    monkeypatch.setattr(train.time, "time", lambda: now + 2 * Team.PATIENCE)
    assert team[0].meet(nets[0], "cpu") == 1


def test_the_rules_sky_gains_what_another_blur_makes_of_it():
    """The kernel has two parts: the mean blur, and what a wider one adds to it. The rule tells only the first map."""
    torch.manual_seed(0)
    target, o = grid(RA, DEC, 0.03, 4.8), torch.arange(-12, 13.0)
    n = target.shape[0]
    narrow, wide = (torch.exp(-(o**2) / (2 * s * s)) for s in (1.5, 1.7))
    narrow, wide = (torch.outer(g, g) / g.sum() ** 2 for g in (narrow, wide))
    kernel = torch.stack([narrow, wide - narrow])
    image = torch.full((1, 1, n, n), 0.5)
    place = torch.randint(20, n - 20, (2, 30))
    image[0, 0, place[0], place[1]] = torch.logspace(0, 4, 30)
    maps = torch.nn.functional.conv2d(image, kernel[:, None], padding=12)
    record = Record(
        target,
        ("F150W",),
        torch.zeros(1, 2, n, n),
        torch.zeros(1, 2, 2, n, n),
        kernel[None],
        (1,),
    )
    variance = torch.full((1, n, n), 1e-2)
    seen = Seen(maps[:, 0], variance, torch.ones(1), torch.empty(0), torch.empty(0))
    sky = complete(seen, record)
    inside = ..., slice(16, -16), slice(16, -16)
    first, other = (sky.mean - maps)[inside][0].abs()
    assert bool((first**2 < 4 * wrong(sky)[0][inside]).all())
    assert float(other.norm() / maps[0, 1][inside].norm()) < 0.06
    assert torch.equal(sky.variance, variance)


def test_the_last_step_is_as_long_as_it_should_be_and_knows_its_error(
    tmp_path, monkeypatch
):
    """The rule and the solve err by themselves, with variances that depend on what the network is told."""
    torch.manual_seed(0)
    hidden, count = 4, 60_000
    told = torch.randn(count, NUMBERS + hidden + ABOUT)
    least = torch.exp(torch.randn(count))
    both = least * torch.exp(torch.stack([told[:, 0], -told[:, 0]]))
    information = 4 * torch.rand(2, count) / both.amin(0)
    rule, solve = both.sqrt() * torch.randn(2, count)
    noise = torch.randn(2, count) / information.sqrt()
    row = {"told": told, "least": least, "information": information, "class": 2}
    row |= {"rule": rule + noise, "solve": solve + noise}
    torch.save([row], tmp_path / "rows.pt")
    monkeypatch.setattr(sure, "STEPS", 600)
    out = tmp_path / "sure.pt"
    sure.learn(argparse.Namespace(rows=[tmp_path / "rows.pt"], out=out))
    share, stated = load_sure(out)(told, least)
    best, error2 = both[0] / both.sum(0), both.prod(0) / both.sum(0)
    for part in (told[:, 0] < -1, told[:, 0].abs() < 1, told[:, 0] > 1):
        assert float((share - best)[part].abs().mean()) < 0.05
        ratio = float((stated / error2)[part].log().mean().exp())
        assert ratio == pytest.approx(1, abs=0.15)


def test_only_exposures_that_see_a_square_are_scored_on_it(opened):
    about, filters = opened
    f, plane = filters["F277W"], filters["F277W"].exposures[0].wcs.plane
    half = replace(  # as one of Hubble's two chips
        f.exposures[1],
        data=f.exposures[1].data[:192],
        variance=f.exposures[1].variance[:192],
        mask=f.exposures[1].keep[:192],
        wcs=score.Lattice(f.exposures[1].wcs.place[:, :7], plane),
    )
    two = replace(f, exposures=[f.exposures[0], half])
    turned = np.array([[math.cos(0.3), -math.sin(0.3)], [math.sin(0.3), math.cos(0.3)]])
    below, above = (tuple(turned @ (0.0, y)) for y in (-5.0, 5.0))
    assert score.covering(two, score.square(about, 0.05, 6.0, below)) == [0, 1]
    assert score.covering(two, score.square(about, 0.05, 6.0, above)) == [0]


def test_every_sky_is_scored_with_the_filters_that_made_it(opened, monkeypatch):
    about, filters = opened
    monkeypatch.setattr(score, "ITERATIONS", (5,))
    monkeypatch.setattr(score, "WIDTHS", (1.0,))
    monkeypatch.setattr(score, "is_hubble", lambda band: band == "F150W")
    target = score.square(about, 0.03, 4.0, (1.0, -2.0))
    made = {b: [0] for b in filters}
    found = {}
    for name, sky in score.skies(OneRule(8).eval(), None, filters, made, target):
        assert sky.mean.shape[0] == len(sky.bands) == len(sky.kernel)
        found.setdefault(name, []).extend(sky.bands)
        check = score.Check(filters[sky.bands[0]], [4, 5], target, 1.0)
        assert sum(check(score.only(sky, sky.bands[0]))["pixels"]) > 500
    assert all(sorted(bands) == ["F150W", "F277W"] for bands in found.values())
    assert next(iter(found)) == "shown"
    assert {"rule", "rule, one telescope", "rule, one filter", "positive 5"} < set(
        found
    )
    brief = score.skies(OneRule(8).eval(), None, filters, made, target, brief=True)
    assert [name for name, _ in brief] == ["shown", "rule", "rule, last solve"]


def test_a_power_law_takes_its_slope_from_filters_that_do_not_overlap():
    names = ("F115W", "F150W", "IR F160W", "F277W")
    light = [score.FILTERS[b][0] ** -2.0 for b in names]
    light[1] *= (
        1.3  # with F160W, which overlaps it, this would give a slope of -13, not -2
    )
    target = grid(RA, DEC, 0.05, 0.8)
    mean = torch.tensor(light)[:, None, None, None].expand(-1, 1, 16, 16)
    kernel = torch.zeros(4, 1, 9, 9)
    kernel[:, :, 4, 4] = 1
    fwhm = dict.fromkeys(names, 0.1)

    def guess(band: str, *others: str) -> dict[str, torch.Tensor]:
        b = [names.index(n) for n in (*others, band)]
        sky = Sky(target, (*others, band), mean[b], None, kernel[b])
        return dict(score.laws(sky, band, fwhm, 1e-6))

    told = guess("F277W", "F115W", "F150W", "IR F160W")["power law"]
    torch.testing.assert_close(told, mean[3, 0])
    assert "power law" not in guess("F277W", "F150W", "IR F160W")
    mean = mean.clone()
    mean[0] = 1e30
    told = guess("F277W", "F115W", "IR F160W")["power law"]
    assert (told**2).isfinite().all()


def test_the_summary_holds_the_rule_against_the_best_classical_sky(tmp_path):
    """Each class has its own best one, a class with few pixels has none, and three constants give the best constant."""
    pixels = np.array([1000, 1000, 1000, 1000, 1000, 10])
    light2 = 100 * pixels
    errors = {
        "rule, last solve": [1, 2, 3, 4, 5, 6],
        "rule": [1, 1, 1, 1, 1, 1],
        "coadd 1.0": [2, 2, 2, 8, 8, 1],
        "positive 10": [4, 1, 6, 2, 10, 1],
        # a constant times another filter: 100 - 120 c + 50 c**2, which is least, 28, at c = 1.2
        "constant 0, filter not given": [100] * 6,
        "constant 1, filter not given": [30] * 6,
        "constant 2, filter not given": [60] * 6,
        "rule, filter not given": [25] * 6,
    }
    rows = []
    for sky, error in errors.items():
        sums = {k: pixels.tolist() for k in summary.ROWS}
        sums |= {"error2": (pixels * error).tolist(), "light2": light2.tolist()}
        where = {"field": "f001", "band": "F200W", "given": 1, "sky": sky}
        halves = {
            k + way: [v / 2 for v in values]
            for k, values in sums.items()
            for way in ("", summary.SHOWN)
        }
        rows += [where | halves] * 2  # two squares of the field
    path = tmp_path / "scores.json"
    path.write_text(json.dumps(rows))
    ((_, sums),) = summary.read([path]).items()
    best = summary.best(sums, "coadd", "positive")
    np.testing.assert_allclose(best, [2, 1, 2, 2, 8, np.nan])
    ratio = summary.ratio(summary.error2(sums, "rule, last solve"), best)
    np.testing.assert_allclose(ratio, [0.5, 2, 1.5, 2, 0.625, np.nan])
    assert summary.won([ratio]) == [
        "1 of 1",
        "0 of 1",
        "0 of 1",
        "0 of 1",
        "1 of 1",
        "0 of 0",
    ]
    constant = summary.relative(sums, "best constant")
    np.testing.assert_allclose(constant, [0.28**0.5] * 5 + [np.nan])
    np.testing.assert_allclose(summary.relative(sums, "rule")[:5], 0.5)
    kept = summary.behind([path])
    assert [r["classes"] for r in kept] == ["light there is", "light shown"]
    assert kept[0]["best coadd"] == [2, 2, 2, 8, 8, None]


def test_all_the_steps_from_exposures_to_a_sky(opened):
    about, filters = opened
    torch.manual_seed(0)
    rule, target = score.rule_for(OneRule(8).eval(), filters), None
    target = score.square(about, 0.03, 6.0, (1.0, -2.0))
    exposures = [e for f in filters.values() for e in f.exposures[:3]]
    blurs = [score.empty(e) for f in filters.values() for e in f.exposures]
    first, final, record, seen = finish(exposures, blurs, target, rule)
    again = finish(exposures, blurs, target, rule, sure.Sure(8))[1]
    assert first.bands == final.bands == ("F150W", "F277W")
    # the last solve goes towards the exposures from wherever the rule was
    assert float(record.chi2(final).sum()) < float(record.chi2(first).sum())
    # before it learns, the net takes an eighth of the step, and states the variance of the formula and half a percent of
    # the light
    share = 1 / (1 + math.exp(2))
    some = torch.lerp(first.mean, final.mean, share)
    assert torch.allclose(again.mean, some, atol=1e-6)
    light = 0.005 * final.mean[:, 0]
    assert torch.allclose(again.variance, final.variance + light**2, rtol=1e-3)
    assert seen.hidden.shape == (2, 8, *target.shape)
