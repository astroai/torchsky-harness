"""Checks of the record on synthetic exposures: rotated, undersampled, masked, with a blur that varies.

Run from the torchsky checkout: ``pixi run -e test -- pytest -q <this file>``."""

from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
from sky_record import (
    Around,
    Exposure,
    Grid,
    Positive,
    Record,
    Response,
    Sky,
    calibrate,
    convolve,
    deposit,
    gather,
    infer,
    interpolate,
    predict,
)

N = 320
GRID = Grid.tan(110.8, -73.45, 0.03, (N, N))
BAND = "F277W"


def gauss(fx: float, fy: float, angle: float = 0.0, k: int = 17) -> torch.Tensor:
    o = torch.arange(-k, k + 1).double()
    y, x = torch.meshgrid(o, o, indexing="ij")
    u = x * math.cos(angle) + y * math.sin(angle)
    v = -x * math.sin(angle) + y * math.cos(angle)
    g = torch.exp(-4 * math.log(2) * ((u / fx) ** 2 + (v / fy) ** 2))
    return (g / g.sum()).float()


ROUND = gauss(4.5, 4.5)[None]
VARYING = torch.stack([ROUND[0], gauss(6, 4.5, 0.4) - ROUND[0], gauss(5, 7, -0.3) - ROUND[0]])


def sources(n: int = 60, seed: int = 0, low: float = 1.5, dex: float = 2.0):
    r = torch.Generator().manual_seed(seed)
    x, y = (torch.rand(n, generator=r) * (N - 120) + 60 for _ in range(2))
    return x, y, 10 ** (torch.rand(n, generator=r) * dex + low)


def blurred(kernel: torch.Tensor, x: torch.Tensor, y: torch.Tensor, flux: torch.Tensor) -> Sky:
    out, half = torch.zeros(len(kernel), N, N), kernel.shape[-1] // 2
    gy, gx = torch.meshgrid(torch.arange(N), torch.arange(N), indexing="ij")
    for a, b, c in zip(x, y, flux, strict=True):
        cut = tuple(slice(max(0, int(v) - half - 2), int(v) + half + 4) for v in (b, a))
        out[(slice(None), *cut)] += c * interpolate(kernel, gx[cut] - a + half, gy[cut] - b + half, 8)
    return Sky(GRID, (BAND,), out[None])


def observe(sky: Sky, kernel: torch.Tensor, n: int = 5, noise: float = 0.05, seed: int = 1) -> list[Exposure]:
    """Rotated, dithered, undersampled and masked exposures; with three modes the blur varies over each of them."""
    r, out = torch.Generator().manual_seed(seed), []
    for i in range(n):
        wcs = Grid.tan(110.8 + 2e-5 * i, -73.45 + 1e-5 * i, 0.063, (150, 150), angle_deg=17.0 * i).header
        a = torch.rand(2, generator=r) * 0.6 - 0.3

        def weights(u, v, a=a):
            return torch.stack([torch.ones(u.shape), a[0] + 0.3 * (u - 75) / 75, a[1] * (v - 75) / 75], -1)

        variance = noise**2 * (1 + torch.rand(150, 150, generator=r))
        mask = torch.rand(150, 150, generator=r) > 0.03
        response = Response(kernel, weights if len(kernel) == 3 else None)
        e = Exposure(torch.zeros(150, 150), variance, wcs, response, BAND, mask, 60000.0 + i)
        out.append(replace(e, data=predict(sky, e) + variance.sqrt() * torch.randn(150, 150, generator=r)))
    return out


def pixel_chi2(exposures: list[Exposure], sky: Sky) -> float:
    return sum(float(((e.data - predict(sky, e)) ** 2 / e.variance * e.keep).double().sum()) for e in exposures)


def test_deposit_is_the_adjoint_of_interpolate():
    r = torch.Generator().manual_seed(0)
    x, y = (torch.rand(500, generator=r) * 50 + 5 for _ in range(2))
    v, image = torch.randn(500, generator=r), torch.randn(64, 64, generator=r)
    left = (deposit(x, y, [v], (64, 64), 6)[0] * image).sum()
    assert float(left) == pytest.approx(float((v * interpolate(image, x, y, 6)).sum()), abs=1e-3)


@pytest.mark.parametrize("kernel", [ROUND, VARYING], ids=["one mode", "three modes"])
def test_record_gives_the_chi2_of_the_pixels(kernel):
    x, y, f = sources()
    truth = blurred(kernel, x, y, f)
    exposures = observe(truth, kernel)
    record = gather(exposures, GRID, sky=replace(truth, mean=0.95 * truth.mean), order=6)
    r = torch.Generator().manual_seed(5)
    trials = [
        blurred(kernel, x, y, f * 1.02),
        blurred(kernel, x + 0.03, y, f),
        blurred(kernel, x + torch.randn(60, generator=r) * 0.05, y, f * (1 + 0.02 * torch.randn(60, generator=r))),
    ]
    base = pixel_chi2(exposures, truth)
    w, d, t = record.weight[0].double(), record.data[0].double(), truth.mean[0].double()
    for trial in trials:
        step = trial.mean[0].double() - t
        from_record = torch.einsum("qpyx,qyx,pyx->", w, step, trial.mean[0].double() + t) - 2 * (d * step).sum()
        from_pixels = pixel_chi2(exposures, trial) - base
        assert float(from_record) == pytest.approx(from_pixels, rel=0.01, abs=0.5)


def test_records_add_and_subtract():
    x, y, f = sources()
    e = observe(blurred(ROUND, x, y, f), ROUND)
    whole, first, rest = gather(e, GRID), gather(e[:2], GRID), gather(e[2:], GRID)
    assert torch.allclose(whole.data, (first + rest).data, atol=1e-4 * float(whole.data.abs().max()))
    assert torch.allclose((whole - rest).weight, first.weight, atol=1e-4 * float(whole.weight.max()))
    assert whole.count == (5,) and (whole - rest).count == (2,)


def test_joint_fluxes_are_unbiased_even_with_a_wrong_sky():
    x, y, f = sources(40, seed=3, low=0.0, dex=1.5)
    truth = blurred(ROUND, x, y, f)
    ra, dec = GRID.world(x.double(), y.double())
    flux = f.double() * GRID.pitch_arcsec**2
    wrong = replace(truth, mean=0.8 * truth.mean + 0.03)  # a fifth of the light is missing, plus a pedestal
    plain, corrected = [], []
    for t in range(12):
        record = gather(observe(truth, ROUND, seed=10 + t), GRID)
        a, b = record.measure(BAND, ra, dec), record.measure(BAND, ra, dec, sky=wrong)
        plain.append((a.flux - flux) / a.error)
        corrected.append((b.flux + 0.8 * flux - flux) / b.error)
    for pulls in (torch.stack(plain), torch.stack(corrected)):
        assert abs(float(pulls.mean())) < 0.15
        assert 0.85 < float(pulls.std()) < 1.15


def test_tiles_give_the_same_fluxes_as_one_solve():
    x, y, f = sources(120, seed=4, low=0.5, dex=1.5)
    record = gather(observe(blurred(ROUND, x, y, f), ROUND), GRID)
    ra, dec = GRID.world(x.double(), y.double())
    one = record.measure(BAND, ra, dec, background=False, tile_arcsec=1e3)
    many = record.measure(BAND, ra, dec, background=False, tile_arcsec=2.0)
    assert float(((many.flux - one.flux) / one.error).abs().max()) < 0.05
    assert torch.allclose(many.error, one.error, rtol=0.01)
    dense = many.covariance.to_dense()
    assert torch.allclose(dense.diagonal().sqrt(), many.error, rtol=1e-6)


def test_calibrate_finds_the_shift_gain_and_background():
    x, y, f = sources(80, seed=6)
    truth = blurred(ROUND, x, y, f)
    exposures = observe(truth, ROUND, n=3, noise=0.02)
    bent = []
    for e in exposures:
        header = dict(e.wcs)
        header["CRVAL2"] += 0.004 / 3600
        bent.append(replace(e, data=1.03 * e.data + 0.05, variance=1.03**2 * e.variance, wcs=header))
    fixed, table = calibrate(bent, truth)
    assert torch.allclose(table["gain"], torch.full((3,), 1.03).double(), atol=5e-4)
    assert torch.allclose(table["background"], torch.full((3,), 0.05).double(), atol=1e-3)
    for a, b in zip(fixed, exposures, strict=True):
        assert abs(a.wcs["CRVAL2"] - b.wcs["CRVAL2"]) * 3600 < 2e-5  # arcsec; the header was wrong by 4e-3


def test_calibrate_finds_a_shift_of_many_pixels():
    """Two visits of one deep field disagree by 0.69 arcsec in the archive, eleven pixels: too far for Newton steps."""
    x, y, f = sources(80, seed=6)
    truth = blurred(ROUND, x, y, f)
    e = observe(truth, ROUND, n=2, noise=0.02)[1]
    header = dict(e.wcs)
    header["CRVAL2"] -= 0.69 / 3600
    fixed, _ = calibrate([replace(e, data=e.data + 0.05, wcs=header)], truth)
    assert abs(fixed[0].wcs["CRVAL2"] - e.wcs["CRVAL2"]) * 3600 < 3e-5


def test_positive_prior_beats_the_raw_mean_on_a_new_exposure():
    x, y, f = sources(low=0.0, dex=1.5)
    truth = blurred(ROUND, x, y, f)
    e = observe(truth, ROUND, n=6)
    record = gather(e[:5], GRID)
    fitted = infer(record, Positive(60))
    image, _ = record.coadd(BAND, 0.03)
    smoothed = replace(fitted, mean=image[None, None])
    assert pixel_chi2(e[5:], fitted) < pixel_chi2(e[5:], smoothed)
    assert pixel_chi2(e[5:], fitted) / float(e[5].keep.sum()) < 1.1


def test_around_solves_the_gaussian_posterior():
    """Against the dense linear system, on a patch small enough to write it out."""
    n, r = 24, torch.Generator().manual_seed(2)
    grid = Grid.tan(110.8, -73.45, 0.03, (n, n))
    kernel = gauss(3.0, 3.0, k=5)[None]
    start = Sky(grid, (BAND,), torch.rand(1, 1, n, n, generator=r), 0.1 + torch.rand(1, n, n, generator=r))
    weight = (torch.rand(n, n, generator=r) * 5 * (torch.rand(n, n, generator=r) > 0.4))[None, None, None]
    record = Record(grid, (BAND,), torch.randn(1, 1, n, n, generator=r), weight, kernel[None])
    unit = torch.eye(n * n).view(n * n, n, n)
    blur = convolve(unit, kernel[0]).reshape(n * n, -1).T.double()  # columns are the blurred unit cells
    w, d, m = (v.reshape(-1).double() for v in (weight, record.data, start.mean))
    v = start.variance.reshape(-1).double() / float((kernel**2).sum())
    v = torch.where(w > 0, v, 1e-20)  # no pixel, no correction
    delta = torch.linalg.solve(blur.T @ (w[:, None] * blur) + torch.diag(1 / v), blur.T @ (d - w * m))
    found = infer(record, Around(start, iterations=200))
    assert torch.allclose(found.mean.reshape(-1).double(), m + blur @ delta, atol=2e-4)


def test_around_corrects_a_wrong_sky_only_where_there_are_data():
    x, y, f = sources(low=2.0, dex=1.0)
    truth = blurred(ROUND, x, y, f)
    exposures = observe(truth, ROUND, n=6)
    wrong = replace(truth, mean=0.9 * truth.mean, variance=(0.1 * truth.mean[:, 0]) ** 2 + 1e-6)
    half = [replace(e, mask=e.keep & (torch.arange(150) < 75)) for e in exposures[:5]]
    sky = infer(gather(half, GRID, sky=wrong), Around(wrong))
    assert pixel_chi2(exposures[5:], sky) < 0.7 * pixel_chi2(exposures[5:], wrong)
    empty = gather(half, GRID).weight[0, 0, 0] == 0
    far = torch.nn.functional.avg_pool2d(empty[None, None].float(), 71, 1, 35)[0, 0] > 0.999
    assert bool(far.any()) and torch.allclose(sky.mean[0, 0][far], wrong.mean[0, 0][far], atol=1e-3)


def test_around_stays_bounded_at_a_saturated_core():
    """No exposure has a valid pixel at the centre of a bright star, and the starting sky is ten percent too faint."""
    truth = blurred(ROUND, torch.tensor([160.4]), torch.tensor([159.7]), torch.tensor([3e4]))
    peak = float(truth.mean.max())
    faint = replace(truth, mean=0.9 * truth.mean, variance=(0.1 * truth.mean[:, 0]) ** 2 + 1e-4)
    for saturation, allowed in ((800, 0.05), (200, 0.2)):
        exposures = [replace(e, mask=e.keep & (predict(truth, e) < saturation)) for e in observe(truth, ROUND, n=6)]
        sky = infer(gather(exposures, GRID, sky=faint), Around(faint))
        sky = infer(gather(exposures, GRID, sky=sky), Around(faint, start=sky))
        error, core = (sky.mean - truth.mean).abs() / peak, truth.mean > saturation
        assert float(error[core].max()) < allowed
        assert float(error[~core].max()) < 0.015


def test_residual_record_finds_what_changed():
    x, y, f = sources(40, seed=8)
    before = blurred(ROUND, x, y, f)
    after = blurred(
        ROUND,
        torch.cat([x, torch.tensor([150.3])]),
        torch.cat([y, torch.tensor([171.6])]),
        torch.cat([f, torch.tensor([20.0])]),
    )
    found = gather(observe(after, ROUND), GRID, sky=before).residual(before).detect(BAND, 6.0)
    gx, gy = GRID.pixel(found["ra_deg"], found["dec_deg"])
    assert found["snr"].numel() == 1
    assert float(torch.hypot(gx - 150.3, gy - 171.6)[0]) < 1.0


def test_same_algebra_gives_polarisation_maps():
    """Coefficients (1, cos 2 psi, sin 2 psi) turn the record into the I, Q, U normal equations of a polarised survey."""
    r = torch.Generator().manual_seed(2)
    x, y, _ = sources(30, seed=2)
    parts = [blurred(ROUND, x, y, torch.randn(30, generator=r) * 50).mean[0, 0] for _ in range(3)]
    truth = Sky(GRID, (BAND,), torch.stack(parts)[None])
    kernel = ROUND.expand(3, -1, -1)
    exposures = []
    for i in range(8):
        wcs = Grid.tan(110.8 + 2e-5 * i, -73.45 + 1e-5 * i, 0.03, (N, N), angle_deg=11.0 * i).header

        def weights(u, v, psi=math.pi * i / 8):
            return torch.stack(
                [torch.ones(u.shape), torch.full(u.shape, math.cos(2 * psi)), torch.full(u.shape, math.sin(2 * psi))],
                -1,
            )

        e = Exposure(torch.zeros(N, N), torch.full((N, N), 1e-4), wcs, Response(kernel, weights), BAND)
        exposures.append(replace(e, data=predict(truth, e) + 0.01 * torch.randn(N, N, generator=r)))
    record = gather(exposures, GRID)
    box = (slice(80, 240), slice(80, 240))
    w = record.weight[0][(..., *box)].permute(2, 3, 0, 1).double()
    d = record.data[0][(..., *box)].permute(1, 2, 0).double()
    solved = torch.linalg.solve(w, d[..., None])[..., 0].permute(2, 0, 1)
    error = (solved - truth.mean[0][(..., *box)]).std((1, 2))
    assert float(error.max()) < 0.02


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
