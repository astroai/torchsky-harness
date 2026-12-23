"""The transforms of ``torchsky.sphere.compat`` against healpy on random maps.

Every case draws its own nside, lmax and mmax, uses all orders, and masks some pixels.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

hp = pytest.importorskip("healpy")

from torchsky.sphere import alm2lonlat_spin, compat  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore")


class Case:
    def __init__(self, seed: int) -> None:
        self.rng = rng = np.random.default_rng(seed)
        self.nside = 2 ** int(rng.integers(1, 5))
        self.npix = 12 * self.nside**2
        self.lmax = int(rng.integers(3, 3 * self.nside))
        self.mmax = self.lmax if seed % 2 else int(rng.integers(0, self.lmax + 1))
        self.band = {"lmax": self.lmax, "mmax": self.mmax}
        self.maps = rng.normal(size=(3, self.npix))
        self.maps[:, rng.integers(0, self.npix, self.npix // 10)] = hp.UNSEEN

    def alm(self, spin: int = 0, mmax: int | None = None) -> np.ndarray:
        mmax = self.mmax if mmax is None else mmax
        size = hp.Alm.getsize(self.lmax, mmax)
        alm = self.rng.normal(size=(3, size)) + 1j * self.rng.normal(size=(3, size))
        alm[:, : self.lmax + 1] = alm[:, : self.lmax + 1].real
        degree = np.concatenate([np.arange(m, self.lmax + 1) for m in range(mmax + 1)])
        alm[:, degree < spin] = 0.0
        return alm


@pytest.fixture(params=range(12))
def case(request) -> Case:
    return Case(request.param)


def _close(ours, theirs, tolerance: float = 1e-10) -> None:
    ours = np.asarray(torch.stack(tuple(ours)) if isinstance(ours, tuple) else ours)
    theirs = np.asarray(theirs)
    assert ours.shape == theirs.shape
    np.testing.assert_allclose(
        ours, theirs, rtol=0, atol=tolerance * np.abs(theirs).max()
    )


def test_analysis_with_gaps_cuts_and_iterations(case: Case) -> None:
    maps = torch.as_tensor(case.maps)
    for count, cut in ((0, 0.0), (2, 0.0), (3, 25.0), (1, 40.0)):
        options = {**case.band, "iter": count, "gal_cut": cut}
        _close(compat.map2alm(maps, **options), hp.map2alm(case.maps, **options))
        _close(compat.anafast(maps[0], **options), hp.anafast(case.maps[0], **options))


def test_smoothing_keeps_the_gaps(case: Case) -> None:
    options = {**case.band, "fwhm": 0.2, "iter": 1}
    ours = compat.smoothing(torch.as_tensor(case.maps), **options).numpy()
    theirs = hp.smoothing(case.maps, **options)
    gaps = theirs == hp.UNSEEN
    assert (gaps == (ours == hp.UNSEEN)).all() and gaps.any()
    _close(ours[~gaps], theirs[~gaps])


def test_least_squares_analysis(case: Case) -> None:
    case.maps[case.maps == hp.UNSEEN] = 0.0
    # healpy fits all orders whatever mmax it is given.
    options = {"lmax": case.lmax, "mmax": case.lmax, "tol": 1e-12, "maxiter": 200}
    alm, residual, _ = hp.map2alm_lsq(case.maps, **options)
    got, ours, _ = compat.map2alm_lsq(torch.as_tensor(case.maps), **options)
    assert ours == pytest.approx(residual, rel=1e-9)
    _close(
        hp.alm2map(got.numpy(), case.nside),
        hp.alm2map(np.asarray(alm), case.nside),
        1e-7,
    )


@pytest.mark.parametrize("spin", [1, 2, 3])
def test_spin_fields_on_pixels_and_at_points(case: Case, spin: int) -> None:
    pair = case.alm(spin)[1:]
    expected = hp.alm2map_spin(list(pair), case.nside, spin, case.lmax, case.mmax)
    tensors = tuple(torch.as_tensor(pair))
    _close(compat.alm2map_spin(tensors, case.nside, spin, **case.band), expected)
    lon, lat = hp.pix2ang(case.nside, np.arange(case.npix), lonlat=True)
    points = torch.as_tensor(lon), torch.as_tensor(lat)
    _close(alm2lonlat_spin(tensors, spin, *points, **case.band), expected)


@pytest.mark.parametrize("eulertype", ["ZYX", "X", "Y"])
def test_rotators(case: Case, eulertype: str) -> None:
    alm = case.alm(2, mmax=case.lmax)
    for coord, inverse in ((None, False), ("GC", False), ("CE", True)):
        rot = tuple(case.rng.uniform(-200.0, 200.0, 3))
        options = {"rot": rot, "coord": coord, "inv": inverse, "eulertype": eulertype}
        ours, theirs = compat.Rotator(**options), hp.Rotator(**options)
        # The systems of coordinates agree to 0.03 arcsec.
        tolerance = 1e-10 if coord is None else 2e-7
        _close(ours.mat, theirs.mat, tolerance)
        _close(
            ours.rotate_alm(torch.as_tensor(alm)),
            theirs.rotate_alm(alm),
            tolerance * case.lmax,
        )
