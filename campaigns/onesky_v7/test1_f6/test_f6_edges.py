"""FreeFormFFTF6 at the edges of its padded grid: atoms outside an exposure's cutout.

The renderer places atoms on a periodic grid padded by pad_nat native pixels. A multi-exposure scene has
atoms that one exposure does not cover (another exposure sees them), often by hundreds of pixels; wrapped
periodically, their light came back into the image as ghosts on the opposite side (real SMACS v5, 13 Dec
2026: 75 % of an off-cutout atom's flux inside a NIRCam cutout). Off-grid stencil points are now dropped,
which is exact because the compact PSF kernel is no longer than the padding, and an atom that straddles the
grid edge stays on the finest pyramid level, where that cut does not ring.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_V7 = Path(__file__).resolve().parents[1]
for _d in ("test1_f6", "test2_solver"):
    if str(_V7 / _d) not in sys.path:
        sys.path.insert(0, str(_V7 / _d))

from candidate_b_freeform import FreeFormFFTF6  # noqa: E402
from psf_models import make_gaussian_optical_psf  # noqa: E402

H, W = 60, 80


def _op(pad: int | None = None) -> FreeFormFFTF6:
    basis = make_gaussian_optical_psf(sigma_pix=1.0, oversample=4, half_native=5)
    return FreeFormFFTF6(basis, H, W, pad_native=pad, device="cpu")


def _render(op: FreeFormFFTF6, xy, cov) -> torch.Tensor:
    p = torch.as_tensor(np.asarray(xy, np.float64)).reshape(-1, 2)
    C = torch.as_tensor(np.asarray(cov, np.float64)).reshape(-1, 2, 2)
    S = torch.zeros((p.shape[0], op.Q1), dtype=op.dtype)
    S[:, 0] = 1.0
    return op.forward(p, C, S)


def _cov(var: float, e: float = 0.0) -> np.ndarray:
    return np.array([[var * (1 + e), 0.3 * var * e], [0.3 * var * e, var * (1 - e)]])


# far outside the cutout on every side, point-like and extended (coarse pyramid levels)
FAR = [
    ((-60.0, 30.0), 0.0),
    ((-300.0, 30.0), 0.0),
    ((W + 50.0, 20.0), 0.0),
    ((40.0, -90.0), 0.0),
    ((40.0, H + 200.0), 0.0),
    ((-150.0, -150.0), 0.0),
    ((-100.0, 30.0), 100.0),
    ((40.0, H + 120.0), 64.0),
    ((-250.0, 30.0), 400.0),
]


@pytest.mark.parametrize("xy,var", FAR)
def test_atoms_far_outside_the_cutout_render_nothing(xy, var):
    op = _op()
    img = _render(op, xy, _cov(var, 0.3))
    # before the fix, e.g. (-60, 30) wrapped to a full-flux ghost at x ~ 68
    assert float(img.abs().max()) < 1e-12


# near or across the edge: the in-image pixels equal a render on a grid padded so far that nothing is cut
EDGE = [
    ((-3.0, 30.0), 0.0),
    ((2.5, 30.2), 0.0),
    ((W + 4.0, 10.0), 0.0),
    ((-12.0, 30.0), 25.0),
    ((-20.0, 25.0), 64.0),
    ((40.0, -18.0), 49.0),
    ((-30.0, -30.0), 225.0),
    ((-45.0, 30.0), 400.0),
    ((40.0, 30.0), 400.0),  # larger than the cutout and its padding
]


@pytest.mark.parametrize("xy,var", EDGE)
def test_atoms_across_the_edge_match_a_wide_padding(xy, var):
    img = _render(_op(), xy, _cov(var, 0.2))
    ref = _render(_op(pad=200), xy, _cov(var, 0.2))
    # an edge atom is rendered on the finest grid, the wide-padding reference on a coarse one: they agree to
    # the renderer's own accuracy (~1e-5 of the peak here; its gate is 1e-3), and before the fix the
    # half-grid stencil cap cut a large atom by up to 10 %
    scale = max(float(ref.abs().max()), 1e-300)
    assert float((img - ref).abs().max()) <= 1e-4 * scale
    assert abs(float(img.sum()) - float(ref.sum())) <= 1e-5 * max(
        abs(float(ref.sum())), 1e-12
    )


def test_adjoint_and_coordinate_gradients_with_off_grid_atoms():
    op = _op()
    rng = np.random.default_rng(3)
    xy = np.array(
        [
            [40.0, 30.0],
            [-60.0, 30.0],
            [-12.0, 30.0],
            [-45.0, 30.0],
            [W + 50.0, 20.0],
            [20.0, H + 3.0],
        ]
    )
    cov = np.stack([_cov(v, 0.2) for v in (0.0, 0.0, 25.0, 400.0, 9.0, 4.0)])
    p = torch.as_tensor(xy)
    C = torch.as_tensor(cov)
    S = torch.as_tensor(rng.normal(size=(len(xy), op.Q1)))
    R = torch.as_tensor(rng.normal(size=(H, W)))
    lhs = float((op.forward(p, C, S) * R).sum())
    gS = op.transpose(p, C, R)
    rhs = float((gS * S).sum())
    assert abs(lhs - rhs) <= 1e-10 * max(abs(lhs), 1.0)
    gS2, gpos, _ = op.transpose_with_coords(p, C, S, R)
    assert torch.allclose(gS2, gS, rtol=1e-10, atol=1e-12)
    # an atom off the grid has no gradient; the ghost used to give it one
    assert float(gS[1].abs().max()) == 0.0 and float(gS[4].abs().max()) == 0.0
    assert float(gpos[1].abs().max()) == 0.0 and float(gpos[4].abs().max()) == 0.0


def test_padding_must_exceed_the_compact_kernel():
    basis = make_gaussian_optical_psf(sigma_pix=1.0, oversample=4, half_native=5)
    with pytest.raises(ValueError):
        FreeFormFFTF6(basis, H, W, pad_native=4, device="cpu")
