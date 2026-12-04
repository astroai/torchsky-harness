"""Tests of the learned continuous rest-frame spectra and the population fit (learned_rest_frame.py)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from learned_rest_frame import (  # noqa: E402
    LearnedRestFrameSpectra,
    PopulationFitConfig,
    ShiftGauge,
    WhitenedSystem,
    atom_responses,
    batched_nnls_quadratic,
    cross_fit_anchored,
    fit_population,
    grid_sweep,
    system_chi2,
)
from rest_frame_spectra import BandpassSet  # noqa: E402
from sim_rest_frame import make_sim_field  # noqa: E402
from smacs_templates import make_smacs_four_latent_spectral_model  # noqa: E402


def test_batched_nnls_matches_scipy():
    from scipy.optimize import nnls

    rng = np.random.default_rng(1)
    B, K = 200, 4
    A = rng.normal(size=(B, 12, K))
    y = rng.normal(size=(B, 12)) + 0.5
    Q = torch.as_tensor(np.einsum("brk,brj->bkj", A, A))
    b = torch.as_tensor(np.einsum("brk,br->bk", A, y))
    w, q = batched_nnls_quadratic(Q, b)
    for i in range(B):
        ws, rn = nnls(A[i], y[i])
        assert np.allclose(w[i].numpy(), ws, atol=1e-8)
        assert math.isclose(
            float(q[i]) + float(y[i] @ y[i]), rn * rn, rel_tol=1e-8, abs_tol=1e-9
        )


@pytest.mark.parametrize("param", ["direct", "field"])
def test_from_templates_keeps_band_fluxes(param):
    """The learnable copy of the hand-typed templates gives the same broadband colours (to < 2 %)."""
    hand = make_smacs_four_latent_spectral_model()
    model = LearnedRestFrameSpectra.from_templates(hand, parameterization=param)
    lo, hi = math.log(0.72), math.log(11.5)
    ln_lam = torch.linspace(lo, hi, 1024, dtype=torch.float64)
    d = torch.full_like(ln_lam, (hi - lo) / 1023)
    edges = [
        (0.795, 1.005),
        (1.331, 1.668),
        (1.755, 2.227),
        (2.423, 3.132),
        (3.881, 4.982),
        (9.02, 10.89),
    ]
    rows = []
    for a, b in edges:
        t = torch.sigmoid((ln_lam - math.log(a)) / 0.004) * torch.sigmoid(
            (math.log(b) - ln_lam) / 0.004
        )
        rows.append(t / (t * d).sum())
    bp = BandpassSet(
        ln_lam=ln_lam,
        d_ln_lam=d,
        trans=torch.stack(rows),
        names=[str(e) for e in edges],
    )
    z = torch.linspace(0.0, 2.0, 21, dtype=torch.float64)
    with torch.no_grad():
        S_h = hand.channel_response(bp, z)
        S_m = model.channel_response(bp, z)
    rel = (S_m - S_h).abs() / S_h.abs().amax(-1, keepdim=True)
    assert float(rel.max()) < 0.02, float(rel.max())
    assert float(model.roughness()) < 1e-2


def test_shift_gauge_measures_a_shift():
    model = LearnedRestFrameSpectra.from_templates(
        make_smacs_four_latent_spectral_model()
    )
    gauge = ShiftGauge.from_model(model)
    assert np.allclose(gauge.shift_equivalent(model), 0.0, atol=1e-12)
    with torch.no_grad():
        nc = model.n_cont
        lg = model.latent_logits[:, :nc].clone()
        # shift every continuum by two kernel spacings (u -> u + 2 du)
        model.latent_logits[:, 2:nc] = lg[:, : nc - 2]
    sh = gauge.shift_equivalent(model)
    assert np.allclose(sh, 2 * model.spacing_ln, rtol=0.1)


@pytest.fixture(scope="module")
def small_sim():
    return make_sim_field(
        n_atoms=14,
        n_cluster=6,
        n_star=2,
        n_spx_train=24,
        n_spx_held=6,
        seed=3,
        n_grid=512,
    )


def test_grid_sweep_never_increases_chi2(small_sim):
    sim = small_sim
    sys_tr = WhitenedSystem.from_normal_eqs(sim.train, sim.d_ln_lam)
    model = make_smacs_four_latent_spectral_model()
    kw = dict(ln_lam=sim.ln_lam, d_ln_lam=sim.d_ln_lam, ref_rest=sim.ref_rest)
    N = sys_tr.n_atoms
    z = torch.zeros(N, dtype=torch.float64)
    tau = torch.zeros(N, dtype=torch.float64)
    w = torch.zeros((N, 4), dtype=torch.float64)
    last = float(system_chi2(model, sys_tr, z, tau, w, **kw).sum())
    for _ in range(2):
        z, tau, w, _moved = grid_sweep(
            model,
            sys_tr,
            z,
            tau,
            w,
            z_grid=np.linspace(0, 2.5, 51),
            tau_grid=np.array([0.0, 0.5]),
            **kw,
        )
        now = float(system_chi2(model, sys_tr, z, tau, w, **kw).sum())
        assert now <= last * (1 + 1e-10)
        last = now
    assert (w >= 0).all()


def test_system_matches_direct_residual(small_sim):
    """Whitened loss differences equal pixel chi2 differences (same algebra as the joint operator)."""
    sim = small_sim
    sys_tr = WhitenedSystem.from_normal_eqs(sim.train[:3], sim.d_ln_lam)
    model = sim.truth
    kw = dict(ln_lam=sim.ln_lam, d_ln_lam=sim.d_ln_lam, ref_rest=sim.ref_rest)
    z = torch.as_tensor(sim.z)
    tau = torch.as_tensor(sim.tau)
    w = torch.as_tensor(sim.w)
    with torch.no_grad():
        S = atom_responses(model, sys_tr, z, tau, **kw)
        f = sys_tr.fluxes(S, w).numpy()
    for e, eq in enumerate(sim.train[:3]):
        fe, fe2 = f[:, e], 1.1 * f[:, e]
        lw = lambda v: float(np.sum((eq.L_factor @ v - eq.y_target) ** 2))  # noqa: E731
        quad = lambda v: float(v @ eq.G @ v - 2 * eq.b @ v)  # noqa: E731
        assert lw(fe2) - lw(fe) == pytest.approx(quad(fe2) - quad(fe), rel=1e-6)


def test_polish_returns_its_best_state(small_sim):
    """A too-large template rate makes Adam overshoot; the polish still never ends above where it started."""
    from learned_rest_frame import ShiftGauge, polish

    sim = small_sim
    tr = WhitenedSystem.from_normal_eqs(sim.train, sim.d_ln_lam)
    kw = dict(ln_lam=sim.ln_lam, d_ln_lam=sim.d_ln_lam, ref_rest=sim.ref_rest)
    model = LearnedRestFrameSpectra.from_templates(
        make_smacs_four_latent_spectral_model()
    )
    N = tr.n_atoms
    z = torch.as_tensor(sim.z)
    tau = torch.as_tensor(sim.tau)
    w = torch.full((N, 4), float(np.median(sim.w.sum(1))) / 4, dtype=torch.float64)
    cfg = PopulationFitConfig(polish_steps=40, lr_template=0.5, lr_atoms=0.2)
    zp, tp, wp, rec = polish(
        model,
        tr,
        z,
        tau,
        w,
        cfg=cfg,
        learn_templates=True,
        gauge=ShiftGauge.from_model(model),
        **kw,
    )
    assert rec["objective_end"] == pytest.approx(rec["objective_best"], rel=1e-9)
    assert rec["objective_end"] <= rec["objective_start"]


def test_neighbour_field_keeps_the_scored_sources():
    a = make_sim_field(
        n_atoms=8,
        n_cluster=3,
        n_star=1,
        n_spx_train=4,
        n_spx_held=2,
        seed=5,
        n_grid=256,
    )
    b = make_sim_field(
        n_atoms=8,
        n_cluster=3,
        n_star=1,
        n_spx_train=4,
        n_spx_held=2,
        seed=5,
        n_grid=256,
        n_hidden=20,
    )
    c = make_sim_field(
        n_atoms=8,
        n_cluster=3,
        n_star=1,
        n_spx_train=4,
        n_spx_held=2,
        seed=5,
        n_grid=256,
        n_hidden=20,
        fit_hidden=True,
    )
    assert np.allclose(a.z, b.z) and np.allclose(a.w, b.w) and len(b.z) == 8
    assert len(c.z) == 28 and c.is_primary.sum() == 8 and np.allclose(c.z[:8], a.z)
    assert b.train[0].G.shape == (8, 8) and c.train[0].G.shape == (28, 28)
    # the neighbours' light is in the data: the same pixels, a different target
    assert not np.allclose(a.train[0].b, b.train[0].b)


def test_anchored_learning_removes_the_template_bias(small_sim):
    """Frozen hand-typed templates bias the z = 0.39 cluster high (bump too blue); learning the templates with
    cross-fitted anchors removes most of it on members it never saw, and lowers the held-out chi2."""
    sim = small_sim
    tr = WhitenedSystem.from_normal_eqs(sim.train, sim.d_ln_lam)
    ho = WhitenedSystem.from_normal_eqs(sim.heldout, sim.d_ln_lam)
    kw = dict(ln_lam=sim.ln_lam, d_ln_lam=sim.d_ln_lam, ref_rest=sim.ref_rest)
    common = dict(
        rounds=3, polish_steps=150, verbose=False, z_grid=np.linspace(-0.02, 2.5, 64)
    )
    frozen = fit_population(
        make_smacs_four_latent_spectral_model(),
        tr,
        cfg=PopulationFitConfig(learn_templates=False, **common),
        **kw,
    )
    gal = np.flatnonzero(~sim.is_star)
    known = {int(i): float(sim.z[i]) for i in gal}
    cf = cross_fit_anchored(
        lambda: LearnedRestFrameSpectra.from_templates(
            make_smacs_four_latent_spectral_model()
        ),
        tr,
        known,
        cfg=PopulationFitConfig(learn_templates=True, gauge=0.0, **common),
        log=lambda *_: None,
        **kw,
    )
    cl = sim.is_cluster
    dz_f = np.median((frozen["z"].numpy()[cl] - sim.z[cl]) / (1 + sim.z[cl]))
    dz_l = np.median((cf["z"].numpy()[cl] - sim.z[cl]) / (1 + sim.z[cl]))
    assert abs(dz_l) < abs(dz_f)
    f0 = cf["fits"][0]
    ho_f = float(
        system_chi2(
            make_smacs_four_latent_spectral_model(),
            ho,
            frozen["z"],
            frozen["tau"],
            frozen["w"],
            **kw,
        ).sum()
    )
    ho_l = float(system_chi2(f0["model"], ho, f0["z"], f0["tau"], f0["w"], **kw).sum())
    assert ho_l < ho_f


def test_atom_responses_of_a_subset(small_sim):
    sim = small_sim
    tr = WhitenedSystem.from_normal_eqs(sim.train, sim.d_ln_lam)
    kw = dict(ln_lam=sim.ln_lam, d_ln_lam=sim.d_ln_lam, ref_rest=sim.ref_rest)
    z = torch.as_tensor(sim.z)
    tau = torch.as_tensor(sim.tau)
    idx = torch.tensor([5, 0, 3])
    with torch.no_grad():
        full = atom_responses(sim.truth, tr, z, tau, **kw)
        part = atom_responses(sim.truth, tr, z, tau, **kw, idx=idx)
    assert torch.allclose(part, full[idx], rtol=1e-12, atol=0)


def test_polish_revives_a_zero_weight_atom_and_keeps_z_in_bounds(small_sim):
    """An atom entering the polish at zero weight comes back (projected steps on a Fisher flux scale); z stays
    inside its bounds."""
    from learned_rest_frame import polish

    sim = small_sim
    tr = WhitenedSystem.from_normal_eqs(sim.train, sim.d_ln_lam)
    kw = dict(ln_lam=sim.ln_lam, d_ln_lam=sim.d_ln_lam, ref_rest=sim.ref_rest)
    model = make_smacs_four_latent_spectral_model()
    z = torch.as_tensor(sim.z).clone()
    tau = torch.as_tensor(sim.tau).clone()
    w = torch.as_tensor(sim.w).clone()
    n = int(np.argmax(sim.w.sum(1)))
    w[n] = 0.0
    z[0] = 0.0  # on the lower bound below: the descent must not push it outside
    cfg = PopulationFitConfig(polish_steps=150, z_bounds=(0.0, 6.0), lr_atoms=0.05)
    zp, tp, wp, rec = polish(
        model, tr, z, tau, w, cfg=cfg, learn_templates=False, gauge=None, **kw
    )
    # steps are a fraction of the atom's 1-sigma flux: it climbs many sigma (the grid sweep makes large moves)
    from learned_rest_frame import flux_scale

    with torch.no_grad():
        sig = flux_scale(tr, atom_responses(model, tr, z, tau, **kw))
    assert float(wp[n].sum()) > 10 * float(sig[n])
    assert float(zp.min()) >= 0.0 and float(zp.max()) <= 6.0
    assert (tp >= 0).all() and (wp >= 0).all()
    assert rec["objective_end"] <= rec["objective_start"]
