"""torchsky.experimental.scene_fit against this folder's Stage One solver, on the same simulated exposures.

    python parity_scene_fit.py            # all fields
    CASES=36src,64src python parity_scene_fit.py

Run it in an environment where torchsky is installed as the subject (pixi run -e <env> install-subject <checkout>); the lab solver and
its PSF model are imported from this folder and ../test1_f6. The fields are those of test_births_and_stop.py: point sources on a jittered
grid seen by three dithers (unit noise, pedestal 2.5) through the lab's NIRCam F090W optical PSF, rendered by the lab. scene_fit gets
the same pixels, the same PSF modes (as an optical PSFModes) and an affine projection with the lab's pixel convention (the two renderers
agree to 3e-14 on one source). Both start from an empty sky with k_sigma = 5.

Reported per field and solver: rounds, stop reason, sources found within one pixel, spurious atoms, position rms [mas], flux ratio
median and rms, and the final chi-square. Results of 21 Dec 2026: PARITY_SCENE_FIT_2026-12-21.md.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

_DIR = Path(__file__).resolve().parent
for p in (str(_DIR), str(_DIR.parent / "test1_f6")):
    if p not in sys.path:
        sys.path.insert(0, p)

from candidate_b_freeform import FreeFormFFTF6  # noqa: E402
from psf_models import make_nircam_synthetic_optical_psf  # noqa: E402
from stage1_solver import (  # noqa: E402
    ExposureSpec,
    LinearTangentWCS,
    SkyAtoms,
    Stage1Config,
    _render_exposure,
    run_stage1_solver,
)
from torchsky.experimental import scene_fit as sf  # noqa: E402
from torchsky.experimental.render import PSFModes, Renderer  # noqa: E402

S = 0.031
F64 = torch.float64
SHIFTS = ((0.0, 0.0), (0.37, -0.41), (-0.43, 0.29))
CASES = {"noise": (0, 48, 101, 60.0), "36src": (6, 64, 3, 60.0), "64src": (8, 64, 5, 60.0), "100src_faint": (10, 72, 7, 30.0)}

BASIS = make_nircam_synthetic_optical_psf(band="F090W", oversample=4, half_native=10, n_zernike_modes=0, pupil_grid=128)
PSF = PSFModes(torch.tensor(BASIS.modes[:1]), int(BASIS.oversample), False, BASIS.cutoff_cyc_per_pix)


def field(n_side, size, seed, fmin, fmax=400.0, background=2.5):
    rng = np.random.default_rng(seed)
    n = n_side * n_side
    if n:
        span = 0.5 * S * (size - 14)
        g = np.linspace(-span, span, n_side)
        gx, gy = np.meshgrid(g, g)
        pos = np.stack([gx.ravel(), gy.ravel()], -1) + rng.uniform(-0.3 * S, 0.3 * S, (n, 2))
        flux = rng.uniform(fmin, fmax, n)
    else:
        pos, flux = np.zeros((0, 2)), np.zeros(0)
    truth = SkyAtoms(pos_sky=pos, vel_sky=np.zeros((n, 2)), cov_sky=np.zeros((n, 2, 2)), is_point=np.ones(n, bool),
                     weights=flux[:, None], birth_order=np.zeros(n, np.int64))
    exps = []
    for i, (dx, dy) in enumerate(SHIFTS):
        wcs = LinearTangentWCS(H=size, W=size, pix_scale_arcsec=S, shift_pix=(dx, dy))
        e = ExposureSpec(name=f"f{i}", y=np.zeros((size, size)), mask=np.ones((size, size), bool), var0=np.ones((size, size)),
                         basis=BASIS, wcs=wcs, f6_op=FreeFormFFTF6(BASIS, size, size, oversample=3, sigma_g=0.95, dtype=F64))
        e.y = _render_exposure(truth, e, background, Stage1Config(oversample=3, sigma_g=0.95)) + rng.normal(0, 1, (size, size))
        exps.append(e)
    return exps, pos, flux


def as_scene_fit(exps):
    out = []
    for e, (dx, dy) in zip(exps, SHIFTS):
        h, w = e.y.shape
        proj = sf.AffineProjection(torch.tensor([[1 / S, 0.0], [0.0, 1 / S]], dtype=F64), torch.tensor([w / 2 + dx, h / 2 + dy], dtype=F64))
        out.append(sf.Exposure(torch.tensor(e.y), torch.tensor(e.var0), Renderer(PSF, (h, w)), proj, band=0))
    return out


def score(pos_fit, flux_fit, pos, flux):
    if len(pos) == 0 or len(pos_fit) == 0:
        return {"n": len(pos_fit), "found": 0}
    d = np.hypot(pos_fit[:, None, 0] - pos[None, :, 0], pos_fit[:, None, 1] - pos[None, :, 1])
    j, ok = d.argmin(0), d.min(0) < S
    ratio = flux_fit[j[ok]] / flux[ok]
    return {"n": len(pos_fit), "found": int(ok.sum()), "spurious": int((d.min(1) >= S).sum()),
            "pos_rms_mas": round(float(1000 * np.sqrt(np.mean(d.min(0)[ok] ** 2))), 3),
            "flux_ratio_median": round(float(np.median(ratio)), 5), "flux_ratio_rms": round(float(np.std(ratio)), 5)}


def main():
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    want = os.environ.get("CASES", ",".join(CASES)).split(",")
    for name in want:
        n_side, size, seed, fmin = CASES[name]
        exps, pos, flux = field(n_side, size, seed, fmin)
        t = time.time()
        res = run_stage1_solver(exps, Stage1Config(k_sigma=5.0, max_rounds=12))
        a = res.atoms
        lab = score(a.pos_sky, a.weights[:, 0] if a.n_atoms else np.zeros(0), pos, flux)
        print(f"[{name}] lab       rounds={res.rounds} stop={res.stopping_certificate['stop_reason']} "
              f"t={time.time() - t:.1f}s chi2={res.history[-1]['two_nll']:.1f} {lab}", flush=True)
        t = time.time()
        fit = sf.fit_scene(as_scene_fit(exps), config=sf.SceneFitConfig(k_sigma=5.0, max_rounds=12, outliers=False), n_bands=1)
        at = fit.atoms
        ts = score(at.position.detach().numpy(), at.flux.detach().numpy()[:, 0], pos, flux)
        print(f"[{name}] scene_fit rounds={len(fit.history)} stop={fit.stop_reason} t={time.time() - t:.1f}s chi2={fit.chi2:.1f} {ts}",
              flush=True)


if __name__ == "__main__":
    main()
