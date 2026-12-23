"""Check 0b of onesky.md 11.1: does the floor on item sizes explain compact sources 0.10 arcsec wide? Reads saved fits; fits nothing.

    python check0b.py --fits RUN1,RUN2 --out OUT [--runs-root /arc/projects/ots/adass2026/onesky_v3]

Runs on CANFAR with the job script (PY=check0b_v1.py, SCORE=0); the other arguments the job script passes are accepted and ignored.

What is written to <out>/check0b_<run>.npz, per saved fit:
* the mean kernel of every filter on a grid of 2 milliarcseconds out to 0.4 arcsec: exp(l(v, h)) at the filter's mean code, each
  wavelength node normalised to unit sum over the grid, then averaged over the nodes; evaluated at v / s when the common dilation s
  of the blur gauge is active (s is saved);
* the items: position, the two widths and the angle, the sum of the spectral coefficients (a proxy for brightness; no unit is
  claimed), the seeding level; and the floor and the pitch of the sky.

Stated limits: the kernel is the mean one of a filter (no exposure code, no position on the detector); its normalisation is that of
the 0.8 arcsec window, not of the whole kernel. Nothing here says how the renderer combines an item's width with the kernel.
"""

import argparse
import os

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fits", required=True)
    ap.add_argument("--runs-root", default="/arc/projects/ots/adass2026/onesky_v3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--half", type=float, default=0.4)
    ap.add_argument("--step", type=float, default=0.002)
    for ignored in ("--field", "--split", "--splits", "--method-name", "--protocol-root", "--svo-cache"):
        ap.add_argument(ignored, default="")
    a = ap.parse_args()

    from torchsky.map.exposure_fit import SkyFit
    from torchsky.map.exposure_fit._skyfit import _module_state

    n = int(round(2 * a.half / a.step)) + 1
    g = torch.linspace(-a.half, a.half, n, dtype=torch.float64)
    V0, V1 = torch.meshgrid(g, g, indexing="xy")
    for run in a.fits.split(","):
        path = os.path.join(a.runs_root, run, "fit")
        try:
            fit = SkyFit.load(path, device=a.device)
        except Exception as err:  # a fit made by code the tarball does not hold: say so and go on
            print(f"{run}: could not be loaded ({type(err).__name__}: {err})", flush=True)
            continue
        model = fit.operator
        cfg, sky = model.cfg, model.sky
        out = {"bands": np.array(list(fit.bands)), "grid": g.numpy(), "floor": sky.floor, "pitch": sky.pitch}
        with _module_state(domain=fit._domain(), item_chunk=cfg.item_chunk), torch.no_grad():
            dil = model.dilation()
            s = 1.0 if dil is None else float(dil)
            us = torch.stack([V0, V1], -1).reshape(-1, 2).to(model.dev, next(model.net.parameters()).dtype)
            feats = model.net.enc(us / s)
            for i, band in enumerate(fit.bands):
                try:
                    lg = model.net(feats, model.mean_codes(i))  # (Q, P)
                except Exception as err:
                    print(f"{run} {band}: no kernel ({type(err).__name__}: {err})", flush=True)
                    continue
                k = torch.softmax(lg.double(), -1).mean(0).reshape(n, n)
                out[f"k_{band}"] = k.cpu().numpy().astype(np.float32)
            w = sky.widths(0)
            lc = sky.log_coeffs(0) if hasattr(sky, "log_coeffs") else sky.lc[0]
            out.update(pos=sky.pos[0].cpu().numpy(), widths=w.cpu().numpy(), ang=sky.ang[0].cpu().numpy(),
                       coef_sum=torch.exp(lc.double()).sum(-1).cpu().numpy(), level=sky.level.cpu().numpy(), dilation=s,
                       blur_floor=float(getattr(cfg, "blur_floor", 0.0)))
        np.savez_compressed(os.path.join(a.out, f"check0b_{run}.npz"), **out)
        wn = w.cpu().numpy()
        at = float((wn.max(1) < 1.05 * sky.floor).mean())
        print(f"{run}: {len(fit.bands)} filters, {wn.shape[0]} items, floor {1e3 * sky.floor:.1f} mas, pitch {1e3 * sky.pitch:.1f} mas, "
              f"dilation {s:.3f}, share of items within 5% of the floor on both axes {at:.3f}", flush=True)


if __name__ == "__main__":
    main()
