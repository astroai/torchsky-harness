"""Frozen hand-typed templates vs learned continuous rest-frame spectra on a simulated blended field.

    pixi run -e test -- python experiments/onesky_v7/test3_spectra/run_sim_learned.py --out /tmp/sim.json

Prints and writes: redshift bias and scatter (cluster members, all galaxies), outliers, held-out chi2 (unseen
F200W and held-out SPHEREx exposures) for both fits and for the truth.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from learned_rest_frame import (  # noqa: E402
    LearnedRestFrameSpectra,
    cross_fit_anchored,
    PopulationFitConfig,
    WhitenedSystem,
    fit_population,
    system_chi2,
)
from sim_rest_frame import make_sim_field  # noqa: E402
from smacs_templates import make_smacs_four_latent_spectral_model  # noqa: E402


def redshift_metrics(
    z_hat: np.ndarray, z_true: np.ndarray, sel: np.ndarray
) -> dict[str, float]:
    d = (z_hat[sel] - z_true[sel]) / (1.0 + z_true[sel])
    if d.size == 0:
        return {}
    return {
        "n": int(d.size),
        "median_dz": float(np.median(d)),
        "nmad": float(1.4826 * np.median(np.abs(d - np.median(d)))),
        "outlier_frac_0p15": float(np.mean(np.abs(d) > 0.15)),
        "median_abs_dz": float(np.median(np.abs(d))),
    }


def run(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    sim = make_sim_field(
        n_atoms=args.n_atoms,
        n_cluster=args.n_cluster,
        n_spx_train=args.n_spx,
        seed=args.seed,
        n_hidden=args.n_hidden,
        fit_hidden=args.fit_hidden,
    )
    tr = WhitenedSystem.from_normal_eqs(sim.train, sim.d_ln_lam)
    ho = WhitenedSystem.from_normal_eqs(sim.heldout, sim.d_ln_lam)
    kw = dict(ln_lam=sim.ln_lam, d_ln_lam=sim.d_ln_lam, ref_rest=sim.ref_rest)
    primary = (
        sim.is_primary if sim.is_primary is not None else np.ones(len(sim.z), bool)
    )
    gal = (
        ~sim.is_star & primary
    )  # scored galaxies: fitted faint neighbours are not scored

    def held_chi2(model, fit) -> dict[str, float]:
        c = system_chi2(model, ho, fit["z"], fit["tau"], fit["w"], **kw).numpy()
        f200 = np.array([k == "broadband" for k in ho.kinds])
        return {
            "f200w": float(c[f200].sum()),
            "spherex": float(c[~f200].sum()),
            "total": float(c.sum()),
        }

    out: dict = {"config": vars(args)}
    truth_fit = {
        "z": torch.as_tensor(sim.z),
        "tau": torch.as_tensor(sim.tau),
        "w": torch.as_tensor(sim.w),
    }
    out["truth"] = {
        "heldout_chi2": held_chi2(sim.truth, truth_fit),
        "train_chi2": float(system_chi2(sim.truth, tr, **truth_fit, **kw).sum()),
    }
    cfg_common = dict(
        rounds=args.rounds,
        polish_steps=args.steps,
        lr_template=args.lr_template,
        verbose=True,
    )
    for label in args.arms:
        t0 = time.perf_counter()
        hand = make_smacs_four_latent_spectral_model()
        learn_cfg = PopulationFitConfig(
            learn_templates=True,
            gauge=args.gauge,
            roughness=args.roughness,
            **cfg_common,
        )
        if label == "frozen":
            model = hand
            fit = fit_population(
                model,
                tr,
                cfg=PopulationFitConfig(learn_templates=False, **cfg_common),
                **kw,
            )
        elif label in ("learned", "learned_field"):
            param = "field" if label == "learned_field" else "direct"
            model = LearnedRestFrameSpectra.from_templates(hand, parameterization=param)
            fit = fit_population(model, tr, cfg=learn_cfg, **kw)
        elif label == "learned_anchored":
            # spec-z known for a random fraction of the galaxies; gauge fixed by cross-fitted anchors
            rng = np.random.default_rng(args.seed + 1)
            gidx = np.flatnonzero(gal)
            known = rng.choice(
                gidx, int(round(args.known_frac * gidx.size)), replace=False
            )
            known_z = {int(i): float(sim.z[i]) for i in known}
            cf = cross_fit_anchored(
                lambda: LearnedRestFrameSpectra.from_templates(
                    make_smacs_four_latent_spectral_model()
                ),
                tr,
                known_z,
                cfg=PopulationFitConfig(
                    learn_templates=True,
                    gauge=0.0,
                    roughness=args.roughness,
                    **cfg_common,
                ),
                **kw,
            )
            # held-out and train chi2 from refits of every atom without any anchor on each fold's learned
            # templates (fold means), so no arm's scores use spec-z; redshifts scored on the never-anchored folds
            refits = [
                fit_population(
                    f["model"],
                    tr,
                    cfg=PopulationFitConfig(learn_templates=False, **cfg_common),
                    **kw,
                )
                for f in cf["fits"]
            ]
            fit = dict(refits[0])
            fit["history"] = cf["fits"][0]["history"]
            fit["chi2_train_total"] = float(
                np.mean([r["chi2_train_total"] for r in refits])
            )
            model = cf["fits"][0]["model"]
            ho_folds = [held_chi2(f["model"], r) for f, r in zip(cf["fits"], refits)]
            zh = cf["z"].numpy()
            scored = np.zeros(len(zh), bool)
            scored[known] = True
            out[label] = {
                "cluster_scored": redshift_metrics(zh, sim.z, sim.is_cluster & scored),
                "galaxies_scored": redshift_metrics(zh, sim.z, gal & scored),
                "galaxies_unknown": redshift_metrics(zh, sim.z, gal & ~scored),
            }
        else:
            raise ValueError(label)
        zh = fit["z"].numpy() if label != "learned_anchored" else zh
        S_tr = system_chi2(model, tr, fit["z"], fit["tau"], fit["w"], **kw).numpy()
        bb_tr = np.array([k == "broadband" for k in tr.kinds])
        out.setdefault(label, {}).update(
            {
                "cluster": redshift_metrics(zh, sim.z, sim.is_cluster),
                "galaxies": redshift_metrics(zh, sim.z, gal),
                "stars_median_z": float(np.median(zh[sim.is_star]))
                if sim.is_star.any()
                else None,
                "train_chi2": fit["chi2_train_total"],
                "train_chi2_split": {
                    "broadband": float(S_tr[bb_tr].sum()),
                    "spherex": float(S_tr[~bb_tr].sum()),
                },
                "heldout_chi2": (
                    {k: float(np.mean([h[k] for h in ho_folds])) for k in ho_folds[0]}
                    if label == "learned_anchored"
                    else held_chi2(model, fit)
                ),
                "history": fit["history"],
                "wall_s": time.perf_counter() - t0,
            }
        )
        show = {k: v for k, v in out[label].items() if k not in ("history", "wall_s")}
        print(label, json.dumps(show), flush=True)
    print("truth", json.dumps(out["truth"]), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-atoms", type=int, default=30)
    ap.add_argument("--n-cluster", type=int, default=12)
    ap.add_argument("--n-spx", type=int, default=48)
    ap.add_argument(
        "--n-hidden",
        type=int,
        default=0,
        help="faint neighbours whose light is in every exposure",
    )
    ap.add_argument(
        "--fit-hidden",
        action="store_true",
        help="fit the neighbours too (default: left out of the fitted atoms)",
    )
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--gauge", type=float, default=10.0)
    ap.add_argument("--roughness", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--known-frac", type=float, default=0.5)
    ap.add_argument("--lr-template", type=float, default=0.05)
    ap.add_argument(
        "--arms", nargs="+", default=["frozen", "learned", "learned_anchored"]
    )
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    res = run(a)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
