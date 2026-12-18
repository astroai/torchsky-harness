"""One Sky v7 track A at the NEP deep field: learned against frozen rest-frame spectra on SPHEREx alone
(ROADMAP_AND_HANDOFF.md 5.15).

The scene (positions, shapes, flux priors) comes from the reference catalogues (`catalog_scene.py`: Euclid DR1
MER deep, its IRAC/ground companion, Gaia); every pixel comes from whole SPHEREx Level-2 frames. Three
resumable stages, everything under --out:

  select  the fitted ("kept") atoms: scene sources within --region-deg of the centre whose predicted
          full-depth SPHEREx S/N per resolution element reaches --snr-min (median over the band), then every
          source the cell builder asks to promote on a sample of frames (`spherex_units.frame_units`: a
          neighbour whose prior error would bias a fitted atom at full depth), until none is asked for.
          Writes kept.npz (atoms, the flux prior's delta, n_eff, kappa, the frame list and its held-out flags).
  units   every frame of the list (a worker's share with --worker I/N): its cells, one unit per fitted atom,
          -> units/<frame>.npz. Frames already done are skipped, so a rerun resumes.
  fit     units -> per-exposure variance scales (moderated on the training exposures) -> the training
          exposures' spectral normal equations, summed shard by shard (`spectral_normal_eq.add_pairs`) ->
          arms frozen / learned / learned_anchored (`spectral_fit`) -> scoreboard.json: held-out SPHEREx chi2
          per whitened row (the same units and scales for every arm) and spec-z (zensus) per arm.

The held-out exposures (a fixed hash of the frame name, --heldout-frac) never enter a fit. The anchored arm's
redshifts are cross-fitted (each spec-z scored by a fit that never saw it); its held-out chi2 comes from refits
of every atom without anchors on each fold's templates, so every arm is scored on fits that used no spec-z.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
for _d in ("", "../protocol_v2", "../test1_f6", "../test2_solver", "../test3_spectra"):
    _p = str((_HERE / _d).resolve())
    if _p not in sys.path:
        sys.path.insert(0, _p)

import spherex_units as su  # noqa: E402
from catalog_scene import FluxPrior, Scene  # noqa: E402
from zensus_field_counts import ang_sep_deg  # noqa: E402

SPX_LAM_UM = np.geomspace(0.75, 5.0, 16)  # where the kept-atom S/N is predicted
N_CHANNELS = (
    102  # SPHEREx spectral channels: a visit samples one resolution element per source
)
REST_U_GRID = (math.log(0.1), math.log(12.0), 1200)


def log(msg: str) -> None:
    print(f"[nep {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ====================================================================================== frames
def frame_list(data_dir: str, *, limit: int = 0) -> list[str]:
    """The Level-2 frames in `data_dir`, one per exposure (the newest processing), sorted by name (week, then
    exposure, then detector); `limit` > 0 keeps that many, evenly spaced in that order."""
    from spherex_field_inventory import exposure_key, l2_version

    best: dict[str, tuple[int, str]] = {}
    for f in sorted(glob.glob(os.path.join(data_dir, "*.fits"))):
        b = os.path.basename(f)
        k, v = exposure_key(b), l2_version(b) or -1
        if k not in best or v > best[k][0]:
            best[k] = (v, f)
    out = sorted(p for _, p in best.values())
    if 0 < limit < len(out):
        idx = np.unique(np.round(np.linspace(0, len(out) - 1, limit)).astype(int))
        out = [out[i] for i in idx]
    return out


def is_heldout(name: str, frac: float) -> bool:
    """A fixed pseudo-random share `frac` of the frames, by the hash of the file name."""
    h = int(hashlib.sha256(os.path.basename(name).encode()).hexdigest()[:8], 16)
    return (h % 100000) < frac * 100000


def frame_stem(path: str) -> str:
    return os.path.basename(path).removesuffix(".fits")


def load_frame(path: str, ra0: float, dec0: float) -> su.FrameData:
    """`spherex_units.load_frame` (a seam for tests)."""
    return su.load_frame(path, ra0, dec0)


def point_norm(zones: su.EPSFZones) -> float:
    """|a| of a unit-flux point centred on a pixel (sqrt of the sum of its native-pixel samples squared),
    the median over the ePSF zones."""
    ov, M = int(zones.osamp), int(zones.table.shape[1])
    c = (M - 1) // 2
    t = zones.table[:, c % ov :: ov, c % ov :: ov]
    return float(np.median(np.sqrt((t * t).sum((1, 2)))))


# ====================================================================================== select
def flux_prior(
    scene: Scene, *, max_sources: int = 20000, seed: int = 0
) -> tuple[FluxPrior, dict]:
    """The scene's flux prior; its interpolation error delta from leave-one-band-out cross-validation
    (`spherex_sources.interpolation_error_fraction`) on up to `max_sources` sources chosen at random."""
    from spherex_sources import interpolation_error_fraction

    free = scene.free_fluxes()
    n = scene.n
    sub = np.sort(np.random.default_rng(seed).permutation(n)[: min(n, max_sources)])
    part = {
        b: {
            **d,
            "flux": d["flux"][sub],
            "sigma": d["sigma"][sub],
            "seen": d["seen"][sub],
        }
        for b, d in free.items()
    }
    ie = interpolation_error_fraction(part)
    info = {k: ie[k] for k in ("delta", "n", "median_z2_at_zero") if k in ie}
    return FluxPrior(free, ie["delta"]), info


def kept_by_snr(
    scene: Scene,
    prior: FluxPrior,
    *,
    region_deg: float,
    n_eff: float,
    var0: float,
    fac: float,
    a_norm: float,
    snr_min: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Sources within `region_deg` of the scene centre whose predicted full-depth S/N per resolution element,
    mu(lambda) fac |a| sqrt(n_eff / s2) (a point source's optimal S/N), has a median over the SPHEREx band
    of at least `snr_min`. Returns (indices, their median S/N)."""
    sep = ang_sep_deg(scene.ra, scene.dec, scene.ra0, scene.dec0)
    cand = np.flatnonzero(sep <= region_deg)
    mu = np.stack([prior(cand, np.full(cand.size, lam))[0] for lam in SPX_LAM_UM], 1)
    snr = np.median(mu, 1) * fac * a_norm * math.sqrt(n_eff / var0)
    ok = snr >= snr_min
    return cand[ok], snr[ok]


def run_select(a: argparse.Namespace) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    scene = Scene.load(a.scene)
    frames = frame_list(a.frames_dir, limit=a.max_frames)
    if not frames:
        raise SystemExit(f"no frames in {a.frames_dir}")
    held = np.array([is_heldout(f, a.heldout_frac) for f in frames])
    n_train = int((~held).sum())
    n_eff = a.n_eff if a.n_eff > 0 else n_train / N_CHANNELS
    log(
        f"{len(frames)} frames ({n_train} training, {int(held.sum())} held out); n_eff {n_eff:.1f}"
    )
    prior, ie = flux_prior(scene)
    log(f"flux prior: interpolation error {ie}")
    fr0 = load_frame(frames[0], scene.ra0, scene.dec0)
    _, J = fr0.wcs.sky_to_pixel_and_jacobian(np.zeros((1, 2)))
    fac = float(abs(np.linalg.det(J[0])))
    a_norm = point_norm(fr0.zones)
    kept, snr = kept_by_snr(scene, prior, region_deg=a.region_deg, n_eff=n_eff, var0=fr0.var0,
                            fac=fac, a_norm=a_norm, snr_min=a.snr_min)  # fmt: skip
    log(f"{kept.size} sources within {a.region_deg} deg reach S/N {a.snr_min} at full depth "
        f"(var0 {fr0.var0:.3g}, |a| {a_norm:.3f}, fac {fac:.4g} px^2/arcsec^2)")  # fmt: skip
    # sources the cells ask for, on a sample of frames; only near the region, so the set cannot creep outward
    sep = ang_sep_deg(scene.ra, scene.dec, scene.ra0, scene.dec0)
    near_region = sep <= a.region_deg + a.promote_margin_deg
    step = max(1, len(frames) // max(a.promote_frames, 1))
    sample = frames[::step][: a.promote_frames]
    history = []
    for rnd in range(a.promote_rounds):
        asked: set[int] = set()
        for f in sample:
            fr = load_frame(f, scene.ra0, scene.dec0)
            _, st = su.frame_units(fr, 0, scene.xy_arcsec, scene.cov_arcsec2, scene.is_point, kept, prior,
                                   n_eff=n_eff, kappa=a.kappa, half=a.half, device=a.device)  # fmt: skip
            asked |= set(st["promote"].tolist())
        new = np.setdiff1d(np.array(sorted(asked), np.int64), kept)
        new = new[near_region[new]]
        history.append({"round": rnd, "asked": len(asked), "added": int(new.size)})
        log(f"promotion round {rnd}: {len(asked)} asked, {new.size} added")
        if new.size == 0:
            break
        kept = np.union1d(kept, new)
    np.savez(
        out / "kept.npz",
        kept=kept,
        delta=ie["delta"],
        n_eff=n_eff,
        kappa=a.kappa,
        half=a.half,
        region_deg=a.region_deg,
        snr_min=a.snr_min,
        frames=np.array(frames),
        heldout=held,
    )
    (out / "select.json").write_text(json.dumps({
        "n_frames": len(frames), "n_train": n_train, "n_eff": n_eff, "kept": int(kept.size),
        "interpolation_error": ie, "var0_frame0": fr0.var0, "a_norm": a_norm, "fac": fac,
        "promotion": history, "args": vars(a),
    }, indent=1, default=str))  # fmt: skip
    log(f"kept {kept.size} atoms -> {out / 'kept.npz'}")


def _selection(out: Path) -> dict[str, Any]:
    with np.load(out / "kept.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# ====================================================================================== units
def run_units(a: argparse.Namespace) -> None:
    out = Path(a.out)
    sel = _selection(out)
    scene = Scene.load(a.scene)
    free = scene.free_fluxes()
    prior = FluxPrior(free, float(sel["delta"]))
    kept = sel["kept"]
    frames = [str(f) for f in sel["frames"]]
    wi, wn = (int(v) for v in a.worker.split("/"))
    mine = frames[wi::wn]
    udir = out / "units"
    udir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, a.threads))
    t_all, done, failed = time.perf_counter(), 0, []
    for k, f in enumerate(mine):
        dst = udir / f"{frame_stem(f)}.npz"
        if dst.exists():
            continue
        t0 = time.perf_counter()
        try:
            fr = load_frame(f, scene.ra0, scene.dec0)
            units, st = su.frame_units(
                fr, 0, scene.xy_arcsec, scene.cov_arcsec2, scene.is_point, kept, prior,
                n_eff=float(sel["n_eff"]), kappa=float(sel["kappa"]), half=int(sel["half"]),
                device=a.device,
            )  # fmt: skip
            su.save_units(str(dst), frame_stem(f), units, st)
        except Exception as exc:  # noqa: BLE001 - one bad frame must not stop the others; it is reported
            failed.append({"frame": frame_stem(f), "error": repr(exc)[:300]})
            log(f"worker {a.worker}: {frame_stem(f)} failed: {exc!r}")
            continue
        done += 1
        dof = max(st["dof_free"], 1.0)
        log(f"worker {a.worker}: {k + 1}/{len(mine)} {frame_stem(f)}: {len(units)} units, "
            f"chi2_free/dof {st['chi2_free'] / dof:.3f}, faint {st['n_faint']:.0f}, promote {st['promote'].size}, "
            f"{time.perf_counter() - t0:.1f} s")  # fmt: skip
    (out / f"units_worker{wi}of{wn}.json").write_text(json.dumps(
        {"done": done, "failed": failed, "seconds": time.perf_counter() - t_all}, indent=1))  # fmt: skip
    log(
        f"worker {a.worker}: {done} frames in {time.perf_counter() - t_all:.0f} s, {len(failed)} failed"
    )


# ====================================================================================== fit
def _unit_files(out: Path, frames: list[str]) -> list[Path]:
    return [
        out / "units" / f"{frame_stem(f)}.npz"
        for f in frames
        if (out / "units" / f"{frame_stem(f)}.npz").exists()
    ]


def _frame_stats(files: list[Path]) -> np.ndarray:
    """(F, 3) chi2_free, dof_free, n_pix per frame."""
    rows = []
    for p in files:
        with np.load(p, allow_pickle=False) as z:
            rows.append(z["stats"][:3])
    return np.array(rows, np.float64).reshape(-1, 3)


def _shards(
    files: list[Path], scales: np.ndarray, n_atoms: int, size: int, device: str
):
    """Pair systems of `size` frames at a time, rows divided by each frame's variance scale."""
    from pair_system import build_pair_system

    for i in range(0, len(files), size):
        units, names, chi2, npix = [], [], [], []
        for j, p in enumerate(files[i : i + size]):
            name, us, st = su.load_units(str(p), exp_index=j)
            units += us
            names.append(name)
            chi2.append(st["chi2_free"])
            npix.append(st["n_pix"])
        sysP = build_pair_system(units, names, n_atoms, chi2_free=np.array(chi2), n_pix=np.array(npix),
                                 device=device)  # fmt: skip
        yield sysP.with_var_scale(scales[i : i + size])


def build_equations(files, scales, n_atoms, ln_lam, d_ln, *, shard: int, device: str):
    """The training exposures' spectral normal equations and the deblended start's, summed shard by shard
    (two passes over the unit files: plan, then sum)."""
    import spectral_normal_eq as sn

    plan = plan_d = None
    for s in _shards(files, scales, n_atoms, shard, device):
        p, pd = (
            sn.plan_normal_eq(s, ln_lam),
            sn.plan_normal_eq(sn.deblended_pairs(s), ln_lam),
        )
        plan, plan_d = (p, pd) if plan is None else (plan.merge(p), plan_d.merge(pd))
    if plan is None:
        raise SystemExit("no training units")
    sne = sn.empty_normal_eq(plan, device=device)
    start = sn.empty_normal_eq(plan_d, device=device)
    for s in _shards(files, scales, n_atoms, shard, device):
        sn.add_pairs(sne, s, ln_lam, d_ln)
        sn.add_pairs(start, sn.deblended_pairs(s), ln_lam, d_ln)
    return sne, start


def heldout_system(files, scales, n_atoms, device):
    """All held-out units as one pair system (scaled), for scoring."""
    systems = list(_shards(files, scales, n_atoms, len(files), device))
    return systems[0] if systems else None


def specz_truth(a: argparse.Namespace, scene: Scene) -> dict[str, Any]:
    """{"objects": [{ra, dec, z}]}: zensus galaxies (wspec >= --wspec-min, not stars) near the region, or a
    JSON of the same form (--specz-json)."""
    if a.specz_json:
        return json.loads(Path(a.specz_json).read_text())
    if not a.zensus:
        return {"objects": []}
    from catalog_scene import read_hats_disc

    cols = ["ra", "dec", "zspec", "wspec", "prob_str"]
    df = read_hats_disc(
        a.zensus, cols, "ra", "dec", scene.ra0, scene.dec0, a.region_deg + 0.01
    )
    get = lambda c: df[c].cast(float, strict=False).fill_null(float("nan")).to_numpy()  # noqa: E731
    z, w, ps_ = get("zspec"), get("wspec"), get("prob_str")
    ok = np.isfinite(z) & np.isfinite(w) & (w >= a.wspec_min) & ~(ps_ >= 0.5)
    ra, dec = get("ra")[ok], get("dec")[ok]
    return {
        "objects": [
            {"ra": float(r), "dec": float(d), "z": float(zz)}
            for r, d, zz in zip(ra, dec, z[ok])
        ]
    }


def run_fit(a: argparse.Namespace) -> None:
    import spectral_fit as sf
    from learned_rest_frame import LearnedRestFrameSpectra, PopulationFitConfig
    from smacs_templates import make_smacs_four_latent_spectral_model
    from specz_xmatch import match_atoms_to_specz, redshift_scores
    from spherex_joint_operator import make_shared_ln_lambda_grid
    from spherex_sources import moderated_variance_scales

    out = Path(a.out)
    dev = a.device
    f64 = torch.float64
    sel = _selection(out)
    scene = Scene.load(a.scene)
    kept = sel["kept"]
    N = int(kept.size)
    frames = [str(f) for f in sel["frames"]]
    held_of = dict(zip(frames, sel["heldout"].tolist()))
    tr_files = _unit_files(out, [f for f in frames if not held_of[f]])
    ho_files = _unit_files(out, [f for f in frames if held_of[f]])
    log(
        f"{len(tr_files)} training and {len(ho_files)} held-out frames with units; {N} atoms"
    )
    st_tr, st_ho = _frame_stats(tr_files), _frame_stats(ho_files)
    sc_tr, prior_sc = moderated_variance_scales(st_tr[:, 0], st_tr[:, 1])
    sc_ho, _ = moderated_variance_scales(st_ho[:, 0], st_ho[:, 1], prior=prior_sc)
    log(f"variance scales: prior (d0 {prior_sc[0]:.3g}, s0^2 {prior_sc[1]:.4g}); training median "
        f"{np.median(sc_tr):.3f}, held-out median {np.median(sc_ho):.3f}")  # fmt: skip
    ln_lam, d_ln = make_shared_ln_lambda_grid(lam_min_um=0.72, lam_max_um=11.5, n_grid=1024, dtype=f64,
                                              device=dev)  # fmt: skip
    ref_rest = torch.linspace(
        math.log(0.72) - math.log(3.6), math.log(11.5), 64, dtype=f64, device=dev
    )
    kw = dict(ln_lam=ln_lam, d_ln_lam=d_ln, ref_rest=ref_rest)
    t0 = time.perf_counter()
    sne, start = build_equations(
        tr_files, sc_tr, N, ln_lam, d_ln, shard=a.shard_frames, device=dev
    )
    log(f"normal equations: {sne.n_pairs} pairs, {sne.n_rows} rows, {int(sne.bi.numel()) - N} blend blocks, "
        f"band {tuple(sne.band.shape)} ({sne.band.numel() * 8 / 1e9:.2f} GB), {time.perf_counter() - t0:.0f} s")  # fmt: skip
    ho = heldout_system(ho_files, sc_ho, N, dev)
    log(f"held-out: {ho.n_pairs if ho else 0} pairs in {ho.n_units if ho else 0} units")
    truth = specz_truth(a, scene)
    matches = match_atoms_to_specz(scene.xy_arcsec[kept], truth, ra0_deg=scene.ra0, dec0_deg=scene.dec0,
                                   radius_arcsec=a.match_radius) if truth["objects"] else {}  # fmt: skip
    known = {i: m["z_spec"] for i, m in matches.items() if m["z_spec"] > 0.05}
    log(
        f"spec-z: {len(truth['objects'])} objects, {len(matches)} matched to atoms ({len(known)} at z > 0.05)"
    )

    common = dict(rounds=a.rounds, polish_steps=a.steps, roughness=a.roughness, tau_max=a.tau_max,
                  start="deblended", verbose=True)  # fmt: skip

    def hand():
        return make_smacs_four_latent_spectral_model(dtype=f64, device=dev)

    def learned_model():
        return LearnedRestFrameSpectra.from_templates(
            hand(), parameterization=a.parameterization
        )

    def heldout_score(model, fit) -> dict[str, Any]:
        if ho is None:
            return {}
        e = sf.pair_chi2(model, ho, fit["z"], fit["tau"], fit["w"], **kw).cpu().numpy()
        y2 = float((ho.y * ho.y).sum())
        rows = torch.bincount(ho.row_exp, minlength=ho.n_exp).cpu().numpy()
        return {
            "chi2_per_row": float(e.sum() / max(rows.sum(), 1)),
            "null_per_row": y2 / max(rows.sum(), 1),
            "chi2_total": float(e.sum()),
            "median_exposure_chi2_per_row": float(np.median(e / np.maximum(rows, 1))),
            "rows": int(rows.sum()),
        }

    u_grid = torch.linspace(*REST_U_GRID, dtype=f64, device=dev)
    board: dict[str, Any] = {}
    record: dict[str, Any] = {"args": vars(a), "n_atoms": N, "n_train": len(tr_files), "n_heldout": len(ho_files),
                              "var_scale_prior": list(prior_sc), "n_specz_matched": len(matches), "arms": {}}  # fmt: skip
    densities: dict[str, np.ndarray] = {"u": u_grid.cpu().numpy()}
    for arm in a.arms:
        t_arm = time.perf_counter()
        log(f"=== arm {arm} ===")
        if arm == "frozen":
            model = hand()
            fit = sf.fit_population(model, sne, cfg=PopulationFitConfig(learn_templates=False, **common),
                                    start_sne=start, log=log, **kw)  # fmt: skip
            z_score, score = fit["z"], heldout_score(model, fit)
        elif arm == "learned":
            model = learned_model()
            fit = sf.fit_population(model, sne, cfg=PopulationFitConfig(learn_templates=True, gauge=a.gauge,
                                    **common), start_sne=start, log=log, **kw)  # fmt: skip
            z_score, score = fit["z"], heldout_score(model, fit)
        elif arm == "learned_anchored":
            if len(known) < 2 * a.folds:
                log(
                    f"skip {arm}: {len(known)} spec-z matches is too few for {a.folds} folds"
                )
                continue
            cf = sf.cross_fit_anchored(learned_model, sne, known, cfg=PopulationFitConfig(
                learn_templates=True, gauge=0.0, **common), n_folds=a.folds, start_sne=start, log=log, **kw)  # fmt: skip
            z_score = cf["z"]
            # held-out scores from refits without anchors on each fold's templates (no spec-z used)
            rows = []
            for fi, ft in enumerate(cf["fits"]):
                m = ft["model"]
                refit = sf.fit_population(m, sne, cfg=PopulationFitConfig(learn_templates=False, **common),
                                          start_sne=start, log=log, **kw)  # fmt: skip
                rows.append(heldout_score(m, refit))
                densities[f"{arm}_fold{fi}"] = (
                    m.rest_density(u_grid).detach().cpu().numpy()
                )
            score = (
                {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
                if rows and rows[0]
                else {}
            )
            model, fit = cf["fits"][0]["model"], cf["fits"][0]
        else:
            raise SystemExit(f"unknown arm {arm}")
        zs = z_score.detach().cpu().numpy()
        sz = (
            redshift_scores({i: float(zs[i]) for i in matches}, matches)
            if matches
            else {}
        )
        rec = {"heldout": score, "specz": {k: v for k, v in sz.items() if k != "per_atom"},
               "specz_per_atom": sz.get("per_atom", []), "wall_s": time.perf_counter() - t_arm}  # fmt: skip
        if (
            arm == "frozen"
        ):  # the hand templates as the learned arms start from them (same grid, same norm)
            densities[arm] = learned_model().rest_density(u_grid).detach().cpu().numpy()
        elif arm == "learned":
            densities[arm] = model.rest_density(u_grid).detach().cpu().numpy()
        np.savez(out / f"fit_{arm}.npz", kept=kept, z=zs, tau=fit["tau"].detach().cpu().numpy(),
                 w=fit["w"].detach().cpu().numpy())  # fmt: skip
        record["arms"][arm] = rec
        g = rec["specz"].get("galaxies", {})
        board[arm] = {"heldout_chi2_per_row": score.get("chi2_per_row"), "heldout_null_per_row": score.get("null_per_row"),
                      "specz_n": g.get("n"), "specz_nmad": g.get("nmad"), "specz_outliers": g.get("outlier_frac_0p15"),
                      "specz_bias": g.get("median_dz")}  # fmt: skip
        log(f"{arm}: {json.dumps(board[arm])} ({rec['wall_s']:.0f} s)")
        record["scoreboard"] = board
        (out / "scoreboard.json").write_text(json.dumps(record, indent=1, default=str))
        np.savez(out / "templates.npz", **densities)
    for arm, r in board.items():
        log(f"[scoreboard] {arm}: held-out chi2/row {r['heldout_chi2_per_row']} (null {r['heldout_null_per_row']}); "
            f"spec-z n {r['specz_n']} nmad {r['specz_nmad']} outliers {r['specz_outliers']} bias {r['specz_bias']}")  # fmt: skip


# ====================================================================================== command line
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["select", "units", "fit"])
    ap.add_argument("--scene", required=True, help="catalog_scene .npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames-dir", default="")
    ap.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="0: every frame; else that many, evenly spaced",
    )
    ap.add_argument("--heldout-frac", type=float, default=0.1)
    ap.add_argument("--region-deg", type=float, default=0.25)
    ap.add_argument("--snr-min", type=float, default=5.0)
    ap.add_argument(
        "--n-eff", type=float, default=0.0, help="0: training frames / 102 channels"
    )
    ap.add_argument("--kappa", type=float, default=0.3)
    ap.add_argument("--half", type=int, default=4)
    ap.add_argument("--promote-frames", type=int, default=16)
    ap.add_argument("--promote-rounds", type=int, default=3)
    ap.add_argument("--promote-margin-deg", type=float, default=0.05)
    ap.add_argument(
        "--worker", default="0/1", help="I/N: this worker's share of the frames"
    )
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--shard-frames", type=int, default=256)
    ap.add_argument(
        "--arms", nargs="+", default=["frozen", "learned", "learned_anchored"]
    )
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--roughness", type=float, default=1.0)
    ap.add_argument("--gauge", type=float, default=10.0)
    ap.add_argument("--tau-max", type=float, default=1.2)
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--parameterization", choices=["direct", "field"], default="direct")
    ap.add_argument(
        "--zensus", default="", help="zensus HATS catalogue (release 20261019)"
    )
    ap.add_argument("--wspec-min", type=float, default=0.9)
    ap.add_argument(
        "--specz-json", default="", help='{"objects": [{ra, dec, z}]} instead of zensus'
    )
    ap.add_argument("--match-radius", type=float, default=1.0, help="arcsec")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    {"select": run_select, "units": run_units, "fit": run_fit}[a.stage](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
