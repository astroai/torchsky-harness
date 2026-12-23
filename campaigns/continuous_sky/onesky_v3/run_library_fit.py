"""The torchsky library path on real exposures, scored by protocol v1: load_exposures -> fit_sky -> predict_exposure -> pred/*.npz.

    python run_library_fit.py --field SMACS --split dither --method-name lib_base_s0 --out /arc/.../onesky_v3/lib_base_s0 \
        --protocol-root /arc/projects/ots/adass2026/protocol/v1 --svo-cache /arc/projects/ots/adass2026/svo_cache --budget-min 200

It uses only the installed torchsky (public names, plus torchsky.experimental.exposure_fit, before Dec 2026 torchsky.map.exposure_fit.experimental, for the arms that are not public yet: --internal
key=value replaces entries of the private settings for this process, through experimental.internal_settings).
What it writes: <out>/fit (SkyFit.save), <out>/metrics.json, and one protocol prediction per held-out exposure.

Cross-instrument test (22 Nov 2026): --instruments keeps the exposures of the named instruments only; --sky-from DIR takes the sky of the
fit saved in DIR, holds it fixed, and fits only the response of the selected exposures (torchsky's experimental fit_response_to_sky). Every
held-out exposure also gets a side file <out>/xpred/<rootname>.npz (data, pipeline error, valid mask, model, model noise, on the cut), which
score_cross.py reads: HST exposures have no protocol mask. metrics.json gains "response": per (instrument, band) the learned mean
log-throughput against the published curve and two widths of the learned kernel.

Concept latents (22 Nov 2026): --latents "pca:2,ae:2,aeshape:3" (with --load-fit) replaces, one variant at a time, every item's intrinsic
description by its reconstruction from d numbers and predicts the held-out exposures again, under the method name <method>_<kind><d>:
  pca      the item's spectrum shape (its K log coefficients minus their mean) projected on d flux-weighted principal directions;
  ae       the same vector through a learned non-linear bottleneck of d numbers (two small networks, trained here on the items);
  aeshape  the spectrum shape and the two log widths together through a bottleneck of d numbers.
An item then costs: position (2), orientation (1), amplitude (1) and d latents (plus its two widths for pca and ae) instead of 5 + K.
The item's total coefficient sum is kept exactly. Shortcuts: the held-out exposures' own terms are the ones fitted with the uncompressed sky;
weights are the items' coefficient sums (bright items count more); nothing is refitted after compression, so this is a lower bound on what
a fit made with the bottleneck in place would reach.

Checkpoints (22 Dec 2026): --checkpoint FILE passes torchsky's fit_sky(checkpoint=FILE): the fit saves its state every 30 minutes and at the
end of the main fit, and a run that finds FILE (same exposures and settings) resumes from it. run_job_v6.sh sets it and relaunches with
RESUME=1.

Several boxes (21 Dec 2026): --boxes all (or a comma list of box ids of the splits file, e.g. one written by make_grid_splits.py) fits
every selected box under one response (torchsky's fit_sky with observations cut per box: one sky per box, one set of terms per exposure).
Each held-out exposure is predicted cut by cut, each cut from its own box's sky; a detector pixel takes the prediction of the box whose square
(on that box's tangent plane, header WCS) holds its centre, and the protocol file is the merge over the exposure's cuts. The xpred side file
of box 0 keeps the name <rootname>.npz (paired with one-box runs); other boxes write <rootname>__b<id>.npz. Side files hold only the pixels
their box owns, so no pixel is scored twice.

Shortcuts, stated: one box unless --boxes; a held-out exposure's own terms are fitted by predict_exposure with cross-fitting (each pixel is
predicted by terms fitted on the other half of the 4 x 4 pixel blocks); the kernel widths are read from the band-averaged stamp inside
0.5 arcsec, without the per-exposure code.
"""

import argparse
import contextlib
import dataclasses
import json
import os
import time

import numpy as np
import torch

SVO = {"NIRCAM": ("JWST", "NIRCam"), "WFC3_IR": ("HST", "WFC3_IR"), "ACS_WFC": ("HST", "ACS_WFC")}


def parse_value(text):
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--field", default="SMACS")
    ap.add_argument("--split", default="dither")
    ap.add_argument("--splits", default="", help="splits file (default <protocol-root>/splits_<FIELD>.json)")
    ap.add_argument("--box-id", type=int, default=0)
    ap.add_argument("--boxes", default="", help="several sky boxes under one response: 'all' or a comma list of box ids ('' = --box-id only)")
    ap.add_argument("--method-name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--protocol-root", required=True)
    ap.add_argument("--svo-cache", required=True)
    ap.add_argument("--budget-min", type=float, default=200.0)
    ap.add_argument("--steps", type=int, default=1000000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--items", type=int, default=60000)
    ap.add_argument("--sky-pitch", type=float, default=0.04)
    ap.add_argument("--item-floor", type=float, default=0.0, help="smallest item width [arcsec]; 0 = 0.4 sky pitch")
    ap.add_argument("--reference-instrument", type=int, default=None)
    ap.add_argument("--max-exposures", type=int, default=0, help="smoke runs: keep the first N exposures of each of train and held-out")
    ap.add_argument("--train-exclude-filters", default="", help="comma list: no training exposure of these filters (their held-out stay)")
    ap.add_argument("--internal", action="append", default=[], help="key=value or key:value override of a private setting (repeatable)")
    ap.add_argument("--no-predict", action="store_true")
    ap.add_argument("--load-fit", default="", help="directory written by SkyFit.save: skip the fit and predict from it (same split and exposures)")
    ap.add_argument("--latents", default="", help='with --load-fit: comma list of kind:d (pca, ae, aeshape), e.g. "pca:1,pca:2,ae:2,aeshape:3"')
    ap.add_argument("--instruments", default="", help="comma list (NIRCAM, WFC3_IR, ACS_WFC): keep only these instruments' exposures")
    ap.add_argument("--train-half", type=int, default=-1, help="0 or 1: keep every second training exposure of each (filter, detector), sorted by name; the two "
                    "halves share no exposure and are scored on the same held-out exposures (split-half test of what the data determine)")
    ap.add_argument("--flat-noise", type=int, default=0, help="1: the pipeline error of every exposure is replaced by ONE number, its median over the "
                    "faintest fifth of the exposure's valid pixels, so that the Poisson noise of the sources is not in the weights (experiment of 23 Nov)")
    ap.add_argument("--model-noise", type=int, default=0, help="1: weights from the model, not from the data. The pipeline error of every exposure is "
                    "replaced by ONE number (its median over the faintest fifth of the valid pixels: the blank-sky noise), and the photon noise of the "
                    "sources is given to the library as one constant per exposure, kappa = median over bright pixels of (error^2 - blank^2) / "
                    "(data - blank level), on card TSKAPPA; with --internal noise_poisson:1 the library then adds kappa x the MODEL's signal to the "
                    "variance. The pipeline error is used for that one constant per exposure only, never per pixel. Scores still use the pipeline error")
    ap.add_argument("--noise-floor-max", type=float, default=-1.0, help="upper bound of the learned noise term proportional to the model's signal "
                    "(library default 0.2); 1e-6 switches that term off")
    ap.add_argument("--spectral-k", type=int, default=0, help="number of spectral bumps per item (0: the library's default, 12), spread over the union of the filters")
    ap.add_argument("--kernel-start", default="", help="npz of official point-source images, key '<DETECTOR>/<FILTER>' -> (wavelength nodes, N, N), "
                    "sampled at 1/--kernel-start-oversample of a detector pixel. The kernel of each NIRCam filter found there STARTS from the mean "
                    "image over nodes and detectors (torchsky's experimental fit_sky_with_kernel_start); nothing holds it there afterwards")
    ap.add_argument("--kernel-start-oversample", type=int, default=4)
    ap.add_argument("--kernel-start-wfc3ir", default="", help="npz of the published WFC3/IR point-source images (Anderson's library), key 'WFC3IR_<FILTER>' -> "
                    "(positions, N, N) at a quarter of a pixel. The kernel of each WFC3/IR filter STARTS from the mean over positions, cropped to the central "
                    "33 x 33 samples (4 pixels each side: beyond, the published values are at their noise, a quarter of them negative) and floored at 2e-6")
    ap.add_argument("--shifts-from", default="", help="with --sky-from: directory of a fit that holds BOTH these exposures and those of the --sky-from fit (a joint "
                    "fit). Each exposure starts at the translation that fit found for it, moved into the frame of the given sky; no search is made")
    ap.add_argument("--sky-from", default="", help="directory written by SkyFit.save: its sky is held fixed and only the response of these exposures is fitted")
    ap.add_argument("--train-filters", default="", help="comma list: training exposures of these filters only (held-out exposures of every filter stay)")
    ap.add_argument("--checkpoint", default="", help="file where torchsky's fit_sky saves the fit every 30 min (private setting checkpoint_every_min) "
                    "and resumes from when it exists (same exposures and settings); needs a torchsky with fit_sky(checkpoint=)")
    a = ap.parse_args()

    from torchsky.filter_profiles import bandpass_from_svo
    from torchsky.instrument import instrument_description
    from torchsky.map.exposure_fit import SkyFit, SkyFitConfig, fit_sky, load_exposures, predict_exposure
    try:  # torchsky after the experimental namespace moved (Dec 2026); the old location before
        from torchsky.experimental import exposure_fit as experimental
    except ImportError:
        from torchsky.map.exposure_fit import experimental
    import torchsky

    t_all = time.perf_counter()
    os.makedirs(a.out, exist_ok=True)
    log_f = open(os.path.join(a.out, "fit.log"), "a")

    def log(s):
        print(s, flush=True)
        log_f.write(s + "\n")
        log_f.flush()

    internal = {}
    for kv in a.internal:
        k, v = kv.replace(":", "=", 1).split("=", 1)  # key:value also accepted: the session launcher drops an env value that holds "="
        internal[k] = parse_value(v)
    settings_scope = contextlib.ExitStack()  # the override lasts for the whole process
    try:
        settings_scope.enter_context(experimental.internal_settings(internal))
    except ValueError as err:
        raise SystemExit(f"--internal: {err}")
    log(f"torchsky {torchsky.__version__} torch {torch.__version__} cuda {torch.version.cuda}; private settings changed: {internal}")

    sp = json.load(open(a.splits or os.path.join(a.protocol_root, f"splits_{a.field}.json")))
    if a.boxes:
        want = sorted(int(b["id"]) for b in sp["boxes"]) if a.boxes == "all" else [int(x) for x in a.boxes.split(",") if x.strip()]
    else:
        want = [a.box_id]
    boxes = [next(b for b in sp["boxes"] if int(b["id"]) == k) for k in want]
    box = boxes[0]
    half = box["size_arcsec"] / 2 + 1.0  # the prototype's data margin
    if any(b["size_arcsec"] != box["size_arcsec"] for b in boxes):
        raise SystemExit("--boxes: the boxes must share one size")
    split = sp["splits"][a.split]
    held, train = set(split["heldout"]), set(split["train"])
    wanted = {str(k) for k in want}
    ex = [e for e in sp["exposures"] if e["rootname"] in held | train and wanted & {str(k) for k in e.get("boxes", {})}]
    keep_inst = [s.strip().upper() for s in a.instruments.split(",") if s.strip()]
    if keep_inst:
        ex = [e for e in ex if e.get("instrument", "NIRCAM") in keep_inst]
    only = [f for f in a.train_filters.split(",") if f.strip()]
    if only:
        ex = [e for e in ex if e["filter"] in only or e["rootname"] in held]
    excl = [f for f in a.train_exclude_filters.split(",") if f.strip()]
    if excl:
        ex = [e for e in ex if not (e["filter"] in excl and e["rootname"] in train and e["rootname"] not in held)]
    if a.train_half in (0, 1):
        groups = {}
        for e in sorted((e for e in ex if e["rootname"] in train and e["rootname"] not in held), key=lambda e: (e["filter"], e.get("detector", ""), e["rootname"])):
            groups.setdefault((e["filter"], e.get("detector", "")), []).append(e["rootname"])
        drop = {r for g in groups.values() for i, r in enumerate(g) if i % 2 != a.train_half}
        ex = [e for e in ex if e["rootname"] not in drop]
    if a.max_exposures > 0:
        ex = [e for e in ex if e["rootname"] in train][: a.max_exposures] + [e for e in ex if e["rootname"] in held][: max(2, a.max_exposures // 4)]
    by_root = {e["rootname"]: e for e in ex}
    insts = sorted({e.get("instrument", "NIRCAM") for e in ex})
    descs = []
    for key in insts:
        fac, ins = SVO[key]
        curves = {}
        for f in sorted({e["filter"] for e in ex if e.get("instrument", "NIRCAM") == key}):
            spec = bandpass_from_svo(band_name=f, facility=fac, instrument=ins, filter_id=f"{fac}/{ins}.{f}", prefer="any", cache_dir=a.svo_cache)
            lam = torch.as_tensor(np.asarray(spec["transmission_wavelength"], np.float64) / 1e4)
            curves[f] = (lam, torch.as_tensor(np.asarray(spec["transmission_throughput"], np.float64)))
        descs.append(instrument_description(key).with_filter_curves(curves))
    log(f"{a.field} box(es) {boxes if len(boxes) > 1 else box}: {len(ex)} exposure files ({sum(e['rootname'] in train for e in ex)} train, "
        f"{sum(e['rootname'] in held for e in ex)} held-out), instruments {insts}, filters {sorted({e['filter'] for e in ex})}")

    t0 = time.perf_counter()
    if len(boxes) == 1:
        obs = load_exposures([e["path"] for e in ex], descs, (box["ra"], box["dec"], half))
    else:
        obs = []
        for b in boxes:
            paths = [e["path"] for e in ex if str(b["id"]) in {str(k) for k in e.get("boxes", {})}]
            got = load_exposures(paths, descs, (b["ra"], b["dec"], half))
            for o in got:
                o.header["TSBOXID"] = int(b["id"])
            obs += got
            log(f"box {b['id']}: {len(got)} cuts from {len(paths)} files")
    if a.flat_noise:
        flat = []
        for o in obs:
            v = o.mask.bool() & torch.isfinite(o.image) & torch.isfinite(o.err) & (o.err > 0)
            faint = v & (o.image <= torch.quantile(o.image[v].float(), 0.2))
            c = float(o.err[faint].median())
            o.err = torch.full_like(o.err, c)
            flat.append(c)
        log(f"flat noise: the pipeline error of each exposure replaced by its blank-sky median ({min(flat):.4g} to {max(flat):.4g} MJy/sr over {len(flat)} exposures)")
    pipe_err = {}  # the pipeline error of each observation as loaded, kept for the side files whatever the weights of the fit are
    if a.model_noise:
        if a.flat_noise:
            raise SystemExit("--model-noise already replaces the pipeline error: do not pass --flat-noise with it")
        rec = []
        for o in obs:
            v = o.mask.bool() & torch.isfinite(o.image) & torch.isfinite(o.err) & (o.err > 0)
            faint = v & (o.image <= torch.quantile(o.image[v].float(), 0.2))
            rho, lvl = float(o.err[faint].median()), float(o.image[faint].median())
            bright = v & ((o.image - lvl) > 20.0 * rho)
            kap = float((((o.err[bright] ** 2) - rho**2) / (o.image[bright] - lvl)).median()) if int(bright.sum()) >= 50 else 0.0
            kap = kap if np.isfinite(kap) and kap > 0 else 0.0
            pipe_err[(int(o.header.get("TSBOXID", a.box_id)), str(o.header["TSNAME"]))] = o.err.clone()  # the cuts of one exposure for several boxes share its name
            o.err = torch.full_like(o.err, rho)
            rec.append((str(o.header["TSINST"]), str(o.band_name), rho, kap, int(bright.sum())))
        for key in sorted({(r[0], r[1]) for r in rec}):
            x = [r for r in rec if (r[0], r[1]) == key]
            have = [r[3] for r in x if r[3] > 0]
            med = float(np.median(have)) if have else 0.0
            for o, r in zip(obs, rec):  # an exposure with too few bright pixels to measure its constant takes the median of its filter (shortcut:
                if (r[0], r[1]) == key:  # exposure times within a filter are assumed alike; the log line gives the range)
                    o.header["TSKAPPA"] = r[3] if r[3] > 0 else med
            log(f"model noise {key[0]}/{key[1]}: {len(x)} exposures; blank-sky noise {min(r[2] for r in x):.4g} to {max(r[2] for r in x):.4g} MJy/sr; photon-noise "
                f"constant kappa {min(r[3] for r in x):.4g} to {max(r[3] for r in x):.4g} MJy/sr (median {float(np.median([r[3] for r in x])):.4g}); "
                f"{sum(r[3] == 0 for r in x)} without one (fewer than 50 bright pixels), given the median")
    n_held = 0
    for o in obs:
        name = str(o.header["TSNAME"])
        root = next((r for r in by_root if name.startswith(r)), None)
        if root is None:
            raise SystemExit(f"observation {name} matches no rootname of the split")
        o.header["TSGROUP"] = by_root[root].get("dither_group", root)
        if by_root[root].get("visit_key"):
            o.header["TSVISIT"] = str(by_root[root]["visit_key"])
        o.header["TSROOT"] = root
        if by_root[root].get("mjd") is not None:
            o.header["TSMJD"] = float(by_root[root]["mjd"])  # time of the exposure: read by the instrument state when it is on
        if root in held:
            o.header["TSSPLIT"] = "held"
            n_held += 1
    log(f"loaded {len(obs)} observations with pixels in the box ({n_held} held-out) in {time.perf_counter() - t0:.0f} s")

    cfg = SkyFitConfig(sky_pitch=a.sky_pitch, item_count=a.items, item_width_floor=a.item_floor, budget_minutes=a.budget_min, steps=a.steps,
                       seed=a.seed, device=a.device, reference_instrument=a.reference_instrument, **({"spectral_k": a.spectral_k} if a.spectral_k else {}),
                       **({"noise_floor_max": a.noise_floor_max} if a.noise_floor_max > 0 else {}))
    ck = {}
    if a.checkpoint:
        import inspect

        if "checkpoint" not in inspect.signature(fit_sky).parameters:
            raise SystemExit(f"--checkpoint: torchsky {torchsky.__version__} has no fit_sky(checkpoint=); install a torchsky with checkpoints")
        if a.load_fit or a.sky_from:
            raise SystemExit("--checkpoint is for fit_sky (and --kernel-start): not with --load-fit or --sky-from")
        ck = {"checkpoint": a.checkpoint}
        log(f"checkpoint {a.checkpoint}" + (" (exists: the fit resumes from it)" if os.path.exists(a.checkpoint) else ""))
    t0 = time.perf_counter()
    if a.load_fit:
        fit = SkyFit.load(a.load_fit, device=a.device)
        log(f"loaded the fit of {a.load_fit}; no fitting")
    elif a.sky_from:
        src = SkyFit.load(a.sky_from, device=a.device)
        cfg = dataclasses.replace(src.config, budget_minutes=a.budget_min, steps=a.steps, seed=a.seed, device=a.device, reference_instrument=None)
        log(f"response-only fit against the sky of {a.sky_from} (instruments {src.instruments}, bands {src.bands}); sky geometry from that fit: "
            f"pitch {cfg.sky_pitch}, {cfg.item_count} items, floor {cfg.item_width_floor}")
        if a.shifts_from:
            # A control for the cross-instrument test: registration is taken from a fit that saw both instruments, so that what is measured
            # is the given sky, not the search for it. A position in the joint frame is x + t_joint; the same exposure of the given sky's own
            # instrument sits at x + t_given in the given sky's frame, so frame offset = median over those exposures of (t_given - t_joint).
            ref = SkyFit.load(a.shifts_from, device="cpu").exposure_terms
            given = src.exposure_terms
            both = sorted(n for n in given if n in ref)
            if len(both) < 3:
                raise SystemExit(f"--shifts-from: only {len(both)} exposures are in both {a.shifts_from} and {a.sky_from}")
            dt = np.array([[given[n]["affine"][4 + i] - ref[n]["affine"][4 + i] for i in (0, 1)] for n in both])
            off = np.median(dt, 0)
            sc = 1.4826 * np.median(np.abs(dt - off), 0)
            log(f"known shifts from {a.shifts_from}: frame offset ({off[0] * 1e3:+.1f}, {off[1] * 1e3:+.1f}) mas from {len(both)} exposures in both fits "
                f"(scatter {sc[0] * 1e3:.1f}, {sc[1] * 1e3:.1f} mas)")
            for o in obs:
                name = str(o.header["TSNAME"])
                if name not in ref:
                    raise SystemExit(f"--shifts-from: exposure {name} is not in {a.shifts_from}")
                o.header["TSSHIFTX"] = float(ref[name]["affine"][4] + off[0])
                o.header["TSSHIFTY"] = float(ref[name]["affine"][5] + off[1])
        fit = experimental.fit_response_to_sky(obs, cfg, src, internal=internal, log=log)
        del src
        fit.save(os.path.join(a.out, "fit"))
    elif a.kernel_start or a.kernel_start_wfc3ir:
        ks = {}
        if a.kernel_start_wfc3ir:
            lib2 = np.load(a.kernel_start_wfc3ir)
            for band in sorted({str(o.band_name) for o in obs if str(o.header["TSINST"]) == "WFC3_IR"}):
                if f"WFC3IR_{band}" not in lib2.files:
                    continue
                m = np.asarray(lib2[f"WFC3IR_{band}"], np.float64).mean(0)
                c, h = (m.shape[0] - 1) // 2, 16
                m = np.clip(m[c - h:c + h + 1, c - h:c + h + 1], 2e-6, None)
                ks[("WFC3_IR", band)] = (torch.tensor(m / m.sum(), dtype=torch.float32), 0.25)
            log(f"kernel start from {a.kernel_start_wfc3ir}: WFC3/IR {sorted(b for i, b in ks if i == 'WFC3_IR')} (mean over 9 positions, central 33 x 33 samples)")
        lib = np.load(a.kernel_start) if a.kernel_start else None
        present = sorted({str(o.band_name) for o in obs if str(o.header["TSINST"]) == "NIRCAM"}) if lib is not None else []
        for band in present:
            st = [np.asarray(lib[k], np.float64).mean(0) for k in lib.files if k.endswith("/" + band)]
            if not st:
                continue
            n = min(x.shape[0] for x in st)  # detectors differ by 1.5% in pixel scale, so their stamps differ in size: centre-crop, then mean
            st = [x[(x.shape[0] - n) // 2:(x.shape[0] - n) // 2 + n, (x.shape[1] - n) // 2:(x.shape[1] - n) // 2 + n] for x in st]
            m = np.mean(st, 0)
            ks[("NIRCAM", band)] = (torch.tensor(m / m.sum(), dtype=torch.float32), 1.0 / a.kernel_start_oversample)
        log(f"kernel start from {a.kernel_start}: NIRCam {sorted(b for i, b in ks if i == 'NIRCAM')} (mean over wavelength nodes and detectors)")
        fit = experimental.fit_sky_with_kernel_start(obs, cfg, ks, internal=internal, log=log, **ck)
        fit.save(os.path.join(a.out, "fit"))
    else:
        fit = fit_sky(obs, cfg, log=log, **ck)
        fit.save(os.path.join(a.out, "fit"))
    fit_s = time.perf_counter() - t0
    rep = fit.report
    log(f"fit done in {fit_s / 60:.1f} min: {rep.get('n_steps')} steps, {rep.get('s_per_step')} s/step, dilation max {rep.get('dilation_max')}, "
        f"noise floor {rep.get('noise_floor_final')}")
    with torch.no_grad():
        sky = fit.operator.sky
        w = sky.widths(0)
        compact = int((w.amax(1) < 2.0 * sky.pitch).sum())
        log(f"items: {sky.n_items}; larger width below 2 sky pitches: {compact} ({100.0 * compact / sky.n_items:.0f}%); smaller width quantiles "
            f"[arcsec] 5/50/95%: {[round(float(q), 4) for q in torch.quantile(w.amin(1).double().cpu(), torch.tensor([0.05, 0.5, 0.95], dtype=torch.float64))]}")

    response = {}
    try:
        for key, v in experimental.response_summary(fit).items():
            mlg = v["mean_log_throughput"]
            response[key] = {"mean_log_throughput": mlg, "kernel_r50_arcsec": v["kernel_r50_arcsec"],
                             "kernel_core_rms_arcsec": v["kernel_core_rms_arcsec"]}
            log(f"response {key}: mean log-throughput against the published curve {mlg:+.4f} (flux factor {v['flux_factor']:.3f}); kernel radius of "
                f"half the light inside 0.5 arcsec {1e3 * v['kernel_r50_arcsec']:.1f} mas; rms radius per axis inside 0.15 arcsec "
                f"{1e3 * v['kernel_core_rms_arcsec']:.1f} mas")
    except Exception as err:  # a read-out only: never lose the predictions of a finished fit to it
        log(f"response summary failed: {err!r}")

    multi = len(boxes) > 1
    box_by_id = {int(b["id"]): b for b in boxes}

    def owned(o):
        """Pixels of a cut whose centre lies in its own box's square (tangent plane at the box centre, header WCS); all True for one box."""
        if not multi:
            return np.ones(tuple(o.image.shape), bool)
        from torchsky.wcs import WCS

        b = box_by_id[int(o.header["TSBOXID"])]
        ny, nx = o.image.shape
        yy, xx = torch.meshgrid(torch.arange(ny, dtype=torch.float64), torch.arange(nx, dtype=torch.float64), indexing="ij")
        ra, dec = WCS(header=o.header).pixel_to_world(xx.reshape(-1), yy.reshape(-1), origin=0)
        ra, dec = np.radians(np.asarray(ra, np.float64)), np.radians(np.asarray(dec, np.float64))
        a0, d0 = np.radians(b["ra"]), np.radians(b["dec"])
        cosc = np.sin(d0) * np.sin(dec) + np.cos(d0) * np.cos(dec) * np.cos(ra - a0)
        xi = np.cos(dec) * np.sin(ra - a0) / cosc
        eta = (np.cos(d0) * np.sin(dec) - np.sin(d0) * np.cos(dec) * np.cos(ra - a0)) / cosc
        h = np.radians(b["size_arcsec"] / 2 / 3600.0)
        return ((np.abs(xi) <= h) & (np.abs(eta) <= h)).reshape(ny, nx)

    def predict_all(method):
        recs = {}
        xdir = os.path.join(a.out, "xpred" if method == a.method_name else "xpred_" + method)
        os.makedirs(xdir, exist_ok=True)
        pdir = os.path.join(a.protocol_root, "pred", a.field, method, a.split)
        os.makedirs(pdir, exist_ok=True)
        t0 = time.perf_counter()
        merged = {}  # rootname -> [model, model_valid, sigma, meta] over the exposure's cuts (protocol file, NIRCam)
        for o in obs:
            if o.header.get("TSSPLIT") != "held":
                continue
            p = predict_exposure(fit, o, cross_fit=True)
            m = p.model.detach().float().cpu().numpy()
            sg = p.sigma.detach().float().cpu().numpy()
            own = owned(o)
            ny, nx = int(o.header["TSDETNY"]), int(o.header["TSDETNX"])
            y0, x0 = int(round(o.detector_y0_pix)), int(round(o.detector_x0_pix))
            root = str(o.header["TSROOT"])
            bid = int(o.header.get("TSBOXID", a.box_id))
            if root not in merged:
                merged[root] = [np.full((ny, nx), np.nan, np.float32), np.zeros((ny, nx), bool), np.full((ny, nx), np.nan, np.float32), {}, o]
            full, val, sig, chi, _ = merged[root]
            sl = (slice(y0, y0 + m.shape[0]), slice(x0, x0 + m.shape[1]))
            take = own & np.isfinite(m) & ~val[sl]  # a pixel owned by two boxes (an edge) keeps the first
            full[sl][take], sig[sl][take], val[sl][take] = m[take], sg[take], True
            chi[str(bid)] = {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in p.chi2.items() if isinstance(v, (int, float, str))}
            xname = root if (not multi or bid == 0) else f"{root}__b{bid}"
            np.savez_compressed(os.path.join(xdir, f"{xname}.npz"), data=o.image.detach().float().cpu().numpy(),
                                err=pipe_err.get((int(o.header.get("TSBOXID", a.box_id)), str(o.header["TSNAME"])), o.err).detach().float().cpu().numpy(),
                                valid=o.mask.detach().cpu().numpy().astype(bool) & own, model=m,
                                sigma=sg, band=str(o.band_name), instrument=str(o.header["TSINST"]),
                                group=str(o.header.get("TSGROUP", "")), y0=y0, x0=x0, box=bid)
            log(f"held-out {root} {o.band_name} box {bid}: chi2/N (pipeline error, own mask) {chi[str(bid)].get('chi2')}")
        for root, (full, val, sig, chi, o) in merged.items():
            meta = {"method": method, "fitted_on_heldout": ["background", "affine", "gain", "kernel_code", "stripes"], "cross_fit": True,
                    "chi2": chi[next(iter(chi))] if not multi else {"by_box": chi}}
            if str(o.header["TSINST"]) == "NIRCAM":  # the protocol's exposures; other instruments have no protocol mask and are scored from xpred
                np.savez_compressed(os.path.join(pdir, f"{root}.npz"), model=full, model_valid=val, sigma=sig, meta=json.dumps(meta))
            recs[root] = meta["chi2"] | {"band": o.band_name}
        log(f"predicted {len(recs)} held-out exposures ({sum(len(v[3]) for v in merged.values())} cuts) in {(time.perf_counter() - t0) / 60:.1f} min -> {pdir}")
        return recs

    recs = {} if a.no_predict else predict_all(a.method_name)
    latent_recs = {}
    variants = [v.strip() for v in a.latents.split(",") if v.strip()]
    if variants and not a.load_fit:
        raise SystemExit("--latents needs --load-fit (a finished fit)")
    if variants:
        sky = fit.operator.sky
        keep = {k: getattr(sky, k).data.clone() for k in ("lc", "lw")}
        for v in variants:
            kind, d = v.split(":")
            for k, t in keep.items():
                getattr(sky, k).data.copy_(t)
            with torch.no_grad():
                r, z = experimental.compress_items(sky, fit.operator.Phi_band, kind, int(d), a.seed, log)
            name = f"{a.method_name}_{kind}{d}"
            np.savez_compressed(os.path.join(a.out, f"latents_{kind}{d}.npz"), z=z.numpy(), pos=sky.pos.data[0].float().cpu().numpy(),
                                log_amp=torch.logsumexp(keep["lc"][0].double(), 1).float().cpu().numpy())
            r["heldout"] = predict_all(name)
            latent_recs[name] = r
        for k, t in keep.items():
            getattr(sky, k).data.copy_(t)
        sky._mut += 1
        sky._cache = None

    json.dump({"args": vars(a), "internal": internal, "report": rep, "response": response, "latents": latent_recs, "fit_seconds": fit_s, "heldout": recs,
               "total_seconds": time.perf_counter() - t_all,
               "torchsky": torchsky.__version__, "torch": torch.__version__,
               "cuda_peak_gb": (torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None)},
              open(os.path.join(a.out, "metrics.json"), "w"), indent=1, default=str)
    log(f"all done in {(time.perf_counter() - t_all) / 60:.1f} min")


if __name__ == "__main__":
    main()
