"""Check 0a of onesky.md 11.1: why three LMC observations do not fit. Reads a saved fit and the exposures it was given; fits nothing.

    python check0a.py --load-fit RUN/fit --field LMC --split dither --splits FILE --out OUT --protocol-root ROOT --svo-cache DIR

Runs on CANFAR with the job script (PY=check0a_v1.py, SCORE=0), as train_resid.py does, on which it is built.

What is written to <out>:
* check0a.json: one row per exposure of the box: the cards that say how it was taken (exposure time, readout pattern, groups,
  integrations), the reduced chi-square of the saved fit on all valid pixels and on bright ones (data / error > 50), the share of
  the model's light that falls on pixels the loader dropped, and counts of data-quality bits inside the cut.
* check0a_stamps.npz: for every exposure, 25 x 25 pixel stamps of data, model, error, valid mask and data-quality word around the
  brightest local maxima of the model (the same stars in every exposure, since the model is one sky), with their pixel and
  tangent-plane positions.
* check0a_cuts.npz: the whole cut (data, model, error, valid) of every exposure of the filters named by --cut-filters.

Stated limits: for a training exposure these are residuals on pixels the fit saw. The NIRCam row and column offsets are re-solved
in closed form on the residual, as in every prediction of the library, so they absorb any row or column structure. Nothing here
reads the ramps: the calibrated files hold slopes and flags only.
"""

import argparse
import dataclasses
import json
import os
import time

import numpy as np
import torch

SVO = {"NIRCAM": ("JWST", "NIRCam"), "WFC3_IR": ("HST", "WFC3_IR"), "ACS_WFC": ("HST", "ACS_WFC")}
CARDS0 = ("EFFEXPTM", "EFFINTTM", "READPATT", "NGROUPS", "NINTS", "NFRAMES", "GROUPGAP", "TFRAME", "TGROUP", "SUBARRAY", "DETECTOR",
          "FILTER", "PUPIL", "DATE-OBS", "TIME-OBS", "EXPSTART", "EXP_TYPE", "CAL_VER", "CRDS_CTX", "TARGPROP", "VISIT_ID")
CARDS1 = ("PHOTMJSR", "PIXAR_SR", "BUNIT")
HALF = 12  # stamps are 25 x 25


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--field", default="LMC")
    ap.add_argument("--split", default="dither")
    ap.add_argument("--splits", default="")
    ap.add_argument("--box-id", type=int, default=0)
    ap.add_argument("--method-name", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--protocol-root", required=True)
    ap.add_argument("--svo-cache", required=True)
    ap.add_argument("--load-fit", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-stars", type=int, default=40)
    ap.add_argument("--cut-filters", default="F277W,F200W")
    a = ap.parse_args()

    import torchfits
    from torchsky.filter_profiles import bandpass_from_svo
    from torchsky.instrument import instrument_description
    from torchsky.map.exposure_fit import SkyFit, load_exposures
    from torchsky.map.exposure_fit import _fit as F
    from torchsky.map.exposure_fit import _load as L
    from torchsky.map.exposure_fit._observations import observation_to_record
    from torchsky.map.exposure_fit._skyfit import _module_state

    sp = json.load(open(a.splits or os.path.join(a.protocol_root, f"splits_{a.field}.json")))
    box = next(b for b in sp["boxes"] if int(b["id"]) == a.box_id)
    half = box["size_arcsec"] / 2 + 1.0
    split = sp["splits"][a.split]
    held, train = set(split["heldout"]), set(split["train"])
    ex = [e for e in sp["exposures"] if e["rootname"] in held | train and str(a.box_id) in {str(k) for k in e.get("boxes", {})}]
    by_root = {e["rootname"]: e for e in ex}
    descs = []
    for key in sorted({e.get("instrument", "NIRCAM") for e in ex}):
        fac, ins = SVO[key]
        curves = {}
        for f in sorted({e["filter"] for e in ex if e.get("instrument", "NIRCAM") == key}):
            spec = bandpass_from_svo(band_name=f, facility=fac, instrument=ins, filter_id=f"{fac}/{ins}.{f}", prefer="any", cache_dir=a.svo_cache)
            lam = torch.as_tensor(np.asarray(spec["transmission_wavelength"], np.float64) / 1e4)
            curves[f] = (lam, torch.as_tensor(np.asarray(spec["transmission_throughput"], np.float64)))
        descs.append(instrument_description(key).with_filter_curves(curves))
    desc_by = {d.name: d for d in descs}

    t0 = time.perf_counter()
    obs = load_exposures([e["path"] for e in ex], descs, (box["ra"], box["dec"], half))
    print(f"loaded {len(obs)} observations in {time.perf_counter() - t0:.0f} s", flush=True)
    fit = SkyFit.load(a.load_fit, device=a.device)
    names, model = fit.exposure_names, fit.operator
    meta, cfg, dev = model.meta, model.cfg, model.dev
    cut_filters = set(a.cut_filters.split(","))
    rows, stamps, cuts = [], {}, {}
    pool = torch.nn.functional.max_pool2d
    with _module_state(domain=fit._domain(), item_chunk=cfg.item_chunk), torch.no_grad():
        P = {k: v.detach() for k, v in model.prepare().items()}
        shifts = (model.affine * model.aff_scale)[:, 4:6].cpu().numpy()
        for o in obs:
            name = str(o.header["TSNAME"])
            root = next((r for r in by_root if name.startswith(r)), None)
            if name not in names or root is None:
                print(f"skipped {name}: not in the fit", flush=True)
                continue
            k = names.index(name)
            path = by_root[root]["path"]
            rec = observation_to_record(o, filt=meta["filt"][k], inst=meta["inst"][k], chan=meta["chan"][k], det=meta["det"][k],
                                        bandpass=model.fset.filters[meta["filt"][k]], name=name)
            e = dataclasses.replace(rec, eid=k, cid=k, extra=dict(rec.extra), d=rec.d.to(dev), sig=rec.sig.to(dev), valid=rec.valid.to(dev),
                                    X=rec.X.to(dev), Y=rec.Y.to(dev))
            m, pv, _ = F.predict_exposure(model, e, P, cfg)
            fin = torch.isfinite(m)
            v = e.valid & pv & fin
            z2 = ((e.d - m) / e.sig)[v].double() ** 2
            bright = (e.d / e.sig)[v] > 50
            ny, nx = m.shape
            y0, x0 = rec.cut0
            # data-quality word of the same cut, read from the file
            desc = desc_by[str(o.header["TSINST"])]
            dq_full = torchfits.read_tensor(path, L._resolve_hdu(path, desc.quality_hdu, None))
            dq = torch.as_tensor(np.asarray(dq_full).astype(np.int64))[y0:y0 + ny, x0:x0 + nx].to(dev)
            if dq.shape != m.shape:
                print(f"WARNING {name}: data-quality cut {tuple(dq.shape)} against model {tuple(m.shape)}; bits not recorded", flush=True)
                dq = torch.zeros_like(m, dtype=torch.int64)
            mm = torch.where(fin, m, torch.zeros_like(m)).clamp(min=0)
            inbox = fin & pv
            light = float(mm[inbox].sum())
            h0 = torchfits.read_header(path, 0)
            h1 = torchfits.read_header(path, L._resolve_hdu(path, desc.science_hdu, None))
            bits = {str(b): int(((dq >> b) & 1)[inbox].sum()) for b in range(32) if int(((dq >> b) & 1)[inbox].sum())}
            row = {"name": name, "root": root, "split": "held" if root in held else "train", "visit": str(by_root[root].get("visit_key", "")),
                   "program": by_root[root].get("program"), "observation": by_root[root].get("observation"), "filter": str(o.band_name),
                   "shape": [ny, nx], "cut0": [int(y0), int(x0)],
                   "n": int(v.sum()), "chi2_n": float(z2.mean()) if int(v.sum()) else None,
                   "n_bright": int(bright.sum()), "chi2_n_bright": float(z2[bright].mean()) if int(bright.sum()) else None,
                   "n_inbox": int(inbox.sum()), "n_dropped": int((inbox & ~e.valid).sum()),
                   "model_light_on_dropped": float(mm[inbox & ~e.valid].sum()) / light if light > 0 else None,
                   "dq_bits_inbox": bits, "peak_data": float(e.d[v].max()) if int(v.sum()) else None,
                   "peak_model": float(mm[inbox].max()) if int(inbox.sum()) else None,
                   "shift_mas": [round(1e3 * float(shifts[k, 0]), 1), round(1e3 * float(shifts[k, 1]), 1)],
                   "cards": {c: (h0.get(c) if not isinstance(h0.get(c), bytes) else str(h0.get(c))) for c in CARDS0},
                   "sci_cards": {c: h1.get(c) for c in CARDS1}}
            rows.append(row)
            # the brightest local maxima of the model, away from the edges: the same stars in every exposure
            peak = (mm == pool(mm[None, None], 7, 1, 3)[0, 0]) & inbox
            peak[:HALF], peak[-HALF:], peak[:, :HALF], peak[:, -HALF:] = False, False, False, False
            idx = torch.nonzero(peak)
            if idx.shape[0]:
                order = torch.argsort(mm[idx[:, 0], idx[:, 1]], descending=True)[: a.n_stars]
                idx = idx[order]
            n = idx.shape[0]
            st = {key: np.full((a.n_stars, 2 * HALF + 1, 2 * HALF + 1), np.nan, np.float32) for key in ("d", "m", "sig")}
            st["valid"] = np.zeros((a.n_stars, 2 * HALF + 1, 2 * HALF + 1), bool)
            st["dq"] = np.zeros((a.n_stars, 2 * HALF + 1, 2 * HALF + 1), np.int64)
            pos = np.full((a.n_stars, 4), np.nan, np.float32)
            for j in range(n):
                iy, ix = int(idx[j, 0]), int(idx[j, 1])
                sl = (slice(iy - HALF, iy + HALF + 1), slice(ix - HALF, ix + HALF + 1))
                st["d"][j], st["m"][j], st["sig"][j] = e.d[sl].cpu().numpy(), m[sl].cpu().numpy(), e.sig[sl].cpu().numpy()
                st["valid"][j], st["dq"][j] = (e.valid & pv)[sl].cpu().numpy(), dq[sl].cpu().numpy()
                pos[j] = [iy, ix, float(e.X[iy, ix]), float(e.Y[iy, ix])]
            for key, arr in st.items():
                stamps[f"{name}__{key}"] = arr
            stamps[f"{name}__pos"] = pos
            if str(o.band_name) in cut_filters:
                cuts[f"{name}__d"], cuts[f"{name}__m"] = e.d.cpu().numpy().astype(np.float32), m.cpu().numpy().astype(np.float32)
                cuts[f"{name}__sig"], cuts[f"{name}__valid"] = e.sig.cpu().numpy().astype(np.float32), (e.valid & pv).cpu().numpy()
            c = row["cards"]
            print(f"{row['split']:5s} obs {row['program']}:{row['observation']} {name} {row['filter']}: chi2/N {row['chi2_n']:.3f}, bright "
                  f"{row['chi2_n_bright']} (N {row['n_bright']}), {c.get('READPATT')} groups {c.get('NGROUPS')} ints {c.get('NINTS')} "
                  f"time {c.get('EFFEXPTM')} s, dropped {row['n_dropped']} of {row['n_inbox']}, light on dropped "
                  f"{row['model_light_on_dropped']:.4f}, stars {n}", flush=True)
    json.dump({"fit": a.load_fit, "rows": rows}, open(os.path.join(a.out, "check0a.json"), "w"), indent=1, default=str)
    np.savez_compressed(os.path.join(a.out, "check0a_stamps.npz"), **stamps)
    np.savez_compressed(os.path.join(a.out, "check0a_cuts.npz"), **cuts)
    print(f"wrote {len(rows)} rows, {len(stamps) // 6} stamp sets, {len(cuts) // 4} cuts to {a.out}", flush=True)


if __name__ == "__main__":
    main()
