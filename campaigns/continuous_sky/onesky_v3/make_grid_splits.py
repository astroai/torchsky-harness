"""Protocol v1 on a grid of boxes: the SMACS splits with box 0 widened to an n x n grid of 20.48" boxes centred on it.

    python make_grid_splits.py splits_SMACS_cross.json splits_SMACS_grid3.json --grid 3 [--remap OLD=NEW ...] [--workers 8]

--remap OLD=NEW swaps a path prefix of the base's files, for reading them and in the written list (the data moved on 28 Nov 2026).

Why: protocol v1 scores one 20.48" box, a third of a NIRCam detector. The response (kernel across the detector, throughput, noise) then
sees little of each detector, and a fit of more sky cannot be scored. Here the same held-out units are scored on more boxes, so box 0's
pixels and scores stay comparable with every v1 run, and the outer boxes add area.

What it writes (the v1 schema, so make_heldout_masks.py, score_common.py and score_cross.py read it unchanged):
  boxes      n x n boxes of side --size arcsec; box 0 is v1's box (the centre); the others are numbered row by row from the north-east
             corner, skipping the centre. Box k's centre is the point (X_k, Y_k) = (i, j) x size of the tangent plane at box 0's centre
             (X west, Y north), so the grid tiles that plane; each box is then a square on its own tangent plane (load_exposures, the
             fit), which differs from the plane's square by about size x (size / 206265)^2: nothing at 20 arcsec.
  exposures  the base list, each with "boxes" {box id: cover fraction} for every box it overlaps (fraction > 0); exposures that overlap
             no box are dropped.
  splits     every split of the base, rebuilt on the grid. A held-out UNIT is kept whole (protocol v1 A3): for NIRCam a dither
             position (dither_group: every detector image of one pointing in one filter), for HST one exposure. A unit held out in the
             base is held out here, with every image of it that overlaps a box; every other image that overlaps a box trains.

Cover fraction (as protocol v1, A1): the fraction of a 21 x 21 grid of points of the box (on its own tangent plane) that falls inside
the image array, by the header WCS of the science extension (SIP; HST lookup-table corrections are not applied). Headers are read with
torchfits; astropy.wcs evaluates them (a reference library, not the subject).

Checks printed (and stored under "grid_report"): per (filter, box), the number of TRAINING dither units covering the box (summed cover of
the unit's images >= 0.5, capped at 1), and the held-out units that reach it. A box with fewer than --min-train-dithers training units in
some filter is reported, not dropped: the runner can leave it out with --boxes.
"""

import argparse
import collections
import copy
import datetime
import json
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def grid_boxes(centre, size, n):
    """n x n boxes; box 0 at the centre (centre = (ra, dec) of the base box)."""
    if n % 2 != 1:
        raise SystemExit("--grid must be odd (box 0 at the centre)")
    a0, d0 = math.radians(centre[0]), math.radians(centre[1])
    h = n // 2
    out = [{"id": 0, "ra": centre[0], "dec": centre[1], "size_arcsec": size, "grid_ij": [0, 0]}]
    k = 1
    for j in range(h, -h - 1, -1):  # north first
        for i in range(-h, h + 1):  # east first (X west negative)
            if i == 0 and j == 0:
                continue
            xi, eta = math.radians(-i * size / 3600.0), math.radians(j * size / 3600.0)  # xi east = -X
            rho = math.hypot(xi, eta)
            c = math.atan(rho)
            dec = math.asin(math.cos(c) * math.sin(d0) + eta * math.sin(c) * math.cos(d0) / rho)
            ra = a0 + math.atan2(xi * math.sin(c), rho * math.cos(d0) * math.cos(c) - eta * math.sin(d0) * math.sin(c))
            out.append({"id": k, "ra": math.degrees(ra) % 360.0, "dec": math.degrees(dec), "size_arcsec": size, "grid_ij": [i, j]})
            k += 1
    return out


def box_points(box, n=21):
    """RA, Dec [deg] of an n x n grid of points of the box (square on the tangent plane at its centre, north up)."""
    h = box["size_arcsec"] / 2.0
    g = np.linspace(-h, h, n)
    xi, eta = np.meshgrid(g, g)
    xi, eta = np.radians(xi.ravel() / 3600.0), np.radians(eta.ravel() / 3600.0)
    ra0, dec0 = math.radians(box["ra"]), math.radians(box["dec"])
    rho = np.hypot(xi, eta)
    c = np.arctan(rho)
    with np.errstate(invalid="ignore", divide="ignore"):
        dec = np.arcsin(np.cos(c) * math.sin(dec0) + np.where(rho > 0, eta * np.sin(c) * math.cos(dec0) / rho, 0.0))
        ra = ra0 + np.arctan2(xi * np.sin(c), rho * math.cos(dec0) * np.cos(c) - eta * math.sin(dec0) * np.sin(c))
    return np.degrees(ra), np.degrees(dec)


def cover_fractions(path, boxes):
    """{box id: cover fraction > 0} of the image's science array (header WCS)."""
    import torchfits
    from astropy.wcs import WCS

    h = dict(torchfits.read_header(path, 1))
    w = WCS({k: v for k, v in h.items() if k not in ("", "COMMENT", "HISTORY")}, relax=True)
    nx, ny = int(h["NAXIS1"]), int(h["NAXIS2"])
    out = {}
    for b in boxes:
        ra, dec = box_points(b)
        px, py = w.all_world2pix(ra, dec, 0)
        ok = (px >= -0.5) & (px <= nx - 0.5) & (py >= -0.5) & (py <= ny - 0.5)
        f = float(ok.mean())
        if f > 0:
            out[str(b["id"])] = round(f, 4)
    return out


def unit_of(e):
    return e["dither_group"] if e.get("instrument", "NIRCAM") == "NIRCAM" else e["rootname"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("base")
    ap.add_argument("out")
    ap.add_argument("--grid", type=int, default=3)
    ap.add_argument("--size", type=float, default=None, help="box side [arcsec] (default the base box's)")
    ap.add_argument("--remap", action="append", default=[], help="OLD=NEW path prefix of the base's files (read and written)")
    ap.add_argument("--min-train-dithers", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    sp = json.load(open(a.base))
    b0 = next(b for b in sp["boxes"] if int(b["id"]) == 0)
    size = float(a.size or b0["size_arcsec"])
    boxes = grid_boxes((float(b0["ra"]), float(b0["dec"])), size, a.grid)
    remap = [kv.split("=", 1) for kv in a.remap]

    def local(p):
        for old, new in remap:
            if p.startswith(old):
                return new + p[len(old):]
        return p

    ex = sp["exposures"]
    with ThreadPoolExecutor(a.workers) as pool:
        covers = list(pool.map(lambda e: cover_fractions(local(e["path"]), boxes), ex))
    keep = []
    for e, c in zip(ex, covers):
        if c:
            e2 = dict(e)
            e2["boxes"] = c
            e2["path"] = local(e["path"])
            keep.append(e2)
    roots = {e["rootname"] for e in keep}
    by_root = {e["rootname"]: e for e in ex}
    splits = {}
    for name, s in sp["splits"].items():
        held_units = {unit_of(by_root[r]) for r in s["heldout"] if r in by_root}
        held = sorted(e["rootname"] for e in keep if unit_of(e) in held_units)
        train = sorted(e["rootname"] for e in keep if unit_of(e) not in held_units)
        s2 = {k: v for k, v in s.items() if k not in ("train", "heldout", "n_train", "n_heldout")}
        s2.update(train=train, heldout=held, n_train=len(train), n_heldout=len(held),
                  rule=(s.get("rule", "") + f" | grid {a.grid} x {a.grid} of {size} arcsec boxes: the held-out units of the base (NIRCam "
                        "dither positions, HST exposures), every image of them that overlaps a box"))
        splits[name] = s2

    # coverage report: training units covering each (filter, box), held-out units reaching it
    rep = {}
    for name, s in splits.items():
        tr, he = set(s["train"]), set(s["heldout"])
        cov = collections.defaultdict(float)
        for e in keep:
            for bid, f in e["boxes"].items():
                cov[(e.get("instrument", "NIRCAM"), e["filter"], bid, unit_of(e), e["rootname"] in tr)] += f
        tab = collections.defaultdict(lambda: {"train_units": 0, "held_units": 0})
        for (ins, filt, bid, u, is_tr), f in cov.items():
            key = f"{ins}/{filt}/box{bid}"
            if is_tr and min(f, 1.0) >= 0.5:
                tab[key]["train_units"] += 1
            if not is_tr and u is not None and any(e["rootname"] in he and unit_of(e) == u for e in keep):
                tab[key]["held_units"] += 1
        short = sorted(k for k, v in tab.items() if k.startswith("NIRCAM/") and v["train_units"] < a.min_train_dithers)
        rep[name] = {"table": dict(sorted(tab.items())), "nircam_short": short}
        print(f"{name}: {len(s['train'])} train / {len(s['heldout'])} held-out images on the grid; NIRCam (filter, box) with fewer than "
              f"{a.min_train_dithers} training dithers: {short or 'none'}")

    out = copy.deepcopy({k: v for k, v in sp.items() if k not in ("boxes", "exposures", "splits", "n_exposures")})
    out.update(
        protocol=str(sp.get("protocol", "v1")) + f"+grid{a.grid}",
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        boxes=boxes, n_exposures=len(keep), exposures=keep, splits=splits, grid_report=rep,
        notes=list(sp.get("notes") or []) + [f"make_grid_splits.py: {a.grid} x {a.grid} grid of {size} arcsec boxes centred on box 0; "
                                              f"{len(keep)} of {len(ex)} base images overlap the grid; {len(ex) - len(roots)} dropped"],
    )
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"wrote {a.out}: {len(boxes)} boxes, {len(keep)} images")
    for b in boxes:
        n = collections.Counter(e.get("instrument", "NIRCAM") for e in keep if str(b["id"]) in e["boxes"])
        print(f"  box {b['id']} {b['grid_ij']} ({b['ra']:.6f}, {b['dec']:.6f}): images {dict(n)}")


if __name__ == "__main__":
    main()
