"""SPHEREx Level-2 images over a field, and a pilot set of cutouts there (One Sky v7 track A, scouting 2 for
the NEP deep field; ROADMAP_AND_HANDOFF.md 5.15).

1. Metadata (IRSA TAP, `spherex.obscore`): every image whose footprint holds the field centre, with its
   bandpass (detector), times, Level-2 version and access URL, written as a CSV for later fetch jobs; the
   distinct exposures (a QR3 or DR1 reprocessing supersedes the QR2 file of the same exposure); and the
   image counts at offsets of `--offsets` degrees, to see how the depth falls off. When obscore's URLs are not
   IBE URLs (the only ones the cutout service takes), the images come from `spherex.artifact` x
   `spherex.plane` as in IRSA's cutout tutorial.
2. Format check: `--check` cutouts of `--size` arcmin around the centre from IRSA's cutout service
   (`<access_url>?center=<ra>,<dec>&size=<size>arcmin`), to scratch: bytes, HDU names and shapes, and
   whether `space_loaders.load_spherex_exposure` reads them (PSF format, wavelength range, shape).
3. Pilot (`--pilot N`): N cutouts of distinct exposures (newest version), spread evenly over the detectors
   and over time, to `--data-dir`, with the URL, sha256 and size of each in `manifest.csv`. It is refused
   when N times the mean size of the checked cutouts exceeds `--max-gb`.
4. With `--zensus`, the zensus spec-z inside the cutout square (all, good, good galaxies).

Runs on CANFAR; the images stay there. Writes one JSON, the metadata CSV, and the pilot files.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import gzip
import hashlib
import io
import json
import math
import os
import re
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from typing import Any, Callable

import numpy as np

TAP = "https://irsa.ipac.caltech.edu/TAP/sync"
WANT_COLS = [
    "obs_id",
    "obs_publisher_did",
    "access_url",
    "access_estsize",
    "energy_bandpassname",
    "t_min",
    "t_max",
    "t_exptime",
    "em_min",
    "em_max",
    "calib_level",
    "dataproduct_type",
    "dataproduct_subtype",
    "obs_collection",
]
Fetch = Callable[[str, float], bytes]


def http_get(url: str, timeout: float = 120.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "torchsky-lab-scout/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def tap_query(
    query: str, fetch: Fetch = http_get, timeout: float = 300.0
) -> list[dict[str, str]]:
    """Rows of a synchronous ADQL query as dicts of strings; a VOTable error document raises."""
    url = (
        TAP
        + "?"
        + urllib.parse.urlencode({"QUERY": query, "LANG": "ADQL", "FORMAT": "csv"})
    )
    text = fetch(url, timeout).decode("utf-8", "replace")
    if text.lstrip().startswith("<"):
        msg = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text)).strip()
        raise RuntimeError(f"TAP error: {msg[:400]}")
    return list(csv.DictReader(io.StringIO(text)))


def obscore_columns(fetch: Fetch = http_get) -> list[str]:
    q = "SELECT TOP 1 * FROM spherex.obscore"
    url = (
        TAP
        + "?"
        + urllib.parse.urlencode({"QUERY": q, "LANG": "ADQL", "FORMAT": "csv"})
    )
    text = fetch(url, 120.0).decode("utf-8", "replace")
    if text.lstrip().startswith("<"):
        raise RuntimeError(f"TAP error: {text[:300]}")
    return next(csv.reader(io.StringIO(text)))


def images_at(
    ra: float, dec: float, cols: list[str], fetch: Fetch = http_get
) -> list[dict[str, str]]:
    q = (
        f"SELECT {', '.join(cols)} FROM spherex.obscore WHERE "
        f"CONTAINS(POINT('ICRS', {ra:.6f}, {dec:.6f}), s_region) = 1"
    )
    return tap_query(q, fetch)


def count_at(ra: float, dec: float, fetch: Fetch = http_get) -> int:
    q = (
        "SELECT COUNT(*) AS n FROM spherex.obscore WHERE "
        f"CONTAINS(POINT('ICRS', {ra:.6f}, {dec:.6f}), s_region) = 1"
    )
    rows = tap_query(q, fetch)
    return int(next(iter(rows[0].values()))) if rows else 0


def offset_point(
    ra: float, dec: float, d_east_deg: float, d_north_deg: float
) -> tuple[float, float]:
    """The point d_east, d_north degrees from (ra, dec) on the gnomonic tangent plane."""
    x, y = math.radians(d_east_deg), math.radians(d_north_deg)
    d0, a0 = math.radians(dec), math.radians(ra)
    den = math.cos(d0) - y * math.sin(d0)
    a = a0 + math.atan2(x, den)
    d = math.atan2(math.sin(d0) + y * math.cos(d0), math.hypot(x, den))
    return math.degrees(a) % 360.0, math.degrees(d)


def l2_version(text: str) -> int | None:
    m = re.search(r"l2b-v(\d+)", text or "")
    return int(m.group(1)) if m else None


def exposure_key(text: str) -> str:
    """The exposure a file belongs to, whatever its processing version: `level2_<week>_<...>_<det>`."""
    m = re.search(r"(level2_[^/?]*?)_spx_l2b-v\d+", text or "")
    return m.group(1) if m else (text or "")


def newest_per_exposure(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """One row per exposure: the highest Level-2 version (QR3 / DR1 reprocessings supersede QR2)."""
    best: dict[str, dict[str, str]] = {}
    for r in rows:
        k = exposure_key(r.get("access_url", "")) or r.get("obs_id", "")
        v = l2_version(r.get("access_url", "")) or -1
        if k not in best or v > (l2_version(best[k].get("access_url", "")) or -1):
            best[k] = r
    return list(best.values())


def artifact_rows(
    ra: float, dec: float, fetch: Fetch = http_get
) -> list[dict[str, str]]:
    """The same images from `spherex.artifact` x `spherex.plane` (IRSA's cutout tutorial), with IBE URLs."""
    q = (
        "SELECT 'https://irsa.ipac.caltech.edu/' || a.uri AS access_url, p.energy_bandpassname, "
        "p.time_bounds_lower AS t_min, p.planeid AS obs_id FROM spherex.artifact a JOIN spherex.plane p "
        f"ON a.planeid = p.planeid WHERE 1 = CONTAINS(POINT('ICRS', {ra:.6f}, {dec:.6f}), p.poly)"
    )
    return tap_query(q, fetch)


def is_level2(row: dict[str, str]) -> bool:
    cl = (row.get("calib_level") or "").strip()
    return cl in ("", "2")


def cutout_url(access_url: str, ra: float, dec: float, size_arcmin: float) -> str:
    sep = "&" if "?" in access_url else "?"
    return f"{access_url}{sep}center={ra:.6f},{dec:.6f}&size={size_arcmin:g}arcmin"


def local_name(access_url: str, size_arcmin: float) -> str:
    base = os.path.basename(urllib.parse.urlparse(access_url).path)
    stem = base[:-5] if base.endswith(".fits") else base
    return f"{stem}_cutout{size_arcmin:g}arcmin.fits"


def as_fits_bytes(data: bytes) -> bytes:
    """Gunzip if gzipped; refuse anything that is not a FITS file."""
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    if not data.startswith(b"SIMPLE"):
        head = data[:200].decode("latin-1", "replace")
        raise ValueError(f"not a FITS file ({len(data)} bytes): {head!r}")
    return data


def fetch_to(
    url: str, path: str, fetch: Fetch = http_get, tries: int = 4
) -> dict[str, Any]:
    """Download to path (atomic rename) with retries; returns bytes and sha256."""
    err = None
    for i in range(tries):
        try:
            data = as_fits_bytes(fetch(url, 300.0))
            tmp = path + ".part"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
            return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        except Exception as exc:  # noqa: BLE001 (retried, then reported)
            err = f"{type(exc).__name__}: {exc}"[:300]
            time.sleep(2.0**i)
    raise RuntimeError(err)


def spread_selection(rows: list[dict[str, str]], n: int) -> list[dict[str, str]]:
    """n rows spread evenly over bandpasses (equal shares, the remainder to the largest groups) and, within a
    bandpass, evenly over start time. Deterministic."""
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        groups[r.get("energy_bandpassname", "")].append(r)
    if n <= 0 or not groups:
        return []
    names = sorted(groups, key=lambda g: (-len(groups[g]), g))
    share = {g: 0 for g in names}
    left = min(n, len(rows))
    while left > 0:
        open_ = [g for g in names if share[g] < len(groups[g])]
        if not open_:
            break
        each = max(1, left // len(open_))
        for g in open_:
            take = min(each, len(groups[g]) - share[g], left)
            share[g] += take
            left -= take
            if left == 0:
                break
    out = []
    for g in names:
        rs = sorted(
            groups[g], key=lambda r: (_float(r.get("t_min")), r.get("obs_id", ""))
        )
        k = share[g]
        if k:
            idx = np.unique(np.round(np.linspace(0, len(rs) - 1, k)).astype(int))
            out += [rs[i] for i in idx]
    return out


def _float(v: Any) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def summarise_rows(rows: list[dict[str, str]]) -> dict[str, Any]:
    by_band = Counter(r.get("energy_bandpassname", "") for r in rows)
    by_ver = Counter(
        str(l2_version(r.get("access_url", "") + r.get("obs_id", ""))) for r in rows
    )
    t = np.array([_float(r.get("t_min")) for r in rows])
    texp = np.array([_float(r.get("t_exptime")) for r in rows])
    kinds = Counter(
        "/".join(
            (r.get(k) or "")
            for k in ("dataproduct_type", "dataproduct_subtype", "calib_level")
        )
        for r in rows
    )
    hosts = Counter(urllib.parse.urlparse(r.get("access_url", "")).netloc for r in rows)
    ok_t = t[np.isfinite(t)]
    return {
        "n": len(rows),
        "per_bandpass": dict(sorted(by_band.items())),
        "per_l2_version": dict(sorted(by_ver.items())),
        "kinds": dict(kinds),
        "access_hosts": dict(hosts),
        "t_min_range_mjd": [float(ok_t.min()), float(ok_t.max())]
        if ok_t.size
        else None,
        "n_days": int(np.unique(np.floor(ok_t)).size) if ok_t.size else 0,
        "t_exptime_median_s": float(np.nanmedian(texp))
        if np.isfinite(texp).any()
        else None,
    }


def check_cutout(
    path: str, ra: float, dec: float, loader: Callable | None
) -> dict[str, Any]:
    """HDU names and shapes (torchfits), and what the track A loader makes of the file."""
    import torchfits

    from audit_headers_s2 import read_header_upper

    out: dict[str, Any] = {
        "file": os.path.basename(path),
        "bytes": os.path.getsize(path),
    }
    hdus = []
    for i in range(int(torchfits.read_num_hdus(path))):
        hdr = read_header_upper(path, i)
        hdus.append(
            {
                "i": i,
                "extname": str(torchfits.read_extname(path, i) or ""),
                "naxis": [
                    int(hdr.get(f"NAXIS{k}", 0))
                    for k in range(1, int(hdr.get("NAXIS", 0)) + 1)
                ],
            }
        )
    out["hdus"] = hdus
    if loader is not None:
        try:
            b = loader(path, ra0_deg=ra, dec0_deg=dec)
            e = b.exposure
            lam = np.asarray(b.lam_map_um, dtype=float)
            out["loader"] = {
                "shape": list(np.asarray(e.y).shape),
                "psf_format": b.psf_format,
                "detector": b.detector,
                "lam_um": [float(np.nanmin(lam)), float(np.nanmax(lam))]
                if lam.size
                else None,
                "good_frac": float(np.asarray(e.mask, dtype=float).mean()),
            }
        except Exception as exc:  # noqa: BLE001 (a format finding, not a job failure)
            out["loader"] = {"error": f"{type(exc).__name__}: {exc}"[:400]}
    return out


def zensus_in_box(
    catalog: str, ra: float, dec: float, size_arcmin: float, wspec_min: float
) -> dict[str, Any]:
    """Zensus rows inside the cutout square (tangent-plane box about the centre)."""
    import polars as pl

    from zensus_field_counts import (
        ang_sep_deg,
        catalog_partitions,
        disc_partition_files,
    )

    half = size_arcmin / 120.0
    files = disc_partition_files(
        catalog, catalog_partitions(catalog), ra, dec, half * math.sqrt(2) + 0.01
    )
    if not files:
        return {"n_rows": 0, "files": 0}
    df = (
        pl.scan_parquet(files)
        .select(["ra", "dec", "zspec", "wspec", "prob_str"])
        .collect()
    )
    r, d = df["ra"].to_numpy(), df["dec"].to_numpy()
    d0, a0 = math.radians(dec), math.radians(ra)
    dr, dd = np.radians(r) - a0, np.radians(d)
    cosc = math.sin(d0) * np.sin(dd) + math.cos(d0) * np.cos(dd) * np.cos(dr)
    xi = np.degrees(np.cos(dd) * np.sin(dr) / cosc)
    eta = np.degrees(
        (math.cos(d0) * np.sin(dd) - math.sin(d0) * np.cos(dd) * np.cos(dr)) / cosc
    )
    inside = (np.abs(xi) <= half) & (np.abs(eta) <= half) & (cosc > 0)
    z = df["zspec"].cast(float, strict=False).fill_null(float("nan")).to_numpy()
    w = df["wspec"].cast(float, strict=False).fill_null(float("nan")).to_numpy()
    ps = df["prob_str"].cast(float, strict=False).fill_null(float("nan")).to_numpy()
    good = inside & np.isfinite(z) & (w >= wspec_min)
    gal = good & ~(ps >= 0.5)
    zg = z[gal]
    return {
        "n_rows": int(inside.sum()),
        "n_spec": int((inside & np.isfinite(z)).sum()),
        "n_good": int(good.sum()),
        "n_good_gal": int(gal.sum()),
        "gal_z_quantiles": np.percentile(zg, [5, 25, 50, 75, 95]).tolist()
        if zg.size
        else None,
        "max_sep_deg": float(ang_sep_deg(r[inside], d[inside], ra, dec).max())
        if inside.any()
        else None,
    }


def main(
    argv: list[str] | None = None,
    fetch: Fetch = http_get,
    loader: Callable | None = None,
) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", default="NEP_deep")
    ap.add_argument("--ra", type=float, default=270.0)
    ap.add_argument("--dec", type=float, default=66.5607)
    ap.add_argument("--offsets", default="0.5,1.0,2.0")
    ap.add_argument("--size", type=float, default=10.0, help="cutout side, arcmin")
    ap.add_argument("--check", type=int, default=3)
    ap.add_argument("--pilot", type=int, default=0)
    ap.add_argument("--max-gb", type=float, default=25.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--scratch", default="/scratch/job/cutout_check")
    ap.add_argument("--zensus", default="")
    ap.add_argument("--wspec-min", type=float, default=0.9)
    ap.add_argument("--no-loader", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if loader is None and not a.no_loader:
        from space_loaders import load_spherex_exposure as loader  # noqa: N813

    out: dict[str, Any] = {
        "field": a.name,
        "ra": a.ra,
        "dec": a.dec,
        "size_arcmin": a.size,
    }
    rc = 0
    t0 = time.perf_counter()
    cols_all = obscore_columns(fetch)
    cols = [c for c in WANT_COLS if c in cols_all]
    if "access_url" not in cols:
        raise RuntimeError(f"spherex.obscore has no access_url column: {cols_all}")
    out["obscore_columns"] = cols_all
    rows_all = images_at(a.ra, a.dec, cols, fetch)
    rows = [r for r in rows_all if is_level2(r)]
    n_ibe = sum("/ibe/data/" in r.get("access_url", "") for r in rows)
    out["metadata_source"] = "spherex.obscore"
    if rows and n_ibe == 0:
        # IRSA's cutout service works on /ibe/data/ URLs only
        rows = rows_all = artifact_rows(a.ra, a.dec, fetch)
        cols = ["access_url", "energy_bandpassname", "t_min", "obs_id"]
        out["metadata_source"] = (
            "spherex.artifact x spherex.plane (obscore URLs are not IBE)"
        )
    out["images_at_centre"] = summarise_rows(rows)
    out["images_at_centre"]["n_all_levels"] = len(rows_all)
    newest = newest_per_exposure(rows)
    out["exposures_at_centre"] = summarise_rows(newest)
    print(
        f"[spherex] {a.name}: {len(rows)} Level-2 images hold the centre ({len(rows_all)} rows), "
        f"{len(newest)} distinct exposures; "
        f"per bandpass {out['images_at_centre']['per_bandpass']}; versions "
        f"{out['images_at_centre']['per_l2_version']} ({time.perf_counter() - t0:.0f}s)",
        flush=True,
    )
    meta_csv = os.path.splitext(a.out)[0] + "_images.csv"
    with open(meta_csv, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)
    out["images_csv"] = meta_csv

    offs = {}
    for r_off in [float(x) for x in a.offsets.split(",") if x.strip()]:
        for lab, (de, dn) in {
            "E": (r_off, 0),
            "N": (0, r_off),
            "W": (-r_off, 0),
            "S": (0, -r_off),
        }.items():
            ra1, dec1 = offset_point(a.ra, a.dec, de, dn)
            try:
                offs[f"{r_off:g}{lab}"] = {
                    "ra": ra1,
                    "dec": dec1,
                    "n": count_at(ra1, dec1, fetch),
                }
            except Exception as exc:  # noqa: BLE001
                offs[f"{r_off:g}{lab}"] = {
                    "ra": ra1,
                    "dec": dec1,
                    "error": str(exc)[:200],
                }
    out["counts_at_offsets"] = offs
    print(
        "[spherex] images at offsets: "
        + ", ".join(f"{k} {v.get('n', 'err')}" for k, v in offs.items()),
        flush=True,
    )

    if a.zensus:
        try:
            out["zensus_in_box"] = zensus_in_box(
                a.zensus, a.ra, a.dec, a.size, a.wspec_min
            )
            print(
                f"[zensus] in the {a.size:g}' box: {out['zensus_in_box']}", flush=True
            )
        except Exception as exc:  # noqa: BLE001
            out["zensus_in_box"] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
            rc = 1

    checks = []
    if a.check > 0 and newest:
        os.makedirs(a.scratch, exist_ok=True)
        for r in spread_selection(newest, a.check):
            url = cutout_url(r["access_url"], a.ra, a.dec, a.size)
            path = os.path.join(a.scratch, local_name(r["access_url"], a.size))
            try:
                got = fetch_to(url, path, fetch)
                c = check_cutout(path, a.ra, a.dec, loader)
                c.update(got, url=url, bandpass=r.get("energy_bandpassname"))
            except Exception as exc:  # noqa: BLE001
                c = {"url": url, "error": f"{type(exc).__name__}: {exc}"[:400]}
                rc = 1
            checks.append(c)
            print(f"[check] {json.dumps(c)[:600]}", flush=True)
    out["checks"] = checks

    sizes = [c["bytes"] for c in checks if "bytes" in c]
    if a.pilot > 0:
        pilot: dict[str, Any] = {"requested": a.pilot}
        est = a.pilot * (float(np.mean(sizes)) if sizes else float("nan")) / 1e9
        pilot["estimated_gb"] = est
        if not sizes or not a.data_dir:
            pilot["skipped"] = "no checked cutout" if not sizes else "no --data-dir"
            rc = 1
        elif est > a.max_gb:
            pilot["skipped"] = f"estimated {est:.1f} GB exceeds --max-gb {a.max_gb:g}"
        else:
            os.makedirs(a.data_dir, exist_ok=True)
            sel = spread_selection(newest, a.pilot)
            t1 = time.perf_counter()

            def one(r: dict[str, str]) -> dict[str, Any]:
                url = cutout_url(r["access_url"], a.ra, a.dec, a.size)
                name = local_name(r["access_url"], a.size)
                path = os.path.join(a.data_dir, name)
                rec = {
                    "file": name,
                    "url": url,
                    "obs_id": r.get("obs_id", ""),
                    "bandpass": r.get("energy_bandpassname", ""),
                    "t_min": r.get("t_min", ""),
                }
                if os.path.exists(path):
                    rec.update(bytes=os.path.getsize(path), sha256="", status="present")
                    return rec
                try:
                    rec.update(fetch_to(url, path, fetch), status="ok")
                except Exception as exc:  # noqa: BLE001
                    rec.update(status=f"error: {exc}"[:300])
                return rec

            with cf.ThreadPoolExecutor(max(1, a.workers)) as ex:
                recs = list(ex.map(one, sel))
            man = os.path.join(a.data_dir, "manifest.csv")
            with open(man, "w", newline="") as f:
                wr = csv.DictWriter(
                    f,
                    fieldnames=[
                        "file",
                        "url",
                        "obs_id",
                        "bandpass",
                        "t_min",
                        "bytes",
                        "sha256",
                        "status",
                    ],
                )
                wr.writeheader()
                wr.writerows(recs)
            st = Counter(
                "error" if str(x["status"]).startswith("error") else x["status"]
                for x in recs
            )
            pilot.update(
                selected=len(sel),
                status=dict(st),
                per_bandpass=dict(Counter(x["bandpass"] for x in recs)),
                gb=sum(int(x.get("bytes") or 0) for x in recs) / 1e9,
                seconds=time.perf_counter() - t1,
                manifest=man,
                data_dir=a.data_dir,
            )
            if st.get("error"):
                rc = 1
        out["pilot"] = pilot
        print(f"[pilot] {json.dumps(pilot)}", flush=True)

    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(
        f"[spherex] wrote {a.out} and {meta_csv} in {time.perf_counter() - t0:.0f}s",
        flush=True,
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
