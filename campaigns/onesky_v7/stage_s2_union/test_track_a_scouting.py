"""Tests of the track A scouting scripts: zensus spec-z counts per field on a synthetic HATS catalogue, and the
SPHEREx PSF size measures on Gaussian kernels."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_HERE = Path(__file__).resolve().parent
for _d in ("", "../protocol_v2", "../test1_f6", "../test2_solver", "../test3_spectra"):
    _p = str((_HERE / _d).resolve())
    if _p not in sys.path:
        sys.path.insert(0, _p)

from spherex_psf_audit import kernel_size  # noqa: E402
from zensus_field_counts import ang_sep_deg, disc_pixels, partition_files  # noqa: E402

pl = pytest.importorskip("polars")


def _gauss_kernel(sigma_x: float, sigma_y: float, o: int, half: int = 8) -> np.ndarray:
    c = np.arange(-half * o, half * o + 1) / o
    yy, xx = np.meshgrid(c, c, indexing="ij")
    return np.exp(-0.5 * (xx**2 / sigma_x**2 + yy**2 / sigma_y**2))


def test_kernel_size_of_a_gaussian():
    k = kernel_size(_gauss_kernel(0.9, 0.6, 5), 5)
    assert k["var_x"] == pytest.approx(0.81, rel=1e-3)
    assert k["var_y"] == pytest.approx(0.36, rel=1e-3)
    assert abs(k["cov_xy"]) < 1e-9
    # half-maximum area of an elliptical Gaussian: pi * 2 ln 2 * sx * sy
    assert k["fwhm_area"] == pytest.approx(
        2.0 * math.sqrt(2 * math.log(2) * 0.9 * 0.6), rel=0.02
    )
    # 50 % encircled energy of a circular Gaussian: sigma sqrt(2 ln 2)
    kc = kernel_size(_gauss_kernel(0.8, 0.8, 10), 10)
    assert kc["r50"] == pytest.approx(0.8 * math.sqrt(2 * math.log(2)), abs=0.02)


def _write_hats(
    root: Path, order: int, ra: np.ndarray, dec: np.ndarray, cols: dict[str, np.ndarray]
) -> None:
    from torchsky.sphere.healpix import ang2pix_nested

    pix = ang2pix_nested(2**order, torch.as_tensor(ra), torch.as_tensor(dec)).numpy()
    df = pl.DataFrame({"ra": ra, "dec": dec, **cols, "_pix": pix})
    for p in np.unique(pix):
        d = root / "dataset" / f"Norder={order}" / f"Dir={(int(p) // 10000) * 10000}"
        d.mkdir(parents=True, exist_ok=True)
        df.filter(pl.col("_pix") == int(p)).drop("_pix").write_parquet(
            d / f"Npix={int(p)}.parquet"
        )


def test_disc_pixels_hold_every_row_of_the_disc(tmp_path):
    rng = np.random.default_rng(1)
    ra0, dec0, r = 270.0, 66.56, 3.0
    # rows uniform on a cap around the field (cos theta uniform)
    u = rng.uniform(math.cos(math.radians(4.0)), 1.0, 20000)
    th, ph = np.arccos(u), rng.uniform(0, 2 * np.pi, u.size)
    # rotate the cap from the pole to (ra0, dec0)
    v = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], 1)
    a0, d0 = math.radians(ra0), math.radians(dec0)
    z = np.array(
        [math.cos(d0) * math.cos(a0), math.cos(d0) * math.sin(a0), math.sin(d0)]
    )
    e = np.array([-math.sin(a0), math.cos(a0), 0.0])
    n = np.cross(z, e)
    w = v[:, :1] * e + v[:, 1:2] * n + v[:, 2:] * z
    ra = np.degrees(np.arctan2(w[:, 1], w[:, 0])) % 360.0
    dec = np.degrees(np.arcsin(np.clip(w[:, 2], -1, 1)))
    _write_hats(tmp_path, 5, ra, dec, {"zspec": rng.uniform(0, 1, u.size)})
    pix = disc_pixels(5, ra0, dec0, r)
    files = [f for p in pix for f in partition_files(str(tmp_path), 5, p)]
    got = pl.concat([pl.read_parquet(f) for f in files])
    sep_all = ang_sep_deg(ra, dec, ra0, dec0)
    sep_got = ang_sep_deg(got["ra"].to_numpy(), got["dec"].to_numpy(), ra0, dec0)
    assert int((sep_got <= r).sum()) == int((sep_all <= r).sum()) > 1000


def test_zensus_field_counts_end_to_end(tmp_path):
    rng = np.random.default_rng(2)
    ra0, dec0 = 150.1191, 2.2058
    n = 4000
    ra = ra0 + rng.uniform(-2, 2, n) / math.cos(math.radians(dec0))
    dec = dec0 + rng.uniform(-2, 2, n)
    zspec = np.where(rng.uniform(size=n) < 0.5, rng.uniform(0.0, 2.0, n), np.nan)
    wspec = np.where(np.isfinite(zspec), rng.uniform(0.5, 1.0, n), np.nan)
    pstr = rng.uniform(0, 1, n)
    zphot = rng.uniform(0, 3, n)
    ref = np.array(["DESI", "zCOSMOS", "Gaia"])[rng.integers(0, 3, n)]
    _write_hats(
        tmp_path / "cat",
        5,
        ra,
        dec,
        {
            "zspec": zspec,
            "wspec": wspec,
            "prob_str": pstr,
            "prob_gal": 1 - pstr,
            "zphot": zphot,
            "ref": ref,
        },
    )
    out = tmp_path / "counts.json"
    env = {**os.environ, "PYTHONPATH": str(_HERE)}
    subprocess.run(
        [
            sys.executable,
            str(_HERE / "zensus_field_counts.py"),
            "--catalog",
            str(tmp_path / "cat"),
            "--fields",
            "COSMOS",
            "--radii",
            "0.5,1",
            "--out",
            str(out),
        ],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    d = json.loads(out.read_text())
    s1 = d["fields"]["COSMOS"]["radii"][1]
    sep = ang_sep_deg(ra, dec, ra0, dec0)
    inside = sep <= 1.0
    good = inside & np.isfinite(zspec) & (wspec >= 0.9)
    assert s1["n_rows"] == int(inside.sum())
    assert s1["n_zspec"] == int((inside & np.isfinite(zspec)).sum())
    assert s1["n_zspec_good"] == int(good.sum())
    assert s1["n_good_star"] == int((good & (pstr >= 0.5)).sum())
    assert s1["n_good_gal"] == int((good & (pstr < 0.5)).sum())
    assert sum(s1["gal_z_hist"]["counts"]) == s1["n_good_gal"]
    assert set(s1["top_refs"]) <= {"DESI", "zCOSMOS", "Gaia"}
    assert "zspec" in d["schema"] and d["fields"]["COSMOS"]["n_partitions"] >= 1


def test_psf_audit_groups_by_detector_and_version(tmp_path, monkeypatch):
    from dataclasses import dataclass
    from types import SimpleNamespace

    import spherex_psf_audit as m
    from psf_models import OpticalPSFBasis

    @dataclass
    class FakeBundle:
        exposure: object
        detector: int
        lam_map_um: np.ndarray
        psf_format: str

    def fake_load(path, **kw):
        det = 6 if "_1D6_" in path else 1
        sig = 1.0 if det == 6 else 0.7
        basis = OpticalPSFBasis(
            modes=_gauss_kernel(sig, sig, 5)[None],
            oversample=5,
            pixel_integrated=True,
            cutoff_cyc_per_pix=None,
            name="fake",
        )
        lam = np.full((4, 4), 4.7 if det == 6 else 0.9)
        return FakeBundle(SimpleNamespace(basis=basis), det, lam, "bintable_epsf_441")

    monkeypatch.setattr(m, "SpherexExposureBundle", FakeBundle)
    monkeypatch.setattr(m, "load_space_exposure", fake_load)
    monkeypatch.setattr(
        m,
        "read_header_upper",
        lambda p, i: {"CD1_1": -6.15 / 3600, "CD2_2": 6.15 / 3600},
    )
    exps = [
        {
            "rootname": f"r{i}",
            "instrument": "SPHEREX",
            "path": f"/x/level2_0{i}_1D{6 if i % 2 else 1}_spx_l2b-v{27 if i < 4 else 24}-x.fits",
        }
        for i in range(6)
    ] + [{"rootname": "j0", "instrument": "NIRCAM", "path": "/x/jw.fits"}]
    sp = {
        "exposures": exps,
        "splits": {"train": ["r0", "r1", "r2"], "tune": ["r3", "r4", "r5"]},
    }
    (tmp_path / "s.json").write_text(json.dumps(sp))
    out = tmp_path / "psf.json"
    monkeypatch.setattr(
        sys, "argv", ["x", "--splits", str(tmp_path / "s.json"), "--out", str(out)]
    )
    m.main()
    d = json.loads(out.read_text())
    assert len(d["exposures"]) == 6
    by = {(s["detector"], s["version"]): s for s in d["summary"]}
    assert set(by) == {(1, 27), (6, 27), (1, 24), (6, 24)}
    assert by[(6, 27)]["var_mean_arcsec2"] == pytest.approx(6.15**2, rel=1e-3)
    assert by[(1, 24)]["var_mean_arcsec2"] == pytest.approx(0.49 * 6.15**2, rel=1e-3)
    assert by[(6, 27)]["n_train"] == 1 and by[(6, 27)]["n"] == 2


def test_catalog_partitions_from_info_csv_and_from_files(tmp_path):
    from zensus_field_counts import catalog_partitions, disc_partition_files

    for o, n in ((3, 17), (5, 300), (5, 12000)):
        d = tmp_path / "dataset" / f"Norder={o}" / f"Dir={(n // 10000) * 10000}"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"Npix={n}.parquet").write_bytes(b"")
    assert catalog_partitions(str(tmp_path)) == [(3, 17), (5, 300), (5, 12000)]
    (tmp_path / "partition_info.csv").write_text(
        "Norder,Npix,num_rows\n3,17,5\n5,300,7\n"
    )
    parts = catalog_partitions(str(tmp_path))
    assert parts == [(3, 17), (5, 300)]
    # a disc over the whole sky reaches every listed partition, at both orders
    files = disc_partition_files(str(tmp_path), parts, 0.0, 0.0, 180.0)
    assert len(files) == 2
