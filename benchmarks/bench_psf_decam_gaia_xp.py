"""Use Gaia DR3 sampled BP/RP spectra to calibrate a native DECam r-band PSF."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
from torchsky.spectrophotometry import synthetic_photometry

from benchmarks import bench_psf_decam_chromatic as sed
from benchmarks import prepare_psf_decam_colours as colours
from benchmarks.bench_psf_decam_residual_sky import repeat, tensor
from torchsky_harness.subject import identify_subject, sha256

QUERY = """SELECT TOP 500000 source_id,ra,dec,phot_g_mean_mag,bp_rp,pmra,pmdec FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',270.89,-29.53,1.23)) AND has_xp_sampled='true'"""
ARCHIVE = (
    "https://cdn.gea.esac.esa.int/Gaia/gdr3/Spectroscopy/xp_sampled_mean_spectrum/"
)
INDEX_SHA256 = "331cd8771a7617926a1bc101e3eb759817c17f8abec8864cd69318821811d56a"
WAVE = np.arange(3360, 10201, 20)
MATCH = 0.5
SECOND = 1.0


def match(table, world):
    """Linear proper motion from J2016 to the midpoint of the visits in 2022."""
    catalog = np.genfromtxt(
        table, skip_header=1, delimiter=",", dtype="i8,f8,f8,f8,f8,f8,f8"
    )
    if len(catalog) >= 500000:
        raise ValueError("TAP limit reached")
    ra, dec = catalog["f1"], catalog["f2"]
    position = np.column_stack((ra, dec))
    position[:, 0] += (
        6.2 * np.nan_to_num(catalog["f5"]) / 3.6e6 / np.cos(np.deg2rad(dec))
    )
    position[:, 1] += 6.2 * np.nan_to_num(catalog["f6"]) / 3.6e6
    d, idx = cKDTree(repeat.pilot._coordinates(position)).query(
        repeat.pilot._coordinates(world), 2
    )
    arcsec = 7200 * np.rad2deg(np.arcsin(d / 2))
    good = (arcsec[:, 0] <= MATCH) & (arcsec[:, 1] > SECOND)
    selected = catalog["f0"][idx[good, 0]]
    if len(np.unique(selected)) != len(selected):
        raise ValueError("duplicated Gaia counterpart")
    return good, selected, arcsec


def spectra(root, ids):
    index = root / "xp-md5"
    if sha256(index) != INDEX_SHA256:
        raise ValueError("changed Gaia DR3 partition checksums")
    wanted = set(ids.tolist())
    hp = ids >> 43
    files, values = {}, {}
    for line in index.read_text().splitlines():
        md5, name = line.split()
        low, high = map(int, name.split("_")[-1].split(".")[0].split("-"))
        if not ((hp >= low) & (hp <= high)).any():
            continue
        path = root / name
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "md5").hexdigest() != md5:
                raise ValueError(f"invalid Gaia product {name}")
        with gzip.open(path, "rt") as stream:
            data = (line for line in stream if not line.startswith("#"))
            header = next(data)
            if header.strip() != "source_id,solution_id,ra,dec,flux,flux_error":
                raise ValueError("wrong XP schema")
            for line in data:
                key = int(line.partition(",")[0])
                if key not in wanted:
                    continue
                if key in values:
                    raise ValueError("duplicate spectrum")
                row = next(csv.reader([line]))
                values[key] = np.fromstring(row[4].strip("[]"), sep=",")
        files[name] = md5
    if values.keys() != wanted:
        raise ValueError("missing Gaia spectra")
    flux = np.stack([values[k] for k in ids])
    if flux.shape != (len(ids), len(WAVE)) or not np.isfinite(flux).all():
        raise ValueError("invalid sampled spectra")
    return flux, files


def on_grid(xp, band):
    # Convert W m^-2 nm^-1 to cgs F_lambda per Angstrom.
    wave = band.wavelength.numpy()
    if wave[0] < WAVE[0] or wave[-1] > WAVE[-1]:
        raise ValueError("spectral extrapolation")
    return 100 * tensor(np.stack([np.interp(wave, WAVE, row) for row in xp]))


def colour_residuals(raw, proxy, keep, colour, held):
    use = np.asarray(proxy["valid"])[keep]
    if (
        len(raw["held"]) != len(keep)
        or not (use & ~held).any()
        or not (use & held).any()
    ):
        raise ValueError("no overlap with proxy colour")
    diff = colour.numpy() - np.asarray(proxy["g_minus_i"])[keep]
    shift = np.median(diff[use & ~held])
    test = diff[use & held]
    return dict(
        calibration=int((use & ~held).sum()),
        test=len(test),
        xp_minus_proxy_calibration_median=float(shift),
        test_median=float(np.median(test)),
        test_median_absolute_after_offset=float(np.median(np.abs(test - shift))),
    )


def complete_spectra(proxy, keep, held, offset, bands, colour, values):
    """Use XP when available, corrected g-i next, then the training median."""
    strong = torch.from_numpy(keep)
    usable = torch.as_tensor(proxy["valid"]) | strong
    c = sed.tensor(proxy["g_minus_i"]) + offset
    c[strong] = colour
    c[~usable] = c[usable & ~held].median()
    slope = sed.slope_from_colour(bands, c)
    spectra = (bands["r"].wavelength / 6200) ** slope[:, None]
    spectra[strong] = values
    return usable, c, spectra


def run(work, archive, cache, previous, colours_dir, proxy, inputs, out):
    meta = json.loads((colours_dir / "metadata.json").read_text())
    parent = json.loads((proxy / "scores.json").read_text())
    if (
        sha256(colours_dir / "colours.json.gz") != meta["colours_sha256"]
        or sha256(colours_dir / "metadata.json") != parent["colours_sha256"]
        or sha256(previous / "scores.json") != meta["parent_sha256"]
        or sha256(proxy / "matched.json.gz") != parent["matched_sha256"]
        or sha256(Path(sed.__file__)) != parent["script_sha256"]
    ):
        raise ValueError("changed colour benchmark")
    raw = {
        k: np.asarray(v)
        for k, v in json.loads(
            gzip.decompress((colours_dir / "colours.json.gz").read_bytes())
        ).items()
    }
    keep, ids, sep = match(inputs / "gaia.csv", raw["world"])
    print("matched", len(ids), int(raw["held"][keep].sum()), flush=True)
    flux, products = spectra(inputs, ids)
    bands = sed.load_bands(inputs)

    def magnitude(k):
        band = bands[k]
        return synthetic_photometry(
            band.wavelength, on_grid(flux, band), band, output="ab_mag"
        ).value

    colour = magnitude("g") - magnitude("i")
    if not bool(torch.isfinite(colour).all()):
        raise ValueError("invalid XP synthetic magnitude")
    band = bands["r"]
    values = on_grid(flux, band)
    held = torch.from_numpy(raw["held"][keep])
    proxy_data = json.loads(gzip.decompress((proxy / "matched.json.gz").read_bytes()))
    residuals = colour_residuals(raw, proxy_data, keep, colour, held.numpy())
    print("spectra", len(products), "proxy", residuals, flush=True)
    groups, _, _, _, mesh, _ = colours.cadence.load(work, archive, cache, previous)
    all_data = sed.gather_stars(groups, mesh, raw)
    data = {k: v[torch.from_numpy(keep)] for k, v in all_data.items()}
    valid = torch.ones_like(held)
    fit = {}
    details = {}
    mixes = {}
    continuum = sed.slope_from_colour(bands, colour)
    for kind, nodes, spectra_grid in (
        ("xp", 3, values),
        ("linear", 2, values),
        ("continuum", 3, (band.wavelength / 6200) ** continuum[:, None]),
    ):
        mix = sed.photon_mix(band, spectra_grid, nodes)
        mixes[kind] = mix.tolist()
        key_results = {}
        details[kind] = {}
        for j, v in enumerate(repeat.VISITS):
            predictions, info = sed.calibrate_visit(
                data, j, held, valid, mix, colour, spectra_grid, band
            )
            details[kind][v] = info
            for k, p in predictions.items():
                if kind == "xp" or k == "spectral":
                    key = kind if k == "spectral" else k
                    key_results.setdefault(key, []).append(p)
        fit.update({k: torch.stack(v, 1) for k, v in key_results.items()})
        print(kind, flush=True)
    result = sed.evaluate(fit, data["mesh"][held], data["weight"][held])
    all_held = torch.from_numpy(raw["held"])
    usable, calibrated, all_flux = complete_spectra(
        proxy_data,
        keep,
        all_held,
        residuals["xp_minus_proxy_calibration_median"],
        bands,
        colour,
        values,
    )
    all_mix = sed.photon_mix(band, all_flux, 3)
    all_calibration = {}
    all_fits = {}
    for j, v in enumerate(repeat.VISITS):
        preds, info = sed.calibrate_visit(
            all_data, j, all_held, usable, all_mix, calibrated, all_flux, band
        )
        all_calibration[v] = info
        for k, p in preds.items():
            all_fits.setdefault(k, []).append(p)
    all_result = sed.evaluate(
        {k: torch.stack(v, 1) for k, v in all_fits.items()},
        all_data["mesh"][all_held],
        all_data["weight"][all_held],
    )
    all_chips = np.column_stack([raw[k][raw["held"], 0] for k in ("first", "second")])
    all_scores = sed.summarize(all_result, all_chips)
    print(
        "all",
        int(usable[all_held].sum()),
        {k: s["shape"]["rms_mag"] for k, s in all_scores.items()},
        flush=True,
    )
    chips = np.column_stack(
        [raw[k][keep][held.numpy(), 0] for k in ("first", "second")]
    )
    scores = sed.summarize(result, chips)
    saved = np.asarray(proxy_data["results"]["mesh"]["shape"])
    np.testing.assert_allclose(all_result["mesh"]["shape"], saved, rtol=1e-9, atol=1e-8)
    np.testing.assert_allclose(
        result["mesh"]["shape"], saved[keep[raw["held"]]], rtol=1e-9, atol=1e-8
    )
    for arm, s in scores.items():
        print(
            arm,
            s["median_relative_rms"],
            s["fixed"]["rms_mag"],
            s["shape"]["rms_mag"],
            flush=True,
        )
    out.mkdir(parents=True, exist_ok=False)
    digest = repeat._write_gzip(
        out / "matched.json.gz",
        dict(
            indices=np.flatnonzero(keep).tolist(),
            gaia_id=list(map(str, ids)),
            nearest_arcsec=sep.tolist(),
            held=held.tolist(),
            g_minus_i=colour.tolist(),
            weights=mixes,
            full_plane=dict(
                weights=all_mix.tolist(),
                used_colour=usable.tolist(),
                g_minus_i=calibrated.tolist(),
                results={k: repeat._json_ready(m) for k, m in all_result.items()},
            ),
            results={
                arm: {k: v.tolist() for k, v in m.items()} for arm, m in result.items()
            },
        ),
    )
    report = dict(
        subject=identify_subject(),
        script_sha256=sha256(Path(__file__)),
        proxy_sha256=sha256(proxy / "scores.json"),
        source_query=QUERY,
        source_sha256=sha256(inputs / "gaia.csv"),
        archive=ARCHIVE,
        products=products,
        md5_list_sha256=INDEX_SHA256,
        matched_sha256=digest,
        calibration=details,
        scores=scores,
        full_plane=dict(
            scores=all_scores,
            calibration=all_calibration,
            ccds=np.unique(all_chips).tolist(),
            test_pairs=len(all_chips),
            training_with_spectrum=int(usable[~all_held].sum()),
            xp_pairs=int(held.sum()),
            corrected_proxy_pairs=int(usable[all_held].sum() - held.sum()),
            missing_pairs=int((~usable[all_held]).sum()),
        ),
        colour_check=residuals,
        signed_r_spectra=int((values < 0).any(1).sum()),
        training_pairs=int((~held).sum()),
        test_pairs=int(held.sum()),
        ccds=np.unique(chips).tolist(),
        match_arcsec=MATCH,
        second_neighbor_arcsec=SECOND,
        scope="Gaia DR3 angular matches among sampled XP sources. Mean spectra, 336 to 1020 nm at 2 nm, linearly interpolated. Signed samples kept. No uncertainty propagation. Native PSF fitted separately per r visit. Differential repeatability only.",
    )
    (out / "scores.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "work",
        "archive",
        "cache",
        "previous",
        "colours-dir",
        "proxy",
        "inputs",
        "out",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
