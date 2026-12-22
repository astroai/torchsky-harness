"""DR4 continuous XP vs DR3 sampled XP on the same full-plane DECam repeat sample."""

from __future__ import annotations

import argparse
from dataclasses import replace
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torchsky.spectrophotometry import Passband, synthetic_photometry

from benchmarks import bench_psf_decam_chromatic as sed
from benchmarks import bench_psf_decam_gaia_xp as dr3
from benchmarks import prepare_psf_decam_colours as colours
from benchmarks.bench_psf_decam_residual_sky import repeat
from benchmarks.diagnose_psf_decam_repeats import delta
from torchsky_harness.subject import identify_subject, sha256

SELECTOR = Path("scripts/canfar/select_psf_dr4.py")


def recover(selection, world, bands):
    import torchgaiaxp as tg
    from torchgaiaxp.io import read_archive_parquet

    audit = json.loads((selection / "selection.json").read_text())
    if (
        sha256(SELECTOR) != audit["selector_sha256"]
        or sha256(selection / "request.json") != audit["request_sha256"]
        or hashlib.sha256(np.asarray(world, dtype="<f8").tobytes()).hexdigest()
        != audit["world_sha256"]
        or any(
            sha256(selection / k) != audit["files"][k]
            for k in ("sky.parquet", "xp.parquet")
        )
    ):
        raise ValueError("changed DR4 selection")
    pos = pq.read_table(selection / "sky.parquet")
    lookup = {
        k: v
        for k, v in zip(
            pos["source_id"].to_pylist(), pos["row"].to_pylist(), strict=True
        )
    }
    batch = read_archive_parquet(selection / "xp.parquet")
    rows = np.array([lookup[int(k)] for k in batch.source_id])
    if len(np.unique(rows)) != len(rows) or np.any((rows < 0) | (rows >= len(world))):
        raise ValueError("invalid DR4 associations")
    # This HATS collection omits the correlations. Evaluate only the mean
    # instead of treating the quoted coefficient errors as independent.
    xp = tg.XPSpectra.from_batch(
        replace(batch, errors=None, correlations=None),
        release="dr4",
        device="cpu",
        dtype=torch.float64,
    )
    xp = xp.corrected()

    def read(b):
        nm = b.wavelength / 10
        out = xp.calibrate(nm, input_correction=False)
        torch.testing.assert_close(out["wavelength"], nm)
        return 100 * out["flux"]

    def mag(b):
        return synthetic_photometry(b.wavelength, read(b), b, output="ab_mag").value

    colour = mag(bands["g"]) - mag(bands["i"])
    r = read(bands["r"])
    use = torch.isfinite(colour) & torch.isfinite(r).all(1) & (r > 0).all(1)
    chosen = use.numpy()
    print("DR4 usable", int(use.sum()), len(rows), flush=True)
    # Re-evaluate the continuous XP basis halfway between tabulated
    # throughput samples. Do not interpolate a sampled XP solution here.
    b = bands["r"]

    def refine(t):
        return torch.cat(
            (torch.stack((t[:-1], (t[:-1] + t[1:]) / 2), 1).flatten(), t[-1:])
        )

    refined = Passband(refine(b.wavelength), refine(b.throughput))
    change = sed.photon_mix(refined, read(refined)[use], 3) - sed.photon_mix(
        b, r[use], 3
    )
    root = Path(tg.__file__).parent
    meta = dict(
        version=tg.__version__,
        module=tg.__file__,
        sources={
            k: sha256(root / k)
            for k in (
                "spectrum.py",
                "io.py",
                "_correction.py",
                "design.py",
                "_assets/dr4/instrument.npz",
                "_assets/dr4/instrument.json",
            )
        },
        maximum_half_step_weight_shift=float(change.abs().max()),
        median_half_step_weight_shift=float(change.abs().amax(dim=1).median()),
        selector=audit,
        invalid=int((~chosen).sum()),
    )
    return rows[chosen], batch.source_id[chosen], colour[use], r[use], meta


def compare(data, held, usable, colour, spectra, band, chips):
    mix = sed.photon_mix(band, spectra, 3)
    fits = {}
    params = {}
    for j, v in enumerate(repeat.VISITS):
        models, info = sed.calibrate_visit(
            data, j, held, usable, mix, colour, spectra, band
        )
        params[v] = info
        for k, profile in models.items():
            fits.setdefault(k, []).append(profile)
    calibrated = {k: torch.stack(seq, 1) for k, seq in fits.items()}
    metrics = sed.evaluate(calibrated, data["mesh"][held], data["weight"][held])
    scores = sed.summarize(metrics, chips)
    return dict(calibration=params, scores=scores), dict(
        held=held.tolist(),
        valid=usable.tolist(),
        colour=colour.tolist(),
        weights=mix.tolist(),
        results={k: repeat._json_ready(m) for k, m in metrics.items()},
    )


def paired_difference(test, baseline, chips):
    def residual(d, arm):
        return delta(np.asarray(d["results"]["spectral"][arm]))

    return {
        k: repeat._difference(residual(test, k), residual(baseline, k), chips[:, 0])
        for k in ("fixed", "shape")
    }


def run(work, archive, cache, previous, study, inputs, selection, out):
    def unpack(path):
        return json.loads(gzip.decompress((study / path).read_bytes()))

    parent = json.loads((study / "xp/scores.json").read_text())
    if (
        sha256(study / "xp/matched.json.gz") != parent["matched_sha256"]
        or sha256(study / "spectral/scores.json") != parent["proxy_sha256"]
        or sha256(Path(dr3.__file__)) != parent["script_sha256"]
    ):
        raise ValueError("changed DR3 run")
    raw = {k: np.asarray(v) for k, v in unpack("colours/colours.json.gz").items()}
    original = unpack("xp/matched.json.gz")
    if (
        sha256(study / "colours/colours.json.gz")
        != json.loads((study / "colours/metadata.json").read_text())["colours_sha256"]
        or sha256(Path(sed.__file__))
        != json.loads((study / "spectral/scores.json").read_text())["script_sha256"]
    ):
        raise ValueError("changed spectral model or paired coordinates")
    held = torch.from_numpy(raw["held"])
    chips = np.column_stack([raw[k][raw["held"], 0] for k in ("first", "second")])
    bands = sed.load_bands(inputs)
    idx, ids, c4, v4, provenance = recover(selection, raw["world"], bands)
    groups, _, _, _, mesh, _ = colours.cadence.load(work, archive, cache, previous)
    data = sed.gather_stars(groups, mesh, raw)
    mask3 = np.zeros(len(held), bool)
    mask3[original["indices"]] = True
    grid3, files = dr3.spectra(inputs, np.array(original["gaia_id"], np.int64))
    if files != parent["products"]:
        raise ValueError("changed DR3 inputs")
    band = bands["r"]
    old = original["full_plane"]
    c = sed.tensor(old["g_minus_i"])
    slope = sed.slope_from_colour(bands, c)
    flux = (band.wavelength / 6200) ** slope[:, None]
    flux[mask3] = dr3.on_grid(grid3, band)
    torch.testing.assert_close(
        sed.photon_mix(band, flux, 3), sed.tensor(old["weights"])
    )
    m4 = np.zeros(len(held), bool)
    m4[idx] = True
    shared = m4 & mask3
    h = held[shared]
    same_chips = chips[shared[raw["held"]]]
    common_data = {k: v[shared] for k, v in data.items()}
    reports = {}
    records = {}

    def subset(key):
        reports[key], records[key] = compare(
            common_data,
            h,
            torch.ones_like(h),
            c[shared],
            flux[shared],
            band,
            same_chips,
        )

    subset("shared_dr3")
    c[idx] = c4
    flux[idx] = v4
    subset("shared_dr4")
    valid = torch.as_tensor(old["used_colour"]) | torch.from_numpy(m4)
    reports["full"], records["full"] = compare(data, held, valid, c, flux, band, chips)
    np.testing.assert_allclose(
        records["full"]["results"]["mesh"]["shape"],
        old["results"]["mesh"]["shape"],
        rtol=1e-9,
        atol=1e-8,
    )
    for k, q in reports.items():
        print(
            k,
            {a: round(r["shape"]["rms_mag"] * 1000, 5) for a, r in q["scores"].items()},
            flush=True,
        )
    out.mkdir(exist_ok=False, parents=True)
    digest = repeat._write_gzip(
        out / "matched.json.gz",
        dict(
            index=idx.tolist(),
            ids=list(map(str, ids)),
            common_index=np.flatnonzero(shared).tolist(),
            **records,
        ),
    )
    report = dict(
        subject=identify_subject(),
        script_sha256=sha256(Path(__file__)),
        parent_sha256=sha256(study / "xp/scores.json"),
        matched_sha256=digest,
        torchgaiaxp=provenance,
        positions_sha256=sha256(study / "colours/colours.json.gz"),
        loader_sha256=sha256(Path("benchmarks/prepare_psf_dr4_selection.py")),
        shared_training=int((~h).sum()),
        shared_test=int(h.sum()),
        shared_chips=len(np.unique(same_chips)),
        test=len(chips),
        chips=len(np.unique(chips)),
        dr4_test=int(m4[raw["held"]].sum()),
        dr3_only_test=int((mask3 & ~m4 & raw["held"]).sum()),
        proxy_only_test=int((valid.numpy() & ~mask3 & ~m4 & raw["held"]).sum()),
        median_test=int((~valid & held).sum()),
        runs=reports,
        shared_dr4_minus_dr3=paired_difference(
            records["shared_dr4"], records["shared_dr3"], same_chips
        ),
        full_minus_previous=paired_difference(records["full"], old, chips),
        scope="Independent source matching by propagated sky position. Evaluate DR4 continuous XP directly at passband knots. Common-only refits and full-coverage substitution with DR3, corrected g-i and calibration median fallbacks. HATS XP errors are not propagated.",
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
        "study",
        "inputs",
        "selection",
        "out",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
