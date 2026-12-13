"""Compare independent and sky-coincident residual sources on frozen DECam pairs."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from torchsky_harness.subject import identify_subject, sha256

from benchmarks import bench_psf_decam_detector_response as study
from benchmarks import bench_psf_detector_companions as companions
from benchmarks.diagnose_psf_decam_repeats import delta, pair_rows

ARMS = (*study.ARMS, "joint", "uniform", "unit_huber")
MIN_GAIN = 25.0


def tangent(chip):
    """Detector-to-sky derivative (arcsec/pixel) from calibration points only."""
    use = ~chip["held"]
    xy = chip["xy"][use]
    rays = study.repeat.pilot._coordinates(chip["world"][use])
    pole = rays.mean(axis=0)
    pole /= np.linalg.norm(pole)
    east = np.cross([0.0, 0.0, 1.0], pole)
    east /= np.linalg.norm(east)
    frame = np.stack([east, np.cross(pole, east)], 1)
    sky = (rays @ frame) / (rays @ pole)[:, None] * np.rad2deg(1) * 3600
    matrix, _, rank, _ = np.linalg.lstsq(xy - xy.mean(0), sky - sky.mean(0), rcond=None)
    if rank != 2 or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) != 2:
        raise ValueError("need a nondegenerate chip-to-sky fit")
    return matrix


def select(fits, maps):
    """Peak match in the first detector frame. Fluxes are always independent."""
    if (
        fits.ndim != 3
        or fits.shape[1:] != (2, 7)
        or maps.shape != (*fits.shape[:2], 2, 2)
    ):
        raise ValueError("two visits and two detector maps required")
    sky_offsets = np.einsum("bvi,bvij->bvj", fits[:, :, 5:7], maps)
    difference = sky_offsets[:, 0] - sky_offsets[:, 1]
    displacement = np.linalg.solve(
        maps[:, 0].transpose(0, 2, 1), difference[..., None]
    )[..., 0]
    # A cell extends half a pixel in each axis. Two independently rounded
    # maxima can differ by one pixel per axis without requiring motion.
    near = np.linalg.norm(displacement, axis=1) <= np.sqrt(2.0)
    accepted = fits[..., 0] > MIN_GAIN
    common = accepted.all(1) & near
    output = {"single": fits[..., 1]}
    for key, selected in (("independent", accepted), ("common", common[:, None])):
        for i, mode in ((2, "integer"), (3, "refined")):
            # A nonpositive secondary in the unrestricted refit falls back
            # to the single nonnegative amplitude at the selected peak.
            value = np.where(fits[..., 4] > 0, fits[..., i], fits[..., 2])
            output[key + "_" + mode] = np.where(selected, value, output["single"])
    return output, accepted, common, displacement


def experiment(data, w, p, maps):
    def flat(a):
        return a.reshape(-1, 21, 21)

    chunks = []
    for start in range(0, len(data), 8):
        s = slice(start, start + 8)
        chunks.append(
            companions.search(flat(data[s]), flat(p[s]), inverse_variance=flat(w[s]))
        )
    fits = np.concatenate(chunks).reshape(-1, 2, 7)
    result, accepted, common, dxy = select(fits, maps)
    return result, dict(
        fits=fits.tolist(),
        detected=accepted.tolist(),
        coincident=common.tolist(),
        displacement=dxy.tolist(),
        nonpositive_refit=int((accepted & (fits[..., 4] <= 0)).sum()),
    )


def run(work, archive, cache, previous, fits, study_dir, out):
    groups, profiles, pairs, indices, _, _ = study.load(work, archive, cache, previous)
    record = json.loads((study_dir / "scores.json").read_text())
    path = study_dir / "matched.json.gz"
    if (
        sha256(path) != record["matched_sha256"]
        or sha256(Path(study.__file__)) != record["script_sha256"]
        or sha256(previous / "scores.json") != record["parent_sha256"]
    ):
        raise ValueError("changed detector study")
    original = json.loads(gzip.decompress(path.read_bytes()))
    for key in ("first", "second"):
        np.testing.assert_array_equal(pairs[key], original[key])
    chips = np.column_stack([pairs[k][:, 0] for k in ("first", "second")])
    subject = identify_subject()
    if subject["package_content_sha256"] != record["subject"]["package_content_sha256"]:
        raise ValueError("installed subject changed")

    def extract(name):
        return pair_rows(
            groups, indices, {k: r[name][r["held"]] for k, r in groups.items()}
        )

    y, w = extract("mesh"), extract("weight")
    transforms = {k: tangent(s) for k, s in groups.items()}
    maps = pair_rows(
        groups,
        indices,
        {
            k: np.broadcast_to(transforms[k], (s["held"].sum(), 2, 2))
            for k, s in groups.items()
        },
    )
    inputs = study.input_hash(groups)
    results, details = {}, {}
    for arm in ARMS:
        if arm in study.ARMS:
            p = pair_rows(groups, indices, {k: r[arm] for k, r in profiles.items()})
        else:
            f = fits / f"{arm}.npz"
            evidence = record["fits"][arm]
            if (
                sha256(f) != evidence["prediction_sha256"]
                or inputs != evidence["data_sha256"]
            ):
                raise ValueError("changed cached response")
            with np.load(f, allow_pickle=False) as content:
                p = pair_rows(
                    groups, indices, {(v, c): content[f"{v}/{c}"] for v, c in groups}
                )
        measurements, details[arm] = experiment(y, w, p, maps)
        np.testing.assert_allclose(
            measurements["single"], original["methods"][arm]["shape"], rtol=1e-9
        )
        results[arm] = measurements
    scores = {}
    for arm, values in results.items():
        detail = details[arm]
        row = dict(
            detections=int(np.sum(detail["detected"])),
            common=int(np.sum(detail["coincident"])),
            nonpositive_refit=detail["nonpositive_refit"],
            methods={},
        )
        for name, flux in values.items():
            d = delta(flux)
            row["methods"][name] = dict(
                **study.repeat._summary(d, chips),
                minus_single=study.repeat._difference(
                    d, delta(values["single"]), chips[:, 0]
                ),
                minus_piff=study.repeat._difference(
                    d, delta(results["piff"][name]), chips[:, 0]
                ),
            )
        scores[arm] = row
        print(
            arm,
            row["detections"],
            row["common"],
            row["nonpositive_refit"],
            [round(metric["rms_mag"] * 1000, 3) for metric in row["methods"].values()],
        )
    out.mkdir(parents=True, exist_ok=False)
    digest = study.repeat._write_gzip(
        out / "matched.json.gz",
        dict(
            **study.repeat._json_ready(pairs),
            maps=maps.tolist(),
            details=details,
            flux={k: study.repeat._json_ready(r) for k, r in results.items()},
        ),
    )
    result = dict(
        scores=scores,
        subject=subject,
        min_gain=MIN_GAIN,
        matched_sha256=digest,
        parent_sha256=sha256(study_dir / "scores.json"),
        hashes={
            p.name: sha256(p)
            for p in (
                Path(__file__),
                Path(companions.__file__),
                Path(companions.cadence.__file__),
            )
        },
    )
    (out / "scores.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "archive", "cache", "previous", "fits", "study-dir", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
