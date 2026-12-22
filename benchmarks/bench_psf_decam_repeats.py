"""Auditable same-star repeat photometry across the two native r-band visits."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
import torch

from benchmarks import bench_psf_decam_multiband as pilot
from benchmarks._psf_decam_model import fit_joint
from benchmarks.prepare_psf_decam_repeats import MANIFEST, PEERS, VISITS
from torchsky_harness.subject import identify_subject, sha256

NEURAL = tuple(key for key in pilot.ARMS if key.startswith("torchsky_"))
ALL = (*pilot.ARMS, "stamp_sum")


def _load(work, protocol):
    if (
        protocol["manifest_sha256"] != sha256(MANIFEST)
        or tuple(protocol["visits"]) != VISITS
        or tuple(protocol["active_ccds"]) != pilot.CHIPS
        or tuple(protocol["arms"]) != pilot.ARMS
        or protocol["reference"] != "psfex"
        or protocol["primary"] != "torchsky_mesh"
    ):
        raise ValueError("changed repeat protocol or detector roster")
    groups, kernels, reports = {}, {}, {}
    setup = json.loads((work / str(VISITS[0]) / "setup.json").read_text())
    if setup["manifest_sha256"] != sha256(MANIFEST) or any(
        sha256(Path(__file__).with_name(name)) != digest
        for name, digest in setup["scripts"].items()
    ):
        raise ValueError("changed inputs or calibration code")
    for visit in VISITS:
        directory = work / str(visit)
        if json.loads((directory / "setup.json").read_text()) != setup:
            raise ValueError("inconsistent visit preparation")
        for chip in pilot.CHIPS:
            key = visit, chip
            path = directory / f"{chip:02}.npz"
            report = json.loads(path.with_suffix(".json").read_text())
            if (report["exposure"], report["ccd"]) != key:
                raise ValueError("mismatched detector report")
            reports[key] = report
            if "extraction" in report["failures"]:
                continue
            if sha256(path) != report["sha256"]:
                raise ValueError(f"changed star pixels or peer profiles on {key}")
            with np.load(path, allow_pickle=False) as samples:
                stars = {k: samples[k] for k in samples.files if k not in PEERS}
                profiles = {k: samples[k] for k in PEERS if k in samples}
            held = stars["held"]
            if (
                int(held.sum()) != report["held"]
                or int((~held).sum()) != report["training"]
                or not held.any()
                or held.all()
                or not np.array_equal(pilot._sky_split(stars["world"])[0], held)
                or set(PEERS) - profiles.keys() != set(report["failures"])
            ):
                raise ValueError(f"invalid star split or peer support on {key}")
            groups[key] = stars
            kernels[key] = profiles
    return setup, groups, kernels, reports


def _rows(groups, visit):
    """Stable keys identify catalogue rows even if the star changes CCD."""
    keys, sky = [], []
    for (exposure, chip), stars in sorted(groups.items()):
        if exposure == visit:
            held = stars["held"]
            keys.extend((chip, int(number)) for number in stars["number"][held])
            sky.append(stars["world"][held])
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("empty or duplicate held stars")
    xyz = pilot._coordinates(np.concatenate(sky))
    return np.asarray(keys, dtype=np.int64), xyz


def match(groups):
    """Mutual nearest neighbors in three dimensions, inclusive at 0.5 arcsec."""
    a, b = (_rows(groups, visit) for visit in VISITS)
    first, second = a[1], b[1]
    distance, index = cKDTree(second).query(first)
    reverse = cKDTree(first).query(second)[1]
    same = (reverse[index] == np.arange(len(first))) & (
        distance <= 2 * np.sin(np.deg2rad(0.5 / 3600) / 2)
    )
    if same.sum() < 2:
        raise ValueError("fewer than two repeated held sources")
    left = np.flatnonzero(same)
    right = index[same]
    return dict(
        first=a[0][left],
        second=b[0][right],
        separation_arcsec=7200 * np.rad2deg(np.arcsin(distance[same] / 2)),
    ), (left, right)


def _summary(delta, ccd):
    zero = float(np.median(delta))
    residual = delta - zero
    by_ccd = {}
    for order, chips in zip(("first", "second"), ccd.T, strict=True):
        scores = [pilot._rms(residual[chips == c]) for c in np.unique(chips)]
        by_ccd[order] = dict(
            represented=len(scores),
            equal_ccd_rms_mag=pilot._rms(scores),
            worst_ccd_rms_mag=max(scores),
        )
    return dict(
        median_offset_mag=zero,
        rms_mag=pilot._rms(residual),
        median_abs_mag=float(np.median(np.abs(residual))),
        p90_abs_mag=float(np.quantile(np.abs(residual), 0.9)),
        by_ccd=by_ccd,
    )


def _difference(a, b, chips):
    """Delete the same detector for both methods, re-estimating each zero point."""

    def rms(x):
        return pilot._rms(x - np.median(x))

    distinct = np.unique(chips)
    delta = rms(a) - rms(b)
    answer = dict(rms_difference_mag=delta, blocks=len(distinct))
    if len(distinct) > 1:
        deletion = np.array(
            [rms(a[chips != chip]) - rms(b[chips != chip]) for chip in distinct]
        )
        answer.update(
            jackknife_se_mag=float(np.std(deletion) * np.sqrt(len(deletion) - 1)),
            leave_one_ccd_out_range_mag=[float(deletion.min()), float(deletion.max())],
        )
    return answer


def score_pairs(pairs, amplitudes):
    """Score a single locked set of pairs. No method-specific clipping."""
    chips = np.column_stack([pairs[k][:, 0] for k in ("first", "second")])
    if set(amplitudes) != set(ALL) or len(chips) < 2:
        raise ValueError("all methods must supply the same matched stars")
    differences = {}
    for name, values in amplitudes.items():
        if (
            values.shape != (len(chips), 2)
            or not np.isfinite(values).all()
            or (values <= 0).any()
        ):
            raise ValueError(f"invalid matched flux in {name}")
        differences[name] = -2.5 * np.log10(values[:, 1] / values[:, 0])
    return dict(
        methods={name: _summary(delta, chips) for name, delta in differences.items()},
        minus_psfex={
            name: _difference(delta, differences["psfex"], chips[:, 0])
            for name, delta in differences.items()
            if name != "psfex"
        },
    )


def _photometer(stars, profiles):
    from torchsky.map.operators.stellar_photometry import fit_stellar_fluxes

    held = stars["held"]
    data = torch.as_tensor(stars["plane"][held], dtype=torch.float64)
    weight = torch.as_tensor(stars["weight"][held], dtype=torch.float64)
    covariance = torch.as_tensor(stars["sky_covariance"][held], dtype=torch.float64)
    # Give every PSF the same signed flux, normalization and sky convention.
    kernels = torch.as_tensor(
        np.stack([profiles[k] for k in pilot.ARMS]), dtype=data.dtype
    )
    kernels = kernels / kernels.sum((-2, -1), keepdim=True)
    shape = kernels.shape[:2]

    def repeated(values):
        return values.repeat(len(pilot.ARMS), 1, 1)

    def solve(**kwargs):
        result = fit_stellar_fluxes(
            repeated(data),
            kernels.flatten(0, 1),
            inverse_variance=repeated(weight),
            sky_covariance=repeated(covariance),
            **kwargs,
        )
        return result.flux.reshape(shape).numpy()

    gaussian = solve()
    for i, name in enumerate(pilot.ARMS):
        reference, _ = pilot._measure(stars, profiles[name])
        np.testing.assert_allclose(gaussian[i], reference, rtol=1e-9)
    huber = solve(huber_delta=3)
    deeper = solve(huber_delta=3, reweight_steps=16)
    if not np.isfinite(deeper).all() or (deeper <= 0).any():
        raise ValueError("invalid robust reference diagnostic")
    stability = np.abs((huber - deeper) / deeper)
    aperture = data.sum((-2, -1)).numpy()
    answers = {}
    for name, flux in (("gaussian", gaussian), ("huber", huber)):
        if not np.isfinite(flux).all() or (flux <= 0).any():
            raise ValueError(f"invalid {name} flux")
        answers[name] = dict(zip(pilot.ARMS, flux, strict=True), stamp_sum=aperture)
    return answers, stability


def _write_gzip(path, content):
    raw = json.dumps(content, allow_nan=False, separators=(",", ":")).encode()
    path.write_bytes(gzip.compress(raw, mtime=0))
    return sha256(path)


def _json_ready(rows):
    return {k: v.tolist() for k, v in rows.items()}


def _matched_fluxes(answers, indices):
    fluxes = {}
    for name in ALL:
        fluxes[name] = np.column_stack(
            [
                np.concatenate(
                    [
                        row[name]
                        for (exposure, _), row in sorted(answers.items())
                        if exposure == visit
                    ]
                )[index]
                for visit, index in zip(VISITS, indices, strict=True)
            ]
        )
    return fluxes


def _coverage(groups, reports):
    failures = {
        f"{v}/{c}": r["failures"] for (v, c), r in reports.items() if r["failures"]
    }
    expected = {(v, c) for v in VISITS for c in pilot.CHIPS}
    if set(reports) != expected or not set(groups) <= expected:
        raise ValueError("missing CCD report or unexpected detector")
    return dict(
        expected=len(expected),
        extracted=len(groups),
        training=sum(int((~g["held"]).sum()) for g in groups.values()),
        held=sum(int(g["held"].sum()) for g in groups.values()),
        failures=failures,
        complete=not failures and set(groups) == expected,
    )


def _train(groups, profiles, device):
    joint = {}
    for name in NEURAL:
        start = perf_counter()
        predicted, meta = fit_joint(
            groups,
            field=name.split("_")[1],
            grid=pilot.GRID,
            visits=pilot.VISITS,
            detectors=pilot.CHIPS,
            device=device,
            coherent=name.endswith("_blocks"),
        )
        joint[name] = {**meta, "seconds": perf_counter() - start}
        for key in groups:
            profiles[key][name] = predicted[key]
        print("FIT", name, joint[name], flush=True)
    return joint


def _supplement(work, groups, profiles):
    """Append only reserved evaluation targets on otherwise unmatched CCDs."""
    expanded = dict(groups)
    predictions = {k: dict(v) for k, v in profiles.items()}
    metadata = {}
    path = work / "extra"
    if not path.exists():
        return expanded, predictions, metadata
    baseline, _ = match(groups)
    represented = set(baseline["first"][:, 0])
    for report in sorted(path.glob("[0-9][0-9].json")):
        record = json.loads(report.read_text())
        chip = record["ccd"]
        # A later first-visit detector can change the global mutual match.
        # Never use an adaptive supplement for an already represented CCD.
        if chip in represented:
            continue
        key = VISITS[0], chip
        source = report.with_suffix(".npz")
        if (
            record["parents"] != [sha256(work / str(v) / source.name) for v in VISITS]
            or sha256(source) != record["sha256"]
            or record["script_sha256"]
            != sha256(Path(__file__).with_name("extend_psf_decam_repeats.py"))
            or source.stem != f"{chip:02}"
        ):
            raise ValueError("inconsistent supplementary detector inputs")
        with np.load(source, allow_pickle=False) as extra:
            reserved, interior = pilot._sky_split(extra["world"])
            if (
                not extra["held"].all()
                or not (reserved & interior).all()
                or len(reserved) != record["held"]
                or np.intersect1d(groups[key]["number"], extra["number"]).size
            ):
                raise ValueError("supplement must contain only new reserved rows")
            expanded[key] = {
                name: np.concatenate((values, extra[name]))
                for name, values in groups[key].items()
            }
            predictions[key] = {
                name: np.concatenate((values, extra[name]))
                for name, values in profiles[key].items()
            }
            metadata[chip] = record
    return expanded, predictions, metadata


def evaluate(groups, profiles, reports, output):
    coverage = _coverage(groups, reports)
    shared = {k: row for k, row in groups.items() if not reports[k]["failures"]}
    coverage["jointly_scored"] = len(shared)
    if any(set(profiles[key]) != set(pilot.ARMS) for key in shared):
        raise ValueError("missing method on a purportedly paired detector")
    pairs, indices = match(shared)
    answers = {"gaussian": {}, "huber": {}}
    checks = []
    for key, stars in sorted(shared.items()):
        by_fit, stability = _photometer(stars, profiles[key])
        for fit in answers:
            answers[fit][key] = by_fit[fit]
        checks.append(stability)
    converted = {}
    scores = {}
    for fit, estimates in answers.items():
        aligned = _matched_fluxes(estimates, indices)
        scores[fit] = score_pairs(pairs, aligned)
        converted[fit] = _json_ready(aligned)
        # Compare against the original multiband runner's sky match and score.
        check = pilot._repeat(shared, estimates)
        if check["pairs"] != len(pairs["first"]):
            raise ValueError("mismatched repeat support")
        for name, metrics in check["methods"].items():
            for key, value in metrics.items():
                np.testing.assert_allclose(
                    scores[fit]["methods"][name][key], value, rtol=1e-10, atol=1e-12
                )
    digest = _write_gzip(
        output / "matched.json.gz",
        dict(
            visits=VISITS,
            keys=["physical_ccd", "source_extractor_number"],
            **_json_ready(pairs),
            flux=converted,
        ),
    )
    counts = {}
    for key, visit in zip(("first", "second"), VISITS, strict=True):
        labels = pairs[key][:, 0]
        counts[visit] = {c: int((labels == c).sum()) for c in pilot.CHIPS}
    repeated = dict(
        pairs=len(pairs["first"]),
        median_separation_arcsec=float(np.median(pairs["separation_arcsec"])),
        max_separation_arcsec=float(np.max(pairs["separation_arcsec"])),
        changed_ccd=int((pairs["first"][:, 0] != pairs["second"][:, 0]).sum()),
        pairs_by_ccd=counts,
        all_ccds_represented=all(min(v.values()) > 0 for v in counts.values()),
        matched_sha256=digest,
    )
    relative = np.concatenate(checks, axis=1)
    stability = {
        name: dict(
            median=float(np.median(row)),
            p99=float(np.quantile(row, 0.99)),
            maximum=float(np.max(row)),
        )
        for name, row in zip(pilot.ARMS, relative, strict=True)
    }
    return dict(
        coverage=coverage,
        matched=repeated,
        scores=scores,
        huber_8_vs_16_fractional_flux_change=stability,
    )


def run(work, protocol, output, device):
    rules = json.loads(protocol.read_text())
    setup, groups, profiles, reports = _load(work, rules)
    split = pilot._check_split(groups)
    print("SKY_SPLIT", split, _coverage(groups, reports), flush=True)
    subject = identify_subject()
    # The production fitter is installed separately from the preparation
    # environment. Check the actual shared PSF and sky modules byte for byte.
    common = {}
    for file in ("empirical_psf.py", "epsf.py", "background.py"):

        def module_hash(identity):
            return sha256(Path(identity["import_path"]).parent / "map/operators" / file)

        common[file] = module_hash(subject)
        if common[file] != module_hash(setup["subject"]):
            raise ValueError(f"{file} changed between extraction and scoring")
    output.mkdir(exist_ok=False, parents=True)
    details = _write_gzip(
        output / "detectors.json.gz", {f"{v}/{c}": r for (v, c), r in reports.items()}
    )
    expanded, predicted, extra = _supplement(work, groups, profiles)
    augmented_split = pilot._check_split(expanded)
    joint = _train(expanded, predicted, device)
    for key, original in groups.items():
        count = int(original["held"].sum())
        for name in NEURAL:
            profiles[key][name] = predicted[key][name][:count]
    result = evaluate(groups, profiles, reports, output)
    result.update(
        protocol_sha256=sha256(protocol),
        script_sha256=sha256(Path(__file__)),
        subject=subject,
        preparation=setup,
        common_module_sha256=common,
        detector_sha256=details,
        torch=torch.__version__,
        threads=torch.get_num_threads(),
        device=device,
        joint=joint,
        minimum_split_distance_arcsec=split,
    )
    (output / "scores.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print("RESULT", result["coverage"], result["matched"]["pairs"], flush=True)
    if extra:
        supplemental = output / "supplement"
        supplemental.mkdir()
        additions = evaluate(expanded, predicted, reports, supplemental)
        additions.update(
            scope="Post-hoc coverage diagnostic. Additional earlier-visit targets on CCDs without a repeat, using later reserved positions before the candidate cap.",
            primary_sha256=sha256(output / "scores.json"),
            minimum_split_distance_arcsec=augmented_split,
            extra=extra,
        )
        (supplemental / "scores.json").write_text(
            json.dumps(additions, indent=2, allow_nan=False) + "\n"
        )
        print("SUPPLEMENT", additions["matched"]["pairs"], flush=True)
    if not result["coverage"]["complete"]:
        raise RuntimeError("only partial detector coverage, see scores.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    options = parser.parse_args()
    run(options.work, options.protocol, options.out, options.device)
