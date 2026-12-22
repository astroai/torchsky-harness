"""Profile residual sky on DECam calibration stars and test on held repeats."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from benchmarks import bench_psf_decam_repeats as repeat
from benchmarks.diagnose_psf_decam_repeats import delta, load_primary, pair_rows
from benchmarks.plot_psf_decam_repeats import audit
from torchsky_harness.subject import identify_subject, sha256


def prepare(groups, cache):
    """Request training-location predictions without altering the optimizer inputs."""
    expanded = {}
    for key, stars in groups.items():
        train = ~stars["held"]
        # The added rows are queries. Only their positions and flags are read.
        expanded[key] = dict(
            xy=np.concatenate((stars["xy"], stars["xy"][train])),
            held=np.concatenate((stars["held"], np.ones(train.sum(), dtype=bool))),
            mesh=np.concatenate((stars["mesh"], np.zeros_like(stars["mesh"][train]))),
            weight=np.concatenate(
                (stars["weight"], np.zeros_like(stars["weight"][train]))
            ),
        )
    predictions, meta = repeat.fit_joint(
        expanded,
        grid=repeat.pilot.GRID,
        visits=repeat.pilot.VISITS,
        detectors=repeat.pilot.CHIPS,
        field="mesh",
        device="cpu",
    )
    ordered = {}
    for (v, c), stars in groups.items():
        held = stars["held"]
        values = predictions[v, c]
        reordered = np.empty_like(values)
        reordered[held] = values[: held.sum()]
        reordered[~held] = values[held.sum() :]
        ordered[f"{v}/{c}"] = reordered
    with cache.open("xb") as stream:
        np.savez(stream, **ordered)
    print("CALIBRATION", meta, flush=True)
    cache.with_suffix(".json").write_text(
        json.dumps(
            dict(
                sha256=sha256(cache),
                subject=identify_subject(),
                fit=meta,
                model_sha256=sha256(Path(__file__).with_name("_psf_decam_model.py")),
            ),
            indent=2,
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--scorecard", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--supplement",
        action="store_true",
        help="Replay the separate all-CCD coverage check",
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--out", type=Path)
    args = parser.parse_args()
    groups, profiles, pairs, indices, _ = load_primary(args.work, args.scorecard)
    if args.supplement:
        groups, profiles, extra = repeat._supplement(args.work, groups, profiles)
        reference, _, _, _ = audit(args.scorecard, supplement=True)
        if not extra or {str(k): v for k, v in extra.items()} != reference["extra"]:
            raise ValueError("changed supplementary calibration inputs")
        pairs, indices = repeat.match(groups)
        for key in ("first", "second"):
            if set(pairs[key][:, 0]) != set(repeat.pilot.CHIPS):
                raise ValueError("incomplete supplementary detector coverage")
    if args.prepare:
        prepare(groups, args.cache)
    else:
        run(groups, profiles, pairs, indices, args)


ARMS = ("torchsky_mesh", "psfex", "piff")
GRID = torch.as_tensor(repeat.pilot.GRID.reshape(-1, 2), dtype=torch.float64)


def tensor(values):
    return torch.as_tensor(values, dtype=torch.float64)


def scene(profiles, shape):
    from torchsky.map.operators.stellar_photometry import stellar_shape_modes

    p = tensor(profiles)
    p = p / p.sum((-2, -1), keepdim=True)
    basis = p[:, None]
    if shape:
        basis = torch.cat((basis, stellar_shape_modes(p)), 1)
    return basis.flatten(2).mT


def calibrate(stars, predictions, shape):
    """A free flux per training star and a single shared sky residual per chip."""
    from torchsky.map.operators.stellar_photometry import profile_scene_background

    use = ~stars["held"]
    data = tensor(stars["mesh"][use]).flatten(1)
    weight = tensor(stars["weight"][use]).flatten(1)
    response = scene(predictions[use], shape)
    result = profile_scene_background(
        data,
        response,
        torch.ones_like(data)[..., None],
        inverse_variance=weight,
    )
    return (float(result.background[0]), float(result.background_covariance[0, 0]))


def pool(measurements):
    """Combine independent scalar profile likelihoods with known variances."""
    keys = sorted(measurements)
    visits = sorted({k[0] for k in keys})
    chips = sorted({k[1] for k in keys})
    values, variance = np.asarray([measurements[k] for k in keys]).T
    if not (
        np.isfinite(values).all()
        and np.isfinite(variance).all()
        and (variance > 0).all()
    ):
        raise ValueError("invalid residual sky measurements")
    exposure = np.asarray([[v == e for e in visits] for v, _ in keys], dtype=float)
    # Drop one detector to anchor the common offset. Only predictions,
    # independent of the choice of anchor, are used for subtraction.
    ccd = np.asarray([[c == d for d in chips[1:]] for _, c in keys], dtype=float)

    def solve(x):
        sigma = np.sqrt(variance)
        beta, _, rank, _ = np.linalg.lstsq(
            x / sigma[:, None], values / sigma, rcond=None
        )
        if rank != x.shape[1]:
            raise ValueError("unconnected visit and detector coverage")
        return x @ beta

    by_visit = solve(exposure)
    crossed = solve(np.column_stack((exposure, ccd)))
    return {
        key: dict(
            visit=float(by_visit[i]),
            visit_plus_detector=float(crossed[i]),
            detector_visit=float(values[i]),
        )
        for i, key in enumerate(keys)
    }


def measure(stars, profiles, sky, shape):
    """Test frozen calibration estimates and an unconstrained sky per star."""
    from torchsky.map.operators.stellar_photometry import fit_stellar_fluxes

    held = stars["held"]

    def stack(field):
        return tensor(stars[field][held]).repeat(len(ARMS), 1, 1)

    mesh = stack("mesh")
    plane = stack("plane")
    weight = stack("weight")
    a = scene(np.concatenate([profiles[name] for name in ARMS]), shape)
    modes = a[:, :, 1:].mT.reshape(len(a), 5, 21, 21) if shape else None
    baseline = fit_stellar_fluxes(
        plane,
        a[:, :, 0].reshape(plane.shape),
        inverse_variance=weight,
        sky_covariance=stack("sky_covariance"),
        profile_modes=modes,
    )
    pixels = mesh.flatten(1)
    root = weight.flatten(1).sqrt()[..., None]
    unit = torch.ones_like(pixels)[..., None]
    tilt = torch.cat((unit, GRID.expand(len(a), -1, -1)), 2)
    rhs = torch.stack((pixels, plane.flatten(1), unit[..., 0]), dim=2)
    outer = GRID.abs().amax(1) > 8

    def solve(keep):
        def fit(matrix, values):
            return torch.linalg.lstsq(
                matrix[:, keep] * root[:, keep],
                values[:, keep] * root[:, keep],
                driver="gels",
            ).solution

        coef = fit(a, rhs)
        fitted = {"mesh": coef[:, :, 0], "outer_plane": coef[:, :, 1]}
        # By linearity a constant correction only needs one extra RHS.
        fitted.update(
            {
                name: coef[:, :, 0] - offset * coef[:, :, 2]
                for name, offset in sky.items()
            }
        )
        sources = {"mesh": pixels, "outer_plane": plane.flatten(1)}
        sources.update({name: pixels - offset for name, offset in sky.items()})
        predictions = {
            k: (sources[k] - (a @ v[..., None]).squeeze(-1)) for k, v in fitted.items()
        }
        for name, columns in (("local_level", unit), ("local_plane", tilt)):
            design = torch.cat((a, columns), 2)
            beta = fit(design, pixels[..., None])
            predictions[name] = pixels - (design @ beta).squeeze(-1)
            fitted[name] = beta[..., 0]
        return {k: v[:, 0] for k, v in fitted.items()}, predictions

    amplitudes, _ = solve(torch.ones_like(outer))
    amplitudes["outer_plane_gls"] = baseline.flux
    _, residuals = solve(~outer)
    if any(not bool((torch.isfinite(f) & (f > 0)).all()) for f in amplitudes.values()):
        raise ValueError("incomplete or nonpositive held-star flux")

    def split(values):
        return dict(zip(ARMS, values.reshape(len(ARMS), -1).numpy(), strict=True))

    amplitudes = {k: split(v) for k, v in amplitudes.items()}
    diagnostics = {}
    for name, residual in residuals.items():
        err = residual[:, outer] * root[:, outer, 0]
        diagnostics[name] = split(err.square().mean(1))
    return amplitudes, diagnostics


def run(groups, profiles, pairs, indices, args):
    cache = args.cache
    metadata = json.loads(cache.with_suffix(".json").read_text())
    if metadata["sha256"] != sha256(cache) or metadata["model_sha256"] != sha256(
        Path(__file__).with_name("_psf_decam_model.py")
    ):
        raise ValueError("changed calibration predictions or model")
    original = args.scorecard / "shape"
    previous = json.loads((original / "scores.json").read_text())
    sample = "supplement" if args.supplement else "primary"
    path = original / ("supplement.json.gz" if args.supplement else "matched.json.gz")
    if previous[sample]["matched_sha256"] != sha256(path):
        raise ValueError("changed reference flux")
    archived = json.loads(gzip.decompress(path.read_bytes()))
    for field in ("first", "second"):
        np.testing.assert_array_equal(pairs[field], archived[field])
    with np.load(cache, allow_pickle=False) as file:
        mesh = {(v, c): file[f"{v}/{c}"] for v, c in groups}
    for key, stars in groups.items():
        profiles[key]["torchsky_mesh"] = mesh[key][stars["held"]]
    chips = np.column_stack([pairs[k][:, 0] for k in ("first", "second")])
    matched = {}
    subject = identify_subject()
    module = Path(subject["import_path"]).parent / "map/operators/stellar_photometry.py"
    summary = dict(
        sample=sample,
        subject=subject,
        calibration=metadata,
        script_sha256=sha256(Path(__file__)),
        stellar_photometry_sha256=sha256(module),
        original_sha256=sha256(original / "scores.json"),
        visits=list(repeat.VISITS),
        detector_visits=len(groups),
        pairs=len(chips),
        calibration_stars=sum(int((~s["held"]).sum()) for s in groups.values()),
        held_stars=sum(int(s["held"].sum()) for s in groups.values()),
        scope="Exploratory CPU replay. Independent held fluxes per visit. All methods use shared TorchSky calibration residuals on top of the original Source Extractor mesh.",
        fits={},
    )
    for fit in ("fixed", "shift_shape"):
        shape = fit == "shift_shape"
        local = {k: calibrate(s, mesh[k], shape) for k, s in groups.items()}
        shared = pool(local)
        scores = {}
        flux = {}
        ring = {}
        for k, s in groups.items():
            phot, diag = measure(s, profiles[k], shared[k], shape)
            for target, rows in ((flux, phot), (ring, diag)):
                for policy, arms in rows.items():
                    target.setdefault(policy, {})[k] = arms
        matched[fit] = {}
        for policy, groups_by_policy in flux.items():
            scores[policy] = {}
            matched[fit][policy] = {}
            for arm in ARMS:
                values = pair_rows(
                    groups, indices, {k: r[arm] for k, r in groups_by_policy.items()}
                )
                baseline = np.asarray(archived["flux"][fit][arm])
                if policy == "outer_plane_gls":
                    np.testing.assert_allclose(values, baseline, rtol=1e-9, atol=1e-9)
                matched[fit][policy][arm] = values.tolist()
                info = repeat._summary(delta(values), chips)
                info["minus_original"] = repeat._difference(
                    delta(values), delta(baseline), chips[:, 0]
                )
                if policy in ring:
                    error = np.concatenate([r[arm] for r in ring[policy].values()])
                    info["outer_ring_weighted_rms"] = float(np.sqrt(error.mean()))
                    info["outer_ring_median_weighted_rms"] = float(
                        np.median(np.sqrt(error))
                    )
                scores[policy][arm] = info
        summary["fits"][fit] = dict(
            scores=scores,
            corrections={
                f"{v}/{c}": dict(**shared[v, c], formal_variance=local[v, c][1])
                for v, c in groups
            },
        )
        print(
            fit,
            "TorchSky mmag",
            {
                k: round(1000 * v["torchsky_mesh"]["rms_mag"], 3)
                for k, v in scores.items()
            },
            flush=True,
        )
    args.out.mkdir(exist_ok=False, parents=True)
    summary["matched_sha256"] = repeat._write_gzip(
        args.out / "matched.json.gz", dict(**repeat._json_ready(pairs), flux=matched)
    )
    (args.out / "scores.json").write_text(
        json.dumps(summary, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
