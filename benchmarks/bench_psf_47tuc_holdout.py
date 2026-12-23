"""Score the frozen PSF renderer crossover on a new NIRCam field and visit."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from dataclasses import dataclass
from hashlib import sha256 as digest
from pathlib import Path

import numpy as np
import torch
import torchfits
from astropy.wcs import WCS
from scipy.spatial import cKDTree

from benchmarks import audit_psf_nircam_camera_holdout as spatial
from benchmarks import audit_psf_renderer_cross as resampling
from benchmarks import bench_psf_renderer_cross as crossed
from benchmarks import stage_psf_lmc_native as native
from torchsky_harness.subject import identify_subject, sha256

CARD = Path(__file__).with_name("scorecards") / "20261214_psf_47tuc_holdout"
LOCK = "51cba96324198dd2022d0334f9a73d137d92aafe84dd69b9c76d926acdf6240b"
MASKED_LOCK = "59dc3072f187ae0809be988af5ba82be5ae8f8870a966085919605bf3a6fc7d4"
PRODUCT_LOCK = "b541374776a3527587c5d2273a7b3efef3177f95cc716401e09879cfb7ffac98"
wir = crossed.wir
CORE = wir.R2 <= 16


@dataclass(frozen=True)
class Frame:
    image: np.ndarray
    weight: np.ndarray
    dq: np.ndarray
    wcs: WCS


def frozen(*, strict=False):
    protocol, products = CARD / "protocol.json", CARD / "products.json"
    if sha256(protocol) != LOCK or sha256(products) != PRODUCT_LOCK:
        raise ValueError("changed 47 Tuc protocol or input products")
    selected = protocol if strict else CARD / "masked_protocol.json"
    selected_lock = LOCK if strict else MASKED_LOCK
    if sha256(selected) != selected_lock:
        raise ValueError("changed selected core-mask protocol")
    cfg = json.loads(selected.read_text())
    files = json.loads(products.read_text())
    if (
        files["protocol_sha256"] != LOCK
        or files["mast_observation_id"] != cfg["mast_observation_id"]
    ):
        raise ValueError("mismatched input lock")
    parent = crossed.PROTOCOL.with_name("scores.json")
    if (
        sha256(parent) != cfg["parent_scores_sha256"]
        or sha256(Path(crossed.__file__)) != cfg["parent_renderer_sha256"]
        or sha256(crossed.PROTOCOL) != crossed.LOCK
    ):
        raise ValueError("changed development experiment")
    controls = json.loads(parent.read_text())
    return cfg, files["products"], controls["ground_coefficients"]


def read(path, record):
    if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
        raise ValueError(f"changed input {path.name}")
    primary = torchfits.read_header(str(path), 0)
    native._check_header(primary, {**record["primary"], "FILENAME": path.name})
    sci = torchfits.read_header(str(path), "SCI")
    for hdu in (sci, torchfits.read_header(str(path), "ERR")):
        native._check_header(hdu, {"BUNIT": "MJy/sr"})
    side = wir.w.SIDE
    planes, _ = native._read_planes(path, (0, 0, side, side), (side, side))
    area = planes["AREA"].astype(float) * native._pixel_area(sci)[0] * 1e12
    image = planes["SCI"] * area
    error = planes["ERR"] * area
    dq = planes["DQ"]
    valid = (
        (dq == 0) & np.isfinite(image) & np.isfinite(error) & (error > 0) & (area > 0)
    )
    return Frame(
        np.where(valid, image, 0),
        np.where(valid, np.where(valid, error, 1) ** -2, 0),
        dq,
        WCS(dict(sci), fix=False).celestial,
    )


def footprint(xy):
    centers = np.rint(xy)
    return ((centers >= wir.R) & (centers < wir.w.SIDE - wir.R)).all(axis=-1)


def supports(weight, dq, config):
    """Return clean and wings-only eligibility for each native exposure."""
    live = weight > 0
    core = live[..., CORE]
    outer = live[..., wir.OUTER].mean(-1) > 0.9
    clean = outer & core.all(-1)
    flagged = (dq[..., CORE] & config["saturation_bit"]) != 0
    wings = outer & (core.mean(-1) >= config["wing_minimum_core_fraction"])
    saturated = (flagged & ~core).any(-1)
    if config.get("core_policy") == "half_masked":
        return wings & ~saturated, wings & saturated
    return clean, wings & (core | flagged).all(-1) & saturated


def extract(frames, xy, visits, ids):
    centers = xy[ids][:, visits]
    images = np.stack(
        [
            wir.extract(frames[visit].image, centers[:, j])
            for j, visit in enumerate(visits)
        ],
        1,
    )
    weights = np.stack(
        [
            wir.extract(frames[visit].weight, centers[:, j])
            for j, visit in enumerate(visits)
        ],
        1,
    )
    return {"xy": centers, **crossed.stamps(centers, images, weights)}


def identify(points):
    return {
        "count": len(points),
        "sha256": digest(points.astype("<f8").tobytes()).hexdigest(),
    }


def select(frames, config):
    """Keep training independent of every holdout mask and image value."""
    discovery = frames[0]
    peaks, snr = wir.detect(discovery.image, discovery.weight > 0)
    world = discovery.wcs.all_pix2world(peaks, 0)
    xy = np.stack([peaks, *[f.wcs.all_world2pix(world, 0) for f in frames[1:]]], 1)
    traceable = footprint(xy[:, :2]).all(1) & (snr >= config["threshold"])
    ids = np.flatnonzero(traceable)
    xy = xy[ids]
    snr = snr[ids]
    x, y = (xy[:, 0] // config["tile"]).astype(int).T
    training = (x + y) % 2 == 0
    pre_weights = np.stack(
        [wir.extract(f.weight, xy[:, j]) for j, f in enumerate(frames[:2])], 1
    )
    pre_dq = np.stack(
        [wir.extract(f.dq, xy[:, j]) for j, f in enumerate(frames[:2])], 1
    )
    clean, wings = supports(pre_weights, pre_dq, config)
    train_support = clean.all(1)
    templates, corrections = crossed.cross.partition(
        xy[:, :2],
        training & train_support & (x % 2 == 0) & (snr >= config["template_threshold"]),
        training & train_support & (x % 2 == 1),
        ~training,
    )
    rng = np.random.default_rng(config["seed"])
    base = rng.permutation(np.flatnonzero(templates))[: config["template_cap"]]
    cal = rng.permutation(np.flatnonzero(corrections))[: config["correction_budget"]]
    if len(base) < config["min_templates"] or len(cal) != config["correction_budget"]:
        raise ValueError(
            f"insufficient calibration stars: templates={len(base)}, corrections={len(cal)}"
        )

    # The third visit is consulted after the fit sample is fixed.
    candidates = np.flatnonzero(~training & footprint(xy[:, 2]))
    last = frames[2]
    last_clean, last_wings = supports(
        wir.extract(last.weight, xy[candidates, 2]),
        wir.extract(last.dq, xy[candidates, 2]),
        config,
    )
    core_clean = clean[candidates].all(1) & last_clean
    core_wing = (
        (clean | wings)[candidates].all(1) & (last_clean | last_wings) & ~core_clean
    )
    keep = core_clean | core_wing
    held = candidates[keep]
    nearest = cKDTree(peaks).query(xy[held, 0], k=2)[0][:, 1]
    batch = extract(frames, xy, (1, 2), held)
    batch.update(
        reference_xy=xy[held, 0],
        chip=(1 + (xy[held, 0, 0] >= 1024) + 2 * (xy[held, 0, 1] >= 1024)),
        clean=core_clean[keep],
        crowd=nearest <= config["nearby_reference_peak_pixels"],
    )
    meta = {
        "reference_peaks": len(peaks),
        "discovery_and_comparison_footprint": len(xy),
        "scoring_tiles_all": int((~training).sum()),
        "scoring_tiles_on_heldout": len(candidates),
        "clean": int(core_clean.sum()),
        "masked_saturation": int(core_wing.sum()),
        "templates": identify(xy[base, 0]),
        "correction": identify(xy[cal, 0]),
        "attempts": identify(xy[held, 0]),
    }
    return extract(frames, xy, (1,), base), extract(frames, xy, (1,), cal), batch, meta


def stratum(batch, measured, wcs, mask):
    if not mask.any():
        return {"attempted": 0, "arms": {}}
    selected = {k: v[mask] for k, v in batch.items()}
    outcomes = {k: (v[mask], s[mask]) for k, (v, s) in measured.items()}

    def repeatability(selection):
        summary = crossed.summarize(selected, selection, wcs)
        for result in summary.values():
            for metrics in (
                result["own"],
                result["common"],
                *result["quadrants"].values(),
            ):
                if metrics["stars"] == 1:
                    # A one-star median-centered repeat residual is identically zero.
                    metrics.pop("mmag", None)
                    metrics.pop("pixels", None)
                    metrics["reason"] = (
                        "one star cannot measure median-centered repeatability"
                    )
        return summary

    return {
        "attempted": int(mask.sum()),
        "arms": repeatability(outcomes),
        "common_within_fitter_descriptive": {
            k: v["common"]
            for method in ("linear", "iterative")
            for k, v in repeatability(
                {k: v for k, v in outcomes.items() if k.startswith(method + "/")}
            ).items()
        },
    }


def intervals(batch, measured, wcs):
    comparisons = {}
    for fitter in ("linear", "iterative"):
        for target in ("sampled", "integrated"):
            prefix = f"{fitter}/{target}/"
            for source in ("integrated", "empirical"):
                arm = prefix + f"pooled_{source}"
                comparisons[arm] = {arm: 1, prefix + "base": -1}
        sampled = f"{fitter}/sampled/"
        integrated = f"{fitter}/integrated/"
        comparisons[f"{fitter}/integrated_minus_sampled/empirical"] = {
            integrated + "pooled_empirical": 1,
            integrated + "base": -1,
            sampled + "pooled_empirical": -1,
            sampled + "base": 1,
        }
    keep = batch["clean"] & np.logical_and.reduce(
        [(s == 0).all(1) for _, s in measured.values()]
    )
    if len(np.unique(batch["reference_xy"][keep] // 256, axis=0)) < 2:
        return {
            "reason": "fewer than two occupied regions on common support",
            "stars": int(keep.sum()),
        }
    labels = {k for contrast in comparisons.values() for k in contrast}
    values = {
        k: spatial.coordinates(
            np.pad(measured[k][0][keep, :, :3], ((0, 0), (0, 0), (1, 0))),
            batch["xy"][keep],
            wcs,
        )
        for k in sorted(labels)
    }
    return resampling.bootstrap(values, batch["reference_xy"][keep], comparisons)


def run(input_dir, output, *, strict=False):
    start = time.monotonic()
    cfg, records, ground = frozen(strict=strict)
    frames = []
    for role, filename in cfg["products"].items():
        entry = records[role]
        if entry["uri"] != "mast:JWST/product/" + filename:
            raise ValueError("changed product role")
        frames.append(read(input_dir / filename, entry))
    base, cal, held, counts = select(frames, cfg)
    print("fixed selection", counts, flush=True)
    wcs = [f.wcs for f in frames[1:]]
    del frames
    parent = json.loads(crossed.PROTOCOL.read_text())
    previous, _ = crossed.prior.locked()
    step = previous["shift_derivative_step"]
    continuous, history = crossed.prior.spline(base, parent["spline"])
    axis = torch.arange(-wir.R - 2, wir.R + 3, dtype=wir.GRID.dtype)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    sampled = continuous(torch.stack((x, y), -1))
    # Only the exact and integer-lattice evaluations of this one spline are used.
    renderer = crossed.Renderers(continuous, sampled, sampled[2:-2, 2:-2])
    templates = {"candidates": len(base["y"]), "spline": history}
    measured, coefficients = {}, {}
    for target in cfg["target_renderers"]:
        print("47 Tuc", target, flush=True)
        blocks = crossed.compress(cal, renderer, target, step)
        arms = {
            "base": blocks.new_zeros(5),
            "local": crossed.cross.fit(blocks),
            **{
                f"pooled_{k}": blocks.new_tensor(ground[k]["pooled"])
                for k in ("empirical", "integrated")
            },
        }
        if list(arms) != cfg["arms"]:
            raise ValueError("changed frozen arms")
        coefficients[target] = {k: v.tolist() for k, v in arms.items()}
        linear, iterative = crossed.measure(
            held, renderer, target, arms, step, parent["iterative"]
        )
        for fitter, result in (("linear", linear), ("iterative", iterative)):
            measured.update({f"{fitter}/{target}/{k}": v for k, v in result.items()})
    clean, crowd = held["clean"], held["crowd"]
    scores = {
        name: stratum(held, measured, wcs, mask)
        for name, mask in (
            ("clean", clean),
            ("clean_near_peak", clean & crowd),
            ("clean_no_near_peak", clean & ~crowd),
            ("masked_saturation", ~clean),
        )
    }
    bounds = intervals(held, measured, wcs)
    output.mkdir(parents=True, exist_ok=False)
    artifact = output / "attempts.json.gz"
    with gzip.open(artifact, "wt") as fp:
        json.dump(
            {
                "fields": [
                    "flux",
                    "dx",
                    "dy",
                    "minimum_psf",
                    "one_step_pixel_error_if_present",
                ],
                "statuses": crossed.FAILURES,
                "reference_xy": held["reference_xy"].tolist(),
                "xy": held["xy"].tolist(),
                "near_peak": crowd.tolist(),
                "clean": clean.tolist(),
                "arms": {
                    k: {
                        "values": np.where(
                            np.isfinite(v), v.astype(object), None
                        ).tolist(),
                        "status": s.tolist(),
                    }
                    for k, (v, s) in measured.items()
                },
            },
            fp,
            allow_nan=False,
        )
    results = {
        "protocol": LOCK if strict else MASKED_LOCK,
        "products": PRODUCT_LOCK,
        "code": sha256(Path(__file__)),
        "subject": identify_subject(),
        "counts": counts,
        "templates": templates,
        "coefficients": coefficients,
        "scores": scores,
        "attempts_sha256": sha256(artifact),
        "elapsed_seconds": time.monotonic() - start,
        "torch_threads": torch.get_num_threads(),
    }
    (output / "scores.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    (output / "spatial.json").write_text(
        json.dumps(bounds, indent=2, allow_nan=False) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--strict", action="store_true", help="Apply the original all-live-core rule."
    )
    args = parser.parse_args()
    run(args.input_dir, args.output, strict=args.strict)


if __name__ == "__main__":
    main()
