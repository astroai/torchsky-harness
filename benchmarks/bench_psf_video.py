"""Run a bounded, guide-calibrated photon-counting burst comparison on CPU.

Use `pixi run --offline --frozen -e phase0-astrometry-portable -- python -m
benchmarks.bench_psf_video --out PATH` with the installed subject wheel.
The output contains regeneration metadata, blind exports and a campaign index.
"""

from __future__ import annotations

import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.ndimage import correlate, maximum_filter, shift
from scipy.optimize import minimize
from scipy.special import ndtr
import torch
from torchsky.map.operators.epsf import GaussianPixelResponse
from torchsky_harness.subject import identify_subject, sha256

from .score_psf_science import score_files

CASE = "low_photon_video"
TRACK = "simulated_bursts"
METHODS = ("torchsky", "registered_stack", "lucky_imaging")
SIZE = 23
N_FRAMES = 160
BLOCKS = {"development": 10, "evaluation": 12}
SKY = 0.018
GUIDE_E = 3000
FLUX_LEVELS = (0.35, 1.2)
VARIABILITY_FRACTION = 0.5
FRAME_SECONDS = 0.01
PERIOD_FRAMES = 40
LUCKY_FRACTION = 0.3
FP_LIMIT = 0.1
MATCH_RADIUS = 1.5
SEED = 20261128
SEARCH_PIXELS = np.arange(7, 16)
STAMP_RADIUS = 4
FLUX_BOUND = 8.0
GUIDE_CENTER = SIZE // 2
GUIDE_OFFSETS = np.arange(SIZE, dtype=float) - GUIDE_CENTER
TIME_TEMPLATE = np.cos(2 * np.pi * np.arange(N_FRAMES) / PERIOD_FRAMES)
X, Y = np.meshgrid(np.arange(SIZE, dtype=float), np.arange(SIZE, dtype=float))
XY = np.stack((X, Y), axis=-1)
GRID = XY[np.ix_(SEARCH_PIXELS, SEARCH_PIXELS)].reshape(-1, 2)


def _simulated_profile(center, sigma):
    """Independent SciPy integral of the continuous simulator's Gaussian PSF."""
    offsets = XY - np.asarray(center)[..., None, None, :]
    scale = np.asarray(sigma)[..., None, None, None]
    return (ndtr((offsets + 0.5) / scale) - ndtr((offsets - 0.5) / scale)).prod(axis=-1)


def simulate_block(split, index):
    """Generate one independent burst block, keeping input arrays and truth separate."""
    tag = {"development": 0, "evaluation": 1}[split]
    rng = np.random.default_rng(np.random.SeedSequence([SEED, tag, index]))
    shifts = rng.uniform(-1.2, 1.2, (N_FRAMES, 2))
    widths = rng.uniform(0.56, 1.65, N_FRAMES)
    guides = rng.poisson(
        SKY + GUIDE_E * _simulated_profile(GUIDE_CENTER + shifts, widths)
    ).astype(np.uint16)
    if split == "development":
        conditions = [(FLUX_LEVELS[0], False)] * 4
    else:
        conditions = [
            (budget, injected) for budget in FLUX_LEVELS for injected in (False, True)
        ]
    fields, truth = {}, {}
    block = f"{split}-{index:02}"
    for slot, condition_index in enumerate(rng.permutation(len(conditions))):
        budget, injected = conditions[condition_index]
        key = f"{block}-field-{slot}"
        # A predetermined position list for forced photometry is available for
        # every field, including blanks. Candidate search does not receive it.
        roster_xy = rng.uniform(7.5, 14.5, 2)
        frame_data = rng.poisson(SKY, (N_FRAMES, SIZE, SIZE)).astype(np.uint16)
        amplitude = budget * VARIABILITY_FRACTION if injected else None
        if injected:
            rate = budget + amplitude * TIME_TEMPLATE
            profile = _simulated_profile(roster_xy + shifts, widths)
            source = rng.poisson(rate[:, None, None] * profile).astype(np.uint16)
        else:
            source = np.zeros_like(frame_data)
        fields[key] = frame_data + source, roster_xy
        truth[key] = {
            "block": block,
            "stratum": f"{budget:g}_e_per_frame",
            "sources_xy_px": [roster_xy.tolist()] if injected else [],
            "target_e_per_frame": budget,
            "amplitude": amplitude,
            "injected_electrons_by_frame": source.sum(axis=(1, 2)),
        }
    return guides, fields, truth


def guide_calibration(guides):
    """Estimate guide displacement and PSF width from independent, bright images."""
    crop = slice(GUIDE_CENTER - 7, GUIDE_CENTER + 8)
    net = guides[:, crop, crop].astype(float) - SKY
    positions = GUIDE_OFFSETS[crop]
    by_x, by_y = net.sum(axis=1), net.sum(axis=2)
    weight = by_x.sum(axis=1)
    x, y = by_x @ positions / weight, by_y @ positions / weight
    # A uniformly integrating unit-width pixel adds approximately 1/12 to the
    # second moment at these sampling phases. Use a common circular width.
    moment = ((by_x + by_y) @ positions**2 / weight - x**2 - y**2) / 2
    return np.stack((x, y), axis=1), np.sqrt(moment - 1 / 12)


def _registered(frames, displacement):
    return np.stack(
        [
            shift(
                frame.astype(float) - SKY,
                (-dy, -dx),
                order=1,
                mode="constant",
                prefilter=False,
            )
            for frame, (dx, dy) in zip(frames, displacement, strict=True)
        ]
    )


def _native_profiles(positions, displacement, widths):
    """Evaluate installed torchsky's pixel-integrated response on the native grid."""
    offsets = torch.from_numpy(XY[None] - positions[:, None, None, :])
    result = np.empty((len(positions), N_FRAMES, SIZE, SIZE))
    for i, (delta, width) in enumerate(zip(displacement, widths, strict=True)):
        response = GaussianPixelResponse(torch.tensor(width, dtype=torch.float64))
        result[:, i] = response(offsets - torch.from_numpy(delta)).numpy()
    return result.reshape(len(positions), -1)


def _events(frames):
    counts = frames.ravel()
    indices = np.flatnonzero(counts)
    return indices, counts[indices]


def _native_search(frames, profiles):
    # Poisson log-likelihood ratio on original detector counts. Missing event
    # pixels contribute through the expected incident-count penalty, mass * f.
    indices, counts = _events(frames)
    relative = profiles[:, indices] / SKY
    weighted = relative * counts
    mass = profiles.sum(axis=1)
    lo, hi = np.zeros(len(mass)), np.full(len(mass), FLUX_BOUND)
    for _ in range(16):
        flux = (lo + hi) / 2
        derivative = (weighted / (1 + flux[:, None] * relative)).sum(axis=1) - mass
        lo = np.where(derivative > 0, flux, lo)
        hi = np.where(derivative > 0, hi, flux)
    flux = (lo + hi) / 2
    return np.maximum(np.log1p(flux[:, None] * relative) @ counts - flux * mass, 0.0)


def _native_amplitude(frames, position, displacement, widths):
    profile = _native_profiles(position[None], displacement, widths)[0]
    indices, counts = _events(frames)
    # Fit nonnegative fluxes at the two extrema of the known sinusoid. Their
    # difference can have either sign under noise.
    peak = (1 + TIME_TEMPLATE) / 2
    phase = np.stack((peak, 1 - peak), axis=1)
    expected = profile.reshape(N_FRAMES, -1).sum(axis=1) @ phase
    events = profile[indices, None] * phase[indices // (SIZE * SIZE)] / SKY

    def objective(flux):
        rate_ratio = events @ flux
        loss = expected @ flux - counts @ np.log1p(rate_ratio)
        grad = expected - (counts / (1 + rate_ratio)) @ events
        return loss, grad

    fit = minimize(
        objective,
        [0.5, 0.5],
        method="L-BFGS-B",
        jac=True,
        bounds=[(0, FLUX_BOUND)] * 2,
    )
    if not fit.success:
        raise RuntimeError(f"native Poisson light-curve fit failed: {fit.message}")
    return float((fit.x[0] - fit.x[1]) / 2)


def _guide_templates(guides, displacement):
    shifted = _registered(guides, displacement)
    net_electrons = guides.sum(axis=(1, 2)) - SIZE**2 * SKY
    return shifted / net_electrons[:, None, None]


def _stamp(position):
    x, y = np.rint(position).astype(int)
    return (
        slice(y - STAMP_RADIUS, y + STAMP_RADIUS + 1),
        slice(x - STAMP_RADIUS, x + STAMP_RADIUS + 1),
    )


def _stack_search(frames, guides):
    center = _stamp([GUIDE_CENTER, GUIDE_CENTER])
    template = guides.mean(axis=0)[center]
    stack = frames.mean(axis=0)
    flux = correlate(stack, template, mode="constant") / np.sum(template**2)
    return flux[np.ix_(SEARCH_PIXELS, SEARCH_PIXELS)].ravel()


def _stack_amplitude(frames, guides, position, keep):
    center = _stamp([GUIDE_CENTER, GUIDE_CENTER])
    dx, dy = position - np.rint(position)
    template = np.stack(
        [
            shift(guide, (dy, dx), order=1, mode="constant", prefilter=False)[center]
            for guide in guides
        ]
    )
    sy, sx = _stamp(position)
    flux = (frames[:, sy, sx] * template).sum(axis=(1, 2)) / (template**2).sum(
        axis=(1, 2)
    )
    design = np.column_stack((np.ones(len(flux)), TIME_TEMPLATE[keep]))
    fitted, _, rank, _ = np.linalg.lstsq(design, flux, rcond=None)
    if rank != 2:
        raise RuntimeError("registered light-curve design is rank deficient")
    return float(fitted[1])


def _local_maxima(scores):
    side = len(SEARCH_PIXELS)
    image = scores.reshape(side, side)
    maxima = maximum_filter(image, size=3, mode="constant", cval=-np.inf)
    keep = (image == maxima).ravel()
    return np.column_stack((GRID[keep], scores[keep]))


def _threshold(candidates):
    """Set a field-level upper quantile using development blanks only."""
    blank_max = [float(field[:, 2].max()) for field in candidates]
    # Exclude equality to the empirical order statistic. With 40 development
    # fields and a 0.1 budget this leaves at most 4 triggered fields.
    rank = int(np.ceil((1 - FP_LIMIT) * len(blank_max))) - 1
    cutoff = np.sort(blank_max)[rank]
    # Control mean spurious candidates as well as triggered-field frequency.
    pooled = np.sort(np.concatenate([field[:, 2] for field in candidates]))
    allowance = int(np.floor(FP_LIMIT * len(blank_max)))
    return float(np.nextafter(max(cutoff, pooled[-1 - allowance]), np.inf))


def _array_record(array):
    little_endian = np.ascontiguousarray(array, dtype="<u2")
    return {
        "shape": list(little_endian.shape),
        "sha256": hashlib.sha256(little_endian.tobytes()).hexdigest(),
    }


def _json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return sha256(path)


def _process_block(guides, fields, collect_amplitude):
    displacement, widths = guide_calibration(guides)
    guides = _guide_templates(guides, displacement)
    selections = {
        "torchsky": np.arange(N_FRAMES),
        "registered_stack": np.arange(N_FRAMES),
        "lucky_imaging": np.sort(
            np.argsort(widths, kind="stable")[: int(N_FRAMES * LUCKY_FRACTION)]
        ),
    }
    started = perf_counter()
    profiles = _native_profiles(GRID, displacement, widths)
    timings = dict.fromkeys(METHODS, 0.0)
    timings["torchsky"] = perf_counter() - started
    rows = {tool: {} for tool in METHODS}
    for key, (frames, position) in fields.items():
        for tool, keep in selections.items():
            started = perf_counter()
            if tool == "torchsky":
                scores = _native_search(frames, profiles)
                amplitude = (
                    _native_amplitude(frames, position, displacement, widths)
                    if collect_amplitude
                    else None
                )
            else:
                registered = _registered(frames[keep], displacement[keep])
                templates = guides[keep]
                scores = _stack_search(registered, templates)
                amplitude = (
                    _stack_amplitude(registered, templates, position, keep)
                    if collect_amplitude
                    else None
                )
            rows[tool][key] = {
                "detections": _local_maxima(scores),
                "amplitude": amplitude,
                "frames_kept": len(keep),
                "accepted_raw_electrons": int(frames[keep].sum()),
            }
            timings[tool] += perf_counter() - started
    return rows, selections, timings


def _blank_counts(accepted):
    return {
        "blank_fields": len(accepted),
        "blank_fields_with_detections": sum(n > 0 for n in accepted),
        "detections_in_blank_fields": sum(accepted),
    }


def run(out):
    torch.set_num_threads(1)
    identity = identify_subject()
    direct = identity["direct_url"] or {}
    if direct.get("dir_info", {}).get("editable"):
        raise RuntimeError(
            "install torchsky non-editably before running the comparison"
        )
    out.mkdir(parents=True, exist_ok=False)
    inputs = {
        "array_encoding": "Raw counts as contiguous little-endian uint16, C order",
        "guide_by_block": {},
        "science_fields": {},
    }
    split = {name: {} for name in BLOCKS}
    development = {tool: [] for tool in METHODS}
    held_out = {tool: {} for tool in METHODS}
    times = {name: dict.fromkeys(METHODS, 0.0) for name in BLOCKS}
    truth = {}
    for partition, n_blocks in BLOCKS.items():
        for index in range(n_blocks):
            guides, fields, reference = simulate_block(partition, index)
            block = f"{partition}-{index:02}"
            inputs["guide_by_block"][block] = _array_record(guides)
            split[partition][block] = list(fields)
            for key, (frames, xy) in fields.items():
                inputs["science_fields"][key] = {
                    **_array_record(frames),
                    "forced_position_xy_px": xy.tolist(),
                }
            evaluating = partition == "evaluation"
            rows, selections, elapsed = _process_block(guides, fields, evaluating)
            for tool, values in rows.items():
                times[partition][tool] += elapsed[tool]
                if evaluating:
                    held_out[tool].update(values)
                else:
                    development[tool].extend(
                        row["detections"] for row in values.values()
                    )
            if evaluating:
                for key, row in reference.items():
                    by_frame = row.pop("injected_electrons_by_frame")
                    row["accepted_injected_electrons"] = {
                        tool: int(by_frame[keep].sum())
                        for tool, keep in selections.items()
                    }
                truth.update(reference)
        if partition == "development":
            thresholds = {
                tool: _threshold(candidates) for tool, candidates in development.items()
            }

    protocol = {
        "case": CASE,
        "track": TRACK,
        "seed": SEED,
        "generator": "NumPy PCG64 SeedSequence([seed, split tag, block index])",
        "split_seed_tags": {"development": 0, "evaluation": 1},
        "simulation": {
            "source_levels_e_per_frame": list(FLUX_LEVELS),
            "background_e_per_pixel_per_frame": SKY,
            "guide_e_per_frame": GUIDE_E,
            "gaussian_sigma_uniform_range_px": [0.56, 1.65],
            "pointing_xy_uniform_range_px": [-1.2, 1.2],
            "phase": "cos(2*pi*frame_index/period_frames), phase angle zero at frame 0",
            "period_frames": PERIOD_FRAMES,
            "amplitude_fraction_of_mean": VARIABILITY_FRACTION,
            "noise": "independent Poisson sky and source electrons, zero read noise",
            "seconds_per_frame": FRAME_SECONDS,
            "elapsed_observing_seconds_per_field": FRAME_SECONDS * N_FRAMES,
            "frames_per_field": N_FRAMES,
            "detector_shape_yx": [SIZE, SIZE],
            "blocks": BLOCKS,
            "fields_per_block": 4,
            "evaluation_layout": "one blank and one variable per flux level; uniform subpixel roster positions",
        },
        "shared": {
            "search_xy_integer_pixels": SEARCH_PIXELS.tolist(),
            "peaks": "3-by-3 local maxima computed only inside the search grid",
            "threshold_calibration": "freeze a per-method order statistic from development blanks; cap both triggered fields and all peaks at the empirical budget",
            "guide_observations": "dedicated simultaneous calibration channel, one known bright isolated star",
            "guide_state": "background-subtracted centroid and circular covariance in fixed 15-pixel stamp with 1/12 pixel variance correction",
            "forced_amplitude": "known independent roster position and fixed phase template for every field; only injected fields evaluated",
            "thresholds": thresholds,
            "match_radius_px": MATCH_RADIUS,
            "fp_per_field_limit": FP_LIMIT,
        },
        "methods": {
            "torchsky": {
                "search": "torchsky GaussianPixelResponse on all native pixels; sparse-event nonnegative Poisson likelihood ratio",
                "variability_fit": "two nonnegative phase-extrema fluxes by native Poisson maximum likelihood",
                "flux_bound_e_per_frame": FLUX_BOUND,
            },
            "registered_stack": {
                "search": "bilinear guide registration, mean of all frames, guide-PSF matched filter",
                "variability_fit": "per-frame registered guide matched photometry and least-squares cosine fit",
            },
            "lucky_imaging": {
                "search": "same registration, coadd and extraction on the sharpest guide-selected frames",
                "selection_fraction": LUCKY_FRACTION,
                "variability_fit": "same per-frame registered photometry and cosine fit on the selected times",
            },
        },
        "limitations": [
            "Synthetic circular Gaussian responses, common translation-only pointing, known uniform sky, independent Poisson detector counts.",
            "One isolated target per injected field, observed with a simultaneous bright guide and a known forced-photometry ephemeris.",
            "Two local classical controls only; observed bursts, reconstruction transfer, DanceCam and other video specialists are untested here.",
            "Finite sample and integer search grid; inference is confined to this simulation and these baselines.",
        ],
    }
    shared = {
        "case": CASE,
        "track": TRACK,
        "input_sha256": _json(out / "input.json", inputs),
        "split_sha256": _json(out / "split.json", split),
        "protocol_sha256": _json(out / "protocol.json", protocol),
    }
    reference = {
        **shared,
        "thresholds": thresholds,
        "match_radius_px": MATCH_RADIUS,
        "fp_per_field_limit": FP_LIMIT,
        "rows": truth,
    }
    products = {}
    versions = {
        "torchsky": identity["version"],
        "registered_stack": f"SciPy {scipy.__version__}",
        "lucky_imaging": f"SciPy {scipy.__version__}",
    }
    source = Path(__file__).resolve()
    code_hash = sha256(source)
    for tool, rows in held_out.items():
        for row in rows.values():
            peaks = row["detections"]
            row["detections"] = peaks[peaks[:, 2] >= thresholds[tool]].tolist()
        path = out / f"{tool}.json"
        products[tool] = _json(
            path,
            {
                **shared,
                "tool": tool,
                "version": versions[tool],
                "source": (
                    identity["import_path"]
                    if tool == "torchsky"
                    else f"benchmarks/{source.name}@{code_hash}; {Path(scipy.__file__).resolve()}"
                ),
                "rows": rows,
            },
        )
    reference_hash = _json(out / "reference.json", reference)
    blank_ids = [key for key, row in truth.items() if not row["sources_xy_px"]]
    _json(
        out / "runs.json",
        {
            "batches": [
                {
                    "case": CASE,
                    "track": TRACK,
                    "reference": "reference.json",
                    "subject": "torchsky.json",
                    "comparators": {tool: f"{tool}.json" for tool in METHODS[1:]},
                }
            ]
        },
    )
    _json(
        out / "execution.json",
        {
            **shared,
            "subject": identity,
            "software": {
                name: metadata.version(name) for name in ("numpy", "scipy", "torch")
            },
            "benchmark_code_sha256": code_hash,
            "reference_sha256": reference_hash,
            "product_sha256": products,
            "algorithm_seconds_excluding_shared_guide_calibration": times,
            "torch_cpu_threads": torch.get_num_threads(),
            "development_blank_audit": {
                tool: _blank_counts(
                    [
                        int(np.count_nonzero(peaks[:, 2] >= thresholds[tool]))
                        for peaks in development[tool]
                    ]
                )
                for tool in METHODS
            },
            "evaluation_blank_audit": {
                tool: _blank_counts(
                    [len(held_out[tool][key]["detections"]) for key in blank_ids]
                )
                for tool in METHODS
            },
            "evaluation_accepted_electrons": {
                tool: {
                    "all_science_fields_raw": sum(
                        row["accepted_raw_electrons"] for row in held_out[tool].values()
                    ),
                    "injected_sources_only": sum(
                        row["accepted_injected_electrons"][tool]
                        for row in truth.values()
                    ),
                    "frames_per_field": next(iter(held_out[tool].values()))[
                        "frames_kept"
                    ],
                }
                for tool in METHODS
            },
        },
    )
    scores = {}
    for peer in METHODS[1:]:
        report = score_files(
            out / "reference.json", out / "torchsky.json", out / f"{peer}.json", peer
        )
        for key in ("reference", "subject", "comparator"):
            report[key]["path"] = Path(report[key]["path"]).name
        scores[peer] = report
    _json(out / "scores.json", scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.out)


if __name__ == "__main__":
    main()
