"""Blind, monochromatic Lyot-coronagraph ADI with a matched pyKLIP-FM peer."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import binomtest
import torch

from benchmarks.score_psf_science import score_files
from torchsky_harness.subject import identify_subject, sha256

CASE = "direct_imaging"
TRACK = "blind_companion_search"
METHODS = ("torchsky", "pyklip", "fixed_basis")
SIZE = 39
PUPIL_PITCH_M = 0.12
WAVELENGTH_M = 1.60e-6
RANK = 2
INNER, OUTER = 5.5, 13.5
REFERENCE_MOVEMENT_PX = 3.0
MATCH_RADIUS_PX = 1.5
DETECTION_BUDGET = 0.1
CONTRASTS = (3e-4, 1e-3, 3e-3)


@dataclass(frozen=True)
class Optics:
    coords: np.ndarray
    pupil: np.ndarray
    focal_mask: np.ndarray
    stop: np.ndarray
    dft: np.ndarray


def optics():
    index = np.arange(SIZE) - SIZE // 2
    y, x = np.meshgrid(index, index, indexing="ij")
    radius = np.hypot(x, y)
    return Optics(
        index * PUPIL_PITCH_M,
        ((radius <= 8.6) & (radius >= 1.8) & ((x != 0) | (y < 0))).astype(float),
        (radius > 3.15).astype(float),
        ((radius <= 7.8) & (radius >= 2.15) & ((x != 0) | (y < 0))).astype(float),
        np.exp(-2j * np.pi * np.outer(index, index) / SIZE) / np.sqrt(SIZE),
    )


def independent_psf(optical, phase, detector_xy):
    """Direct matrix DFT with explicit phase tilt in focal pixel units."""
    coords = optical.coords / PUPIL_PITCH_M
    x, y = np.moveaxis(np.asarray(detector_xy), -1, 0)
    tilt = (2 * np.pi / SIZE) * (
        x[..., None, None] * coords + y[..., None, None] * coords[:, None]
    )
    pupil = optical.pupil * np.exp(1j * (phase + tilt))
    dft = optical.dft
    focal = (dft @ pupil @ dft.T) * optical.focal_mask
    stop = (dft.conj().T @ focal @ dft.conj()) * optical.stop
    return np.abs(dft @ stop @ dft.T) ** 2 / np.square(optical.pupil).sum()


def detector_positions(xy, rotation):
    """Image coordinates have x rightward and y increasing down the array."""
    c, s = np.cos(rotation), np.sin(rotation)
    matrices = np.stack((np.stack((c, -s), -1), np.stack((s, c), -1)), -2)
    return np.einsum("tij,...j->...ti", matrices, xy)


def nominal_psf(optical, xy, rotation, *, device="cpu"):
    """Public TorchSky propagation on the known instrument, with zero residual OPD."""
    from torchsky.map.operators.waveoptics import fraunhofer_image

    directions = (
        detector_positions(xy, rotation) * WAVELENGTH_M / (SIZE * PUPIL_PITCH_M)
    )
    pupil = torch.as_tensor(optical.pupil, device=device)
    return (
        (
            fraunhofer_image(
                pupil,
                torch.zeros_like(pupil),
                pupil.new_tensor(WAVELENGTH_M),
                pupil_pitch_m=PUPIL_PITCH_M,
                source_direction_xy=pupil.new_tensor(directions),
                focal_plane_mask=pupil.new_tensor(optical.focal_mask),
                lyot_stop=pupil.new_tensor(optical.stop),
            ).intensity
            / pupil.square().sum()
        )
        .cpu()
        .numpy()
    )


def rotating_field(optical, rotation, seed, xy=None):
    """Generate a correlated speckle field and a noiseless unit-contrast injection.

    The constant stellar photon scale is normalized to its pre-coronagraph
    flux. The planet and star are mutually incoherent. Detector noise on the
    stellar background is Poisson plus 3 e- Gaussian read noise. Injections
    share the realized blank data and do not add a new planet shot noise draw.
    """
    rng = np.random.default_rng(seed)
    x, y = np.meshgrid(optical.coords / 1.032, optical.coords / 1.032, indexing="xy")
    spatial_frequency = rng.uniform(1, 6, size=(8, 2))
    modes = np.sin(
        np.pi
        * (
            spatial_frequency[:, 0, None, None] * x
            + spatial_frequency[:, 1, None, None] * y
        )
        + rng.uniform(0, 2 * np.pi, size=(8, 1, 1))
    )
    static = rng.normal(scale=0.10, size=8)
    innovation = rng.normal(scale=0.026, size=(len(rotation), 8))
    for i in range(1, len(rotation)):
        innovation[i] += 0.65 * innovation[i - 1]
    phase = (static + innovation) @ modes.reshape(8, -1)
    phase = phase.reshape(len(rotation), SIZE, SIZE)
    star = independent_psf(optical, phase, (0.0, 0.0))
    stellar_electrons = 2e7
    blank = (
        rng.poisson(star * stellar_electrons) + rng.normal(scale=3, size=star.shape)
    ) / stellar_electrons
    planet = (
        None
        if xy is None
        else independent_psf(optical, phase, detector_positions(xy, rotation))
    )
    return blank, planet, star.sum(axis=(-1, -2))


def reference_indices(rotation):
    difference = rotation[:, None] - rotation
    movement = 2 * INNER * np.abs(np.sin(difference / 2))
    refs = tuple(np.flatnonzero(row >= REFERENCE_MOVEMENT_PX) for row in movement)
    if min(map(len, refs)) <= RANK:
        raise ValueError(
            "field rotation cannot support the requested reference movement and KL rank"
        )
    return refs


def _center(value):
    return value - value.mean(-1, keepdims=True)


def torch_klip(data, models, refs):
    """KL reduction and projector derivative for every blind model trajectory."""
    data = _center(torch.from_numpy(data))
    models = _center(torch.from_numpy(models))
    residues, projected, forward = [], [], []
    for frame, indices in enumerate(refs):
        science, library = data[frame], data[indices]
        eigenvalue, eigenvector = torch.linalg.eigh(library @ library.T)
        kept = eigenvector[:, -RANK:]
        root = eigenvalue[-RANK:].sqrt()
        basis = (kept.T @ library) / root[:, None]
        sci_dot = science @ basis.T
        residues.append(science - sci_dot @ basis)

        science_model, reference_model = models[:, frame], models[:, indices]
        fixed = science_model - (science_model @ basis.T) @ basis
        projected.append(fixed)
        covariance_half = reference_model @ library.T
        delta_covariance = covariance_half + covariance_half.mT
        rotated = eigenvector.T @ delta_covariance @ kept
        gaps = eigenvalue[-RANK:] - eigenvalue[:, None]
        diagonal = torch.arange(len(indices))[:, None] == torch.arange(
            len(indices) - RANK, len(indices)
        )
        delta_eigenspace = (rotated / gaps.masked_fill(diagonal, 1)).masked_fill(
            diagonal, 0
        )
        delta_eigenvalue = rotated[:, -RANK:].diagonal(dim1=-1, dim2=-2)
        delta_basis = (
            (eigenvector @ delta_eigenspace).mT @ library + kept.T @ reference_model
        ) / root[:, None] - basis * (delta_eigenvalue / (2 * root.square()))[..., None]
        fm = fixed - ((delta_basis @ science) @ basis) - (sci_dot @ delta_basis)
        forward.append(fm)
    return (
        torch.stack(residues).numpy(),
        torch.stack(forward, 1).numpy(),
        torch.stack(projected, 1).numpy(),
    )


def pyklip_fm(data, models, refs):
    """Apply the installed pyKLIP reduction and analytic KL basis perturbation."""
    from pyklip import fm

    models = _center(models)
    residues, response = [], np.empty_like(models)
    for frame, indices in enumerate(refs):
        science, library = data[frame], data[indices]
        # Keep the full reference eigensystem when perturbing the selected modes.
        _, basis, eigenvalues, eigenvectors = fm.klip_math(
            science, library, np.array([len(indices)])
        )
        cutoff = np.array([RANK])
        residue, *_ = fm.klip_math(science, library, cutoff)
        residues.append(residue[:, 0])
        for candidate, model in enumerate(models):
            perturbation = fm.perturb_specIncluded(
                eigenvalues, eigenvectors, basis, library, model[indices]
            )
            # The single-cutoff pyKLIP path expects pre-truncated mode arrays.
            forward, *_ = fm.calculate_fm(
                perturbation[:RANK], basis[:RANK], cutoff, science, model[frame]
            )
            response[candidate, frame] = forward[0]
    return np.stack(residues), response


def match(residual, template):
    norm = np.sqrt(np.einsum("ctp,ctp->c", template, template))
    if not np.isfinite(norm).all() or np.any(norm <= 0):
        raise ValueError("search has nonfinite or zero template norms")
    score = np.einsum("tp,ctp->c", residual, template) / norm
    return score, score / norm


def search(data, models, refs):
    torch_residual, torch_fm, fixed_basis = torch_klip(data, models, refs)
    pyklip_residual, peer_fm = pyklip_fm(data, models, refs)
    return {
        "torchsky": match(torch_residual, torch_fm),
        "pyklip": match(pyklip_residual, peer_fm),
        "fixed_basis": match(torch_residual, fixed_basis),
    }


def threshold(blank_field_maxima):
    """Conservative split-conformal threshold, for independent exchangeable fields."""
    maxima = np.sort(blank_field_maxima)
    index = int(np.ceil((len(maxima) + 1) * (1 - DETECTION_BUDGET))) - 1
    if index >= len(maxima):
        raise ValueError(
            "need at least nine blank sequences to calibrate the search threshold"
        )
    return float(np.nextafter(maxima[index], np.inf))


def peaks(neighbors, score, cutoff):
    """Export all local maxima passing the frozen cutoff, strongest first."""
    order = np.lexsort((np.arange(len(score)), -score))
    suppressed = np.zeros(len(order), dtype=bool)
    result = []
    for index in order[score[order] >= cutoff]:
        if not suppressed[index]:
            result.append(int(index))
            suppressed[neighbors[index]] = True
    return result


def write_json(path, payload):
    path.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n")


def run(
    output, *, seed=203508, evaluation=30, calibration=19, normalization=8, device="cpu"
):
    if evaluation < 3 or calibration < 9 or normalization < 2:
        raise ValueError(
            "need at least three evaluations, nine threshold fields and two scale fields"
        )
    from pyklip import fm

    identity = identify_subject()
    if (
        not identity["install_record"]
        or identity["install_record"]["import_path"] != identity["import_path"]
    ):
        raise RuntimeError(
            "install the torchsky subject with the harness install-subject task"
        )
    output.mkdir(exist_ok=False, parents=True)
    optical = optics()
    rotation = np.deg2rad(np.linspace(-60, 60, 9))
    refs = reference_indices(rotation)
    index = np.arange(SIZE) - SIZE // 2
    y, x = np.meshgrid(index, index, indexing="ij")
    radius = np.hypot(x, y)
    mask = (radius >= 4) & (radius <= 16)
    search_mask = (radius >= INNER) & (radius <= OUTER)
    xy = np.column_stack((x[search_mask], y[search_mask]))
    neighbors = cdist(xy, xy) <= 2.0
    models = nominal_psf(optical, xy, rotation, device=device)[..., mask]

    roots = np.random.SeedSequence(seed).spawn(4)
    norm_seeds, cal_seeds, evaluation_seeds, position_seeds = (
        [int(child.generate_state(1)[0]) for child in root.spawn(count)]
        for root, count in zip(
            roots, (normalization, calibration, evaluation, evaluation), strict=True
        )
    )
    if (
        len(set(norm_seeds + cal_seeds + evaluation_seeds + position_seeds))
        != normalization + calibration + 2 * evaluation
    ):
        raise ValueError("duplicate RNG seeds across fields")
    input_hash = hashlib.sha256()

    def observe(cube):
        input_hash.update(np.ascontiguousarray(cube, dtype="<f8").tobytes())
        return search(cube[:, mask], models, refs)

    def blanks(seeds):
        return [observe(rotating_field(optical, rotation, draw)[0]) for draw in seeds]

    scale_samples = blanks(norm_seeds)
    # A per-candidate null offset and noise scale, shared across threshold and evaluation.
    moments = {}
    for name in METHODS:
        sample = np.stack([row[name][0] for row in scale_samples])
        moments[name] = sample.mean(0), sample.std(0, ddof=1)
    if any(np.any(scale <= 0) for _, scale in moments.values()):
        raise ValueError("blank field noise estimates are degenerate")

    def normalize(row, name):
        center, scale = moments[name]
        return (row[name][0] - center) / scale

    threshold_samples = blanks(cal_seeds)
    thresholds = {
        name: threshold([normalize(row, name).max() for row in threshold_samples])
        for name in METHODS
    }
    truth = {}
    exports = {name: {} for name in METHODS}
    measurements = []
    for i, (noise_seed, injection_seed) in enumerate(
        zip(evaluation_seeds, position_seeds, strict=True)
    ):
        random = np.random.default_rng(injection_seed)
        # Alternate two radial bands within each of the three fixed contrast strata.
        band, contrast_index = i % 2, (i // 2) % len(CONTRASTS)
        r = random.uniform(*((6.0, 8.5), (9.0, 13.0))[band])
        angle = random.uniform(-np.pi, np.pi)
        position = r * np.array([np.cos(angle), np.sin(angle)])
        contrast = CONTRASTS[contrast_index]
        blank, planet, stellar_leakage = rotating_field(
            optical, rotation, noise_seed, position
        )
        injected = blank + contrast * planet
        block = f"sequence-{i:03d}"
        for suffix, cube in (("blank", blank), ("injected", injected)):
            field = f"{block}-{suffix}"
            candidates = observe(cube)
            truth[field] = {
                "block": block,
                "stratum": "blank"
                if suffix == "blank"
                else f"{contrast:.0e}_{'inner' if band == 0 else 'outer'}",
                "sources_xy_px": [] if suffix == "blank" else [position.tolist()],
            }
            for name in METHODS:
                score = normalize(candidates, name)
                detections = peaks(neighbors, score, thresholds[name])
                exports[name][field] = {
                    "detections": [
                        [*xy[j].tolist(), float(score[j])] for j in detections
                    ],
                    "contrasts": [float(candidates[name][1][j]) for j in detections],
                }
        nominal = nominal_psf(optical, position[None], rotation, device=device)
        before = _center(planet[:, mask])
        residual_blank, *_ = torch_klip(blank[:, mask], nominal[..., mask], refs)
        residual_injected, forward, _ = torch_klip(
            injected[:, mask], nominal[..., mask], refs
        )
        response = (residual_injected - residual_blank) / contrast
        measurements.append(
            {
                "id": f"{block}-injected",
                "position_xy_px": position.tolist(),
                "separation_px": float(r),
                "incident_flux_ratio": contrast,
                "optical_throughput": float(planet.sum(axis=(-1, -2)).mean()),
                "modeled_optical_throughput": float(nominal.sum(axis=(-1, -2)).mean()),
                "onsky_stellar_leakage": float(stellar_leakage.mean()),
                "algorithm_throughput": float(
                    np.vdot(before, response) / np.vdot(before, before)
                ),
                "first_order_response_relative_error": float(
                    np.linalg.norm(response - forward[0]) / np.linalg.norm(response)
                ),
            }
        )

    protocol = {
        "analysis_region_radius_px": [4, 16],
        "search_region_radius_px": [INNER, OUTER],
        "search_grid_points": len(xy),
        "pupil_pitch_m": PUPIL_PITCH_M,
        "image_size_px": SIZE,
        "wavelength_m": WAVELENGTH_M,
        "rotation_deg": np.rad2deg(rotation).tolist(),
        "reference_frame_indices": [row.tolist() for row in refs],
        "reference_movement_px_at_inner_edge": REFERENCE_MOVEMENT_PX,
        "kl_rank": RANK,
        "nms_radius_px": 2.0,
        "blank_field_false_alarm_budget": DETECTION_BUDGET,
        "normalization": "candidate-wise: subtract the mean and divide by the standard deviation of first-split blank scores",
        "threshold": "second-split order statistic of maximum signed score across the whole search region",
        "common_detector": "signed unit-norm forward-template correlation in native detector-time coordinates",
        "shared_forward_optics": "nominal TorchSky FFT Lyot pupil model with zero OPD",
        "independent_truth": "explicit matrix DFT Lyot model with unseen time-correlated aberrations",
        "fixed_basis": "stellar basis frozen during candidate propagation; corrects oversubtraction only",
        "contrast": "companion to stellar flux ratio before focal mask and Lyot stop at the single wavelength",
        "algorithm_throughput": "projection of paired post-KLIP difference onto the centered pre-KLIP planet signal, divided by its energy and the injected contrast",
        "precision": "float64",
        "propagation_device": device,
        "reduction_device": "cpu",
    }
    paths = {
        name: output / f"{name}.json"
        for name in (*METHODS, "input", "split", "protocol", "reference")
    }
    write_json(
        paths["input"],
        {
            "generator_sha256": sha256(Path(__file__)),
            "detector_cube_stream_sha256": input_hash.hexdigest(),
            "seed": seed,
        },
    )
    write_json(
        paths["split"],
        {
            "normalization": norm_seeds,
            "threshold": cal_seeds,
            "evaluation": evaluation_seeds,
            "injection": position_seeds,
        },
    )
    write_json(paths["protocol"], protocol)
    header = {
        "case": CASE,
        "track": TRACK,
        **{
            f"{name}_sha256": sha256(paths[name])
            for name in ("input", "split", "protocol")
        },
    }
    write_json(
        paths["reference"],
        {
            **header,
            "rows": truth,
            "thresholds": thresholds,
            "match_radius_px": MATCH_RADIUS_PX,
            "fp_per_field_limit": DETECTION_BUDGET,
        },
    )
    peer_version = importlib.metadata.version("pyklip")
    sources = {
        "torchsky": (identity["version"], identity["import_path"]),
        "pyklip": (peer_version, fm.__file__),
        "fixed_basis": (identity["version"], str(Path(__file__).resolve())),
    }
    for name in METHODS:
        version, source = sources[name]
        write_json(
            paths[name],
            {
                **header,
                "tool": name,
                "version": version,
                "source": source,
                "rows": exports[name],
            },
        )
    report = score_files(
        paths["reference"], paths["torchsky"], paths["pyklip"], "pyklip"
    )
    write_json(output / "scorecard.json", report)
    write_json(
        output / "runs.json",
        {
            "batches": [
                {
                    "case": CASE,
                    "track": TRACK,
                    "reference": "reference.json",
                    "subject": "torchsky.json",
                    "comparators": {"pyklip": "pyklip.json"},
                }
            ]
        },
    )
    write_json(
        output / "execution.json",
        {
            "subject": identity,
            "peer_version": peer_version,
            "peer_fm_source_sha256": sha256(Path(fm.__file__)),
            "bands": ["1.60 um monochromatic"],
            "spectrum_unavailable_reason": "only one wavelength with no spectral resolution",
            "characterization": measurements,
            "methods": {
                name: characterize(truth, exports[name], measurements)
                for name in METHODS
            },
        },
    )
    return report


def characterize(truth, products, measurements):
    """Score confirmed candidates only; missed injections remain in the denominator."""
    fields = {row["id"]: row for row in measurements}
    recovered = []
    errors = []
    contrast_biases = []
    blank_false_alarms, blanks = 0, 0
    for field_id, entry in truth.items():
        prediction = products[field_id]
        if not entry["sources_xy_px"]:
            blanks += 1
            blank_false_alarms += int(bool(prediction["detections"]))
            continue
        row = fields[field_id]
        for detection, contrast in zip(
            prediction["detections"], prediction["contrasts"], strict=True
        ):
            error = np.asarray(detection[:2]) - row["position_xy_px"]
            if np.linalg.norm(error) <= MATCH_RADIUS_PX:
                delta = contrast / row["incident_flux_ratio"] - 1
                errors.append(error)
                contrast_biases.append(delta)
                recovered.append(
                    {
                        "id": field_id,
                        "centroid_error_xy_px": error.tolist(),
                        "incident_contrast": contrast,
                        "incident_contrast_fractional_error": delta,
                    }
                )
                break
    interval = binomtest(blank_false_alarms, blanks).proportion_ci()
    return {
        "injected": len(fields),
        "recovered": len(recovered),
        "blank_sequences": blanks,
        "blank_sequences_with_false_alarm": blank_false_alarms,
        "false_alarm_fraction_95_exact": [interval.low, interval.high],
        "median_detected_contrast_fractional_error": float(np.median(contrast_biases))
        if recovered
        else None,
        "detected_centroid_rmse_px": float(
            np.sqrt(np.mean(np.sum(np.square(errors), axis=1)))
        )
        if recovered
        else None,
        "recovered_rows": recovered,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=203508)
    parser.add_argument("--evaluation", type=int, default=30)
    parser.add_argument("--calibration", type=int, default=19)
    parser.add_argument("--normalization", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    result = run(
        args.output,
        seed=args.seed,
        evaluation=args.evaluation,
        calibration=args.calibration,
        normalization=args.normalization,
        device=args.device,
    )
    print(json.dumps(result["overall"], indent=2))


if __name__ == "__main__":
    main()
