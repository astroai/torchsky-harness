"""Recover β Pic b and injected sources in the public VLT/NACO L′ ADI sequence."""

from __future__ import annotations

import argparse
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.distance import cdist
import torch
import torch.nn.functional as F
import torchfits

from benchmarks.bench_psf_direct_imaging import (
    METHODS,
    RANK,
    _center,
    detector_positions,
    peaks,
    search,
    torch_klip,
    write_json,
)
from torchsky.map.operators.calibration import registered_image_stamps
from torchsky_harness.subject import identify_subject, sha256

ASSETS = (
    "naco_betapic_cube_cen.fits",
    "naco_betapic_derot_angles.fits",
    "naco_betapic_psf.fits",
)
SOURCE_URL = "https://github.com/vortex-exoplanet/VIP_extras/tree/master/datasets"
REFERENCE_URL = "https://vip.readthedocs.io/en/latest/tutorials/03A_psfsub_ADI.html"
PAPER_URL = "https://doi.org/10.1051/0004-6361/201322748"
# The VIP tutorial publishes this position with (0, 0) at the first FITS pixel.
KNOWN_XY = np.array([58.5, 35.5])
# Predeclared diagnostics away from the real companion. Fluxes are in input-cube
# units integrated over the normalized empirical off-mask calibration PSF.
INJECTIONS = (([-14.3, -10.7], 1000.0), ([13.9, 14.1], 1000.0))


def trajectory_models(psf, sampling_xy, positions, *, cubic=False):
    coords = sampling_xy - positions[..., None, :]
    center = psf.shape[0] // 2
    if cubic:
        return map_coordinates(
            psf,
            np.moveaxis(coords + center, -1, 0)[::-1],
            order=3,
            mode="grid-constant",
        )
    grids = torch.from_numpy(coords / center)
    samples = F.grid_sample(
        torch.from_numpy(psf)[None, None].expand(len(grids), -1, -1, -1),
        grids,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    return samples[:, 0].numpy()


def references(rotation):
    angle = rotation[:, None] - rotation[None, :]
    movement = 2 * 10.0 * np.abs(np.sin(angle / 2))
    refs = tuple((order := np.argsort(row))[row[order] >= 3.5][:12] for row in movement)
    if min(map(len, refs)) <= RANK:
        raise ValueError(
            "insufficient angularly separated references for NACO reduction"
        )
    return refs


def input_data(root):
    cube, angles, psf = [
        torchfits.read(root / name).to(torch.float64) for name in ASSETS
    ]
    if cube.shape != (61, 101, 101) or angles.shape != (61,) or psf.shape != (39, 39):
        raise ValueError("unexpected shape for the frozen VIP NACO test arrays")
    if not all(bool(image.isfinite().all()) for image in (cube, angles, psf)):
        raise ValueError("nonfinite NACO data")
    y, x = torch.meshgrid(
        torch.arange(39, dtype=psf.dtype),
        torch.arange(39, dtype=psf.dtype),
        indexing="ij",
    )
    radius = torch.hypot(x - 19, y - 19)
    psf = psf - psf[radius >= 16].median()
    weights = psf.clamp_min(0) * (radius <= 5)
    centroid = torch.stack(((weights * x).sum(), (weights * y).sum())) / weights.sum()
    stamp = registered_image_stamps(psf, centroid[None], radius_px=13)[0]
    # Taper only the edge of the stamp so translating the finite support does
    # not introduce an abrupt discontinuity at the stamp boundary.
    axis = torch.arange(-13, 14, dtype=psf.dtype)
    taper = torch.cos(torch.pi / 2 * ((axis.abs() - 10) / 3).clamp(0, 1)).square()
    stamp = stamp * taper[:, None] * taper[None, :]
    return (
        cube.numpy(),
        # VIP derotation angles have the opposite sign to the mapping from
        # registered sky offsets into this detector's numeric row coordinates.
        -np.deg2rad(angles.numpy()),
        (stamp / stamp.sum()).numpy(),
        centroid.tolist(),
    )


def run(root, output):
    from pyklip import fm

    subject = identify_subject()
    if (
        not subject["install_record"]
        or subject["install_record"]["import_path"] != subject["import_path"]
    ):
        raise RuntimeError(
            "install the torchsky subject with the harness install-subject task"
        )
    cube, rotation, psf, calibrator_centroid = input_data(root)
    refs = references(rotation)
    grid = np.arange(-50, 51)
    x, y = np.meshgrid(grid, grid, indexing="xy")
    radii = np.hypot(x, y)
    region = (radii >= 8) & (radii <= 31)
    sampling = np.column_stack((x[region], y[region]))
    search_area = (radii >= 10) & (radii <= 25) & (x % 2 == 0) & (y % 2 == 0)
    xy = np.column_stack((x[search_area], y[search_area]))
    neighbors = cdist(xy, xy) <= 4.8
    radial_bins = (np.hypot(*xy.T) // 5).astype(int)
    bin_members = [radial_bins == value for value in np.unique(radial_bins)]
    # Independently rendered cubic trajectories are injected on observed frames.
    cube = cube[:, region]
    injections = [
        flux
        * trajectory_models(
            psf, sampling, detector_positions(np.asarray([pos]), rotation), cubic=True
        )[0]
        for pos, flux in INJECTIONS
    ]
    fields = [cube, *(cube + injected for injected in injections)]
    results = [{name: ([], []) for name in METHODS} for _ in fields]
    for start in range(0, len(xy), 24):
        positions = detector_positions(xy[start : start + 24], rotation)
        models = trajectory_models(psf, sampling, positions)
        for field, result in zip(fields, results, strict=True):
            score = search(field, models, refs)
            for name in METHODS:
                result[name][0].extend(score[name][0].tolist())
                result[name][1].extend(score[name][1].tolist())

    measurements = {}
    for name in METHODS:
        fixed_scores = np.asarray(results[0][name][0])
        null_center = np.empty_like(fixed_scores)
        null_scale = np.empty_like(fixed_scores)
        for member in bin_members:
            center = np.median(fixed_scores[member])
            null_center[member] = center
            null_scale[member] = 1.4826 * np.median(
                np.abs(fixed_scores[member] - center)
            )
        if np.any(null_scale <= 0):
            raise ValueError("degenerate annular score scale")
        fields_report = []
        for i, result in enumerate(results):
            target = KNOWN_XY - 50 if i == 0 else np.asarray(INJECTIONS[i - 1][0])
            score, flux = map(np.asarray, result[name])
            rank_score = (score - null_center) / null_scale
            ranked = peaks(neighbors, rank_score, -1e10)
            match_radius = 3.0
            candidate = next(
                (j for j in ranked if np.linalg.norm(xy[j] - target) <= match_radius),
                None,
            )
            entry = {
                "target_xy_px": (target + 50).tolist(),
                "top_five_xy_px": (xy[ranked[:5]] + 50).tolist(),
                "rank": None if candidate is None else ranked.index(candidate) + 1,
                "estimate_xy_px": None
                if candidate is None
                else (xy[candidate] + 50).tolist(),
                "centroid_error_px": None
                if candidate is None
                else float(np.linalg.norm(xy[candidate] - target)),
                "annular_score_mad_units": None
                if candidate is None
                else float(rank_score[candidate]),
                "detector_flux": None if candidate is None else float(flux[candidate]),
            }
            if i:
                expected_flux = INJECTIONS[i - 1][1]
                corrected = (
                    None
                    if candidate is None
                    else float(flux[candidate] - results[0][name][1][candidate])
                )
                entry.update(
                    injected_detector_flux=expected_flux,
                    detector_flux_after_baseline_subtraction=corrected,
                    fractional_flux_error=None
                    if corrected is None
                    else corrected / expected_flux - 1,
                )
            fields_report.append(entry)
        measurements[name] = fields_report
    algorithms = []
    for (position, intensity), field, injected in zip(
        INJECTIONS, fields[1:], injections, strict=True
    ):
        nominal = trajectory_models(
            psf, sampling, detector_positions(np.asarray([position]), rotation)
        )
        before = _center(injected)
        initial, *_ = torch_klip(cube, nominal, refs)
        final, *_ = torch_klip(field, nominal, refs)
        algorithms.append(
            {
                "position_xy_px": (np.asarray(position) + 50).tolist(),
                "detector_flux": intensity,
                "algorithm_throughput": float(
                    np.vdot(before, final - initial) / np.vdot(before, before)
                ),
            }
        )
    card = {
        "scope": "Single real ADI sequence; rankings and controlled cubic injections on one shared background",
        "subject": subject,
        "source_url": SOURCE_URL,
        "reference_astrometry_url": REFERENCE_URL,
        "paper": PAPER_URL,
        "inputs": {name: sha256(root / name) for name in ASSETS},
        "generator_sha256": sha256(Path(__file__)),
        "pyklip_version": version("pyklip"),
        "pyklip_fm_sha256": sha256(Path(fm.__file__)),
        "cube_shape": [61, 101, 101],
        "field_rotation_deg": float(np.ptp(np.rad2deg(rotation))),
        "calibrator_centroid_xy_px": calibrator_centroid,
        "candidate_count": len(xy),
        "annular_analysis_region_px": [8, 31],
        "annular_search_region_px": [10, 25],
        "search_grid_step_px": 2,
        "ranking": "Largest residual/template correlation in native time and detector coordinates after scaling by the baseline cube annular median and MAD; peaks separated by 4.8 px",
        "reference_frames": [indices.tolist() for indices in refs],
        "photometry_scope": "Integrated detector units for the common empirical PSF stamp. No AGPM throughput or exposure normalization for an absolute contrast, no spectrum, and no independent blank field to estimate false-alarm probability.",
        "algorithm_throughput": algorithms,
        "measurements": measurements,
    }
    write_json(output, card)
    return card


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.inputs, args.output)


if __name__ == "__main__":
    main()
