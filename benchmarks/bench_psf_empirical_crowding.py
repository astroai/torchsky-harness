"""Score frozen empirical PSFs on independent synthetic native crowd scenes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torchsky.catalogs import CrowdedFieldExposure, fit_crowded_field
from torchsky.map.operators.empirical_psf import EmpiricalNeuralPSF
from torchsky.map.operators.epsf import NativePixelStamp

from torchsky_harness.subject import identify_subject, sha256

from .bench_psf_empirical_transfer import DETECTOR_SEEDS, _pixel_truth
from .score_psf_blind_catalog import match_sources

DITHERS = ((-0.30, 0.35), (0.23, -0.18), (0.48, 0.53))
BACKGROUNDS = (41.0, 53.0, 47.0)
NOISE_ELECTRONS = 8.0
PATCH_RADIUS = 6
SEARCH_RADIUS = 3
SEARCH_STEP = 0.5
MATCH_RADIUS = 0.6
FIT_OPTIONS = {
    "min_delta_chi2": 30.0,
    "max_sources": 5,
    "candidate_batch_size": 32,
    "max_trial_seeds": 2,
    "max_refinement_steps": 22,
    "max_topology_steps": 1,
}


@dataclass(frozen=True)
class _Scene:
    name: str
    patch_center_xy: tuple[int, int]
    wavelength_nm: float
    seed: int
    separation_px: float
    flux_electrons: tuple[float, ...]


SCENES = (
    _Scene("tight_pair_blue", (18, 23), 555.0, 3931, 1.25, (5800.0, 3800.0)),
    _Scene("tight_pair_red", (39, 44), 835.0, 3943, 1.50, (6700.0, 2350.0)),
    _Scene("moderate_pair", (46, 18), 685.0, 3947, 2.30, (5200.0, 3500.0)),
    _Scene("moderate_triple", (23, 44), 750.0, 3967, 2.05, (4900.0, 3000.0, 2100.0)),
    _Scene("blank", (31, 31), 650.0, 3989, 0.0, ()),
)


@dataclass(frozen=True)
class _BandResponse:
    model: EmpiricalNeuralPSF
    wavelength_nm: float

    def pixel_fractions(self, detector_xy, source_xy):
        condition = source_xy.new_tensor([(self.wavelength_nm - 700.0) / 200.0])
        return self.model.pixel_fractions(detector_xy, source_xy, condition=condition)


def _simulate(scene):
    """Draw truth and independent exposures at fixed acquisition geometry."""
    rng = np.random.default_rng(scene.seed)
    center = np.asarray(scene.patch_center_xy)
    midpoint = center + rng.uniform(-0.35, 0.35, size=2)
    angle = rng.uniform(0.0, 2 * np.pi)
    direction = np.array([np.cos(angle), np.sin(angle)])
    half_pair = 0.5 * scene.separation_px * direction
    third = 2.15 * np.array([-direction[1], direction[0]])
    flux = np.asarray(scene.flux_electrons)
    positions = midpoint + np.stack((-half_pair, half_pair, third))[: len(flux)]
    axis = np.arange(-PATCH_RADIUS, PATCH_RADIUS + 1)
    pixels = center + np.stack(np.meshgrid(axis, axis), axis=-1)

    stamps = []
    signal = None
    for dither, background in zip(DITHERS, BACKGROUNDS, strict=True):
        fractions = _pixel_truth(
            DETECTOR_SEEDS[-1],
            positions + dither,
            pixels.reshape(-1, 2),
            np.full(len(flux), scene.wavelength_nm),
        )
        signal = (flux @ fractions).reshape(pixels.shape[:-1])
        image = torch.tensor(
            signal + background + rng.normal(0, NOISE_ELECTRONS, signal.shape),
            dtype=torch.float32,
        )
        stamps.append(
            NativePixelStamp(
                image,
                torch.full_like(image, NOISE_ELECTRONS**2),
                image.new_tensor(pixels),
            )
        )
    return stamps, positions, flux, signal


def _search(stamps, scene, model):
    response = _BandResponse(model, scene.wavelength_nm)
    exposures = [
        CrowdedFieldExposure(
            stamp, response, lambda xy, shift=stamp.data.new_tensor(dither): xy + shift
        )
        for stamp, dither in zip(stamps, DITHERS[:-1], strict=True)
    ]
    grid = torch.arange(
        -SEARCH_RADIUS,
        SEARCH_RADIUS + SEARCH_STEP,
        SEARCH_STEP,
        dtype=stamps[0].data.dtype,
    )
    search_xy = torch.cartesian_prod(grid, grid) + grid.new_tensor(
        scene.patch_center_xy
    )
    return fit_crowded_field(exposures, search_xy, **FIT_OPTIONS)


def _recover(stamps, scene, model):
    fit = _search(stamps[:-1], scene, model)
    response = _BandResponse(model, scene.wavelength_nm)
    holdout_xy = fit.positions_xy + fit.positions_xy.new_tensor(DITHERS[-1])
    pixels = stamps[-1].pixel_xy
    with torch.no_grad():
        templates = response.pixel_fractions(pixels[None], holdout_xy[:, None, None])
        heldout_signal = torch.einsum("n,nyx->yx", fit.flux, templates)
    return fit, heldout_signal.numpy()


def _score_catalogue(positions, flux, detected_positions, detected_flux):
    def coordinates(xy):
        return [{"x_px": float(x), "y_px": float(y)} for x, y in xy]

    truth_ids, detection_ids = match_sources(
        coordinates(positions), coordinates(detected_positions), MATCH_RADIUS
    )
    return {
        "matches": [
            {
                "truth_index": int(t),
                "detection_index": int(d),
                "centroid_error_pixels": float(
                    np.linalg.norm(detected_positions[d] - positions[t])
                ),
                "fractional_flux_error": float(detected_flux[d] / flux[t] - 1),
            }
            for t, d in zip(truth_ids, detection_ids, strict=True)
        ],
        "unmatched_detections": len(detected_positions) - len(detection_ids),
        "unmatched_truth": len(positions) - len(truth_ids),
    }


def _aggregate(rows):
    matches = [match for row in rows for match in row["matches"]]
    n_truth = len(matches) + sum(row["unmatched_truth"] for row in rows)
    n_detections = len(matches) + sum(row["unmatched_detections"] for row in rows)

    def rmse(key):
        return (
            float(np.sqrt(np.mean([match[key] ** 2 for match in matches])))
            if matches
            else None
        )

    return {
        "truth_sources": n_truth,
        "detections": n_detections,
        "matched_sources": len(matches),
        "missed_sources": n_truth - len(matches),
        "false_detections": n_detections - len(matches),
        "matched_centroid_radial_rmse_pixels": rmse("centroid_error_pixels"),
        "matched_fractional_flux_rmse": rmse("fractional_flux_error"),
        "heldout_signal_rmse_electrons": float(
            np.sqrt(
                np.mean([row["heldout_signal_rmse_electrons"] ** 2 for row in rows])
            )
        ),
    }


def run_crowded_control(pretrained, adapted, scratch):
    """Fit sources with identical blind searches and score against separate truth."""
    models = {"zero_shot": pretrained, "adapted": adapted, "scratch": scratch}
    for model in models.values():
        model.eval().requires_grad_(False)
    fields = []
    for scene in SCENES:
        stamps, positions, flux, heldout_truth = _simulate(scene)
        fitted = {
            name: _recover(stamps, scene, model) for name, model in models.items()
        }
        scores = {}
        for name, (fit, heldout_signal) in fitted.items():
            detected_positions = fit.positions_xy.numpy()
            detected_flux = fit.flux.numpy()
            scores[name] = {
                "positions_xy_pixels": detected_positions.tolist(),
                "flux_electrons": detected_flux.tolist(),
                "training_chi2_per_pixel": float(
                    fit.chi2 / sum(stamp.data.numel() for stamp in stamps[:-1])
                ),
                "heldout_signal_rmse_electrons": float(
                    np.sqrt(np.mean((heldout_signal - heldout_truth) ** 2))
                ),
                "stop_reason": fit.stop_reason,
                "topology_moves": fit.topology_moves,
                **_score_catalogue(positions, flux, detected_positions, detected_flux),
            }
        fields.append(
            {
                "field": scene.name,
                "patch_center_xy_pixels": scene.patch_center_xy,
                "wavelength_nm": scene.wavelength_nm,
                "scene_seed": scene.seed,
                "injected_pair_separation_pixels": scene.separation_px
                if len(flux)
                else None,
                "true_positions_xy_pixels": positions.tolist(),
                "true_flux_electrons": flux.tolist(),
                "results": scores,
            }
        )
    return {
        "case": "synthetic-empirical-psf-crowding-v2",
        "evidence_scope": "four independent synthetic crowded patches and one blank on one reserved detector; descriptive estimates without statistical uncertainty",
        "subject": identify_subject(),
        "diagnostic_sha256": sha256(Path(__file__)),
        "protocol": {
            "detector_seed": DETECTOR_SEEDS[-1],
            "pixel_noise_std_electrons": NOISE_ELECTRONS,
            "pixel_truth": "SciPy Gaussian CDF integrals with independent homoscedastic Gaussian noise",
            "native_dithers_xy_pixels": DITHERS,
            "backgrounds_electrons": BACKGROUNDS,
            "fitted_exposures": [0, 1],
            "heldout_signal_exposure": 2,
            "heldout_signal_scoring": "compare the predicted stellar signal with the noiseless synthetic signal, using no held-out pixel data in the fit",
            "patch_radius_pixels": PATCH_RADIUS,
            "search_radius_pixels": SEARCH_RADIUS,
            "search_grid_step_pixels": SEARCH_STEP,
            "search": FIT_OPTIONS,
            "matching_radius_pixels": MATCH_RADIUS,
            "matching": "one-to-one maximum cardinality within radius, then minimum sum of centroid distances",
        },
        "results": {
            name: _aggregate([field["results"][name] for field in fields])
            for name in models
        },
        "fields": fields,
    }
