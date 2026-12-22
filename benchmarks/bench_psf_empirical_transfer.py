"""Measure empirical PSF transfer to a detector absent from pretraining.

Four synthetic detectors have separate parameter, sky, and noise seeds. Their
pixel integrals are generated independently with SciPy Gaussian CDFs. A fifth
detector supplies 12 calibration stars and a disjoint blind evaluation field.
Transfer and scratch use the same target stars and Adam update budget.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy.special import ndtr

CASE = "synthetic-empirical-psf-detector-transfer-v1"
FIELD_SIZE = 64
STAMP_RADIUS = 4
SOURCE_LIMIT = 48
CALIBRATION_LIMIT = 12
RESERVED_LIMIT = 72
PRETRAIN_STEPS = 180
TARGET_STEPS = 70
FIT_STEPS = 65
TRAIN_RATE = 0.025
FIT_RATE = 0.022
MODEL_SEED = 3023
MODEL_CONFIG = {"knot_shape": (17, 17), "oversampling": 3, "hidden_features": 24}
DETECTOR_SEEDS = (1709, 1733, 1777, 1789, 1801)
SOURCE_SKY_SEEDS = (2309, 2341, 2351, 2377)
SOURCE_NOISE_SEEDS = (2401, 2411, 2437, 2447)
TARGET_CAL_SEEDS = (2711, 2719)
TARGET_RESERVED_SEEDS = (2819, 2833)


@dataclass(frozen=True)
class _Stamps:
    pixels: np.ndarray
    center: np.ndarray
    phase: np.ndarray
    hint: np.ndarray
    wave_nm: np.ndarray
    truth: np.ndarray
    image: np.ndarray
    flux: np.ndarray
    sky: np.ndarray


def _stamps(detector_seed, sky_seed, noise_seed, count, *, role):
    sky_rng = np.random.default_rng(sky_seed)
    noise_rng = np.random.default_rng(noise_seed)
    axis = np.arange(8, FIELD_SIZE - 8)
    anchors = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    diagonal = anchors.sum(axis=-1)
    if role == "calibration":
        anchors = anchors[diagonal % 2 == 0]
        phase_range = (0.04, 0.45)
    elif role == "reserved":
        anchors = anchors[diagonal % 2 == 1]
        phase_range = (0.55, 0.96)
    elif role == "source":
        phase_range = (0.0, 1.0)
    else:
        raise ValueError(f"invalid dataset role {role!r}")
    anchor = anchors[sky_rng.choice(len(anchors), count, replace=False)]
    phase = sky_rng.uniform(*phase_range, size=(count, 2))
    center = anchor + phase
    hint = center + sky_rng.uniform(-0.2, 0.2, size=center.shape)
    wave_nm = sky_rng.uniform(500, 900, size=count)
    axis = np.arange(-STAMP_RADIUS, STAMP_RADIUS + 1)
    lattice = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    pixels = anchor[:, None, :] + lattice
    truth = _pixel_truth(detector_seed, center, pixels, wave_nm)
    flux = noise_rng.uniform(15000, 42000, count)
    sky = noise_rng.uniform(20, 70, count)
    mean = flux[:, None] * truth + sky[:, None]
    image = noise_rng.poisson(mean) + noise_rng.normal(0, 3.0, mean.shape)
    return _Stamps(pixels, center, phase, hint, wave_nm, truth, image, flux, sky)


def _pixel_truth(detector_seed, center, pixels, wave_nm):
    detector = np.random.default_rng(detector_seed).uniform(-1, 1, size=5)
    wave = (wave_nm - 700) / 200
    field_x, field_y = (2 * center / FIELD_SIZE - 1).T
    widths = np.column_stack(
        (
            0.70 + 0.11 * wave + 0.13 * field_x + 0.075 * detector[0],
            0.78 - 0.10 * wave - 0.13 * field_y + 0.075 * detector[1],
        )
    )
    wing_fraction = 0.10 + 0.025 * wave + 0.025 * detector[2]
    displacement = np.column_stack(
        (
            0.80 + 0.15 * wave + 0.10 * detector[3],
            -0.50 + 0.12 * field_y + 0.10 * detector[4],
        )
    )
    offset = pixels - center[:, None, :]

    def integrate(mean, sigma):
        delta = offset - mean[:, None, :]
        width = sigma[:, None, :]
        return (ndtr((delta + 0.5) / width) - ndtr((delta - 0.5) / width)).prod(-1)

    # Offsets of both components preserve the continuous photocentre.
    w = wing_fraction[:, None]
    core = integrate(-w * displacement, widths)
    wing = integrate((1 - w) * displacement, 1.55 * widths)
    return (1 - w) * core + w * wing


def _profile(template, image):
    # Identical positive flux and constant sky fits for all models and roles.
    mean = template.mean(dim=-1, keepdim=True)
    sky_data = image.mean(dim=-1, keepdim=True)
    centered = template - mean
    flux = (
        (centered * (image - sky_data)).sum(dim=-1, keepdim=True)
        / centered.square().sum(dim=-1, keepdim=True)
    ).clamp_min(0)
    sky = sky_data - flux * mean
    return flux, sky, flux * template + sky


def _measure(model, stamps, arrays):
    import torch

    pixel, center, condition, image = arrays
    with torch.no_grad():
        # Oracle-centre diagnostic is evaluated after training is frozen.
        fractions = model(pixel, center[:, None], condition=condition).numpy()
    hint = torch.from_numpy(stamps.hint.astype(np.float32))
    blind_center = hint.clone().requires_grad_()
    optimizer = torch.optim.Adam([blind_center], lr=FIT_RATE)
    for _ in range(FIT_STEPS):
        optimizer.zero_grad()
        prediction = model(pixel, blind_center[:, None], condition=condition)
        _, _, profiled = _profile(prediction, image)
        (blind_center.grad,) = torch.autograd.grad(
            ((profiled - image) / 30000).square().mean(), blind_center
        )
        optimizer.step()
    with torch.no_grad():
        prediction = model(pixel, blind_center[:, None], condition=condition)
        flux, sky, _ = _profile(prediction, image)

    def rms(values):
        return float(np.sqrt(np.mean(np.square(values))))

    def trace(values):
        mass = values.sum(axis=-1, keepdims=True)
        offset = stamps.pixels - stamps.center[:, None, :]
        centroid = (values[..., None] * offset).sum(axis=1) / mass
        radius_squared = np.sum((offset - centroid[:, None, :]) ** 2, axis=-1)
        return (values * radius_squared).sum(axis=1) / mass[:, 0]

    return {
        "pixel_fraction_rmse_at_true_center": rms(fractions - stamps.truth),
        "fractional_trace_rmse_at_true_center": rms(
            trace(fractions) / trace(stamps.truth) - 1
        ),
        "blind_centroid_radial_rms_pixels": rms(
            np.linalg.norm(blind_center.detach().numpy() - stamps.center, axis=-1)
        ),
        "blind_flux_fractional_rmse": rms(flux[:, 0].numpy() / stamps.flux - 1),
        "blind_background_rmse_electrons": rms(sky[:, 0].numpy() - stamps.sky),
    }


def _crowded_control(pretrained, adapted):
    import torch
    from scipy.optimize import linear_sum_assignment
    from torchsky.catalogs import CrowdedFieldExposure, fit_crowded_field
    from torchsky.map.operators.epsf import NativePixelStamp

    rng = np.random.default_rng(3929)
    first = np.array([28, 33]) + rng.uniform(0.1, 0.9, 2)
    positions = np.stack((first, first + np.array([1.55, 0.42])))
    flux = np.array([36000.0, 21000.0])
    wavelength_nm = 680.0
    xx, yy = np.meshgrid(np.arange(23, 36), np.arange(27, 40))
    pixels = np.stack((xx, yy), axis=-1)
    stamps = []
    for dither, sky in (([-0.30, 0.35], 41.0), ([0.23, -0.18], 53.0)):
        truth = _pixel_truth(
            DETECTOR_SEEDS[-1], positions + dither, pixels.reshape(-1, 2),
            np.full(2, wavelength_nm),
        )
        mean = (flux @ truth).reshape(xx.shape) + sky
        image = torch.tensor(
            rng.poisson(mean) + rng.normal(0, 3.0, mean.shape), dtype=torch.float32
        )
        stamps.append(
            (
                NativePixelStamp(image, image.new_full(image.shape, 350), image.new_tensor(pixels)),
                image.new_tensor(dither),
            )
        )

    class FixedBand:
        def __init__(self, model):
            self.model = model

        def pixel_fractions(self, detector_xy, source_xy):
            condition = source_xy.new_tensor([(wavelength_nm - 700) / 200])
            return self.model(detector_xy, source_xy, condition=condition)

    def recover(model):
        exposures = [
            CrowdedFieldExposure(stamp, FixedBand(model.requires_grad_(False)),
                                 lambda sky_xy, shift=dither: sky_xy + shift)
            for stamp, dither in stamps
        ]
        axes = [torch.arange(float(a.min() + 2), float(a.max() - 1), 0.5) for a in (xx, yy)]
        fit = fit_crowded_field(
            exposures, torch.cartesian_prod(*axes), min_delta_chi2=100.0, max_sources=4,
        )
        estimates = fit.positions_xy.numpy()
        separation = np.linalg.norm(estimates[:, None] - positions, axis=-1)
        selected, mapping = linear_sum_assignment(separation)
        return {
            "positions_xy_pixels": estimates.tolist(),
            "flux_electrons": fit.flux.tolist(),
            "matched_centroid_errors_pixels": separation[selected, mapping].tolist(),
            "matched_fractional_flux_errors": (fit.flux.numpy()[selected] / flux[mapping] - 1).tolist(),
            "unmatched_detections": len(estimates) - len(selected),
            "unmatched_truth": len(positions) - len(mapping),
            "stop_reason": fit.stop_reason,
        }

    return {
        "case": "independent-synthetic-close-pair-catalog-free",
        "noise_seed": 3929,
        "wavelength_nm": wavelength_nm,
        "true_positions_xy_pixels": positions.tolist(),
        "true_flux_electrons": flux.tolist(),
        "separation_pixels": float(np.linalg.norm(positions[1] - positions[0])),
        "search": "geometry-only half-pixel bank; max_sources 4; delta chi2 100; fixed 350-electron-squared fit variance",
        "results": {"zero_shot": recover(pretrained), "adapted": recover(adapted)},
    }


def run(
    identity_file: Path,
    *,
    crowded_out: Path | None = None,
    crowded_panel_out: Path | None = None,
) -> dict:
    import torch
    import torchsky
    from torchsky.map.operators import empirical_psf

    identity = json.loads(identity_file.read_text())
    actual_import = Path(torchsky.__file__).resolve()
    if actual_import != Path(identity["import_path"]).resolve():
        raise RuntimeError("subject identity does not match imported torchsky")
    subject_module = Path(empirical_psf.__file__).resolve()
    if not subject_module.is_relative_to(actual_import.parent):
        raise RuntimeError("empirical_psf does not belong to the installed subject")

    sources = [
        _stamps(detector, sky, noise, SOURCE_LIMIT, role="source")
        for detector, sky, noise in zip(
            DETECTOR_SEEDS[:-1], SOURCE_SKY_SEEDS, SOURCE_NOISE_SEEDS, strict=True
        )
    ]
    calibration = _stamps(
        DETECTOR_SEEDS[-1], *TARGET_CAL_SEEDS, CALIBRATION_LIMIT, role="calibration"
    )
    reserved = _stamps(
        DETECTOR_SEEDS[-1], *TARGET_RESERVED_SEEDS, RESERVED_LIMIT, role="reserved"
    )

    def arrays(stamps):
        fields = ("pixels", "center", "wave_nm", "image")
        values = [
            torch.from_numpy(
                np.concatenate([getattr(s, name) for s in stamps]).astype(np.float32)
            )
            for name in fields
        ]
        pixel, center, wave, image = values
        return pixel, center, ((wave - 700) / 200)[:, None, None], image

    def fit(model, data, steps):
        pixel, center, condition, image = data
        optimizer = torch.optim.Adam(model.parameters(), lr=TRAIN_RATE)
        for _ in range(steps):
            optimizer.zero_grad()
            prediction = model(pixel, center[:, None], condition=condition)
            _, _, profiled = _profile(prediction, image)
            loss = ((profiled - image) / 30000).square().mean()
            loss.backward()
            optimizer.step()

    torch.manual_seed(MODEL_SEED)
    bounds = torch.tensor([[0.0, 0.0], [FIELD_SIZE, FIELD_SIZE]], dtype=torch.float32)
    scratch = empirical_psf.EmpiricalNeuralPSF(
        **MODEL_CONFIG, condition_features=1, detector_bounds_xy=bounds
    )
    pretrained = copy.deepcopy(scratch)
    fit(pretrained, arrays(sources), PRETRAIN_STEPS)
    adapted = copy.deepcopy(pretrained)
    fit(adapted, arrays([calibration]), TARGET_STEPS)
    fit(scratch, arrays([calibration]), TARGET_STEPS)
    if crowded_out is not None:
        crowded = _crowded_control(pretrained, adapted)
        crowded["subject"] = identity
        crowded_out.parent.mkdir(parents=True, exist_ok=True)
        crowded_out.write_text(json.dumps(crowded, indent=2, sort_keys=True) + "\n")
    heldout = arrays([reserved])
    result = {
        "case": CASE,
        "evidence_scope": "synthetic detector transfer, one reserved detector, no external pretraining corpus",
        "subject": {
            **identity,
            "actual_import": str(actual_import),
            "empirical_psf_module": str(subject_module),
            "empirical_psf_sha256": hashlib.sha256(
                subject_module.read_bytes()
            ).hexdigest(),
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "torch_threads": torch.get_num_threads(),
        },
        "protocol": {
            "pretrain_detectors": [
                {
                    "detector_seed": d,
                    "sky_seed": s,
                    "noise_seed": n,
                    "stamps": SOURCE_LIMIT,
                }
                for d, s, n in zip(
                    DETECTOR_SEEDS[:-1],
                    SOURCE_SKY_SEEDS,
                    SOURCE_NOISE_SEEDS,
                    strict=True,
                )
            ],
            "target_detector_seed": DETECTOR_SEEDS[-1],
            "target_calibration": {
                "stamps": CALIBRATION_LIMIT,
                "sky_seed": TARGET_CAL_SEEDS[0],
                "noise_seed": TARGET_CAL_SEEDS[1],
                "phase_interval_pixels": [0.04, 0.45],
            },
            "target_reserved": {
                "stamps": RESERVED_LIMIT,
                "sky_seed": TARGET_RESERVED_SEEDS[0],
                "noise_seed": TARGET_RESERVED_SEEDS[1],
                "phase_interval_pixels": [0.55, 0.96],
            },
            "model_seed": MODEL_SEED,
            "model_config": MODEL_CONFIG,
            "pretrain_steps": PRETRAIN_STEPS,
            "each_target_fit_steps": TARGET_STEPS,
            "learning_rate": TRAIN_RATE,
            "blind_fit_steps": FIT_STEPS,
            "blind_fit_learning_rate": FIT_RATE,
            "blind_centroid_initialization": "independent uniform [-0.2, 0.2] pixel error per axis",
            "conditioning": "measured source coordinates and wavelength in nm, scaled by (wavelength-700)/200",
            "loss": "unweighted residual sum of squares with nonnegative stellar flux and a constant background profiled per stamp",
            "truth": "SciPy ndtr exact integrals of a wavelength-, field- and detector-dependent two-component Gaussian mixture; Poisson plus 3-electron Gaussian read noise",
        },
        "results": {
            name: _measure(model, reserved, heldout)
            for name, model in (
                ("zero_shot", pretrained),
                ("adapted", adapted),
                ("scratch", scratch),
            )
        },
    }
    if crowded_panel_out is not None:
        from .bench_psf_empirical_crowding import run_crowded_control

        crowded = run_crowded_control(pretrained, adapted, scratch)
        crowded["environment"] = result["environment"]
        crowded["transfer_protocol"] = result["protocol"]
        crowded["transfer_runner_sha256"] = hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest()
        crowded_panel_out.parent.mkdir(parents=True, exist_ok=True)
        crowded_panel_out.write_text(json.dumps(crowded, indent=2, sort_keys=True) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject-identity", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--crowded-out", type=Path)
    parser.add_argument("--crowded-panel-out", type=Path)
    args = parser.parse_args()
    result = run(
        args.subject_identity,
        crowded_out=args.crowded_out,
        crowded_panel_out=args.crowded_panel_out,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
