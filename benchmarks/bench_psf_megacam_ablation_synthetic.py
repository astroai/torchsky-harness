"""Stress the real MegaCam fit variants with known calibration defects."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import galsim
import numpy as np
from scipy.special import ndtr

from benchmarks import bench_psf_megacam_focal_plane as mosaic
from benchmarks import _psf_megacam_ablation_fit as fitter
from torchsky_harness.subject import identify_subject, sha256

SEED = 7711211
TRAIN_PER_CCD = 12
RESERVED_PER_CCD = 4


def fixture(seed):
    """Share clean/stressed photons, positions, sky anchors and held images."""
    rng = np.random.default_rng(seed)
    training, stressed, reserved = [], [], []
    chip_width = rng.normal(0, 0.12, (len(mosaic.CCD_IDS), 2))
    for index, chip in enumerate(mosaic.CCD_IDS):
        count = TRAIN_PER_CCD + RESERVED_PER_CCD
        focal_origin = np.array([2200 * (index % 8), 3500 * (index // 8)])
        for star in range(count):
            centre = 8 + rng.uniform(-0.49, 0.49, size=2)
            focal = focal_origin + rng.uniform([100, 100], [2100, 3400])
            field = 2 * focal / mosaic.FOCAL_SIZE - 1
            colour = rng.uniform(0.15, 2.5)
            width = np.array([1.25, 1.55]) + 0.12 * field + chip_width[index]
            width += 0.05 * (colour - 1.1)
            wing_mass = 0.08 + 0.02 * field[0] + rng.uniform(-0.005, 0.005)
            displacement = np.array([1.6, -1.0]) + 0.3 * field

            def profile(center):
                def integrate(shift, sigma):
                    delta = mosaic.XY - center - shift
                    return np.prod(
                        ndtr((delta + 0.5) / sigma) - ndtr((delta - 0.5) / sigma),
                        axis=-1,
                    )

                core = integrate(-wing_mass * displacement, width)
                wing = integrate((1 - wing_mass) * displacement, [3.9, 4.8])
                return (1 - wing_mass) * core + wing_mass * wing

            signal = rng.uniform(30_000, 90_000)
            sky = rng.uniform(30, 90)
            truth = profile(centre)
            row = {
                "id": f"{chip}-{star}",
                "ccd": chip,
                "focal": focal,
                "centre": centre,
                "colour": colour,
                "variance": (signal * truth + sky + 25) / signal**2,
                "stamp": truth,
                "snr": 150.0,
            }
            if star >= TRAIN_PER_CCD:
                reserved.append(row)
                continue
            mean = signal * truth + sky
            pixels = rng.poisson(mean) + rng.normal(0, 5, size=truth.shape)
            offset = rng.normal(0, 0.0015)
            sky_variance = (sky + 25) / (512 * signal**2)
            normal_sky = sky / signal - offset + rng.normal(0, np.sqrt(sky_variance))
            clean = {
                **row,
                "stamp": pixels / signal - offset,
                "sky_anchor": (normal_sky, sky_variance),
            }
            training.append(clean)
            capacity = np.sqrt(row["variance"])
            defects = np.zeros_like(pixels)
            locations = rng.choice(pixels.size, 3, replace=False)
            defects.flat[locations] = 25 * capacity.flat[locations]
            stressed.append(
                {
                    **clean,
                    "centre": centre + rng.normal(0, 0.16, size=2),
                    "stamp": clean["stamp"] + defects,
                }
            )
    return training, stressed, reserved


def run(seed, steps, device, *, centre_warmup_sweep=False):
    clean, stressed, reserved = fixture(seed)
    mosaic.validate_coverage(reserved, {})
    truth = np.stack([row["stamp"] for row in reserved])
    radius = np.stack(
        [np.linalg.norm(mosaic.XY - row["centre"], axis=-1) for row in reserved]
    )
    results = {}
    arms = mosaic.ABLATION_ARMS
    if centre_warmup_sweep:
        arms = {
            name: {
                **mosaic.ABLATION_ARMS[name],
                "centre_warmup_steps": 2 * steps // 3,
            }
            for name in (
                "detector_wings_sky_centres",
                "detector_wings_sky_centres_robust",
            )
        }
    for noise, training in (
        ("clean_calibration", clean),
        ("shifted_and_contaminated_calibration", stressed),
    ):
        fitted = {}
        results[noise] = fitted
        for name, switches in arms.items():
            psfs, provenance = fitter.fit_ablation(
                training, reserved, device=device, steps=steps, **switches
            )
            residual = psfs - truth
            by_star = np.linalg.norm(residual, axis=(-2, -1)) / np.linalg.norm(
                truth, axis=(-2, -1)
            )
            estimates = {
                row["id"]: psf for row, psf in zip(reserved, psfs, strict=True)
            }
            shapes = mosaic.summarize(reserved, {name: estimates}, galsim)[name]
            if not shapes["full_focal_plane_complete"]:
                raise ValueError(f"{name} has incomplete synthetic shape support")
            forced = mosaic._forced_companions(reserved, {name: estimates})
            fitted[name] = {
                "fit": provenance,
                "relative_pixel_rms": float(
                    np.linalg.norm(residual) / np.linalg.norm(truth)
                ),
                "relative_pixel_p90": float(np.quantile(by_star, 0.9)),
                "equal_ccd_shape_rms": shapes["equal_ccd_rms"],
                "worst_ccd_shape_rms": shapes["worst_ccd_rms"],
                "encircled_energy_rms": [
                    float(
                        np.sqrt(
                            np.square((residual * (radius <= r)).sum((-2, -1))).mean()
                        )
                    )
                    for r in (2, 4, 6, 8)
                ],
                "forced_aperture_flux_rms": {
                    key: channel["equal_ccd_rms"]
                    for key, channel in forced["metrics"][name].items()
                },
            }
            print(
                noise,
                name,
                f"pixel RMS {fitted[name]['relative_pixel_rms']:.5f}",
                flush=True,
            )
    return {
        "seed": seed,
        "steps": steps,
        "device": device,
        "implementation_sha256": sha256(Path(__file__)),
        "fitter_sha256": sha256(Path(fitter.__file__)),
        "subject": identify_subject(),
        "galsim": galsim.__version__,
        "fixture": "independently integrated asymmetric Gaussian core and wide wing, with CCD width variation",
        "calibration_perturbation": "0.16 px per-axis centroid error and three +25 sigma pixels per calibration stamp",
        "held_objects": "exact fixed-centroid profiles shared by both calibration runs",
        "shape_fields": [
            "fractional_T_error",
            "e1_error",
            "e2_error",
            "adaptive_radial_fourth_error",
        ],
        "encircled_energy_radii_px": [2, 4, 6, 8],
        "detectors": list(mosaic.CCD_IDS),
        "calibration_stars": len(clean),
        "held_stars": len(reserved),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--steps", type=int, default=360)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--centre-warmup-sweep",
        action="store_true",
        help="fit the sky-anchored centroid arms with refinement delayed for two thirds of the steps",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.out.exists():
        parser.error("--out must be a new file")
    result = run(
        args.seed, args.steps, args.device, centre_warmup_sweep=args.centre_warmup_sweep
    )
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
