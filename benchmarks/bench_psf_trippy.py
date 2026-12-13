"""Bounded three-epoch trail photometry with native torchsky fitting and TRIPPy.

The optical Moffat parameters and exposure time are known to every method.
All three use the same image-derived midpoint and velocity estimator. The
independent comparison is flux recovery. Pixels are in (x,y), zero-based.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from importlib import import_module, metadata
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
from scipy.ndimage import shift
from torchsky.map.operators.epsf import native_pixel_stamp, profile_native_star

from torchsky_harness.subject import identify_subject, sha256

ALPHA, BETA = 1.8, 3.8
SHAPE = (49, 49)
EPOCHS = np.array([-2.0, 0.0, 2.0])
EXPOSURE_S = 1.0
BACKGROUND = 20.0
SEED = 20261127
SUBPIXELS = 5
PILL_RADIUS = 5
PILL_SKY_RADIUS = 9
PILL_HALF_WIDTH = 17


def quadrature(order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return nodes / 2, weights / 2


def numpy_trail(xy, position, velocity, order=6):
    # Pixel area and shutter integration for an incident unit-flux source.
    nodes, weights = quadrature(order)
    time, dt = quadrature(24)
    profile = np.zeros(xy.shape[:-1])
    offsets = xy - position
    for t, w in zip(time, dt, strict=True):
        dx = offsets[..., 0, None, None] - t * EXPOSURE_S * velocity[0] + nodes[:, None]
        dy = offsets[..., 1, None, None] - t * EXPOSURE_S * velocity[1] + nodes
        density = (1 + (dx**2 + dy**2) / ALPHA**2) ** -BETA
        profile += w * ((density @ weights) @ weights)
    return profile * ((BETA - 1) / (np.pi * ALPHA**2))


def torch_trail(velocity):
    nodes, weights = quadrature(4)
    time, dt = quadrature(12)
    x, y, t = np.meshgrid(nodes, nodes, time, indexing="ij")
    shifts = np.stack(
        (x - t * EXPOSURE_S * velocity[0], y - t * EXPOSURE_S * velocity[1]), axis=-1
    ).reshape(-1, 2)
    area = weights[:, None, None] * weights[None, :, None] * dt
    shifts, area = torch.from_numpy(shifts), torch.from_numpy(area.ravel())

    def pixel_integral(offset_xy):
        r2 = (offset_xy.unsqueeze(-2) + shifts).square().sum(-1)
        return ((1 + r2 / ALPHA**2).pow(-BETA) @ area) * (
            (BETA - 1) / (np.pi * ALPHA**2)
        )

    return pixel_integral


def fit_track(images, xy):
    centers = []
    for image in images:
        background = np.median(image)
        peak_yx = np.unravel_index(np.argmax(image), image.shape)
        support = ((xy - peak_yx[::-1]) ** 2).sum(axis=-1) <= 9**2
        weights = (image - background) * support
        centers.append((xy * weights[..., None]).sum(axis=(0, 1)) / weights.sum())
    return np.linalg.lstsq(
        np.column_stack((np.ones_like(EPOCHS), EPOCHS)), centers, rcond=None
    )[0]


def fit_torchsky(image, center, velocity):
    data = torch.from_numpy(image)
    stamp = native_pixel_stamp(
        data,
        torch.ones_like(data),
        x_slice=slice(0, SHAPE[1]),
        y_slice=slice(0, SHAPE[0]),
    )
    fit = profile_native_star(stamp, torch_trail(velocity), torch.from_numpy(center))
    return float(fit.flux)


def import_trippy():
    version = metadata.version("trippy")
    try:
        return import_module("trippy"), version, []
    except ModuleNotFoundError as exc:
        if version != "1.1.1" or exc.name != "imp":
            raise

    # TRIPPy 1.1.1 uses the removed imp module only to detect Astropy on import.
    # Supply that existence probe for the import, with no changes to peer code.
    def find_module(name):
        if find_spec(name) is None:
            raise ImportError(name)

    shim = ModuleType("imp")
    shim.find_module = find_module
    sys.modules["imp"] = shim
    try:
        return (
            import_module("trippy"),
            version,
            ["imp.find_module uses importlib.util.find_spec"],
        )
    finally:
        del sys.modules["imp"]


def trippy_template(trippy, center, velocity, *, alpha=ALPHA, beta=BETA):
    speed = float(np.linalg.norm(velocity))
    angle = (np.rad2deg(np.arctan2(velocity[1], velocity[0])) + 90) % 180 - 90
    model = trippy.psf.modelPSF(SHAPE[1], SHAPE[0], alpha, beta, repFact=SUBPIXELS)
    model.lookupTable = np.zeros_like(model.PSF)  # calibrated pure Moffat
    model.genPSF()
    # Rate is already in pixel/s. The numeric scale factor is therefore unity.
    model.line(
        speed, angle, EXPOSURE_S, pixScale=1.0, useLookupTable=False, verbose=False
    )
    oversampled = shift(
        model.longPSF,
        SUBPIXELS * (center[::-1] - (np.array(SHAPE) - 1) / 2),
        order=1,
        mode="constant",
    )
    template = oversampled.reshape(SHAPE[0], SUBPIXELS, SHAPE[1], SUBPIXELS).sum(
        axis=(1, 3)
    )
    return template / template.sum(), speed * EXPOSURE_S, angle


def fit_trippy_tsf(image, template):
    design = np.column_stack((template.ravel(), np.ones(image.size)))
    return float(np.linalg.lstsq(design, image.ravel(), rcond=None)[0][0])


def fit_trippy_pill(trippy, image, template, center, length, angle):
    def aperture(data):
        phot = trippy.pill.pillPhot(data, zscale=False, repFact=SUBPIXELS)
        # Use the public multi-aperture path with one integral radius. The
        # legacy scalar-float path passes a float count to numpy.linspace.
        phot(
            *(center + 1),  # TRIPPy takes one-based pixel centers.
            radius=np.array([PILL_RADIUS], dtype=object),
            l=length,
            a=angle,
            width=PILL_HALF_WIDTH,
            skyRadius=PILL_SKY_RADIUS,
            backupMode="median",
            forceBackupMode=True,
        )
        return float(phot.sourceFlux[0])

    # Measure the PSF-derived aperture correction with the same TRIPPy mask.
    # The offset and scale keep its background estimator in normal count units.
    captured = aperture(50 + 10_000 * template) / 10_000
    if not 0 < captured <= 1.0001:
        raise ValueError(f"invalid aperture correction {captured}")
    return aperture(image) / captured


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def run_case(output):
    trippy, trippy_version, compatibility = import_trippy()

    rng = np.random.default_rng(SEED)
    xy = np.indices(SHAPE)[::-1].transpose(1, 2, 0)
    methods = ("torchsky", "trippy_tsf", "trippy_pill")
    rows = {tool: {} for tool in methods}
    truth, input_hashes = {}, {}
    for i, (speed, direction) in enumerate(
        ((0.0, 0.0), (1.4, 0.0), (2.2, 0.65), (3.0, -0.8))
    ):
        v = speed * np.array([np.cos(direction), np.sin(direction)])
        c = np.array([24.25 + 0.11 * i, 23.8 - 0.14 * i])
        flux = 8000.0 + 600 * i
        images = np.stack(
            [
                rng.poisson(BACKGROUND + flux * numpy_trail(xy, c + t * v, v)).astype(
                    float
                )
                for t in EPOCHS
            ]
        )
        row = f"sequence-{i}"
        input_hashes[row] = hashlib.sha256(images.astype("<f8").tobytes()).hexdigest()
        center, velocity = fit_track(images, xy)
        truth[row] = {
            "flux": flux,
            "x_px": c[0],
            "y_px": c[1],
            "vx_px_s": v[0],
            "vy_px_s": v[1],
            "block": row,
            "stratum": "moving" if speed else "stationary",
        }
        image = images[1]
        template, length, angle = trippy_template(trippy, center, velocity)
        fluxes = {
            "torchsky": fit_torchsky(image, center, velocity),
            "trippy_tsf": fit_trippy_tsf(image, template),
            "trippy_pill": fit_trippy_pill(
                trippy, image, template, center, length, angle
            ),
        }
        for method, f in fluxes.items():
            rows[method][row] = {
                "flux": f,
                "x_px": center[0],
                "y_px": center[1],
                "vx_px_s": velocity[0],
                "vy_px_s": velocity[1],
            }

    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "input.json",
        {
            "seed": SEED,
            "epochs_s": EPOCHS.tolist(),
            "exposure_s": EXPOSURE_S,
            "background_electrons_per_pixel": BACKGROUND,
            "image_shape": SHAPE,
            "poisson_arrays_float64le": input_hashes,
        },
    )
    write_json(output / "split.json", {"evaluation_sequences": list(truth)})
    write_json(
        output / "protocol.json",
        {
            "case": "trails",
            "track": "injected_trails",
            "alpha_pix": ALPHA,
            "beta": BETA,
            "source": "known Moffat and shutter",
            "code_sha256": sha256(Path(__file__)),
            "runtime_versions": {
                name: metadata.version(name)
                for name in ("numpy", "scipy", "torch", "astropy", "matplotlib")
            },
            "flux_unit": "incident electrons per exposure",
            "coordinates": "zero-based pixel centers in (x, y) array coordinates",
            "valid_pixels": "all pixels; no detector defects or masks",
            "shared_astrometry": "background-subtracted first moments then three-epoch linear fit",
            "photometry": "middle epoch with fixed shared astrometry; unweighted flux and constant background fits for torchsky and TRIPPy TSF",
            "trippy_tsf": {
                "subpixels": SUBPIXELS,
                "centering": "bilinear shift on the oversampled TSF before binning",
                "normalization": "unit sum on the finite stamp",
            },
            "trippy_pill": {
                "subpixels": SUBPIXELS,
                "radius_px": PILL_RADIUS,
                "sky_exclusion_radius_px": PILL_SKY_RADIUS,
                "cutout_half_width_px": PILL_HALF_WIDTH,
                "background": "median of valid sky samples",
                "correction": "apply the same TRIPPy pill extraction to the unit-sum TSF",
            },
        },
    )
    common = {
        "case": "trails",
        **{
            k + "_sha256": sha256(output / (k + ".json"))
            for k in ("input", "split", "protocol")
        },
    }
    subject = identify_subject()
    trippy_identity = {
        "version": trippy_version,
        "source": str(Path(trippy.__file__).resolve()),
        "module_sha256": {
            name: sha256(Path(getattr(trippy, name).__file__))
            for name in ("psf", "pill", "trippy_utils", "bgFinder")
        },
        "import_compatibility": compatibility,
    }
    for method in methods:
        identity = (
            {
                "version": subject["version"],
                "source": subject["import_path"],
                "subject": subject,
            }
            if method == "torchsky"
            else trippy_identity
        )
        write_json(
            output / (method + ".json"),
            {
                **common,
                "tool": method,
                **identity,
                "rows": rows[method],
            },
        )
    write_json(
        output / "reference.json", {**common, "track": "injected_trails", "rows": truth}
    )
    write_json(
        output / "runs.json",
        {
            "batches": [
                {
                    "case": "trails",
                    "track": "injected_trails",
                    "reference": "reference.json",
                    "subject": "torchsky.json",
                    "comparators": {m: m + ".json" for m in methods if m != "torchsky"},
                }
            ]
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="new directory for the blind-product exports",
    )
    args = parser.parse_args()
    run_case(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
