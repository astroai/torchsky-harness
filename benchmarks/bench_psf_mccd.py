"""Compare published MCCD-HYB with torchsky over a 40-CCD focal plane."""

from __future__ import annotations

import argparse
from importlib.metadata import version
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np

from benchmarks import bench_psf_megacam_focal_plane as mosaic
from benchmarks import bench_psf_weak_lensing as lensing
from torchsky_harness.subject import identify_subject, sha256

SEED = 481259
MODEL_OPTIONS = dict(
    n_comp_loc=2,
    d_comp_glob=2,
    d_hyb_loc=2,
    upfact=1,
    ccd_star_thresh=-1,
    verbose=0,
    fp_geometry="CFIS",
)
BOUNDED_FIT = dict(
    nb_iter=1,
    nb_iter_glob=1,
    nb_iter_loc=1,
    nb_subiter_S_loc=18,
    nb_subiter_A_loc=30,
    nb_subiter_S_glob=12,
    nb_subiter_A_glob=25,
)


def _by_chip(rows, chip):
    return [row for row in rows if row["ccd"] == chip]


def _mccd_shifts(rows):
    # MCCD receives (row, column) offsets from size/2. Harness centres are (x, y)
    # pixel-centre coordinates measured from pixel zero.
    return np.stack([row["centre"] for row in rows])[:, ::-1] - mosaic.SIZE / 2


def _focal_origin(geometry):
    return -np.array([geometry.x_coord_range()[0], geometry.y_coord_range()[0]])


class _MccdNumpy:
    """Keep MCCD 1.2.4's generator call to vstack working on current NumPy."""

    def __getattr__(self, name):
        return getattr(np, name)

    @staticmethod
    def vstack(arrays):
        return np.vstack(tuple(arrays))


def build_mccd(training, *, bounded=True):
    import mccd
    from mccd import utils

    starlet = shutil.which("mr_transform")
    if starlet is None:
        raise FileNotFoundError(
            "put Sparse2D mr_transform on PATH for the MCCD Starlet"
        )
    groups = [_by_chip(training, chip) for chip in mosaic.CCD_IDS]
    if any(len(group) < 15 for group in groups):
        raise ValueError("MCCD needs at least 15 training stars on every science CCD")
    pixels = [
        np.stack([row["stamp"] for row in group], axis=-1, dtype=np.float64)
        for group in groups
    ]
    model = mccd.MCCD(**MODEL_OPTIONS)
    origin = _focal_origin(model.loc2glob)
    coordinates = [
        np.stack([row["focal"] for row in group]) - origin for group in groups
    ]
    shifts = [_mccd_shifts(group) for group in groups]
    fit_options = {"loc_model": "hybrid", "psf_size": 1.6, "psf_size_type": "sigma"}
    if bounded:
        fit_options.update(BOUNDED_FIT)
    ids = list(range(len(groups)))
    # MCCD 1.2.4 skips this HSM starting guess when shifts are provided.
    model.psf_size = fit_options["psf_size"]
    # Both inputs are already normalized by their calibration aperture or truth
    # flux. MCCD's automatic flux path requires its own internal centroids.
    fluxes = [np.ones(len(group)) for group in groups]
    with patch.object(utils, "np", _MccdNumpy()):
        model.fit(pixels, coordinates, ids, shifts=shifts, flux=fluxes, **fit_options)
    if list(model.ccd_list) != ids or not model.is_fitted:
        raise RuntimeError("MCCD fit dropped a required CCD")

    # Use the fitted global position polynomial with its training normalization.
    # The package default interpolates the global coefficients with local RBFs.
    def basis(position):
        return utils.poly_pos(
            position,
            max_degree=model.d_comp_glob,
            x_lims=model.loc2glob.x_coord_range(),
            y_lims=model.loc2glob.y_coord_range(),
            normalice_Pi=False,
        )

    basis_norms = np.linalg.norm(basis(np.concatenate(coordinates)), axis=1)

    def predict(rows):
        output = {}
        for chip_id, chip in enumerate(mosaic.CCD_IDS):
            group = _by_chip(rows, chip)
            if not group:
                continue
            coords = np.stack([row["focal"] for row in group]) - origin
            cube = model.estimate_psf(
                coords,
                chip_id,
                apply_degradation=True,
                shifts=_mccd_shifts(group),
                global_pol_interp=basis(coords) / basis_norms[:, None],
            )
            if cube is None or not np.isfinite(cube).all():
                raise RuntimeError(f"MCCD failed to predict finite PSFs on {chip}")
            flux = cube.sum(axis=(1, 2))
            if (flux <= 0).any():
                raise RuntimeError(
                    f"MCCD predicted a nonpositive PSF integral on {chip}"
                )
            output.update(
                (row["id"], stamp / integral)
                for row, stamp, integral in zip(group, cube, flux, strict=True)
            )
        return output

    provenance = {
        "version": version("mccd"),
        "import_path": mccd.__file__,
        "modopt_version": version("modopt"),
        "pysap_version": version("python-pysap"),
        "starlet_executable": starlet,
        "starlet_sha256": sha256(Path(starlet)),
        "model": MODEL_OPTIONS,
        "fit": fit_options,
        "training_flux": "unit flux from the shared calibration stamps",
        "numpy_compatibility": "materialize the upstream local-graph vstack generator",
        "global_interpolation": "training-normalized focal-plane polynomial",
        "local_interpolation": "15-neighbour thin plate RBF",
        "ccd_count": len(model.ccd_list),
    }
    return predict, provenance


def _synthetic_rows(seed):
    from mccd.mccd_utils import Loc2Glob

    rng = np.random.default_rng(seed)
    geometry = Loc2Glob()
    chip_size = np.array([geometry.x_npix, geometry.y_npix])
    train, reserved, galaxies = [], [], []
    focal_origin = _focal_origin(geometry)
    for chip_id, chip in enumerate(mosaic.CCD_IDS):
        lower_corner = np.array(geometry.shift_coord(chip_id))
        origin = lower_corner + focal_origin
        # Six random stars in each quadrant, with one reserved after generation.
        for quadrant in range(4):
            corner = np.array([quadrant % 2, quadrant // 2]) / 2
            positions = (corner + rng.uniform(0.025, 0.475, (6, 2))) * chip_size
            for index, position in enumerate(positions):
                phase = rng.uniform(-0.47, 0.47, 2)
                row = {
                    "id": f"{chip}-{quadrant}-{index}",
                    "ccd": chip,
                    "focal": origin + position,
                    "centre": mosaic.RADIUS + phase,
                    "colour": 1.1,
                }
                (train if index else reserved).append(row)
        galaxies.append(
            {
                "id": f"{chip}-ring",
                "ccd": chip,
                "focal": origin + chip_size / 2,
                "centre": mosaic.RADIUS + rng.uniform(-0.47, 0.47, 2),
                "colour": 1.1,
            }
        )

    for rows in (train, reserved, galaxies):
        clean = _point_images(rows)
        for row, image in zip(rows, clean, strict=True):
            noise = lensing.STAR_NOISE
            row["variance"] = np.full(image.shape, noise**2)
            row["stamp"] = image
            if rows is train:
                row["stamp"] = image + rng.normal(0, noise, image.shape)
    return train, reserved, galaxies


def _covariances(rows):
    # A smooth common pattern with a detector-level width step and nonzero shear.
    xy = np.stack([row["focal"] for row in rows]) / mosaic.FOCAL_SIZE * 2 - 1
    x, y = xy.T
    chip_id = np.array([mosaic.CCD_IDS.index(row["ccd"]) for row in rows])
    sigma = 1.45 + 0.12 * x - 0.09 * y + 0.06 * np.sin(chip_id)
    shear = np.column_stack((0.035 + 0.07 * x, -0.045 + 0.05 * y))
    transform = sigma[:, None, None] * lensing._shear_matrix(shear)
    return transform @ transform.swapaxes(-1, -2)


def _offsets(rows):
    centres = np.stack([row["centre"] for row in rows])
    return mosaic.XY - centres[:, None, None, :]


def _point_images(rows):
    return lensing._pixel_integrals(_offsets(rows), _covariances(rows))


def _galaxy_images(rows, seed):
    rng = np.random.default_rng(seed)
    offsets = _offsets(rows)
    covariances = _covariances(rows)
    sigma = rng.uniform(1.5, 2.5, len(rows))
    angle = rng.uniform(0, np.pi / 4, len(rows))
    theta = 2 * (angle[:, None] + lensing.RING_ANGLES)
    intrinsic = lensing.INTRINSIC_DISTORTION / (
        1 + np.sqrt(1 - lensing.INTRINSIC_DISTORTION**2)
    )
    intrinsic_shear = intrinsic * np.stack((np.cos(theta), np.sin(theta)), axis=-1)
    transform = (
        lensing._shear_matrix(lensing.SHEARS)[None, :, None]
        @ lensing._shear_matrix(intrinsic_shear)[:, None]
    )
    galaxy_covariances = (
        sigma[:, None, None, None, None] ** 2 * transform @ transform.swapaxes(-1, -2)
    )
    clean = np.empty(
        (
            len(rows),
            len(lensing.SHEARS),
            len(lensing.RING_ANGLES),
            mosaic.SIZE,
            mosaic.SIZE,
        )
    )
    for shear in range(len(lensing.SHEARS)):
        for rotation in range(len(lensing.RING_ANGLES)):
            cov = galaxy_covariances[:, shear, rotation]
            clean[:, shear, rotation] = sum(
                flux * lensing._pixel_integrals(offsets, cov * size**2 + covariances)
                for flux, size in ((0.7, 1.0), (0.3, 0.65))
            )
    noise = rng.normal(
        size=(len(rows), 1, len(lensing.RING_ANGLES), mosaic.SIZE, mosaic.SIZE)
    )
    return np.stack(
        [
            lensing.GALAXY_FLUX * clean + level * noise
            for level in lensing.NOISE_LEVELS.values()
        ]
    )


def run(out, *, image=None, gaia=None, seed=SEED, bounded=True):
    import galsim

    out.mkdir(parents=True, exist_ok=True)
    if image is None:
        training, reserved, galaxies = _synthetic_rows(seed)
        inputs = {"fixture": "achromatic 40-CCD synthetic mosaic", "seed": seed}
        detectors = {chip: {"synthetic": True} for chip in mosaic.CCD_IDS}
    else:
        stars, detectors = mosaic.extract_stars(image, gaia)
        training, reserved, _ = mosaic.partition(stars)
        inputs = {"image_sha256": sha256(image), "gaia_sha256": sha256(gaia)}
        galaxies = []
    mccd_predict, mccd_provenance = build_mccd(training, bounded=bounded)
    combined = reserved + galaxies
    torchsky_predictions, torchsky_fit = mosaic.fit_tensor(
        training, combined, "empirical"
    )
    torchsky = dict(
        zip((row["id"] for row in combined), torchsky_predictions, strict=True)
    )
    predictions = {"mccd": mccd_predict(combined), "torchsky": torchsky}
    per_star = {
        tool: {row["id"]: estimates[row["id"]] for row in reserved}
        for tool, estimates in predictions.items()
    }
    metrics = mosaic.summarize(reserved, per_star, galsim)
    summary = {
        "inputs": inputs,
        "implementation_sha256": sha256(Path(__file__)),
        "subject": identify_subject(),
        "galsim_version": galsim.__version__,
        "detectors": detectors,
        "training_ids": [row["id"] for row in training],
        "reserved_ids": [row["id"] for row in reserved],
        "mccd": mccd_provenance,
        "torchsky_fit": torchsky_fit,
        "metrics": metrics,
    }
    if not all(result["full_focal_plane_complete"] for result in metrics.values()):
        common_ids = set.intersection(
            *(set(result["star_residuals"]) for result in metrics.values())
        )
        common = [row for row in reserved if row["id"] in common_ids]
        if {row["ccd"] for row in common} == set(mosaic.CCD_IDS):
            summary["paired_measurable_support"] = {
                "star_count": len(common),
                "excluded_ids": sorted(set(summary["reserved_ids"]) - common_ids),
                "metrics": mosaic.summarize(
                    common,
                    {
                        tool: {id_: values[id_] for id_ in common_ids}
                        for tool, values in per_star.items()
                    },
                    galsim,
                ),
            }
    lensing._write(out / "shapes.json", summary)
    if galaxies:
        _write_shear(
            out, seed, training, reserved, galaxies, predictions, summary, galsim
        )


def _write_shear(out, seed, training, reserved, galaxies, predictions, summary, galsim):
    from benchmarks.score_psf_science import score_files

    observed = _galaxy_images(galaxies, seed + 1)
    frozen = out / "inputs.npz"
    np.savez_compressed(
        frozen,
        training_xy=np.stack([row["focal"] for row in training]),
        training_centres=np.stack([row["centre"] for row in training]),
        training_pixels=np.stack([row["stamp"] for row in training]),
        reserved_xy=np.stack([row["focal"] for row in reserved]),
        reserved_centres=np.stack([row["centre"] for row in reserved]),
        reserved_pixels=np.stack([row["stamp"] for row in reserved]),
        galaxy_xy=np.stack([row["focal"] for row in galaxies]),
        galaxy_centres=np.stack([row["centre"] for row in galaxies]),
        observed_galaxies=observed,
    )
    split = out / "split.json"
    lensing._write(
        split,
        {
            "training": summary["training_ids"],
            "reserved": summary["reserved_ids"],
            "galaxy_rings": [row["id"] for row in galaxies],
        },
    )
    protocol = out / "protocol.json"
    lensing._write(
        protocol,
        {
            "implementation_sha256": summary["implementation_sha256"],
            "seed": seed,
            "method": "GalSim HSM REGAUSS on achromatic isolated synthetic galaxy rings",
            "applied_shears": lensing.SHEARS.tolist(),
            "noise_std": lensing.NOISE_LEVELS,
            "responsivity": lensing.RESPONSIVITY,
            "stamp_size": mosaic.SIZE,
            "mccd": summary["mccd"],
            "torchsky": summary["torchsky_fit"],
        },
    )
    header = {
        "case": lensing.CASE,
        "track": lensing.TRACK,
        "input_sha256": sha256(frozen),
        "split_sha256": sha256(split),
        "protocol_sha256": sha256(protocol),
    }
    eval_indices = [
        (f"{row['id']}-{stratum}-{shear}", noise, ring, shear, stratum)
        for ring, row in enumerate(galaxies)
        for noise, stratum in enumerate(lensing.NOISE_LEVELS)
        for shear in range(len(lensing.SHEARS))
    ]
    lensing._write(
        out / "reference.json",
        {
            **header,
            "rows": {
                key: {
                    "g1": lensing.SHEARS[shear, 0],
                    "g2": lensing.SHEARS[shear, 1],
                    "block": galaxies[ring]["ccd"],
                    "stratum": stratum,
                }
                for key, _, ring, shear, stratum in eval_indices
            },
        },
    )
    predictions["oracle"] = dict(
        zip((row["id"] for row in galaxies), _point_images(galaxies), strict=True)
    )
    for tool, estimates in predictions.items():
        psfs = np.stack([estimates[row["id"]] for row in galaxies])
        shears = lensing._measure_shear(galsim, observed, psfs)
        identity = summary["mccd"] if tool == "mccd" else summary["subject"]
        if tool == "oracle":
            identity = {
                "version": "analytic-v1",
                "import_path": str(Path(__file__).resolve()),
            }
        lensing._write(
            out / f"{tool}.json",
            {
                **header,
                "tool": tool,
                "version": identity["version"],
                "source": identity["import_path"],
                "rows": {
                    key: {
                        "g1": shears[noise, ring, shear, 0],
                        "g2": shears[noise, ring, shear, 1],
                    }
                    for key, noise, ring, shear, _ in eval_indices
                },
            },
        )
    for peer in ("mccd", "oracle"):
        lensing._write(
            out / f"score_{peer}.json",
            score_files(
                out / "reference.json",
                out / "torchsky.json",
                out / f"{peer}.json",
                peer,
            ),
        )
    reserved_shapes = {
        tool: (
            np.stack([predictions[tool][row["id"]] for row in reserved]),
            identity["version"],
            identity["import_path"],
        )
        for tool, identity in (
            ("mccd", summary["mccd"]),
            ("torchsky", summary["subject"]),
        )
    }
    lensing._save_reserved(
        out,
        header,
        galsim,
        lensing.Locations(
            np.stack([row["focal"] for row in reserved]), np.full(len(reserved), 1.1)
        ),
        reserved_shapes,
        truth_psfs=np.stack([row["stamp"] for row in reserved]),
        bin_edges=np.array([0, 1000, 2000, 4000, 8000, 16000, 32000]),
    )
    lensing._write(
        out / "runs.json",
        {
            "batches": [
                {
                    "case": lensing.CASE,
                    "track": lensing.TRACK,
                    "reference": "reference.json",
                    "subject": "torchsky.json",
                    "comparators": {"mccd": "mccd.json"},
                },
                {
                    "case": lensing.CASE,
                    "track": lensing.RESERVED_TRACK,
                    "reference": "reference_reserved.json",
                    "subject": "torchsky_reserved.json",
                    "comparators": {"mccd": "mccd_reserved.json"},
                },
            ]
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--gaia", type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--full-iterations", action="store_true")
    args = parser.parse_args()
    if (args.image is None) != (args.gaia is None):
        parser.error("--image and --gaia must be given together")
    run(
        args.out,
        image=args.image,
        gaia=args.gaia,
        seed=args.seed,
        bounded=not args.full_iterations,
    )


if __name__ == "__main__":
    main()
