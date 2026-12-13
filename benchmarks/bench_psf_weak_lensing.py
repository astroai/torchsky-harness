"""Measure shear response from matched, colour-dependent PSF fits.

The command uses an installed torchsky subject, Piff 1.7.0 and GalSim 2.8.5.

    pixi run -e test -- /path/to/piff-venv/bin/python -m \
        benchmarks.bench_psf_weak_lensing --out /tmp/psf-weak-lensing

The simulated fixture models a single detector and a two-node photon
passband. Stellar and galaxy colours are supplied. Each galaxy has a spatially
uniform spectrum.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmarks.bench_piff_reserved_stars import PIFF_VERSION
from benchmarks.score_psf_science import score_files
from torchsky_harness.subject import identify_subject, sha256

CASE = "weak_lensing"
TRACK = "known_shear"
RESERVED_TRACK = "reserved_star_shapes"
FIELD_SIZE = 96
STAMP_SIZE = 21
SEED = 412152
GALSIM_VERSION = "2.8.5"
STAR_NOISE = 4e-5  # In units of the total stellar flux.
GALAXY_FLUX = 1000.0  # Electrons.
NOISE_LEVELS = {"noiseless": 0.0, "sky_noise": 3.5}  # Electrons per pixel.
SHEARS = np.array([[0, 0], [-0.04, 0], [0.04, 0], [0, -0.04], [0, 0.04]])
RING_ANGLES = np.arange(4) * np.pi / 4
INTRINSIC_DISTORTION = 0.35
# At g=0, de/dg = 2(I - e e^T). The four orientations make the
# unweighted mean e e^T = (|e|^2 / 2) I.
RESPONSIVITY = 2 - INTRINSIC_DISTORTION**2
NEURAL_SEED = 469
NEURAL_STEPS = 500
RHO_BINS_PIX = np.array([0.0, 15, 24, 39, 55, 90])


@dataclass(frozen=True)
class Locations:
    xy: np.ndarray
    colour: np.ndarray

    @property
    def anchors(self):
        return np.rint(self.xy).astype(int)

    @property
    def offsets(self):
        axis = np.arange(STAMP_SIZE) - STAMP_SIZE // 2
        grid = np.stack(np.meshgrid(axis, axis), axis=-1)
        return grid + (self.anchors - self.xy)[..., None, None, :]


def _shear_matrix(g):
    g1, g2 = np.moveaxis(np.asarray(g), -1, 0)
    return (
        np.stack((1 + g1, g2, g2, 1 - g1), axis=-1).reshape((*g1.shape, 2, 2))
        / np.sqrt(1 - g1**2 - g2**2)[..., None, None]
    )


def _psf_components(locations):
    """Centred monochromatic elliptical Gaussians at blue and red nodes."""
    x, y = (2 * locations.xy / FIELD_SIZE - 1).T
    sigmas = np.stack((0.92 + 0.09 * x - 0.05 * y, 1.26 + 0.08 * y + 0.07 * x))
    shears = np.stack(
        (
            np.column_stack((0.07 + 0.055 * x, -0.085 + 0.07 * y)),
            np.column_stack((-0.065 - 0.055 * y, 0.055 - 0.06 * x)),
        )
    )
    transform = sigmas[..., None, None] * _shear_matrix(shears)
    covariance = transform @ transform.swapaxes(-1, -2)
    return covariance, np.stack((1 - locations.colour, locations.colour))


def _pixel_integrals(offsets, covariance, order=6):
    """Integrate normalized Gaussian densities over native square pixels."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    quadrature_xy = np.stack(np.meshgrid(nodes, nodes), axis=-1).reshape(-1, 2) / 2
    quadrature_weights = np.outer(weights, weights).ravel() / 4
    xy = offsets[..., None, :] + quadrature_xy
    r2 = np.einsum("n...i,nij,n...j->n...", xy, np.linalg.inv(covariance), xy)
    norm = 2 * np.pi * np.sqrt(np.linalg.det(covariance))
    return (np.exp(-0.5 * r2) @ quadrature_weights) / norm[:, None, None]


def _point_images(locations, *, field_xy=None):
    field = Locations(field_xy, locations.colour) if field_xy is not None else locations
    covariances, fractions = _psf_components(field)
    return sum(
        fraction[:, None, None] * _pixel_integrals(locations.offsets, covariance)
        for fraction, covariance in zip(fractions, covariances, strict=True)
    )


def _galaxy_images(locations, sigma, angle):
    """Convolve two concentric galaxy components with two monochromatic PSFs."""
    psf_covariances, spectral_fractions = _psf_components(locations)
    offsets = locations.offsets
    intrinsic_g = INTRINSIC_DISTORTION / (1 + np.sqrt(1 - INTRINSIC_DISTORTION**2))
    orientations = 2 * (angle[:, None] + RING_ANGLES)
    intrinsic = intrinsic_g * np.stack(
        (np.cos(orientations), np.sin(orientations)), axis=-1
    )
    transform = _shear_matrix(SHEARS)[None, :, None] @ _shear_matrix(intrinsic)[:, None]
    galaxy_covariances = (
        sigma[:, None, None, None, None] ** 2 * transform @ transform.swapaxes(-1, -2)
    )
    rendered = np.empty((*galaxy_covariances.shape[:3], STAMP_SIZE, STAMP_SIZE))
    for shear_index in range(len(SHEARS)):
        for rotation in range(len(RING_ANGLES)):
            covariance = galaxy_covariances[:, shear_index, rotation]
            rendered[:, shear_index, rotation] = sum(
                (weight * fraction)[:, None, None]
                * _pixel_integrals(offsets, covariance * size_ratio**2 + psf_cov)
                for weight, size_ratio in ((0.7, 1.0), (0.3, 0.65))
                for psf_cov, fraction in zip(
                    psf_covariances, spectral_fractions, strict=True
                )
            )
    return GALAXY_FLUX * rendered


def _fixture(rings, seed):
    if rings < 8 or rings % 2:
        raise ValueError("use an even number of galaxy rings, at least eight")
    rng = np.random.default_rng(seed)
    field = np.array([(x, y) for x in (14, 48, 82) for y in (14, 48, 82)])
    train_colours = np.array([0.12, 0.5, 0.88])
    phases = rng.uniform(-0.47, 0.47, (len(field), len(train_colours), 4, 2))
    training = Locations(
        (field[:, None, None] + phases).reshape(-1, 2),
        np.tile(np.repeat(train_colours, 4), len(field)),
    )
    reserve_axis = (19, 29, 39, 56, 66, 76)
    reserve_field = np.array([(x, y) for x in reserve_axis for y in reserve_axis])
    reserve = Locations(
        reserve_field + rng.uniform(-0.47, 0.47, reserve_field.shape),
        rng.uniform(0.14, 0.86, len(reserve_field)),
    )
    galaxy = Locations(
        rng.uniform(19, 77, (rings, 2)),
        np.concatenate(
            (rng.uniform(0.15, 0.32, rings // 2), rng.uniform(0.68, 0.85, rings // 2))
        ),
    )
    stars = _point_images(training)
    stars += rng.normal(0, STAR_NOISE, stars.shape)
    sigma = rng.uniform(1.5, 2.5, rings)
    angle = rng.uniform(0, np.pi / 4, rings)
    clean = _galaxy_images(galaxy, sigma, angle)
    # Preserve this background realisation across shear signs and PSF methods.
    noise = rng.normal(size=(rings, 1, len(RING_ANGLES), STAMP_SIZE, STAMP_SIZE))
    observed = np.stack([clean + level * noise for level in NOISE_LEVELS.values()])
    return training, stars, reserve, galaxy, observed


def _fit_piff(training, stars, piff, galsim):
    def make_stars(locations, images):
        result = []
        for xy, anchor, colour, image in zip(
            locations.xy, locations.anchors, locations.colour, images, strict=True
        ):
            x0, y0 = anchor - STAMP_SIZE // 2
            stamp = galsim.ImageD(image.copy(), xmin=int(x0), ymin=int(y0), scale=1)
            data = piff.StarData(
                stamp,
                galsim.PositionD(*xy),
                properties={"chipnum": 0, "trust_pos": True, "colour": float(colour)},
            )
            result.append(piff.Star(data, piff.StarFit(None)))
        return result

    model = piff.SimplePSF(
        piff.PixelGrid(scale=0.6, size=17, interp=galsim.Lanczos(3), centered=True),
        piff.BasisPolynomial(
            order=(1, 1, 1), max_order=2, keys=("u", "v", "colour"), solver="cpp"
        ),
        max_iter=15,
    )
    model.set_context({0: galsim.PixelScale(1)}, None)
    model.fit(make_stars(training, stars))
    accepted = sum(not star.is_flagged and not star.is_reserve for star in model.stars)
    if accepted != len(stars):
        raise RuntimeError(f"Piff accepted {accepted} of {len(stars)} training stars")

    def predict(locations):
        blank = np.zeros((len(locations.xy), STAMP_SIZE, STAMP_SIZE))
        templates = model.interpolateStarList(make_stars(locations, blank))
        return np.stack([model.drawStar(star).image.array for star in templates])

    return predict, {"iterations": model.niter, "accepted_training_stars": accepted}


def _fit_torchsky(training, stars):
    import torch
    from torchsky.map.operators.empirical_psf import EmpiricalNeuralPSF

    def inputs(locations):
        anchor = locations.anchors[:, None, None, :]
        axis = np.arange(STAMP_SIZE) - STAMP_SIZE // 2
        grid = np.stack(np.meshgrid(axis, axis), axis=-1)
        return (
            torch.as_tensor(anchor + grid, dtype=torch.float64),
            torch.from_numpy(locations.xy)[:, None, None, :],
            torch.from_numpy(2 * locations.colour - 1)[:, None, None, None],
        )

    bounds = torch.tensor([[0, 0], [FIELD_SIZE, FIELD_SIZE]], dtype=torch.float64)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(NEURAL_SEED)
        model = EmpiricalNeuralPSF(
            knot_shape=(19, 19),
            oversampling=2,
            hidden_features=24,
            condition_features=1,
            detector_bounds_xy=bounds,
        )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    observed = torch.from_numpy(stars)
    pixels, sources, colour = inputs(training)
    history = []
    for _ in range(NEURAL_STEPS):
        profile = model.pixel_fractions(pixels, sources, condition=colour)
        flux = (profile * observed).sum((-2, -1)) / profile.square().sum((-2, -1))
        loss = (flux[:, None, None] * profile - observed).square().mean()
        history.append(float(loss.detach()))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    def predict(locations):
        with torch.no_grad():
            pixels, sources, colour = inputs(locations)
            return model.pixel_fractions(pixels, sources, condition=colour).numpy()

    return predict, {
        "steps": NEURAL_STEPS,
        "seed": NEURAL_SEED,
        "first_step_mse": history[0],
        "last_step_mse": history[-1],
    }


def _measure_shear(galsim, observed, psfs):
    """One fixed forced estimator and selection for all methods and controls."""
    recovered = np.zeros(observed.shape[:3] + (2,))
    for noise_index, level in enumerate(NOISE_LEVELS.values()):
        for ring, psf in enumerate(psfs):
            for shear in range(observed.shape[2]):
                distortion = []
                for stamp in observed[noise_index, ring, shear]:
                    result = galsim.hsm.EstimateShear(
                        galsim.ImageD(stamp, scale=1),
                        galsim.ImageD(psf, scale=1),
                        shear_est="REGAUSS",
                        guess_sig_gal=2.2,
                        guess_sig_PSF=1.2,
                        sky_var=level**2,
                    )
                    distortion.append((result.corrected_e1, result.corrected_e2))
                recovered[noise_index, ring, shear] = np.mean(distortion, axis=0)
    recovered /= RESPONSIVITY
    if not np.isfinite(recovered).all():
        raise RuntimeError("nonfinite shear estimates on the fixed galaxy sample")
    return recovered


def _write(path, payload):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def _adaptive_shapes(galsim, psfs):
    moments = [galsim.hsm.FindAdaptiveMom(galsim.ImageD(psf, scale=1)) for psf in psfs]
    ellipticity = np.array([m.observed_e1 + 1j * m.observed_e2 for m in moments])
    sigma = np.array([m.moments_sigma for m in moments])
    trace = 2 * sigma**2 / np.sqrt(1 - np.abs(ellipticity) ** 2)
    fourth = np.array([m.moments_rho4 for m in moments])
    return trace, ellipticity, fourth


def _rho_statistics(xy, e, delta_e, e_dt, bin_edges=RHO_BINS_PIX):
    """Real ξ+ correlations from Jarvis et al. (2016), eq. 3.18–3.22."""
    i, j = np.triu_indices(len(xy), 1)
    separation = np.linalg.norm(xy[i] - xy[j], axis=1)
    bins = np.searchsorted(bin_edges, separation, side="right") - 1
    nbin = len(bin_edges) - 1
    if (bins < 0).any() or (bins >= nbin).any():
        raise ValueError("reserved-star separation outside the predeclared bins")
    counts = np.bincount(bins, minlength=nbin)
    if np.any(counts == 0):
        raise ValueError("reserved-star fixture leaves an empty separation bin")
    correlations = []
    for left, right in (
        (delta_e, delta_e),
        (e, delta_e),
        (e_dt, e_dt),
        (delta_e, e_dt),
        (e, e_dt),
    ):
        products = (left[i].conj() * right[j] + left[j].conj() * right[i]).real / 2
        correlations.append(
            np.bincount(bins, weights=products, minlength=nbin) / counts
        )
    return np.stack(correlations), counts


def _save_reserved(
    out,
    header,
    galsim,
    reserve,
    predictions,
    *,
    truth_psfs=None,
    bin_edges=RHO_BINS_PIX,
    torchsky_variants=(),
):
    """Write the same reserved-star residual channels for both fitted models."""
    header = {**header, "track": RESERVED_TRACK}
    if truth_psfs is None:
        truth_psfs = _point_images(reserve)
    true_t, true_e, true_fourth = _adaptive_shapes(galsim, truth_psfs)
    grid = np.column_stack((reserve.xy, reserve.colour))
    star_digest = hashlib.sha256(grid.astype("<f8").tobytes()).hexdigest()
    rho_digest = hashlib.sha256(
        grid.astype("<f8").tobytes() + bin_edges.astype("<f8").tobytes()
    ).hexdigest()

    def channel(tool, name, values, digest):
        path = out / f"{tool}_{name}.npy"
        np.save(path, values, allow_pickle=False)
        return {
            "path": path.name,
            "sha256": sha256(path),
            "unit": "dimensionless",
            "grid_sha256": digest,
        }

    channels = {}
    for tool, (psfs, version, source) in predictions.items():
        size, ellipticity, fourth = _adaptive_shapes(galsim, psfs)
        delta_t = (true_t - size) / true_t
        delta_e = true_e - ellipticity
        rho, counts = _rho_statistics(
            reserve.xy, true_e, delta_e, true_e * delta_t, bin_edges
        )
        residuals = {
            "size_residual": delta_t,
            "ellipticity_residual": np.column_stack((delta_e.real, delta_e.imag)),
            "fourth_moment_residual": true_fourth - fourth,
            "rho_statistics": rho,
        }
        product = {}
        for name, values in residuals.items():
            digest = rho_digest if name == "rho_statistics" else star_digest
            if name not in channels:
                truth = channel("reserved_truth", name, np.zeros_like(values), digest)
                channels[name] = {"shape": list(values.shape), "truth": truth, **truth}
            product[name] = channel(tool, name, values, digest)
        _write(
            out / f"{tool}_reserved.json",
            {
                **header,
                "tool": "torchsky" if tool in torchsky_variants else tool,
                **({"model_variant": tool} if tool in torchsky_variants else {}),
                "version": version,
                "source": source,
                "channels": product,
            },
        )
    _write(
        out / "reference_reserved.json",
        {
            **header,
            "channels": channels,
            "rho_order": ["rho1", "rho2", "rho3", "rho4", "rho5"],
            "separation_bin_edges_pix": bin_edges.tolist(),
            "distinct_star_pairs_by_bin": counts.tolist(),
            "star_coordinates_by_row": grid.tolist(),
        },
    )


def _row_indices(rings):
    for noise_index, noise in enumerate(NOISE_LEVELS):
        for ring in range(rings):
            colour = "blue" if ring < rings // 2 else "red"
            for shear in range(len(SHEARS)):
                yield f"{noise}_{ring:03}_{shear}", noise_index, ring, shear, colour


def run_case(out, rings, seed):
    import galsim
    import piff
    import torch

    for module, expected in ((piff, PIFF_VERSION), (galsim, GALSIM_VERSION)):
        if module.__version__ != expected:
            raise RuntimeError(
                f"expected {module.__name__} {expected}, found {module.__version__}"
            )
    subject = identify_subject()
    training, stars, reserve, galaxy, observed = _fixture(rings, seed)
    out.mkdir(parents=True, exist_ok=False)
    inputs = out / "input.npz"
    np.savez_compressed(
        inputs,
        train_xy=training.xy,
        train_colour=training.colour,
        train_pixels=stars,
        reserved_xy=reserve.xy,
        reserved_colour=reserve.colour,
        galaxy_xy=galaxy.xy,
        galaxy_colour=galaxy.colour,
        galaxy_pixels=observed,
    )
    indices = list(_row_indices(rings))
    split = out / "split.json"
    _write(
        split,
        {
            "training_stars": len(training.xy),
            "reserved_stars": len(reserve.xy),
            "evaluation_rows": [row[0] for row in indices],
        },
    )
    protocol = out / "protocol.json"
    _write(
        protocol,
        {
            "fixture": "synthetic-two-node-single-detector-v1",
            "implementation_sha256": sha256(Path(__file__)),
            "seed": seed,
            "rings": rings,
            "colour": "red-node fraction of detected photons, one value per source",
            "applied_reduced_shears": SHEARS.tolist(),
            "galaxy_morphology": "two concentric elliptical Gaussians",
            "intrinsic_distortion_modulus": INTRINSIC_DISTORTION,
            "ring_rotation_degrees": np.rad2deg(RING_ANGLES).tolist(),
            "noise_std_electrons": NOISE_LEVELS,
            "training_stellar_noise_std_per_unit_flux": STAR_NOISE,
            "estimator": "GalSim HSM REGAUSS, average four ring distortions, divide by fixed responsivity",
            "responsivity": RESPONSIVITY,
            "selection": "Force a measurement on every preassigned isolated stamp. A measurement failure invalidates the run.",
            "jackknife": "Omit whole galaxy rings. Intervals condition on the single stellar calibration and detector.",
            "piff_model": "PixelGrid 17x17 at 0.6 pix, Lanczos(3), colour and spatial terms plus bilinear interactions",
            "torchsky_model": "EmpiricalNeuralPSF 19x19 at 0.5 pix, conditioned on colour and field position",
            "reserved_diagnostics": "True minus predicted HSM adaptive-moment trace (fractional), distortion and radial fourth moment. Real xi+ correlations rho1–rho5 in predeclared detector separation bins.",
            "controls": [
                "exact galaxy-colour PSF",
                "exact PSF at colour 0.5",
                "exact PSF at detector centre and true colour",
            ],
        },
    )
    header = {
        "case": CASE,
        "track": TRACK,
        "input_sha256": sha256(inputs),
        "split_sha256": sha256(split),
        "protocol_sha256": sha256(protocol),
    }
    _write(
        out / "input_manifest.json",
        {
            "input": inputs.name,
            "sha256": header["input_sha256"],
            "bytes": inputs.stat().st_size,
            "generator": "benchmarks.bench_psf_weak_lensing",
            "seed": seed,
            "rings": rings,
        },
    )
    ts_predict, ts_fit = _fit_torchsky(training, stars)
    piff_predict, piff_fit = _fit_piff(training, stars, piff, galsim)
    fixed_colour = Locations(galaxy.xy, np.full(rings, 0.5))
    fixed_field = np.full_like(galaxy.xy, FIELD_SIZE / 2)
    analytic_identity = ("analytic-v1", str(Path(__file__).resolve()))
    methods = {
        "torchsky": (ts_predict(galaxy), subject["version"], subject["import_path"]),
        "piff": (piff_predict(galaxy), piff.__version__, piff.__file__),
        "oracle": (_point_images(galaxy), *analytic_identity),
        "fixed_colour_oracle": (_point_images(fixed_colour), *analytic_identity),
        "fixed_field_oracle": (
            _point_images(galaxy, field_xy=fixed_field),
            *analytic_identity,
        ),
    }
    for tool, (psfs, version, source) in methods.items():
        estimates = _measure_shear(galsim, observed, psfs)
        rows = {
            key: {
                "g1": estimates[n, ring, shear, 0],
                "g2": estimates[n, ring, shear, 1],
            }
            for key, n, ring, shear, _ in indices
        }
        _write(
            out / f"{tool}.json",
            {
                **header,
                "tool": tool,
                "version": version,
                "source": source,
                "rows": rows,
            },
        )
    reference = {
        key: {
            "g1": SHEARS[shear, 0],
            "g2": SHEARS[shear, 1],
            "block": f"ring_{ring:03}",
            "stratum": f"{colour}_{list(NOISE_LEVELS)[n]}",
        }
        for key, n, ring, shear, colour in indices
    }
    _write(out / "reference.json", {**header, "rows": reference})
    _save_reserved(
        out,
        header,
        galsim,
        reserve,
        {
            "torchsky": (ts_predict(reserve), *methods["torchsky"][1:]),
            "piff": (piff_predict(reserve), *methods["piff"][1:]),
        },
    )
    _write(
        out / "provenance.json",
        {
            "torchsky": subject,
            "torchsky_fit": ts_fit,
            "piff_fit": piff_fit,
            "piff": {"version": piff.__version__, "import_path": piff.__file__},
            "galsim": {"version": galsim.__version__, "import_path": galsim.__file__},
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
    )
    _write(
        out / "runs.json",
        {
            "batches": [
                {
                    "case": CASE,
                    "track": TRACK,
                    "reference": "reference.json",
                    "subject": "torchsky.json",
                    "comparators": {"piff": "piff.json"},
                },
                {
                    "case": CASE,
                    "track": RESERVED_TRACK,
                    "reference": "reference_reserved.json",
                    "subject": "torchsky_reserved.json",
                    "comparators": {"piff": "piff_reserved.json"},
                },
            ]
        },
    )
    for peer in ("piff", "oracle", "fixed_colour_oracle", "fixed_field_oracle"):
        _write(
            out / f"score_{peer}.json",
            score_files(
                out / "reference.json",
                out / "torchsky.json",
                out / f"{peer}.json",
                peer,
            ),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rings", type=int, default=32)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run_case(args.out, args.rings, args.seed)


if __name__ == "__main__":
    main()
