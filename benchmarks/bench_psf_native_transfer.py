"""Transfer an aperture-anchored empirical PSF correction between NIRCam fields."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, nnls
import torch

from benchmarks.bench_psf_lmc_spatial import _pool
from benchmarks.bench_psf_m92_halo import (
    HALO_CAP,
    HALO_RADIUS,
    _core_stamp,
    halo_search,
)
from benchmarks.bench_psf_m92_wings import (
    LibraryResponse,
    _fit,
    _load_table,
    _response_tables,
)
from benchmarks.smoke_psf_lmc_dithers import prepare_lmc_fields
from benchmarks.stage_psf_m92_injections import _reference, pixel_response
from benchmarks.stage_psf_m92_native import PHASES
from torchsky_harness.subject import identify_subject, sha256

APERTURE = 10
MODE_COUNT = 10
# Prior standard deviation 0.10 for coefficients of the normalized modes.
RIDGE = 100.0
MAX_RELATIVE_CHANGE = 0.5
ROUNDS = 12
LMC_PATCHES = 12
LMC_FIT_COUNTS = (2, 5)


def _gauge_and_raw(offset):
    x, y = offset.unbind(-1)
    r2 = x.square() + y.square()
    u, v = x / 8, y / 8
    weights = (1 - r2 / 64).clamp_min(0).square()
    # Radial, elliptic, odd and diffraction-spike patterns. Every term is
    # tapered to zero before the edge of the flux-defining aperture.
    radial = [(-r2 / (width**2)).exp() for width in (0.75, 1.5, 3.0, 6.0)]
    angular = [
        u.square() - v.square(),
        2 * u * v,
        u * (u.square() - 3 * v.square()),
        v * (3 * u.square() - v.square()),
        u.pow(6) - 15 * u.pow(4) * v.square() + 15 * u.square() * v.pow(4) - v.pow(6),
        6 * u.pow(5) * v - 20 * u.pow(3) * v.pow(3) + 6 * u * v.pow(5),
    ]
    gauge = torch.stack((torch.ones_like(x), u, v), -1)
    return gauge, weights, weights[..., None] * torch.stack((*radial, *angular), -1)


def correction_modes(base, pixels, sources):
    """Return the base response and modes orthogonal to flux and first moments."""
    axis = torch.arange(
        -APERTURE, APERTURE + 1, dtype=sources.dtype, device=sources.device
    )
    aperture_offsets = torch.cartesian_prod(axis, axis)
    aperture_offsets = aperture_offsets[
        aperture_offsets.square().sum(-1) <= APERTURE**2
    ]
    anchor = (sources + 0.5).floor()
    aperture_pixels = anchor[:, None] + aperture_offsets
    reference = base.pixel_fractions(aperture_pixels, sources[:, None])
    gauge, window, raw = _gauge_and_raw(aperture_pixels - sources[:, None])
    weighted_gauge = gauge.mT * reference[:, None, :]
    gram = weighted_gauge @ (window[..., None] * gauge)
    coefficient = torch.linalg.solve(gram, weighted_gauge @ raw)
    orthogonal = raw - (window[..., None] * gauge) @ coefficient
    # Bounds are determined over the whole discrete aperture. The same taper
    # vanishes outside it, which makes the L1 radius a global positivity bound.
    scale = orthogonal.abs().amax(dim=-2).clamp_min(torch.finfo(sources.dtype).eps)
    gauge, window, raw = _gauge_and_raw(pixels[:, None] - sources)
    projected = (
        raw - torch.einsum("nsk,skm->nsm", window[..., None] * gauge, coefficient)
    ) / scale
    base_pixels = base.pixel_fractions(pixels[:, None], sources)
    return base_pixels, projected


def _spatial(modes, positions):
    coords = (positions.clamp(0, 2047) / 2047) * 2 - 1
    return torch.cat(
        (modes, modes * coords[None, :, :1], modes * coords[None, :, 1:]), dim=-1
    )


@dataclass
class Design:
    baseline: np.ndarray
    relative: np.ndarray
    optics: np.ndarray | None
    target: np.ndarray
    pixel_var: np.ndarray
    xy: np.ndarray
    center: np.ndarray

    def matrix(self, coeff, *, raw=False, optical=False):
        nominal = self.optics if optical else self.baseline
        if nominal is None:
            raise ValueError("requested optical template is unavailable")
        model = nominal
        if coeff.size:
            model = model * (
                1 + np.einsum("nsk,k->ns", self.relative[..., : len(coeff)], coeff)
            )
        return model if raw else self.whiten(model)

    def whiten(self, values):
        std = np.sqrt(self.pixel_var)
        precision = 1 / self.pixel_var
        average = np.tensordot(precision / precision.sum(), values, axes=(0, 0))
        factor = std.reshape((-1,) + (1,) * (values.ndim - 1))
        return (values - average) / factor


def _optical_columns(model, sampling, xy, centers):
    # Crop the large published image symmetrically for the same finite ±24
    # offset support as the library. Keep the inner-aperture normalization.
    extent = min(model.shape[0] // 2, (24 + 2) * sampling)
    center_index = model.shape[0] // 2
    crop = model[
        center_index - extent : center_index + extent,
        center_index - extent : center_index + extent,
    ]
    output = np.zeros((len(xy), len(centers)))
    axis = np.arange(-24, 25)
    mask = (axis[:, None] ** 2 + axis**2) <= APERTURE**2
    for i, center in enumerate(centers):
        anchor = np.floor(center + 0.5).astype(int)
        a = pixel_response(crop, sampling, anchor[0] + axis, anchor[1] + axis, center)
        index = np.rint(xy).astype(int) - anchor + 24
        good = ((index >= 0) & (index < len(axis))).all(axis=1)
        output[good, i] = a[index[good, 1], index[good, 0]] / a[mask].sum()
    return output


def _design(stamp, transform, locations, library, optics=None):
    xy = stamp.pixel_xy[stamp.valid_mask]
    positions = transform(locations)
    base, modes = correction_modes(library, xy, positions)
    return Design(
        base.numpy(),
        _spatial(modes, positions).numpy(),
        _optical_columns(*optics, xy.numpy(), positions.numpy())
        if optics is not None
        else None,
        stamp.data[stamp.valid_mask].numpy(),
        stamp.variance[stamp.valid_mask].numpy(),
        xy.numpy(),
        transform(xy.new_zeros(2)).numpy(),
    )


def fit_flux(exposures, coeff, *, optical=False):
    design = np.concatenate([obs.matrix(coeff, optical=optical) for obs in exposures])
    target = np.concatenate([obs.whiten(obs.target) for obs in exposures])
    flux, error = nnls(design, target)
    return flux, float(error**2)


def _bounded_weights(gram, target, previous):
    """Minimize the coefficient quadratic on its L1 ball."""
    unconstrained = np.linalg.solve(gram, target)
    if np.abs(unconstrained).sum() <= MAX_RELATIVE_CHANGE:
        return unconstrained

    width = len(previous)
    scale = max(np.diag(gram).max(), np.abs(target).max())
    hessian, linear = gram / scale, target / scale

    def objective(split):
        coeff = split[:width] - split[width:]
        curvature = hessian @ coeff
        gradient = curvature - linear
        return float(coeff @ (0.5 * curvature - linear)), np.r_[gradient, -gradient]

    result = minimize(
        objective,
        np.r_[previous.clip(min=0), (-previous).clip(min=0)],
        jac=True,
        method="SLSQP",
        bounds=[(0.0, MAX_RELATIVE_CHANGE)] * (2 * width),
        constraints=[
            {
                "type": "ineq",
                "fun": lambda split: MAX_RELATIVE_CHANGE - split.sum(),
                "jac": lambda split: np.full_like(split, -1),
            }
        ],
        options={"ftol": 1e-12, "maxiter": 300},
    )
    coeff = result.x[:width] - result.x[width:]
    norm = np.abs(coeff).sum()
    if norm > MAX_RELATIVE_CHANGE + 1e-9 or not np.isfinite(coeff).all():
        raise RuntimeError("constrained PSF coefficient solve was infeasible")
    if norm > MAX_RELATIVE_CHANGE:
        coeff *= MAX_RELATIVE_CHANGE / norm
    gradient = hessian @ coeff - linear
    # The Frank-Wolfe dual gap bounds suboptimality on a convex quadratic.
    gap = float(gradient @ coeff + MAX_RELATIVE_CHANGE * np.abs(gradient).max())
    if gap > 1e-6:
        raise RuntimeError(
            f"constrained PSF coefficient gap {gap:.3g}: {result.message}"
        )
    return coeff


def learn(groups, width, *, rounds=ROUNDS, prior=None):
    prior = np.zeros(width) if prior is None else np.asarray(prior, dtype=float)
    if (
        prior.shape != (width,)
        or not np.isfinite(prior).all()
        or np.abs(prior).sum() > MAX_RELATIVE_CHANGE + 1e-9
    ):
        raise ValueError("prior must be a finite feasible PSF correction")
    coeff = prior.copy()
    trace = []

    def profile(value):
        fits = [fit_flux(group, value) for group in groups]
        difference = value - prior
        score = sum(loss for _, loss in fits) + RIDGE * float(difference @ difference)
        return fits, score

    fits, best = profile(coeff)
    trace.append(best)
    for _ in range(rounds):
        gram, target = RIDGE * np.eye(width), RIDGE * prior
        for group, (flux, _) in zip(groups, fits, strict=True):
            for obs in group:
                residual = obs.whiten(obs.target - obs.baseline @ flux)
                weighted_modes = np.einsum(
                    "ns,nsk,s->nk", obs.baseline, obs.relative[..., :width], flux
                )
                block = obs.whiten(weighted_modes)
                gram += block.T @ block
                target += block.T @ residual
        candidate = _bounded_weights(gram, target, coeff)
        candidate_fits, score = profile(candidate)
        if score >= best:
            break
        coeff, fits, best = candidate, candidate_fits, score
        trace.append(best)
    return coeff, trace


def _held_score(obs, coeff, flux, *, optical=False):
    prediction = obs.matrix(coeff, raw=True, optical=optical) @ flux
    residual = obs.target - prediction
    radius = np.linalg.norm(obs.xy - obs.center, axis=1)
    outer = radius > 7.5
    if not outer.any() or not (~outer).any():
        raise ValueError("held data must have separate score and sky pixels")
    sky = np.average(residual[outer], weights=1 / obs.pixel_var[outer])
    squares = (residual[~outer] - sky) ** 2
    return {
        "pixels": int((~outer).sum()),
        "ss_ujy2": float(squares.sum()),
        "chi2": float((squares / obs.pixel_var[~outer]).sum()),
    }


def _own_training_pixels(stamp, used):
    """Assign potentially overlapping native pixels to the first frozen patch."""
    coords = stamp.pixel_xy.long()
    key = coords[..., 1] * 2048 + coords[..., 0]
    keep = stamp.valid_mask & ~used[key]
    used[key[keep]] = True
    return replace(stamp, mask=keep)


def _lmc(ingestion, geometry, library, optics):
    report = json.loads(ingestion.read_bytes())
    phases = tuple(row["phase"] for row in report["records"])
    products = [row["archive_uri"] for row in report["records"]]
    protocol = report["transfer_protocol"]
    if (
        protocol["calibration"] != products[:5]
        or protocol["withheld"] != products[5:]
        or len(phases) != 7
    ):
        raise ValueError("expected the frozen five-calibration, two-withheld LMC split")
    frozen = json.loads(geometry.read_bytes())
    if frozen["ingestion_sha256"] != sha256(ingestion):
        raise ValueError("LMC centres must match the frozen ingestion")
    records, centers, fields, held = prepare_lmc_fields(
        ingestion,
        phases=phases,
        patch_count=LMC_PATCHES,
        detector_coordinates=True,
        centers_xy=frozen["centers_xy"],
        stamp_radius=HALO_RADIUS,
    )
    all_design, counts = [], []
    used = [torch.zeros(2048**2, dtype=torch.bool) for _ in phases[:5]]
    for i, (field, (remaining, _)) in enumerate(zip(fields, held, strict=True)):
        train = field.exposures(library)
        scene = _fit(train, halo_search(field.search_xy), HALO_CAP)
        location = scene.positions_xy
        if not len(location):
            raise ValueError(f"empty LMC training scene in patch {i}")
        rows = [(e.stamp, e.reference_to_detector) for e in train] + remaining
        all_design.append(
            [
                _design(
                    _core_stamp(s) if j >= 5 else _own_training_pixels(s, used[j]),
                    convert,
                    location,
                    library,
                    optics,
                )
                for j, (s, convert) in enumerate(rows)
            ]
        )
        counts.append(int(len(location)))
        print(f"LMC common scene {i} ({len(location)} sources)", flush=True)
    return records, centers, counts, all_design


def _m92(ingestion, source_file, library, optics):
    frozen = json.loads(source_file.read_bytes())
    if frozen["ingestion_sha256"] != sha256(ingestion):
        raise ValueError("M92 shared catalogue must match the evaluation images")
    centres = [p["first_dither_cutout_xy"] for p in frozen["patches"]]
    records, _, fields, held = prepare_lmc_fields(
        ingestion,
        phases=PHASES,
        patch_count=len(centres),
        detector_coordinates=True,
        centers_xy=centres,
        stamp_radius=HALO_RADIUS,
    )
    result = []
    for patch, field, (remaining, _) in zip(
        frozen["patches"], fields, held, strict=True
    ):
        exposures = field.exposures(library)
        transform = exposures[0].reference_to_detector
        probe = transform(
            torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
        )
        xys = probe.new_tensor(
            [
                x["native_xy_zero_based_by_dither"][0]
                for x in patch["methods"]["joint_halo"]["sources"]
            ]
        )
        locations = torch.linalg.solve(
            (probe[1:] - probe[0]).mT, (xys - probe[0]).mT
        ).mT
        rows = [(e.stamp, e.reference_to_detector) for e in exposures] + remaining
        result.append(
            [
                _design(
                    _core_stamp(s) if j >= 2 else s, convert, locations, library, optics
                )
                for j, (s, convert) in enumerate(rows)
            ]
        )
    return records, result


def _evaluate(groups, withheld, coeff, optical=False):
    fits = [fit_flux(group[:2], coeff, optical=optical) for group in groups]
    return {
        str(index): {
            "pooled": _pool(
                scores := [
                    _held_score(group[index], coeff, flux, optical=optical)
                    for group, (flux, _) in zip(groups, fits, strict=True)
                ]
            ),
            "patches": scores,
        }
        for index in withheld
    }


def measure(lmc, lmc_geometry, m92, source_file, library_path, optics_path):
    library = LibraryResponse(_response_tables(_load_table(library_path))[0])
    model, sampling, optical_identity = _reference(optics_path)
    lmc_records, centers, counts, lmc_groups = _lmc(
        lmc, lmc_geometry, library, (model, sampling)
    )
    m92_records, m92_groups = _m92(m92, source_file, library, (model, sampling))
    cases = {
        "library": (np.empty(0), [], False),
        "stsci_optics": (np.empty(0), [], True),
    }
    for count in LMC_FIT_COUNTS:
        for model, width in (("shared", MODE_COUNT), ("spatial", MODE_COUNT * 3)):
            coeff, trace = learn([group[:count] for group in lmc_groups], width)
            cases[f"{model}_{count}_exposures"] = coeff, trace, False
            print(f"learned {model} correction from {count} exposures", flush=True)
    return {
        "scope": "Train PSF only on LMC. Refit flux and backgrounds on two designated exposures per field at a common fixed catalogue. Predict native held dithers.",
        "subject": identify_subject(),
        "optical_identity": optical_identity,
        "lmc_ingestion_sha256": sha256(lmc),
        "lmc_geometry_sha256": sha256(lmc_geometry),
        "m92_ingestion_sha256": sha256(m92),
        "m92_scene_sha256": sha256(source_file),
        "library_sha256": sha256(library_path),
        "lmc_products": [r["archive_uri"] for r in lmc_records],
        "m92_products": [r["archive_uri"] for r in m92_records],
        "lmc_patch_xy": [x.tolist() for x in centers],
        "lmc_source_count": counts,
        "modes": MODE_COUNT,
        "ridge": RIDGE,
        "coefficient_solver": "L1-constrained quadratic with scaled dual-gap check",
        "max_relative_change": MAX_RELATIVE_CHANGE,
        "results": {
            name: {
                "weights": c.tolist(),
                "training_objective_history": t,
                "lmc": _evaluate(lmc_groups, (5, 6), c, optical=o),
                "m92": _evaluate(m92_groups, (2,), c, optical=o),
            }
            for name, (c, t, o) in cases.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lmc", "lmc-geometry", "m92", "m92-scene", "library", "optics", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    ns = parser.parse_args()
    result = measure(
        ns.lmc, ns.lmc_geometry, ns.m92, ns.m92_scene, ns.library, ns.optics
    )
    with ns.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
