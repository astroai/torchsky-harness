"""Paired native-pixel ePSF calibration and supplied-binary recovery on CPU.

Both methods see the same noiseless dithered standards, known standard-star
fluxes and initial centres. Each inferred response feeds the same two-source
least-squares fit with supplied approximate positions and an unknown sky level.
The synthetic circular Gaussian fixture tests sampling, interpolation and flux
conventions. It provides no estimate of real-field model error.
"""

from __future__ import annotations

import argparse
import hashlib
from importlib import metadata
import json
import math
from pathlib import Path
import re
from time import perf_counter

import numpy as np

CASE = "photutils-epsf-dithered-binary-v1"
SUBJECT_METHOD = "GaussianPixelResponse, fitted sigma"
INITIAL = [[7.25, 8.35], [9.34, 8.58]]
TRUTH = [[7.42, 8.19], [9.11, 8.74]]
FLUXES = [1000.0, 270.0]
# Engineering tolerances for the noiseless, known-binary Gaussian fixture.
LIMITS = {
    "flux_ratio_fractional_bias": 0.05,
    "separation_bias_pix": 0.05,
    "max_centroid_error_pix": 0.05,
}


def _fixture():
    yy, xx = np.indices((17, 17), dtype=float)
    xy = np.stack([xx, yy], axis=-1)
    # Independent quadrature of the continuous density over a unit-square pixel.
    nodes, weights = np.polynomial.legendre.leggauss(16)
    sigma = 0.85

    def integrated_profile(center):
        offsets = xy - center
        density = np.exp(-0.5 * ((offsets[..., None] + nodes * 0.5) / sigma) ** 2)
        integral = (density @ weights) / (2 * np.sqrt(2 * np.pi) * sigma)
        return integral.prod(axis=-1)

    phases = (np.arange(4) + 0.5) / 4 - 0.5
    centers = 8 + np.array([(x, y) for x in phases for y in phases])
    standards = np.stack([integrated_profile(center) for center in centers])
    truth = np.array(TRUTH)
    fluxes = np.array(FLUXES)
    image = 3.0 + sum(
        f * integrated_profile(c) for f, c in zip(fluxes, truth, strict=True)
    )
    return xy, centers, standards, truth, fluxes, image


def _torchsky_fit(xy, centers, standards):
    import torch
    from scipy.optimize import minimize_scalar
    from torchsky.map.operators.epsf import GaussianPixelResponse

    grid = torch.from_numpy(xy)
    offsets = grid[None] - torch.from_numpy(centers)[:, None, None, :]
    reference = torch.from_numpy(standards)

    def loss(sigma):
        response = GaussianPixelResponse(torch.tensor(sigma, dtype=torch.float64))
        return float(torch.sum((response(offsets) - reference) ** 2))

    fit = minimize_scalar(
        loss, bounds=(0.3, 2.5), method="bounded", options={"xatol": 1e-10}
    )
    if not fit.success:
        raise RuntimeError(f"torchsky calibration failed: {fit.message}")
    response = GaussianPixelResponse(torch.tensor(fit.x, dtype=torch.float64))
    return lambda center: response(grid - torch.from_numpy(center)).numpy()


def _photutils_fit(xy, centers, standards):
    from photutils.psf import EPSFBuilder, EPSFStar, EPSFStars

    stars = EPSFStars(
        [
            EPSFStar(stamp, cutout_center=center, flux=1.0)
            for center, stamp in zip(centers, standards, strict=True)
        ]
    )
    builder = EPSFBuilder(oversampling=4, maxiters=10, progress_bar=False)
    epsf, _ = builder(stars)
    return lambda center: epsf.evaluate(xy[..., 0], xy[..., 1], 1.0, *center)


def _recover_pair(profile, image, initial_xy):
    from scipy.optimize import least_squares

    def solve(positions):
        columns = [profile(center).ravel() for center in positions.reshape(2, 2)]
        design = np.column_stack([*columns, np.ones(image.size)])
        coeff, _, rank, _ = np.linalg.lstsq(design, image.ravel(), rcond=None)
        if rank != design.shape[1]:
            raise ValueError("Binary and sky templates are rank deficient")
        return coeff, design @ coeff - image.ravel()

    fit = least_squares(lambda x: solve(x)[1], initial_xy.ravel())
    if not fit.success:
        raise RuntimeError(f"Binary fit failed: {fit.message}")
    coefficients, residual = solve(fit.x)
    return fit.x.reshape(2, 2), coefficients[:2], residual


def run_case():
    import photutils
    from photutils.psf import EPSFBuilder  # noqa: F401 -- exclude import latency from timers
    from scipy.optimize import minimize_scalar  # noqa: F401
    from torchsky.map.operators.epsf import GaussianPixelResponse  # noqa: F401
    from torchsky_harness.subject import identify_subject

    xy, centers, standards, truth, fluxes, image = _fixture()
    initial_xy = np.array(INITIAL)
    digest = hashlib.sha256()
    for data in (xy, centers, standards, truth, fluxes, image, initial_xy):
        digest.update(data.astype("<f8").tobytes())
    subject = identify_subject()
    fixture_hash = digest.hexdigest()
    results = {}
    for name, calibrate in (("torchsky", _torchsky_fit), ("photutils", _photutils_fit)):
        start = perf_counter()
        profile = calibrate(xy, centers, standards)
        calibrated = perf_counter()
        measured, flux, residual = _recover_pair(profile, image, initial_xy)
        finished = perf_counter()
        true_separation = np.linalg.norm(truth[0] - truth[1])
        separation_bias = np.linalg.norm(measured[0] - measured[1]) - true_separation
        ratio_bias = (flux[1] / flux[0]) / (fluxes[1] / fluxes[0]) - 1
        results[name] = {
            "fixture_sha256": fixture_hash,
            "centers_xy_pix": measured.tolist(),
            "flux_electrons": flux.tolist(),
            "separation_bias_pix": float(separation_bias),
            "flux_ratio_fractional_bias": float(ratio_bias),
            "max_centroid_error_pix": float(
                np.linalg.norm(measured - truth, axis=1).max()
            ),
            "pixel_rms_electrons": float(np.sqrt(np.mean(residual**2))),
            "calibration_ms": (calibrated - start) * 1000,
            "binary_fit_ms": (finished - calibrated) * 1000,
        }
    passed = all(
        abs(row[key]) <= limit
        for row in results.values()
        for key, limit in LIMITS.items()
    )
    return {
        "case": CASE,
        "status": "OK" if passed else "FAILED",
        "subject": subject,
        "peer": {
            "name": "photutils",
            "version": metadata.version("photutils"),
            "import_path": str(Path(photutils.__file__).resolve()),
            "method": "EPSFBuilder",
        },
        "subject_method": SUBJECT_METHOD,
        "fixture": {
            "sha256": fixture_hash,
            "shape": list(image.shape),
            "calibration_stars": len(centers),
            "truth_xy_pix": truth.tolist(),
            "truth_flux_electrons": fluxes.tolist(),
            "initial_xy_pix": initial_xy.tolist(),
            "sky_electrons_per_pixel": 3.0,
        },
        "absolute_error_limits": LIMITS.copy(),
        "results": results,
    }


def load_measured_scorecard(path: Path) -> dict:
    """Validate this bounded case offline, including its originally declared gates."""
    card = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        if card["case"] != CASE or card["subject_method"] != SUBJECT_METHOD:
            raise ValueError("Unexpected benchmark or subject method")
        subject, peer = card["subject"], card["peer"]
        if (subject["distribution"], peer["name"], peer["method"]) != (
            "torchsky",
            "photutils",
            "EPSFBuilder",
        ):
            raise ValueError("Unexpected ePSF comparator identity")
        for identity, package in ((subject, "torchsky"), (peer, "photutils")):
            package_path = Path(identity["import_path"])
            if (
                not package_path.is_absolute()
                or package_path.name != "__init__.py"
                or package_path.parent.name != package
                or not isinstance(identity["version"], str)
                or not identity["version"].strip()
            ):
                raise ValueError(f"Incomplete {package} import identity")
        fixture = card["fixture"]
        if not all(
            re.fullmatch("[0-9a-f]{64}", value)
            for value in (subject["package_content_sha256"], fixture["sha256"])
        ):
            raise ValueError("Invalid fixture or subject digest")
        if (
            fixture["shape"] != [17, 17]
            or fixture["calibration_stars"] != 16
            or fixture["truth_xy_pix"] != TRUTH
            or fixture["truth_flux_electrons"] != FLUXES
            or fixture["initial_xy_pix"] != INITIAL
            or fixture["sky_electrons_per_pixel"] != 3
        ):
            raise ValueError("Unexpected binary calibration or measurement fixture")
        if card["absolute_error_limits"] != LIMITS or card["status"] != "OK":
            raise ValueError("Missing original tolerances or successful run status")
        if set(card["results"]) != {"torchsky", "photutils"}:
            raise ValueError("Exactly two measured competitors are required")
        for row in card["results"].values():
            if row["fixture_sha256"] != fixture["sha256"]:
                raise ValueError("Competitors used different fixtures")
            for key in (
                *LIMITS,
                "pixel_rms_electrons",
                "calibration_ms",
                "binary_fit_ms",
            ):
                if type(row[key]) not in (int, float) or not math.isfinite(row[key]):
                    raise ValueError(f"Invalid metric {key}")
            if (
                row["pixel_rms_electrons"] < 0
                or min(row["binary_fit_ms"], row["calibration_ms"]) <= 0
            ):
                raise ValueError("Invalid pixel RMS or measured duration")
            positions = np.array(row["centers_xy_pix"])
            flux = np.array(row["flux_electrons"])
            if (
                positions.shape != (2, 2)
                or flux.shape != (2,)
                or positions.dtype.kind not in "if"
                or flux.dtype.kind not in "if"
                or not np.isfinite(positions).all()
                or not np.isfinite(flux).all()
                or min(flux) <= 0
            ):
                raise ValueError("Invalid fitted binary position or flux")
            observed = {
                "separation_bias_pix": math.dist(*positions) - math.dist(*TRUTH),
                "flux_ratio_fractional_bias": (flux[1] / flux[0])
                / (FLUXES[1] / FLUXES[0])
                - 1,
                "max_centroid_error_pix": max(
                    math.dist(c, t) for c, t in zip(positions, TRUTH, strict=True)
                ),
            }
            for key, value in observed.items():
                if (
                    not math.isclose(row[key], value, abs_tol=1e-12)
                    or abs(row[key]) > LIMITS[key]
                    or abs(value) > LIMITS[key]
                ):
                    raise ValueError(
                        f"Inconsistent or failed science measurement: {key}"
                    )
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f"Malformed photutils ePSF scorecard: {exc}") from exc
    return {
        "case": CASE,
        "status": card["status"],
        "fixture_sha256": fixture["sha256"],
        "subject_version": subject["version"],
        "subject_package_sha256": subject["package_content_sha256"],
        "peer_version": peer["version"],
        "results": card["results"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    result = run_case()
    payload = json.dumps(result, indent=2, allow_nan=False)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0 if result["status"] == "OK" else 1


if __name__ == "__main__":
    raise SystemExit(main())
