"""Compare native PSFs on every detector of a calibrated MegaCam exposure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from time import perf_counter
import warnings

from astropy.wcs import WCS, FITSFixedWarning
import numpy as np
from scipy.spatial import cKDTree
import torch
import torchfits
from torchsky.map.operators.empirical_psf import EmpiricalNeuralPSF
from torchsky_harness.subject import identify_subject, sha256

from .bench_psf_weak_lensing import _adaptive_shapes

SIZE = 17
RADIUS = SIZE // 2
CCD_IDS = tuple(f"ccd{i:02d}" for i in range(40))
FOCAL_SIZE = np.array([23219.0, 19354.0])
XY = np.moveaxis(np.indices((SIZE, SIZE), dtype=float)[::-1], 0, -1).copy()
STEPS = 120
MAX_PER_QUADRANT = 30
METHODS = ("piff", "photutils_epsf", "physical_gaussian", "empirical", "hybrid")
ACCURACY_METHODS = (
    "photutils_epsf",
    "piff",
    "empirical",
    "empirical_extended",
    "hierarchical_core",
    "hierarchical_wings",
)
ABLATION_ARMS = {
    "pooled_core": {},
    "pooled_wings": {"wings": True},
    "detector_core": {"detector_offsets": True},
    "detector_wings": {"detector_offsets": True, "wings": True},
    "detector_wings_sky": {"detector_offsets": True, "wings": True, "sky_anchor": True},
    "detector_wings_centres": {
        "detector_offsets": True,
        "wings": True,
        "refine_centres": True,
    },
    "detector_wings_sky_centres": {
        "detector_offsets": True,
        "wings": True,
        "sky_anchor": True,
        "refine_centres": True,
    },
    "detector_wings_sky_centres_robust": {
        "detector_offsets": True,
        "wings": True,
        "sky_anchor": True,
        "refine_centres": True,
        "robust": True,
    },
}
ABLATION_PEERS = ("photutils_epsf", "piff", "mccd", "empirical_extended")
RHO1_BINS_PX = np.array([0, 100, 250, 500, 1000, 2000, 4000, 8000, 16000, 32000])


def section(card):
    values = re.fullmatch(r"\[(\d+):(\d+),(\d+):(\d+)\]", str(card).strip())
    if not values:
        raise ValueError(f"invalid FITS image section {card!r}")
    return np.array(values.groups(), dtype=int).reshape(2, 2).T - 1


def focal_geometry(header):
    detector, active = section(header["DETSEC"]), section(header["DATASEC"])
    sign = np.sign(detector[1] - detector[0])
    if not np.array_equal(abs(detector[1] - detector[0]), active[1] - active[0]):
        raise ValueError("CCD data and focal-plane sections disagree")
    return detector[0], sign, active


def partition(records):
    """Reserve every fourth star in each chip quadrant after deterministic sorting."""
    training, reserved = [], []
    for chip in CCD_IDS:
        rows = [item for item in records if item["ccd"] == chip]
        for region in range(4):
            group = sorted(
                (item for item in rows if item["quadrant"] == region),
                key=lambda item: (item["gmag"], item["id"]),
            )[:MAX_PER_QUADRANT]
            for index, item in enumerate(group):
                (reserved if index % 4 == 0 else training).append(item)
    counts = {
        chip: [
            sum(row["ccd"] == chip for row in subset) for subset in (training, reserved)
        ]
        for chip in CCD_IDS
    }
    if bad := {chip: n for chip, n in counts.items() if min(n) == 0}:
        raise ValueError(f"empty required CCD split {bad}")
    return training, reserved, counts


def validate_coverage(records, estimates):
    ids = [row["id"] for row in records]
    if len(set(ids)) != len(ids) or {row["ccd"] for row in records} != set(CCD_IDS):
        raise ValueError(
            "reserved split must cover all 40 science CCDs with unique stars"
        )
    for name, prediction in estimates.items():
        if prediction.keys() != set(ids):
            raise ValueError(f"{name} does not predict every reserved star")


def _blank_sky(pixels, centre, active, catalog):
    """Estimate background off the fit stamp and account for sector variation."""
    radius = 40
    lower = np.maximum(active[0], np.floor(centre).astype(int) - radius)
    upper = np.minimum(active[1], np.ceil(centre).astype(int) + radius)
    x, y = lower
    xx, yy = upper
    values = pixels[y : yy + 1, x : xx + 1]
    offset_y, offset_x = np.ogrid[y : yy + 1, x : xx + 1]
    dy, dx = offset_y - centre[1], offset_x - centre[0]
    distance = np.hypot(dx, dy)
    use = (distance >= 24) & (distance <= radius) & np.isfinite(values) & (values != 0)
    coords = np.column_stack(
        (
            np.broadcast_to(offset_x, values.shape)[use],
            np.broadcast_to(offset_y, values.shape)[use],
        )
    )
    clear = catalog.query(coords, k=1)[0] >= 10
    blank = values[use][clear].astype(np.float64)
    sectors = (
        np.floor(
            np.arctan2(coords[clear, 1] - centre[1], coords[clear, 0] - centre[0])
            * (4 / np.pi)
        ).astype(np.int64)
        % 8
    )
    occupied, counts = np.unique(sectors, return_counts=True)
    if len(blank) < 256 or np.count_nonzero(counts >= 32) < 4:
        return None
    position = float(np.median(blank))
    sigma = max(1.0, 1.4826 * np.median(np.abs(blank - position)))
    leave_one = np.array([np.median(blank[sectors != item]) for item in occupied])
    between_sectors = (len(occupied) - 1) * np.square(
        leave_one - leave_one.mean()
    ).mean()
    return position, float(max(np.pi * sigma**2 / (2 * len(blank)), between_sectors))


def extract_stars(image, gaia_path, *, measure_blank_sky=False):
    stars = np.genfromtxt(
        gaia_path, delimiter=",", names=True, dtype=None, encoding="utf8"
    )
    primary = torchfits.read_header(str(image), 0)
    if int(primary["NEXTEND"]) != len(CCD_IDS):
        raise ValueError("exposure does not have 40 CCD image extensions")
    delta_year = (float(primary["MJD-OBS"]) - 57388.5) / 365.25
    ra = stars["ra"] + np.nan_to_num(stars["pmra"]) * delta_year / (
        3.6e6 * np.cos(np.deg2rad(stars["dec"]))
    )
    dec = stars["dec"] + np.nan_to_num(stars["pmdec"]) * delta_year / 3.6e6
    records, detectors = [], {}
    for index, chip in enumerate(CCD_IDS, start=1):
        pixels, header = torchfits.read(str(image), hdu=index, return_header=True)
        header = dict(header)
        # Tile-compressed archives report EXTNAME=COMPRESSED_IMAGE through
        # CFITSIO. The original amplifier identifiers survive compression.
        amplifier = re.fullmatch(
            r"(\d\d)a\s*\+\s*(\d\d)b", str(header["AMPNAME"]).strip()
        )
        extension = str(header["EXTNAME"]).strip().lower()
        if extension != chip and (
            extension != "compressed_image"
            or amplifier is None
            or amplifier.groups() != (chip[-2:],) * 2
        ):
            raise ValueError(f"expected detector {chip} in HDU {index}")
        origin, sign, active = focal_geometry(header)
        pixels = pixels.numpy().astype(np.float32, copy=False)
        if str(header.get("ASTCAT", "")).lower().find("gaia") >= 0:
            header["RADESYS"] = "ICRS"
        if "PV1_1" in header:
            header.update(CTYPE1="RA---TPV", CTYPE2="DEC--TPV")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)
            ccd_wcs = WCS(header, relax=True).celestial
        predicted = ccd_wcs.all_world2pix(np.column_stack((ra, dec)), 0, quiet=True)
        inside = (
            (predicted >= active[0] + RADIUS + 3)
            & (predicted <= active[1] - RADIUS - 3)
        ).all(-1)
        local_indices = np.flatnonzero(inside)
        local = predicted[inside]
        if not len(local):
            raise ValueError(f"no Gaia sources on {chip}")
        isolation = cKDTree(local).query(local, k=2)[0][:, 1]
        if measure_blank_sky:
            footprint = ((predicted >= active[0]) & (predicted <= active[1])).all(-1)
            catalog = cKDTree(predicted[footprint])
        seen = len(records)
        for row, approx, neighbour in zip(
            stars[local_indices], local, isolation, strict=True
        ):
            if neighbour < SIZE or not np.isfinite(row["bp_rp"]):
                continue
            anchor = np.rint(approx).astype(int)
            x, y = anchor
            stamp = pixels[
                y - RADIUS : y + RADIUS + 1, x - RADIUS : x + RADIUS + 1
            ].copy()
            if (
                not np.isfinite(stamp).all()
                or np.any(stamp == 0)
                or stamp.max() > 0.8 * float(header["SATURATE"])
            ):
                continue
            outer = np.linalg.norm(XY - RADIUS, axis=-1) >= 7
            background = np.median(stamp[outer])
            net = stamp - background
            rms = max(1.0, 1.4826 * np.median(np.abs(net[outer])))
            center = approx - anchor + RADIUS
            for _ in range(8):
                offset = XY - center
                weight = np.exp(-np.square(offset).sum(-1) / 8) * net
                if weight.sum() <= 0:
                    break
                center = (
                    center + 2 * np.einsum("ij,ijc->c", weight, offset) / weight.sum()
                )
            if (
                np.linalg.norm(center - (approx - anchor + RADIUS)) > 2
                or net.max() < 15 * rms
            ):
                continue
            core = np.linalg.norm(XY - center, axis=-1) <= 6
            flux = float(net[core].sum())
            if flux <= 50 * rms * np.sqrt(core.sum()):
                continue
            native = anchor + center - RADIUS
            focal = origin + sign * (native - active[0])
            q = (2 * native > active.sum(axis=0)).astype(int)
            if sign[0] < 0:
                net = net[:, ::-1]
            if sign[1] < 0:
                net = net[::-1, :]
            fractional_center = RADIUS + sign * (center - RADIUS)
            variance = (rms**2 + np.maximum(net, 0) / float(header["GAIN"])) / flux**2
            aperture = np.linalg.norm(XY - fractional_center, axis=-1) <= 6
            sky_anchor = None
            if (
                measure_blank_sky
                and (blank := _blank_sky(pixels, native, active, catalog)) is not None
            ):
                blank_background, blank_variance = blank
                sky_anchor = (
                    (blank_background - float(background)) / flux,
                    blank_variance / flux**2,
                )
            records.append(
                {
                    "id": str(row["source_id"]),
                    "ccd": chip,
                    "quadrant": int(q[0] + 2 * q[1]),
                    "focal": focal,
                    "centre": fractional_center,
                    "stamp": net / flux,
                    "variance": variance,
                    "colour": float(row["bp_rp"]),
                    "gmag": float(row["phot_g_mean_mag"]),
                    "snr": float(1 / np.sqrt(variance[aperture].sum())),
                    "neighbour_px": float(neighbour),
                    **({"sky_anchor": sky_anchor} if measure_blank_sky else {}),
                    "edge_px": float(
                        np.min(np.minimum(native - active[0], active[1] - native))
                    ),
                }
            )
        detectors[chip] = {
            "physical_ccd": header["CCDNAME"],
            "detsec": header["DETSEC"],
            "datasec": header["DATASEC"],
            "gaia_in_footprint": len(local),
            "quality_selected": len(records) - seen,
        }
        print(chip, detectors[chip], flush=True)
    if len({row["physical_ccd"] for row in detectors.values()}) != len(CCD_IDS):
        raise ValueError("mosaic contains repeated physical CCDs")
    return records, detectors


def piff_fit(training, reserved, piff, galsim):
    def as_stars(rows, data):
        stars = []
        for row in rows:
            focal = row["focal"]
            stamp = galsim.ImageD(
                row["stamp"].copy() if data else np.zeros((SIZE, SIZE)), scale=1
            )
            center = galsim.PositionD(*(row["centre"] + 1))
            weight = galsim.ImageD(
                np.reciprocal(row["variance"]).astype(float), scale=1
            )
            props = {
                "chipnum": 0,
                "trust_pos": True,
                "colour": row["colour"],
                "fx": float(focal[0] / FOCAL_SIZE[0]),
                "fy": float(focal[1] / FOCAL_SIZE[1]),
            }
            stars.append(
                piff.Star(
                    piff.StarData(stamp, center, weight=weight, properties=props),
                    piff.StarFit(None),
                )
            )
        return stars

    model = piff.SimplePSF(
        piff.PixelGrid(scale=0.7, size=19, interp=galsim.Lanczos(3), centered=True),
        piff.BasisPolynomial(
            order=(2, 2, 1), max_order=2, keys=("fx", "fy", "colour"), solver="cpp"
        ),
        max_iter=10,
    )
    model.set_context({0: galsim.PixelScale(1)}, None)
    model.fit(as_stars(training, True))
    reserve = model.interpolateStarList(as_stars(reserved, False))
    return [model.drawStar(star).image.array.copy() for star in reserve], {
        "iterations": model.niter
    }


def fit_photutils(training, reserved):
    from photutils.psf import EPSFBuilder, EPSFStar, EPSFStars

    result = {}
    fallback = []

    def fit(rows):
        stars = []
        for row in rows:
            star = EPSFStar(
                row["stamp"], weights=1 / row["variance"], cutout_center=row["centre"]
            )
            star.flux = 1.0
            stars.append(star)
        return EPSFBuilder(oversampling=2, maxiters=5, progress_bar=False)(
            EPSFStars(stars)
        )[0]

    for chip in CCD_IDS:
        sample = [row for row in training if row["ccd"] == chip]
        if len(sample) < 6:
            fallback.append(chip)
            sample = training
        model = fit(sample)
        for row in reserved:
            if row["ccd"] == chip:
                result[row["id"]] = model.evaluate(
                    *np.moveaxis(XY, -1, 0), 1.0, *row["centre"]
                )
    return [result[row["id"]] for row in reserved], {
        "pooled_calibration_fallback_ccds": fallback
    }


def fit_tensor(training, reserved, method, *, device="cpu", extended_steps=360):
    # All arms share the profiled flux/background loss and matched pixels.
    torch.manual_seed(30514)
    hierarchical = method.startswith("hierarchical_")
    use_gaussian = method in ("physical_gaussian", "hybrid")
    use_wings = method == "hierarchical_wings"
    steps = extended_steps if hierarchical or method == "empirical_extended" else STEPS
    neural = EmpiricalNeuralPSF(
        knot_shape=(23, 23),
        oversampling=2,
        hidden_features=24,
        condition_features=3 if hierarchical else len(CCD_IDS) + 3,
        **(
            {"detector_count": len(CCD_IDS), "initial_core_sigma": 1.5}
            if hierarchical
            else {}
        ),
        **(
            {
                "wing_knot_shape": (7, 7),
                "wing_knot_spacing": 2.5,
                "initial_wing_fraction": 0.03,
            }
            if use_wings
            else {}
        ),
    ).to(device)
    # Width calibration is a low-order shared optical/seeing baseline on the
    # focal plane, including one colour term and smooth field variation.
    width_model = torch.nn.Linear(7, 2).to(device)
    with torch.no_grad():
        width_model.weight.zero_()
        width_model.bias.fill_(0.44)

    def arrays(rows):
        focal = torch.tensor(
            np.stack([row["focal"] for row in rows]) / FOCAL_SIZE * 2 - 1,
            dtype=torch.float32,
        )
        colour = torch.tensor(
            [(row["colour"] - 1.1) / 1.5 for row in rows], dtype=torch.float32
        )
        chips = torch.tensor([CCD_IDS.index(row["ccd"]) for row in rows])
        condition = torch.cat((focal, colour[:, None]), -1)
        if not hierarchical:
            condition = torch.cat(
                (condition, torch.nn.functional.one_hot(chips, len(CCD_IDS)).float()),
                -1,
            )
        features = torch.cat(
            (
                focal,
                focal.square(),
                focal.prod(-1)[:, None],
                colour[:, None],
                colour.square()[:, None],
            ),
            -1,
        )
        local = torch.tensor(
            np.stack([row["centre"] for row in rows]), dtype=torch.float32
        )
        data = torch.tensor(
            np.stack([row["stamp"] for row in rows]), dtype=torch.float32
        )
        weights = 1 / torch.tensor(
            np.stack([row["variance"] for row in rows]), dtype=torch.float32
        )
        return tuple(
            tensor.to(device)
            for tensor in (condition, features, local, chips, data, weights)
        )

    pixels = torch.as_tensor(XY, dtype=torch.float32, device=device)

    def render(condition, features, local, chips):
        estimates = []
        if use_gaussian:
            delta = pixels - local[:, None, None, :]
            sigma = width_model(features).exp()[:, None, None, :]
            scale = sigma * np.sqrt(2)
            estimates.append(
                (
                    0.5
                    * (
                        torch.erf((delta + 0.5) / scale)
                        - torch.erf((delta - 0.5) / scale)
                    )
                ).prod(-1)
            )
        if method != "physical_gaussian":
            # The MLP sees position via its condition values. Offset coordinates
            # stay in native pixels and are integrated once by the spline model.
            estimates.append(
                neural(
                    pixels,
                    local[:, None, None, :],
                    condition=condition[:, None, None, :],
                    **(
                        {"detector_index": chips[:, None, None]} if hierarchical else {}
                    ),
                )
            )
        return torch.stack(estimates).mean(0)

    params = list(width_model.parameters()) + list(neural.parameters())
    optimizer = torch.optim.Adam(params, lr=0.016)
    data = arrays(training)
    generator = torch.Generator().manual_seed(2431)
    detector_penalty = 1e-7 if hierarchical else 0.0
    for _ in range(steps):
        indices = torch.randperm(len(training), generator=generator)[:64]
        condition, features, local, chips, stamp, weights = (a[indices] for a in data)
        profile = render(condition, features, local, chips)
        normalized = weights / weights.sum((-2, -1), keepdim=True)
        dt = stamp - (normalized * stamp).sum((-2, -1), keepdim=True)
        pt = profile - (normalized * profile).sum((-2, -1), keepdim=True)
        flux = (
            (normalized * dt * pt).sum((-2, -1))
            / (normalized * pt.square()).sum((-2, -1))
        ).clamp_min(0)
        loss = (
            (normalized * (dt - flux[:, None, None] * pt).square()).sum((-2, -1)).mean()
        )
        optimizer.zero_grad()
        objective = loss
        if hierarchical:
            objective = loss + detector_penalty * neural.detector_deviation_penalty()
        objective.backward()
        optimizer.step()
    with torch.no_grad():
        new = arrays(reserved)
        output = [
            render(*a).cpu().numpy()
            for a in zip(*(t.split(64) for t in new[:4]), strict=True)
        ]
    return np.concatenate(output), {
        "steps": steps,
        "device": device,
        "detector_penalty": detector_penalty,
        "wing_grid": [7, 7, 2.5] if use_wings else None,
        "calibration_loss": float(loss.detach()),
    }


def shape_errors(observed, predicted, galsim):
    trace, e, fourth = _adaptive_shapes(galsim, (observed, predicted))
    difference = e[1] - e[0]
    return [
        float(trace[1] / trace[0] - 1),
        float(difference.real),
        float(difference.imag),
        float(fourth[1] - fourth[0]),
    ]


def rho1_by_pair_type(rows, star_residuals):
    """Measure spin-two residual correlations within and across CCDs."""
    xy = np.stack([row["focal"] for row in rows])
    chips = np.array([row["ccd"] for row in rows])
    e = np.array([star_residuals[row["id"]][1:3] for row in rows])
    left, right = np.triu_indices(len(rows), 1)
    distance = np.linalg.norm(xy[left] - xy[right], axis=1)
    bins = np.searchsorted(RHO1_BINS_PX, distance, side="right") - 1
    values = np.einsum("ij,ij->i", e[left], e[right])
    same = chips[left] == chips[right]
    output = {}
    for name, relation in (("within_ccd", same), ("across_ccds", ~same)):
        counts = np.bincount(bins[relation], minlength=len(RHO1_BINS_PX) - 1)
        sums = np.bincount(
            bins[relation], weights=values[relation], minlength=len(counts)
        )
        output[name] = [
            {
                "distance_px": [int(lo), int(hi)],
                "pairs": int(n),
                "rho1": float(total / n) if n else None,
            }
            for lo, hi, n, total in zip(
                RHO1_BINS_PX[:-1], RHO1_BINS_PX[1:], counts, sums, strict=True
            )
        ]
    return output


def summarize(rows, predictions, galsim):
    validate_coverage(rows, predictions)
    metrics = {}
    for name, values in predictions.items():
        measured = {chip: [] for chip in CCD_IDS}
        failures = {chip: [] for chip in CCD_IDS}
        star_residuals = {}
        for row in rows:
            try:
                errors = shape_errors(row["stamp"], values[row["id"]], galsim)
                if not np.isfinite(errors).all():
                    raise ValueError("nonfinite adaptive moment")
                measured[row["ccd"]].append(errors)
                star_residuals[row["id"]] = errors
            except (ValueError, RuntimeError) as exc:
                failures[row["ccd"]].append({"star_id": row["id"], "reason": str(exc)})
        by_ccd = {
            chip: {
                "scored": len(measured[chip]),
                "failed": failures[chip],
                "rms": np.sqrt(np.square(measured[chip]).mean(axis=0)).tolist()
                if measured[chip]
                else None,
            }
            for chip in CCD_IDS
        }
        complete = all(not failures[chip] and measured[chip] for chip in CCD_IDS)
        metrics[name] = {
            "full_focal_plane_complete": complete,
            "by_ccd": by_ccd,
            "star_residuals": star_residuals,
            "rho1": rho1_by_pair_type(rows, star_residuals) if complete else None,
            "equal_ccd_rms": np.sqrt(
                np.square([m["rms"] for m in by_ccd.values()]).mean(axis=0)
            ).tolist()
            if complete
            else None,
            "worst_ccd_rms": np.max(
                [m["rms"] for m in by_ccd.values()], axis=0
            ).tolist()
            if complete
            else None,
        }
    return metrics


def _matched_shape_support(rows, predictions, metrics, galsim):
    common = set.intersection(
        *(set(metric["star_residuals"]) for metric in metrics.values())
    )
    selected = [row for row in rows if row["id"] in common]
    by_ccd = {chip: sum(row["ccd"] == chip for row in selected) for chip in CCD_IDS}
    if min(by_ccd.values()) == 0:
        raise ValueError("measurable comparison support is missing a science CCD")
    result = summarize(
        selected,
        {
            method: {key: estimates[key] for key in common}
            for method, estimates in predictions.items()
        },
        galsim,
    )
    return {
        "star_count": len(common),
        "excluded_ids": sorted({row["id"] for row in rows} - common),
        "by_ccd": by_ccd,
        "metrics": result,
    }


def _full_plane_shape_methods(rows, metrics, priority):
    chip_of = {row["id"]: row["ccd"] for row in rows}
    common = set(chip_of)
    selected, excluded = [], {}
    for method in priority:
        if method not in metrics:
            continue
        support = common.intersection(metrics[method]["star_residuals"])
        missing = sorted(set(CCD_IDS) - {chip_of[star] for star in support})
        if missing:
            excluded[method] = missing
        else:
            selected.append(method)
            common = support
    return selected, excluded


def _shape_strata(training, rows, metrics):
    thresholds = {
        "snr": float(np.median([row["snr"] for row in training])),
        "neighbour_px": float(np.median([row["neighbour_px"] for row in training])),
        "edge_px": 150.0,
        "peak_pixel_phase": 0.25,
    }
    fields = {
        **{
            key: np.array([row[key] for row in rows])
            for key in ("snr", "neighbour_px", "edge_px")
        },
        "peak_pixel_phase": np.array(
            [np.abs(row["centre"] - np.rint(row["centre"])).max() for row in rows]
        ),
    }
    strata = {}
    for field, values in fields.items():
        for label, mask in (
            ("low", values < thresholds[field]),
            ("high", values >= thresholds[field]),
        ):
            ids = [row["id"] for row, keep in zip(rows, mask, strict=True) if keep]
            if not ids:
                continue
            strata[f"{field}_{label}"] = {
                "stars": len(ids),
                "rms": {
                    method: np.sqrt(
                        np.square([metric["star_residuals"][id_] for id_ in ids]).mean(
                            axis=0
                        )
                    ).tolist()
                    for method, metric in metrics.items()
                },
            }
    return {"thresholds": thresholds, "strata": strata}


def forced_companion_error(row, prediction, axis, separation):
    """Aperture-flux response to adding a translated native holdout stamp."""
    aperture = np.linalg.norm(XY - row["centre"], axis=-1) <= 6
    observed = np.where(aperture, row["stamp"], 0.0)
    predicted = np.where(aperture, prediction, 0.0)
    if min(observed.sum(), predicted.sum()) <= 0:
        raise ValueError("expected positive aperture integrals")
    observed /= observed.sum()
    predicted /= predicted.sum()

    def shift(stamp):
        shifted = np.roll(stamp, separation, axis=axis)
        np.moveaxis(shifted, axis, 0)[:separation] = 0.0
        return shifted

    # Fixed weights and a linear solver make this identical to the change in
    # fitted companion flux between the injected and original native images.
    design = np.column_stack(
        (predicted.ravel(), shift(predicted).ravel(), np.ones(SIZE**2))
    )
    weight = np.reciprocal(np.sqrt(row["variance"].ravel()))
    coefficients, _, rank, _ = np.linalg.lstsq(
        design * weight[:, None], shift(observed).ravel() * weight, rcond=None
    )
    if rank != design.shape[1]:
        raise ValueError("forced blend cannot separate the companion flux")
    return float(coefficients[1] - 1)


def _forced_companions(rows, predictions):
    held = [row for row in rows if row["snr"] >= 100]
    support = {chip: sum(row["ccd"] == chip for row in held) for chip in CCD_IDS}
    result = {}
    for method, estimates in predictions.items():
        channels = {}
        for axis, direction in ((1, "x"), (0, "y")):
            for separation in (1, 2, 3):
                by_ccd = {chip: [] for chip in CCD_IDS}
                for row in held:
                    error = forced_companion_error(
                        row, estimates[row["id"]], axis, separation
                    )
                    by_ccd[row["ccd"]].append(error)
                rms = {
                    chip: float(np.sqrt(np.square(errors).mean()))
                    for chip, errors in by_ccd.items()
                    if errors
                }
                channels[f"{direction}_{separation}px"] = {
                    "ccd_rms": rms,
                    "equal_ccd_rms": float(
                        np.sqrt(np.square(list(rms.values())).mean())
                    )
                    if rms
                    else None,
                    "worst_ccd_rms": max(rms.values(), default=None),
                    "median_signed_error": float(
                        np.median(
                            [error for errors in by_ccd.values() for error in errors]
                        )
                    )
                    if held
                    else None,
                }
        result[method] = channels
    return {
        "stars": len(held),
        "by_ccd": support,
        "full_focal_plane_complete": min(support.values()) > 0,
        "minimum_aperture_snr": 100,
        "metrics": result,
    }


def run(
    image,
    gaia,
    out,
    *,
    accuracy=False,
    ablation=False,
    device="cpu",
    extended_steps=360,
):
    import galsim
    import photutils
    import piff

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA fit requested but no usable CUDA device is visible")
    stars, detectors = extract_stars(image, gaia, measure_blank_sky=ablation)
    training, reserved, coverage = partition(stars)
    predictions, provenance, failed_methods = {}, {}, {}
    methods = (
        (*ABLATION_PEERS, *ABLATION_ARMS)
        if ablation
        else (ACCURACY_METHODS if accuracy else METHODS)
    )
    for method in methods:
        print(f"fitting {method} on {len(training)} stars", flush=True)
        started = perf_counter()
        try:
            if method == "piff":
                templates, info = piff_fit(training, reserved, piff, galsim)
            elif method == "photutils_epsf":
                templates, info = fit_photutils(training, reserved)
            elif method == "mccd":
                from .bench_psf_mccd import build_mccd

                predict, info = build_mccd(training, bounded=False)
                fitted = predict(reserved)
                templates = [fitted[row["id"]] for row in reserved]
            elif method in ABLATION_ARMS:
                from ._psf_megacam_ablation_fit import fit_ablation

                templates, info = fit_ablation(
                    training,
                    reserved,
                    device=device,
                    steps=extended_steps,
                    **ABLATION_ARMS[method],
                )
            else:
                templates, info = fit_tensor(
                    training,
                    reserved,
                    method,
                    device=device,
                    extended_steps=extended_steps,
                )
        except (
            ImportError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
            np.linalg.LinAlgError,
        ) as exc:
            failed_methods[method] = str(exc)
            print(f"{method} failed: {exc}", flush=True)
            continue
        predictions[method] = {
            row["id"]: template
            for row, template in zip(reserved, templates, strict=True)
        }
        provenance[method] = (
            {**info, "wall_seconds": perf_counter() - started} if ablation else info
        )
    report = {
        "subject": identify_subject(),
        "inputs": {"image_sha256": sha256(image), "gaia_sha256": sha256(gaia)},
        "versions": {p.__name__: p.__version__ for p in (piff, photutils, galsim)},
        "detectors": detectors,
        "coverage": coverage,
        "calibration_stars": len(training),
        "evaluation_stars": len(reserved),
        "training_ids": [row["id"] for row in training],
        "reserved_stars": [
            {
                "id": row["id"],
                "ccd": row["ccd"],
                "quadrant": row["quadrant"],
                "focal_xy": row["focal"].tolist(),
                "colour_bp_rp": row["colour"],
                "gmag": row["gmag"],
            }
            for row in reserved
        ],
        "shape_fields": [
            "fractional_T_error",
            "e1_error",
            "e2_error",
            "adaptive_radial_fourth_error",
        ],
        "calibration": provenance,
        "failed_methods": failed_methods,
        "metrics": summarize(reserved, predictions, galsim),
    }
    if ablation:
        report["ablation"] = {
            "arms": ABLATION_ARMS,
            "peers": ABLATION_PEERS,
            "training_sky_anchors_by_ccd": {
                chip: sum(
                    row["ccd"] == chip and row["sky_anchor"] is not None
                    for row in training
                )
                for chip in CCD_IDS
            },
            "sky_support": "24–40 native pixel annulus outside fit stamp; 10 pixel Gaia exclusion; sector jackknife and white-noise variance floor",
        }
    if accuracy or ablation:
        report["runtime"] = {
            "torch": torch.__version__,
            "device": device,
            "cuda": torch.version.cuda if device == "cuda" else None,
            "accelerator": torch.cuda.get_device_name() if device == "cuda" else None,
        }
        missing = set(methods) - predictions.keys()
        if missing and not ablation:
            raise ValueError(
                f"full accuracy run is missing arms {sorted(missing)}: {failed_methods}"
            )
        shape_methods = tuple(predictions)
        if ablation:
            shape_methods, excluded_methods = _full_plane_shape_methods(
                reserved, report["metrics"], (*ABLATION_ARMS, *ABLATION_PEERS)
            )
            report["ablation"]["shape_excluded_methods_missing_ccds"] = excluded_methods
        if not shape_methods:
            raise ValueError("no method has measurable shapes across all 40 CCDs")
        common = _matched_shape_support(
            reserved,
            {method: predictions[method] for method in shape_methods},
            {method: report["metrics"][method] for method in shape_methods},
            galsim,
        )
        report["paired_measurable_support"] = common
        excluded = set(common["excluded_ids"])
        report["shape_strata"] = _shape_strata(
            training,
            [row for row in reserved if row["id"] not in excluded],
            common["metrics"],
        )
        report["forced_companions"] = _forced_companions(reserved, predictions)
    with out.open("x", encoding="utf8") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--image", type=Path, required=True)
    cli.add_argument("--gaia", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--accuracy", action="store_true")
    cli.add_argument("--ablation", action="store_true")
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--extended-steps", type=int, default=360)
    args = cli.parse_args()
    if args.extended_steps < 1:
        cli.error("--extended-steps must be positive")
    run(
        args.image,
        args.gaia,
        args.out,
        accuracy=args.accuracy,
        ablation=args.ablation,
        device=args.device,
        extended_steps=args.extended_steps,
    )
