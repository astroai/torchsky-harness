"""``torchsky.experimental.psf.measure_psf``, Piff and PSFEx on the same stars of one real exposure.

Every detector is measured by itself. Source Extractor finds the sources and picks the stars. The stars are split into
folds, and each program measures the blur from the stars of the other folds and predicts the ones left out. The
judgement is the same for all: flux, level and place of a left-out star are fitted with the program's own blur, without
weights, and what remains beyond the noise of the pixels is the error of the blur.

The exposure is a file of CFHT's MegaCam with some of its detectors, from the public archive:

    https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/raven/files/cadc:CFHT/1728694p.fits.fz?SUB=[5]&SUB=[14]&SUB=[23]

usage: python -m benchmarks.bench_measured_psf EXPOSURE.fits OUT.json WORK [--device cuda]
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torchfits
from scipy.ndimage import map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from benchmarks._psfex import fit_psfex, render_psfex

RADIUS = 20  # pixels around a star that every program sees
JUDGED = 10  # pixels around a left-out star that are compared
SIZE = 2 * RADIUS + 1
FULL = 0.7  # of the level at which a value saturates
BRIGHT = 200.0  # signal to noise above which the noise hides little of the error
ORDERS = (
    1,
    2,
)  # of the polynomials of Piff and PSFEx, which leave the choice to the user
Draw = Callable[
    [np.ndarray], np.ndarray
]  # places (N, 2) of the left-out stars -> their stamps


@dataclass(frozen=True)
class Detector:
    """Electrons without the background, the variance of a blank pixel, and where there is a value."""

    name: str
    data: np.ndarray
    variance: np.ndarray
    good: np.ndarray


def read(path: Path, hdu: int) -> tuple[str, np.ndarray, np.ndarray, float]:
    """Name, electrons, usable pixels and read noise of a detector, its overscan cut off."""
    header = dict(torchfits.read_header(str(path), hdu))
    columns, rows = (
        [int(v) for v in part.split(":")]
        for part in header["DATASEC"].strip("[] ").split(",")
    )
    counts = np.asarray(torchfits.read(str(path), hdu=hdu)).astype(np.float32)
    counts = counts[rows[0] - 1 : rows[1], columns[0] - 1 : columns[1]]
    good = np.isfinite(counts) & (counts > 0) & (counts < FULL * header["SATURATE"])
    electrons = np.where(good, counts, 0) * header["GAIN"]
    return header["EXTNAME"].strip(), electrons, good, float(header["RDNOISE"])


def detect(
    electrons: np.ndarray, good: np.ndarray, work: Path, extractor: str
) -> tuple[Path, dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """The catalogue (its file and its columns), the background and which source every pixel belongs to."""
    work.mkdir(parents=True)
    torchfits.write(str(work / "image.fits"), torch.from_numpy(electrons.copy()))
    torchfits.write(
        str(work / "weight.fits"), torch.from_numpy(good.astype(np.float32))
    )
    (work / "columns").write_text(
        "NUMBER\nX_IMAGE\nY_IMAGE\nXWIN_IMAGE\nYWIN_IMAGE\nFLUX_RADIUS\nSNR_WIN\nFLUX_APER(1)\n"
        f"FLUXERR_APER(1)\nELONGATION\nFLAGS\nVIGNET({SIZE},{SIZE})\n"
    )
    options = {
        "CATALOG_NAME": "all.ldac",
        "CATALOG_TYPE": "FITS_LDAC",
        "PARAMETERS_NAME": "columns",
        "WEIGHT_TYPE": "MAP_WEIGHT",
        "WEIGHT_IMAGE": "weight.fits",
        "FILTER": "N",
        "DETECT_THRESH": "2.5",
        "ANALYSIS_THRESH": "2.5",
        "DEBLEND_MINCONT": "0.001",
        "PHOT_APERTURES": str(2 * JUDGED),
        "MASK_TYPE": "NONE",
        "SATUR_LEVEL": "1e9",
        "GAIN": "1",
        "BACK_SIZE": "128",
        "CHECKIMAGE_TYPE": "BACKGROUND,SEGMENTATION",
        "CHECKIMAGE_NAME": "background.fits,sources.fits",
        "VERBOSE_TYPE": "QUIET",
    }
    command = [extractor, "image.fits"]
    for key, value in options.items():
        command += [f"-{key}", value]
    subprocess.run(command, cwd=work, check=True, capture_output=True)
    with torchfits.open(str(work / "all.ldac")) as hdus:
        table = hdus["LDAC_OBJECTS"].read(mmap=False)
        table = {name: np.asarray(v).squeeze() for name, v in table.items()}
    background, sources = (
        np.asarray(torchfits.read(str(work / f"{name}.fits")))
        for name in ("background", "sources")
    )
    return work / "all.ldac", table, background, sources


def pick(
    table: dict[str, np.ndarray], good: np.ndarray, sources: np.ndarray
) -> np.ndarray:
    """Rows of the stars: bright, whole, unblended, and as wide as most bright sources are."""
    x, y = table["XWIN_IMAGE"] - 1, table["YWIN_IMAGE"] - 1
    height, width = good.shape
    inside = (np.minimum(x, y) > RADIUS + 1) & (x < width - RADIUS - 2)
    inside &= y < height - RADIUS - 2
    bright = inside & (table["FLAGS"] == 0) & (table["SNR_WIN"] > 50)
    bright &= table["ELONGATION"] < 1.5
    for i in np.flatnonzero(bright):  # nothing missing or detected close by
        at = stamp(x[i], y[i], JUDGED)
        bright[i] = (
            good[at].all() and np.isin(sources[at], (0, table["NUMBER"][i])).all()
        )
    sizes = np.sort(table["FLUX_RADIUS"][bright])
    n = max(len(sizes) // 2, 2)  # the shortest interval with half of the sizes
    first = int(np.argmin(sizes[n - 1 :] - sizes[: len(sizes) - n + 1]))
    middle = float(np.median(sizes[first : first + n]))
    return np.flatnonzero(bright & (abs(table["FLUX_RADIUS"] / middle - 1) < 0.15))


def stamp(x: float, y: float, radius: int) -> tuple[slice, slice]:
    i, j = round(float(x)), round(float(y))
    return slice(j - radius, j + radius + 1), slice(i - radius, i + radius + 1)


def split(xy: np.ndarray, folds: int) -> np.ndarray:
    """The fold of every star. Stars whose stamps overlap share one, so no program sees a pixel of a star left out."""
    pairs = cKDTree(xy).query_pairs(SIZE + 1, p=np.inf, output_type="ndarray")
    links = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(xy),) * 2)
    count, group = connected_components(links, directed=False)
    return np.random.default_rng(0).permutation(count)[group] % folds


# ------------------------------------------------------------------ the programs
def with_torchsky(
    d: Detector, xy: np.ndarray, others: np.ndarray, held: np.ndarray, device: str
) -> tuple[Draw, dict]:
    from torchsky.experimental.psf import StarField, measure_psf

    # the stars left out are no part of the exposure, not even as neighbours
    good = d.good.copy()
    for x, y in xy[held]:
        good[stamp(x, y, JUDGED)] = False
    places = torch.from_numpy(np.concatenate([xy[~held], others])).to(device)
    star = torch.arange(len(places), device=device) < int((~held).sum())
    field = StarField(
        torch.from_numpy(d.data).to(device),
        torch.from_numpy(d.variance).to(device),
        *places.T,
        mask=torch.from_numpy(good).to(device),
        photon=1.0,
        star=star,
    )
    psf = measure_psf(field, RADIUS)
    n, middle = psf.oversample, psf.response.psf.modes.shape[-1] // 2
    tables = [psf.at(*at).double().cpu().numpy() for at in np.rint(xy[held])]
    grid = np.arange(-JUDGED, JUDGED + 1)

    def draw(at: np.ndarray) -> np.ndarray:
        out = []
        for table, (x, y) in zip(tables, at - np.rint(xy[held]), strict=True):
            rows, columns = ((grid - v) * n + middle for v in (y, x))
            where = np.meshgrid(rows, columns, indexing="ij")
            out.append(map_coordinates(table, where, order=5))
        return np.stack(out)

    return draw, {
        "order": psf.order,
        "fwhm": psf.fwhm,
        "scatter": psf.scatter,
        "error": psf.error,
        "used": int(psf.stars.used.sum()),
    }


def with_piff(
    d: Detector, xy: np.ndarray, held: np.ndarray, pitch: float, order: int
) -> tuple[Draw, dict]:
    import galsim
    import piff

    stars = []
    for x, y in xy[~held]:
        at = stamp(x, y, RADIUS)
        data, corner = d.data[at].astype(float), (at[1].start, at[0].start)
        variance = d.variance[at] + np.maximum(data, 0)
        weight = np.where(d.good[at], 1 / variance, 0.0)
        # as Piff does when it reads an exposure: no star counts for more than one with signal to noise 100
        snr = math.sqrt((weight * data**2).sum())
        weight *= min(1.0, (100 / snr) ** 2)
        image, weight = (
            galsim.ImageD(v.copy(), xmin=corner[0], ymin=corner[1], scale=1)
            for v in (data, weight)
        )
        star = piff.StarData(
            image, galsim.PositionD(x, y), weight, properties={"chipnum": 0}
        )
        stars.append(piff.Star(star, piff.StarFit(None)))
    size = 21  # more take it hours
    model = piff.SimplePSF(
        piff.PixelGrid(scale=pitch, size=size, interp=galsim.Lanczos(3)),
        piff.BasisPolynomial(order=order, solver="cpp"),
        outliers=[piff.ChisqOutliers(nsigma=5.5, max_remove=0.01)],
    )
    model.fit(stars, {0: galsim.PixelScale(1)})

    def draw(at: np.ndarray) -> np.ndarray:
        out = []
        for (x0, y0), (x, y) in zip(xy[held], at, strict=True):
            row, column = stamp(x0, y0, JUDGED)
            image = galsim.ImageD(
                2 * JUDGED + 1,
                2 * JUDGED + 1,
                xmin=column.start,
                ymin=row.start,
                scale=1,
            )
            model.draw(x0, y0, chipnum=0, center=(x, y), image=image)
            out.append(image.array.copy())
        return np.stack(out)

    used = sum(not s.is_flagged and not s.is_reserve for s in model.stars)
    return draw, {"pitch": pitch, "size": size, "used": used}


def with_psfex(
    catalog: Path,
    numbers: np.ndarray,
    xy: np.ndarray,
    held: np.ndarray,
    work: Path,
    executable: str,
    sampling: float | None,
    order: int,
) -> tuple[Draw, dict]:
    path, record = fit_psfex(
        catalog,
        numbers[~held],
        work,
        executable=executable,
        degree=order,
        sampling=sampling,
        recenter=True,
    )
    corner = np.rint(xy[held]).astype(int) - JUDGED

    def draw(at: np.ndarray) -> np.ndarray:
        return render_psfex(path, at, corner, 2 * JUDGED + 1).astype(float)

    return draw, {
        "sampling": record["sample_scale_px"],
        "used": record["accepted_rows"],
        "version": record["version"],
    }


# ------------------------------------------------------------------ the judgement
def judge(d: Detector, start: np.ndarray, draw: Draw) -> dict[str, np.ndarray]:
    """Fit level, flux and place of every star with a program's blur, without weights, and measure what is left.

    ``error`` is the square of the error of the blur over that of the blur, summed over the pixels. The noise of the
    pixels is taken out with the variance that the pixels themselves state, which is right on average, so that a good
    blur can come out below zero."""
    cut = [stamp(x, y, JUDGED) for x, y in start]
    data = np.stack([d.data[c] for c in cut]).astype(float)
    noise = np.stack([d.variance[c] for c in cut]).astype(float) + data
    at, step = start.astype(float).copy(), 0.05
    for _ in range(8):
        light = draw(at)
        slopes = [
            (draw(at + shift) - draw(at - shift)) / (2 * step)
            for shift in step * np.eye(2)
        ]
        design = np.stack([np.ones_like(light), light, *slopes], -1)
        design = design.reshape(len(data), -1, 4)
        found = np.linalg.pinv(design) @ data.reshape(len(data), -1, 1)
        level, flux = found[:, 0, 0], found[:, 1, 0]
        move = found[:, 2:, 0] / flux[:, None]
        at += np.clip(move, -0.5, 0.5)
        if abs(move).max() < 1e-4:
            break
    light = draw(at)
    design[..., 1] = light.reshape(len(data), -1)
    inverse = np.linalg.pinv(design)
    model = (
        design[..., :2] @ (inverse @ data.reshape(len(data), -1, 1))[:, :2]
    ).reshape(data.shape)
    left = data - model
    kept = 1 - np.einsum("npk,nkp->np", design, inverse).reshape(data.shape)
    star = flux[:, None, None] * light
    power = (star**2).sum((1, 2))
    return {
        "error": ((left**2).sum((1, 2)) - (noise * kept).sum((1, 2))) / power,
        "x": at[:, 0],
        "y": at[:, 1],
        **shapes(data - level[:, None, None], star),
    }


def shapes(data: np.ndarray, model: np.ndarray) -> dict[str, np.ndarray]:
    """How the adaptive moments of the stars differ from those of the blur: size (fraction) and ellipticities."""
    import galsim

    def moments(image: np.ndarray) -> tuple[float, float, float]:
        found = galsim.hsm.FindAdaptiveMom(galsim.ImageD(image, scale=1), strict=False)
        if found.error_message:
            return (math.nan,) * 3
        return found.moments_sigma, found.observed_shape.e1, found.observed_shape.e2

    a, b = (np.array([moments(v) for v in images]) for images in (data, model))
    return {
        "size": a[:, 0] / b[:, 0] - 1,
        "e1": a[:, 1] - b[:, 1],
        "e2": a[:, 2] - b[:, 2],
    }


def summary(rows: dict[str, np.ndarray], snr: np.ndarray) -> dict[str, float]:
    """Over the bright stars: the error of the blur, and the mean (with its error) and spread of the shape residuals."""

    def root(v: float) -> float:
        return math.copysign(math.sqrt(abs(v)), v)

    bright = snr > BRIGHT
    out = {
        "stars": len(snr),
        "bright": int(bright.sum()),
        "error_median": root(float(np.median(rows["error"][bright]))),
        "error_mean": root(float(np.mean(rows["error"][bright]))),
        "error_worst_tenth": root(float(np.quantile(rows["error"][bright], 0.9))),
    }
    for name in ("size", "e1", "e2"):
        v = rows[name][bright & np.isfinite(rows[name])]
        out |= {
            f"{name}_mean": float(v.mean()),
            f"{name}_mean_error": float(v.std() / math.sqrt(len(v))),
            f"{name}_rms": float(np.sqrt(np.mean(v**2))),
        }
    return out


def against(pooled: dict[str, dict[str, np.ndarray]], bright: np.ndarray) -> dict:
    """The squared error of every program less that of ``torchsky``, star by star, with the 95% interval of a bootstrap.

    What a star has beside it adds to its error with every program alike, and so drops out. The tenth of the stars that
    all programs predict worst are pairs and the like; they are left out."""
    errors = {program: r["error"][bright] for program, r in pooled.items()}
    typical = np.median(np.stack(list(errors.values())), 0)
    keep = typical <= np.quantile(typical, 0.9)
    draws = np.random.default_rng(1).integers(keep.sum(), size=(4000, keep.sum()))
    out = {}
    for program, error in errors.items():
        if program == "torchsky":
            continue
        more = (error - errors["torchsky"])[keep]
        low, high = np.quantile(more[draws].mean(1), (0.025, 0.975))
        out[program] = {
            "squared_error_more": float(more.mean()),
            "low": float(low),
            "high": float(high),
            "stars_worse": float((more > 0).mean()),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("exposure", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("work", type=Path, help="a new folder")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--most", type=int, default=400, help="stars of a detector, taken at random"
    )
    parser.add_argument("--rounds", type=int, help="only the first so many folds")
    parser.add_argument("--detectors", type=int, help="only the first so many")
    parser.add_argument(
        "--only", nargs="*", help="programs, by the start of their names"
    )
    parser.add_argument("--extractor", default="source-extractor")
    parser.add_argument("--psfex", default="psfex")
    args = parser.parse_args()
    extractor = shutil.which(args.extractor) or parser.error("no Source Extractor")

    rounds = args.rounds or args.folds
    everything: dict[str, list[dict[str, np.ndarray]]] = {}
    report: dict = {"exposure": args.exposure.name, "folds": args.folds}
    report["machine"] = {
        "processor": platform.processor(),
        "threads": torch.get_num_threads(),
        "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
    }
    report["detectors"], signals = [], []
    hdus = range(1, torchfits.read_num_hdus(str(args.exposure)))
    for hdu in list(hdus)[: args.detectors]:
        name, electrons, good, read_noise = read(args.exposure, hdu)
        folder = args.work / name
        catalog, table, background, sources = detect(electrons, good, folder, extractor)
        d = Detector(
            name,
            np.where(good, electrons - background, 0).astype(np.float32),
            (np.maximum(background, 0) + read_noise**2).astype(np.float32),
            good,
        )
        all_xy = np.stack([table["XWIN_IMAGE"], table["YWIN_IMAGE"]], 1) - 1.0
        rows = pick(table, good, sources)
        rng = np.random.default_rng(0)
        rows = np.sort(rng.permutation(rows)[: args.most])
        xy, numbers, snr = all_xy[rows], table["NUMBER"][rows], table["SNR_WIN"][rows]
        others = np.delete(all_xy, rows, axis=0)
        fold = split(xy, args.folds)
        judged = fold < rounds
        programs: dict[str, Callable[[np.ndarray, Path], tuple[Draw, dict]]] = {
            "torchsky": lambda held, _: with_torchsky(d, xy, others, held, args.device)
        }
        for order in ORDERS:
            for sampling in (None, 1.0):
                programs[f"psfex, cells {sampling or 'automatic'}, order {order}"] = (
                    lambda held, to, s=sampling, o=order: with_psfex(
                        catalog, numbers, xy, held, to, args.psfex, s, o
                    )
                )
        for order in ORDERS:
            for pitch in (1.0, 1.5):
                programs[f"piff, cells {pitch}, order {order}"] = (
                    lambda held, _, p=pitch, o=order: with_piff(d, xy, held, p, o)
                )
        entry = {"name": name, "sources": len(all_xy), "stars": len(xy), "programs": {}}
        for program, fit in programs.items():
            if args.only and not program.startswith(tuple(args.only)):
                continue
            result, notes, seconds = {}, [], 0.0
            for k in range(rounds):
                held, began = fold == k, perf_counter()
                draw, note = fit(held, folder / f"{len(entry['programs'])}_{k}")
                seconds += perf_counter() - began
                notes.append(note)
                for key, v in judge(d, xy[held], draw).items():
                    result.setdefault(key, np.empty(len(xy)))[held] = v
            result = {key: v[judged] for key, v in result.items()}
            everything.setdefault(program, []).append(result)
            entry["programs"][program] = {
                **summary(result, snr[judged]),
                "seconds_per_fit": seconds / rounds,
                "fits": notes,
            }
            print(
                name,
                program,
                json.dumps(
                    {k: v for k, v in entry["programs"][program].items() if k != "fits"}
                ),
                notes[0],
                flush=True,
            )
        report["detectors"].append(entry)
        signals.append(snr[judged])
    snr = np.concatenate(signals)
    pooled = {
        program: {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
        for program, parts in everything.items()
    }
    report["stars"] = {"snr": snr.tolist()} | {
        program: r["error"].tolist() for program, r in pooled.items()
    }
    report["all"] = {program: summary(r, snr) for program, r in pooled.items()}
    if "torchsky" in pooled:
        report["against"] = against(pooled, snr > BRIGHT)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report.get(k) for k in ("all", "against")}, indent=1))


if __name__ == "__main__":
    main()
