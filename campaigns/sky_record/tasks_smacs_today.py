"""The tasks of ``tasks_smacs.py`` with torchsky's current functions, and a comparison of the fluxes.

Coadd: ``torchsky.map.coadd``.  Joint fluxes of the blended sources in two boxes, one of them in the crowded middle of the
cluster: ``torchsky.catalogs.profile_crowded_field``.

usage: tasks_smacs_today.py CAL_DIR EPSF_FILE RECORD.pt THREADS [skip-coadd]"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch
import torchfits
from tasks_smacs import BAND, open_nircam
from torchsky.catalogs import CrowdedFieldExposure, profile_crowded_field
from torchsky.experimental.record import Response, Sky, gather
from torchsky.experimental.render import PSFModes
from torchsky.map import Observation, coadd
from torchsky.map.operators import NativePixelStamp
from torchsky.wcs import WCS

BOXES = {
    "sparse": (110.825246, -73.463429),
    "crowded": (110.876039, -73.454561),
}  # centres, in degrees
HALF = 150.0  # half size, in cells of the record


def interpolate(table: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Read a table ``(H, W)`` between its nodes with polynomials of degree five; zero outside."""
    nodes = torch.arange(-2, 4, dtype=table.dtype)

    def split(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        low = torch.floor(p)
        t = (p - low)[..., None]
        weights = [
            torch.cat([(t - m) / (n - m) for m in nodes if m != n], -1).prod(-1)
            for n in nodes
        ]
        return low.long(), torch.stack(weights, -1)

    (x0, wx), (y0, wy) = split(x), split(y)
    out, (h, w) = torch.zeros_like(x), table.shape
    for i in range(6):
        for j in range(6):
            row, column = y0 - 2 + i, x0 - 2 + j
            on = (row >= 0) & (row < h) & (column >= 0) & (column < w)
            out += (
                on
                * table[row.clamp(0, h - 1), column.clamp(0, w - 1)]
                * wy[..., i]
                * wx[..., j]
            )
    return out


class LibraryEPSF:
    """The library table includes the pixel, so ``SplinePixelResponse`` cannot take it."""

    def __init__(self, table: torch.Tensor) -> None:
        self.table = table.double()

    def __call__(self, offset_xy: torch.Tensor) -> torch.Tensor:
        x, y = (50 + 4 * offset_xy[..., i].double() for i in (0, 1))
        near = (x > -3) & (x < 103) & (y > -3) & (y < 103)
        out = torch.zeros_like(x)
        out[near] = interpolate(self.table, x[near], y[near]).clamp(
            min=0
        )  # negative values are refused
        return out.to(offset_xy.dtype)


def stamps(exposures, target, table, box) -> list[CrowdedFieldExposure]:
    out = []
    for e in exposures:
        wcs = WCS(dict(e.wcs))

        def to_detector(p: torch.Tensor, wcs=wcs) -> torch.Tensor:
            return torch.stack(
                wcs.world_to_pixel(*target.wcs.pixel_to_world(p[:, 0], p[:, 1])), -1
            )

        reach = HALF + 30
        corners = [
            [box[0] + i * reach, box[1] + j * reach] for i in (-1, 1) for j in (-1, 1)
        ]
        corners = to_detector(torch.tensor(corners, dtype=torch.float64))
        low = corners.min(0).values.floor().long().clamp(0, 2047)
        high = corners.max(0).values.ceil().long().clamp(0, 2047)
        if int((high - low).min()) < 20:
            continue
        cut = (slice(int(low[1]), int(high[1])), slice(int(low[0]), int(high[0])))
        rows, columns = (torch.arange(s.start, s.stop).double() for s in cut)
        y, x = torch.meshgrid(rows, columns, indexing="ij")
        stamp = NativePixelStamp(
            e.data[cut].double(),
            e.variance[cut].double(),
            torch.stack([x, y], -1),
            e.keep[cut],
        )
        out.append(CrowdedFieldExposure(stamp, LibraryEPSF(table), to_detector))
    return out


def main(
    folder: str, table_path: str, saved: str, threads: str, skip: str = ""
) -> None:
    torch.set_num_threads(int(threads))
    state = torch.load(saved, weights_only=False)
    record, found = state["record"], state["found"]
    target, result = record.target, {}
    paths = sorted(Path(folder).glob("jw02736001001_02101_*_nrcblong_cal.fits"))
    # Today's function refuses negative values, so both take the table without them. The sums do not depend on it.
    table = torchfits.read(table_path).float().mean(0).clamp(min=0)
    table = table * 16 / table.sum()
    blur = Response(PSFModes(table[None], oversample=4, pixel_integrated=True))
    exposures = [open_nircam(p, blur) for p in paths]
    record = replace(record, kernel=gather(exposures[:1], target).kernel)

    if not skip:
        t = time.time()
        observations = [
            Observation(
                data=torch.where(e.keep, e.data, 0.0),
                wcs=e.wcs,
                mask=e.keep,
                weight_map=torch.where(e.keep, 1 / e.variance, 0.0),
                weight_is_inverse_variance=True,
            )
            for e in exposures
        ]
        image = coadd(
            observations,
            target.header,
            kernel="lanczos3",
            semantics="surface_brightness",
            method="weighted_mean",
        )
        result["coadd seconds"] = round(time.time() - t, 2)
        both = (image.weight > 0) & torch.isfinite(state["image"])
        for name, m in (("today", image.data), ("record", state["image"])):
            blank = m[both][::7]
            blank = blank[blank.abs() < 0.03]
            result[f"blank scatter {name}"] = round(
                1.4826 * float((blank - blank.median()).abs().median()), 5
            )

    x, y = target.wcs.world_to_pixel(found["ra_deg"], found["dec_deg"])
    for name, place in BOXES.items():
        box = [
            float(v)
            for v in target.wcs.world_to_pixel(
                *(torch.tensor([p], dtype=torch.float64) for p in place)
            )
        ]
        chosen = (
            ((x - box[0]).abs() < HALF)
            & ((y - box[1]).abs() < HALF)
            & (found["snr"] < 3000)
        )
        ra, dec = found["ra_deg"][chosen], found["dec_deg"][chosen]
        t = time.time()
        profile = profile_crowded_field(
            stamps(exposures, target, table, box),
            torch.stack([x, y], -1)[chosen],
            return_flux_covariance=True,
        )
        seconds = round(time.time() - t, 2)
        today, today_error = (
            profile.flux * 0.0629**2,
            profile.flux_covariance.diagonal().sqrt() * 0.0629**2,
        )
        t = time.time()
        record.measure(BAND, ra, dec)
        seconds_record = round(time.time() - t, 3)
        # the same background as today's fit
        level = Sky(
            target,
            (BAND,),
            torch.full((1, 1, *target.shape), float(profile.background.mean())),
        )
        new = record.measure(BAND, ra, dec, sky=level, background=False)
        pull, bright = (new.flux - today) / new.error, today > 5 * today_error
        result[f"joint fluxes, {name}"] = {
            "sources": int(chosen.sum()),
            "seconds": seconds,
            "seconds, record": seconds_record,
            "median flux ratio": round(float((new.flux / today)[bright].median()), 4),
            "median difference in sigma": round(float(pull.median()), 3),
            "scatter of the difference in sigma": round(
                1.4826 * float((pull - pull.median()).abs().median()), 3
            ),
            "median error ratio": round(float((new.error / today_error).median()), 4),
        }
    print(json.dumps(result, indent=1))
    Path(saved).with_name("tasks_today.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
