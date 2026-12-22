"""The tasks of ``tasks_smacs.py`` with torchsky's current functions, and a comparison of the fluxes.

Coadd: ``torchsky.map.coadd``.  Joint fluxes of the blended sources in one box: ``torchsky.catalogs.profile_crowded_field``.

usage: tasks_smacs_today.py CAL_DIR EPSF_FILE RECORD.pt THREADS [skip-coadd]"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torchfits

sys.path.insert(0, str(Path(__file__).parent))
from sky_record import interpolate
from tasks_smacs import BAND, open_nircam
from torchsky.catalogs import CrowdedFieldExposure, profile_crowded_field
from torchsky.map import Observation, coadd
from torchsky.map.operators import NativePixelStamp
from torchsky.wcs import WCS

BOX, HALF = (1500.0, 3000.0), 150.0  # centre and half size on the record's grid


class LibraryEPSF:
    """The library table includes the pixel, so ``SplinePixelResponse`` cannot take it; negative values are refused."""

    def __init__(self, table: torch.Tensor) -> None:
        self.table = table.double()

    def __call__(self, offset_xy: torch.Tensor) -> torch.Tensor:
        x, y = (50 + 4 * offset_xy[..., i].float() for i in (0, 1))
        return interpolate(self.table, x, y).to(offset_xy.dtype).clamp(min=0)


def stamps(exposures, grid, table) -> list[CrowdedFieldExposure]:
    out = []
    for e in exposures:
        wcs = WCS(dict(e.wcs))

        def to_detector(p: torch.Tensor, wcs=wcs) -> torch.Tensor:
            return torch.stack(wcs.world_to_pixel(*grid.world(p[:, 0], p[:, 1])), -1)

        reach = HALF + 30
        corners = [[BOX[0] + i * reach, BOX[1] + j * reach] for i in (-1, 1) for j in (-1, 1)]
        corners = to_detector(torch.tensor(corners, dtype=torch.float64))
        low = corners.min(0).values.floor().long().clamp(0, 2047)
        high = corners.max(0).values.ceil().long().clamp(0, 2047)
        if int((high - low).min()) < 20:
            continue
        cut = (slice(int(low[1]), int(high[1])), slice(int(low[0]), int(high[0])))
        rows, columns = (torch.arange(s.start, s.stop).double() for s in cut)
        y, x = torch.meshgrid(rows, columns, indexing="ij")
        stamp = NativePixelStamp(e.data[cut].double(), e.variance[cut].double(), torch.stack([x, y], -1), e.keep[cut])
        out.append(CrowdedFieldExposure(stamp, LibraryEPSF(table), to_detector))
    return out


def main(folder: str, table_path: str, saved: str, threads: str, skip: str = "") -> None:
    torch.set_num_threads(int(threads))
    state = torch.load(saved, weights_only=False)
    record, found = state["record"], state["found"]
    grid, result = record.grid, {}
    paths = sorted(Path(folder).glob("jw02736001001_02101_*_nrcblong_cal.fits"))
    exposures = [open_nircam(p, None) for p in paths]
    table = torchfits.read(table_path).float().mean(0)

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
            observations, grid.header, kernel="lanczos3", semantics="surface_brightness", method="weighted_mean"
        )
        result["coadd seconds"] = round(time.time() - t, 2)
        both = (image.weight > 0) & (state["variance"] < 1e3)
        for name, m in (("today", image.data), ("record", state["image"])):
            blank = m[both][::7]
            blank = blank[blank.abs() < 0.03]
            result[f"blank scatter {name}"] = round(1.4826 * float((blank - blank.median()).abs().median()), 5)

    x, y = grid.pixel(found["ra_deg"], found["dec_deg"])
    chosen = ((x - BOX[0]).abs() < HALF) & ((y - BOX[1]).abs() < HALF) & (found["snr"] < 3000)
    ra, dec = found["ra_deg"][chosen], found["dec_deg"][chosen]
    t = time.time()
    profile = profile_crowded_field(
        stamps(exposures, grid, table), torch.stack([x, y], -1)[chosen], return_flux_covariance=True
    )
    result["joint fluxes seconds"] = round(time.time() - t, 2)
    today, today_error = profile.flux * 0.0629**2, profile.flux_covariance.diagonal().sqrt() * 0.0629**2

    t = time.time()
    record.measure(BAND, ra, dec)
    result["joint fluxes seconds, record"] = round(time.time() - t, 3)
    level = torch.full((1, 1, *grid.shape), float(profile.background.mean()))
    flat = type("Flat", (), {"__getitem__": lambda self, band: level[0]})()  # the same background as today's fit
    new = record.measure(BAND, ra, dec, sky=flat, background=False)
    pull = (new.flux - today) / new.error
    result |= {
        "sources": int(chosen.sum()),
        "median flux ratio": round(float((new.flux / today).median()), 4),
        "median difference in sigma": round(float(pull.median()), 3),
        "scatter of the difference in sigma": round(1.4826 * float((pull - pull.median()).abs().median()), 3),
        "median error ratio": round(float((new.error / today_error).median()), 4),
    }
    print(json.dumps(result, indent=1))
    Path(saved).with_name("tasks_today.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
