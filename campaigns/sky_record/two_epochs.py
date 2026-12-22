"""What changed in a year: two records of one deep field, subtracted (NGDEEP, NIRCam long-wave module b).

The steps are those of the small API.  The exposures of both epochs are calibrated against one sky, each epoch is gathered
into one record, and the difference of what that sky leaves in the two records is searched for point sources.

usage: two_epochs.py CAL_DIR EPSF_FILE BAND OUT.json THREADS OLD_VISIT NEW_VISIT X0 Y0 SIZE
with visits such as jw02079004002 and jw02079001002, and a square of the grid in cells of 0.032 arcsec."""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch
import torchfits

sys.path.insert(0, str(Path(__file__).parent))
from sky_record import Exposure, Grid, Positive, Record, Sky, calibrate, gather, infer, predict
from tasks_smacs import PITCH, on_grid, open_nircam
from torch.nn import functional as F
from torchsky.wcs import WCS


def cut(e: Exposure, grid: Grid) -> Exposure:
    """The rows and columns of an exposure that fall on the grid, with two arcseconds to spare."""
    h, w = e.data.shape
    v, u = torch.meshgrid(torch.arange(0, h, 16), torch.arange(0, w, 16), indexing="ij")
    x, y = e.on(grid, u, v)
    near = (x > -60) & (x < grid.shape[1] + 60) & (y > -60) & (y < grid.shape[0] + 60)
    r, c = (16 * i for i in torch.nonzero(near, as_tuple=True))
    part = (slice(int(r.min()), int(r.max()) + 16), slice(int(c.min()), int(c.max()) + 16))
    header = dict(e.wcs)
    header["CRPIX1"] -= part[1].start
    header["CRPIX2"] -= part[0].start
    data, variance, mask = (a[part].clone() for a in (e.data, e.variance, e.mask))
    return replace(e, data=data, variance=variance, mask=mask, wcs=header)


def without_hits(e: Exposure, sky: Sky, sigma: float = 6.0) -> Exposure:
    """Leave out single values far from the sky.  Bright and steep parts of the sky get more room."""
    model = predict(sky, e)
    steep = F.max_pool2d(model[None, None], 3, 1, 1)[0, 0] + F.max_pool2d(-model[None, None], 3, 1, 1)[0, 0]
    room = sigma * (e.variance + (0.05 * model) ** 2 + (0.25 * steep) ** 2).sqrt()
    return replace(e, mask=e.keep & ((e.data - model).abs() < room))


def difference(new: Record, old: Record, sky: Sky) -> Record:
    """The record of ``new`` minus ``old``: their mean residuals about one sky, with the noise of both."""
    a, b = new.residual(sky), old.residual(sky)
    wa, wb = (r.weight[:, :1, 0] for r in (a, b))
    both = (wa > 0) & (wb > 0)
    weight = torch.where(both, wa * wb / (wa + wb).clamp(min=1e-30), 0.0)
    data = torch.where(both, a.data / wa.clamp(min=1e-30) - b.data / wb.clamp(min=1e-30), 0.0)
    return replace(a, data=weight * data, weight=weight[:, :, None])


def main(folder: str, table: str, band: str, out: str, threads: str, old: str, new: str, *square: str) -> None:
    torch.set_num_threads(int(threads))
    t = time.time()
    response = on_grid(torchfits.read(table).float().mean(0))
    epochs = {}
    for name in (old, new):
        paths = sorted(Path(folder).glob(f"{name}_*_nrcblong_cal.fits"))
        paths = [p for p in paths if torchfits.read_header(str(p), 0)["FILTER"] == band]
        epochs[name] = [replace(open_nircam(p, response), band=band) for p in paths]
    wcs = WCS(epochs[new][0].wcs)
    centre = [float(v) for v in wcs.pixel_to_world(*(torch.tensor([1023.5], dtype=torch.float64) for _ in range(2)))]
    whole = Grid.like(wcs, *centre, PITCH, (4352, 4352)).header
    x0, y0, n = map(int, square)
    here = {"NAXIS1": n, "NAXIS2": n, "CRPIX1": whole["CRPIX1"] - x0, "CRPIX2": whole["CRPIX2"] - y0}
    grid = Grid(whole | here, (n, n), PITCH)
    epochs = {k: [cut(e, grid) for e in v] for k, v in epochs.items()}
    print({k: len(v) for k, v in epochs.items()}, "exposures opened", round(time.time() - t), "s", flush=True)

    rough = infer(gather(epochs[new], grid, order=2), Positive(15))
    shifts = {}
    for k, v in epochs.items():
        epochs[k], shifts[k] = calibrate(v, rough)
        print(k, "shifts (arcsec)", shifts[k]["dx_arcsec"].numpy().round(4), shifts[k]["dy_arcsec"].numpy().round(4))
    sky = infer(gather(epochs[old] + epochs[new], grid, order=2), Positive(30))
    epochs = {k: [without_hits(e, sky) for e in v] for k, v in epochs.items()}
    records = {k: gather(v, grid, order=2) for k, v in epochs.items()}
    sky = infer(records[old] + records[new], Positive(40))
    print("two records", round(time.time() - t), "s", flush=True)

    change = difference(records[new], records[old], sky)
    d, w, kernel = change[band]
    half = kernel.shape[-1] // 2
    o = torch.arange(-half, half + 1)
    core = torch.hypot(o[:, None].float(), o[None].float()) < 9
    rows = []
    for sign in (1, -1):
        found = replace(change, data=sign * change.data).detect(band, 8.0)
        x, y = grid.pixel(found["ra_deg"], found["dec_deg"])
        for i in range(x.numel()):
            cx, cy = int(x[i].round()), int(y[i].round())
            if not (half < cx < n - half - 1 and half < cy < n - half - 1):
                continue
            z = (slice(cy - half, cy + half + 1), slice(cx - half, cx + half + 1))
            image, weight = d[z] / w[z].clamp(min=1e-30), w[z] * core
            f = float((weight * image * kernel).sum() / (weight * kernel**2).sum())
            left = float((weight * (image - f * kernel) ** 2).sum() / (weight * image**2).sum())
            jansky = abs(f) * PITCH**2 * 1e6 * (math.pi / 180 / 3600) ** 2
            rows.append(
                {
                    "ra_deg": round(float(found["ra_deg"][i]), 6),
                    "dec_deg": round(float(found["dec_deg"][i]), 6),
                    "x": cx + x0,
                    "y": cy + y0,
                    "snr": round(sign * float(found["snr"][i]), 1),
                    "change_nJy": round(math.copysign(jansky * 1e9, f), 2),
                    "ab_magnitude": round(-2.5 * math.log10(jansky / 3631), 2),
                    "explained_by_a_point_source": round(1 - left, 3),
                }
            )
    rows.sort(key=lambda r: -r["explained_by_a_point_source"])
    for r in rows[:12]:
        print(r)
    print(len(rows), "changes above 8 sigma", round(time.time() - t), "s")
    table_ = {k: {c: v[c].tolist() for c in ("dx_arcsec", "dy_arcsec", "gain")} for k, v in shifts.items()}
    Path(out).write_text(json.dumps({"band": band, "changes": rows, "calibration": table_}, indent=1))
    torch.save({"grid": grid, "records": records, "sky": sky, "change": change}, Path(out).with_suffix(".pt"))


if __name__ == "__main__":
    main(*sys.argv[1:])
