"""What changed in a year: two records of one deep field, subtracted (NGDEEP, NIRCam long-wave module b).

The exposures of both epochs are calibrated against one sky, each epoch is gathered into one record about that sky, and
the change between the two records is searched for point sources.

usage: two_epochs.py CAL_DIR EPSF_FILE BAND OUT.json THREADS OLD_VISIT NEW_VISIT RA DEC SIZE
with visits such as jw02079004002 and jw02079001002, and a square of SIZE arcsec around RA, DEC (degrees)."""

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
from tasks_smacs import PITCH, nircam_blur, open_nircam
from torch import Tensor
from torch.nn import functional as F
from torchsky.experimental.record import (
    Exposure,
    Positive,
    Record,
    Sky,
    calibrate,
    gather,
    infer,
    predict,
)
from torchsky.map import Target

CORE = 9  # cells around a source in which a point source is compared with the change
JANSKY = 1e6 * (math.pi / 180 / 3600) ** 2  # one MJy/sr times one arcsec^2


def square(ra: float, dec: float, size: float) -> Target:
    n = 2 * round(size / PITCH / 2)
    header = {
        "NAXIS": 2,
        "NAXIS1": n,
        "NAXIS2": n,
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
    }
    header |= {
        "CRPIX1": (n + 1) / 2,
        "CRPIX2": (n + 1) / 2,
        "CRVAL1": ra,
        "CRVAL2": dec,
    }
    return Target(header | {"CDELT1": -PITCH / 3600, "CDELT2": PITCH / 3600})


def empty(e: Exposure) -> Exposure:
    """An exposure that adds its blur to a record and no value."""
    return replace(e, mask=torch.zeros_like(e.keep))


def without_hits(e: Exposure, sky: Sky, sigma: float = 6.0) -> Exposure:
    """Leave out single values far from the sky.  Bright and steep parts of the sky get more room."""
    model = predict(sky, e)
    steep = (
        F.max_pool2d(model[None, None], 3, 1, 1)[0, 0]
        + F.max_pool2d(-model[None, None], 3, 1, 1)[0, 0]
    )
    room = sigma * (e.variance + (0.05 * model) ** 2 + (0.25 * steep) ** 2).sqrt()
    return replace(e, mask=e.keep & ((e.data - model).abs() < room))


def stamps(record: Record, x: Tensor, y: Tensor, half: int) -> tuple[Tensor, Tensor]:
    """The sums of a record of one band around cells: data ``(N, Q, P)`` and weight ``(N, Q, Q, P)``."""
    o = torch.arange(-half, half + 1)
    rows, columns = y[:, None, None] + o[:, None], x[:, None, None] + o
    data, weight = (
        m[0][..., rows, columns].double().flatten(-2)
        for m in (record.data, record.weight)
    )
    return data.movedim(-2, 0), weight.movedim(-2, 0)


def shifted(kernel: Tensor, dx: Tensor, dy: Tensor) -> Tensor:
    """The kernels ``(Q, K, K)`` moved by (dx, dy) cells, ``(N, Q, K, K)``."""
    n = kernel.shape[-1]
    fy, fx = (
        torch.fft.fftfreq(n, dtype=dx.dtype)[:, None],
        torch.fft.rfftfreq(n, dtype=dx.dtype),
    )
    phase = torch.exp(
        -2j * math.pi * (fx * dx[:, None, None, None] + fy * dy[:, None, None, None])
    )
    return torch.fft.irfft2(torch.fft.rfft2(kernel) * phase, s=(n, n))


def most(data: Tensor, weight: Tensor) -> Tensor:
    """How much a free value in every cell would lower chi-square, per source: the most that any model can."""
    inverse = torch.linalg.pinv(weight.movedim(-1, 1), rtol=1e-6, hermitian=True)
    return torch.einsum("nqp,npqr,nrp->n", data, inverse, data)


def changes(change: Record, band: str) -> list[dict[str, float]]:
    """The point sources among the changes, and how much of the change around each is one."""
    half, n = change.kernel.shape[-1] // 2, change.target.shape[0]
    cut = slice(half - CORE, half + CORE + 1)
    o = torch.arange(-CORE, CORE + 1.0)
    core = (torch.hypot(o[:, None], o) < CORE).flatten()
    rows = []
    for sign in (1, -1):
        found = change.detect(band, 8.0, negative=sign < 0)
        x, y = change.target.wcs.world_to_pixel(found["ra_deg"], found["dec_deg"])
        inside = (torch.minimum(x, y) > half + 1) & (torch.maximum(x, y) < n - half - 2)
        x, y = x[inside], y[inside]
        data, weight = (
            m[..., core]
            for m in stamps(change, x.round().long(), y.round().long(), CORE)
        )
        model = shifted(change.kernel[0].double(), x - x.round(), y - y.round())[
            ..., cut, cut
        ].flatten(-2)[..., core]
        norm = torch.einsum("nqp,nqrp,nrp->n", model, weight, model)
        flux = torch.einsum("nqp,nqp->n", model, data) / norm
        columns = {
            "ra_deg": (found["ra_deg"][inside], 6),
            "dec_deg": (found["dec_deg"][inside], 6),
            "snr": (sign * found["snr"][inside], 1),
            "change_nJy": (flux * PITCH**2 * JANSKY * 1e9, 2),
            "ab_magnitude": (
                -2.5 * torch.log10(flux.abs() * PITCH**2 * JANSKY / 3631),
                2,
            ),
            # chi-square that the point source takes away, over what a free value in every cell would
            "explained_by_a_point_source": (flux**2 * norm / most(data, weight), 3),
        }
        lists = [
            [round(v, digits) for v in values.tolist()]
            for values, digits in columns.values()
        ]
        rows += [
            dict(zip(columns, row, strict=True)) for row in zip(*lists, strict=True)
        ]
    return sorted(rows, key=lambda r: -r["explained_by_a_point_source"])


def write(path: str, name: str, rows: list[dict], about: dict) -> None:
    """A table as JSON, one row per line."""
    head = json.dumps(about, indent=1)[:-2]
    lines = ",\n".join(json.dumps(r) for r in rows)
    Path(path).write_text(f'{head},\n "{name}": [\n{lines}\n]}}\n')


def main(
    folder: str,
    table: str,
    band: str,
    out: str,
    threads: str,
    old: str,
    new: str,
    *place: str,
) -> None:
    torch.set_num_threads(int(threads))
    t = time.time()
    target, epochs = square(*map(float, place)), {}
    for name in (old, new):
        paths = sorted(Path(folder).glob(f"{name}_*_nrcblong_cal.fits"))
        paths = [p for p in paths if torchfits.read_header(str(p), 0)["FILTER"] == band]
        epochs[name] = [open_nircam(p, nircam_blur(table), band) for p in paths]
    print(
        {k: len(v) for k, v in epochs.items()},
        "exposures opened",
        round(time.time() - t),
        "s",
        flush=True,
    )

    # the telescope had another roll: the first sky needs the blur of both epochs to be compared with both
    rough = infer(gather([*epochs[new], empty(epochs[old][0])], target), Positive(15))
    shifts = {}
    for k, v in epochs.items():
        epochs[k], shifts[k] = calibrate(v, rough)
        print(
            k,
            "shifts (arcsec)",
            shifts[k]["dx_arcsec"].numpy().round(4),
            shifts[k]["dy_arcsec"].numpy().round(4),
        )
    sky = infer(gather(epochs[old] + epochs[new], target), Positive(30))
    epochs = {k: [without_hits(e, sky) for e in v] for k, v in epochs.items()}
    records = {k: gather(v, target) for k, v in epochs.items()}
    sky = infer(records[old] + records[new], Positive(40))
    print("one sky", round(time.time() - t), "s", flush=True)
    records = {k: gather(v, target, sky=sky) for k, v in epochs.items()}
    change = records[new].change(records[old], sky)
    print("change", round(time.time() - t), "s", flush=True)

    rows = changes(change, band)
    for r in rows[:12]:
        print(r)
    print(len(rows), "changes above 8 sigma", round(time.time() - t), "s")
    table_ = {
        k: {c: v[c].tolist() for c in ("dx_arcsec", "dy_arcsec", "gain")}
        for k, v in shifts.items()
    }
    write(out, "changes", rows, {"band": band, "calibration": table_})
    torch.save(
        {"records": records, "sky": sky, "change": change}, Path(out).with_suffix(".pt")
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
