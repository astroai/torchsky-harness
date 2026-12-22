"""Locked optical/infrared PSF transfer to unseen NIRCam stars on M92."""

from __future__ import annotations

import argparse
from hashlib import sha256 as digest
import json
from pathlib import Path

from astropy.wcs import WCS
import numpy as np
import torch
import torchfits
from torchsky.map.operators.epsf import SplinePixelResponse
from torchsky_harness.subject import identify_subject, sha256

from benchmarks import bench_psf_cross_camera as cross
from benchmarks import stage_psf_lmc_native as native
from benchmarks.stage_psf_m92_native import MANIFEST

wir = cross.wir
ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "scorecards/20261213_psf_nircam_camera_holdout/protocol.json"
PARENT = ROOT / "scorecards/20261213_psf_cross_camera/complete.json"
LOCK = "2aa9bb331953b7547e654e220c63a78b987cd5f0435c75d69001b627ace1cdd5"


def locked():
    if sha256(PROTOCOL) != LOCK:
        raise ValueError("changed target protocol")
    cfg = json.loads(PROTOCOL.read_text())
    for path, key in [
        (MANIFEST, "manifest"),
        (PARENT, "source_scores"),
        (Path(cross.__file__), "source_experiment"),
    ]:
        if sha256(path) != cfg[key + "_sha256"]:
            raise ValueError(f"changed {key}")
    parent = json.loads(PARENT.read_text())
    models = {
        name: torch.tensor(parent[name]["parameters"]["local"], dtype=torch.float64)
        for name in ("decam", "wircam")
    }
    models["pooled"] = torch.tensor(
        parent["decam"]["parameters"]["pooled"], dtype=torch.float64
    )
    return cfg, models


def read(path, record):
    if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
        raise ValueError("changed NIRCam exposure")
    header = torchfits.read_header(str(path), 0)
    native._check_header(
        header,
        dict(
            TELESCOP="JWST",
            INSTRUME="NIRCAM",
            DETECTOR="NRCBLONG",
            FILTER="F277W",
            PUPIL="CLEAR",
            FILENAME=path.name,
            S_WCS="COMPLETE",
            S_PHOTOM="COMPLETE",
            **record["calibration"],
        ),
    )
    science = torchfits.read_header(str(path), "SCI")
    for h in [science, torchfits.read_header(str(path), "ERR")]:
        native._check_header(h, {"BUNIT": "MJy/sr"})
    shape = (wir.w.SIDE,) * 2
    planes, _ = native._read_planes(path, (0, 0, *shape), shape)
    area = planes["AREA"].astype(float) * native._pixel_area(science)[0] * 1e12
    y = planes["SCI"] * area
    sigma = planes["ERR"] * area
    good = (
        (planes["DQ"] == 0)
        & np.isfinite(y)
        & np.isfinite(sigma)
        & (area > 0)
        & (sigma > 0)
    )
    return (
        np.where(good, y, 0),
        np.where(good, 1 / np.where(good, sigma, 1) ** 2, 0),
        WCS(dict(science), fix=False).celestial,
    )


def footprint(positions, config):
    keep = np.ones(len(positions), bool)
    for xy, box in zip(
        positions.transpose(1, 0, 2),
        config["exclude_previous_pilot_xyxy_each"],
        strict=True,
    ):
        center = np.rint(xy)
        keep &= ((center >= wir.R) & (center < wir.w.SIDE - wir.R)).all(1)
        pad = config["exclusion_pad"]
        keep &= ~(
            (center >= np.array(box[:2]) - pad) & (center < np.array(box[2:]) + pad)
        ).all(1)
    return keep


def supported(weight):
    valid = weight > 0
    return valid[..., wir.R2 <= 16].all(-1) & (valid[..., wir.OUTER].mean(-1) > 0.9)


def load(root, cfg):
    records = json.loads(MANIFEST.read_text())["nominal_dithers"]
    files = [root / r["archive_uri"].split("/")[-1] for r in records]
    frames = [read(f, r) for f, r in zip(files, records, strict=True)]
    ref, weight, wcs = frames[0]
    initial, snr = wir.detect(ref, weight > 0)
    world = wcs.all_pix2world(initial, 0)
    points = np.stack(
        [initial] + [t.all_world2pix(world, 0) for x, w, t in frames[1:]], axis=1
    )
    use = (snr >= cfg["threshold"]) & footprint(points, cfg)
    points, snr = points[use], snr[use]
    weights = np.stack(
        [wir.extract(frame[1], points[:, j]) for j, frame in enumerate(frames)], 1
    )
    ok = supported(weights)
    x, y = (points[:, 0] // cfg["tile"]).astype(int).T
    training = (x + y) % 2 == 0
    live = ok[:, 0] & ok[:, 1]
    target = ~training & live
    init = training & (x % 2 == 0) & live & (snr >= cfg["template_threshold"])
    learn = training & (x % 2 == 1) & live
    # Only the first two dithers admit, thin or reject training stars.
    base, cal = cross.partition(points[:, :2], init, learn, target)
    rng = np.random.default_rng(cfg["seed"])
    templates = rng.permutation(np.flatnonzero(base))[: cfg["template_cap"]]
    corrections = rng.permutation(np.flatnonzero(cal))[: cfg["correction_budget"]]
    test = np.flatnonzero(target & ok[:, 2])
    print(
        "candidates, templates, calibration, test",
        len(initial),
        len(templates),
        len(corrections),
        len(test),
        flush=True,
    )
    if (
        len(templates) < cfg["min_templates"]
        or len(corrections) < cfg["correction_budget"]
        or not len(test)
    ):
        raise ValueError("insufficient independent stars for protocol")

    def take(ids, n):
        xy = points[ids, 1 : n + 1]
        image = np.stack(
            [wir.extract(frames[j + 1][0], xy[:, j]) for j in range(n)], axis=1
        )
        w = weights[ids, 1 : n + 1]
        outer = np.nanmedian(
            np.where(w[..., wir.OUTER] > 0, image[..., wir.OUTER], np.nan), axis=-1
        )
        data = np.where(w > 0, image - outer[..., None, None], 0)
        return dict(
            y=data,
            weight=w,
            xy=xy,
            phase=xy - np.rint(xy),
            chip=1
            + (x[ids] * cfg["tile"] >= 1024)
            + 2 * (y[ids] * cfg["tile"] >= 1024),
        )

    meta = dict(
        files=[f.name for f in files],
        peaks=len(initial),
        footprint=len(snr),
        candidates=int((~training).sum()),
        first_two=int(target.sum()),
    )
    for name, ids in [
        ("templates", templates),
        ("calibration", corrections),
        ("evaluation", test),
    ]:
        meta[name] = dict(
            count=len(ids),
            reference_sha256=digest(points[ids, 0].astype("<f8").tobytes()).hexdigest(),
        )
    return (
        take(templates, 1),
        take(corrections, 1),
        take(test, 2),
        [t for _, _, t in frames[1:]],
        meta,
    )


def rows(batch, ids):
    def tensor(key):
        return torch.as_tensor(batch[key][ids], dtype=torch.float64).flatten(0, 1)

    y = tensor("y").flatten(1)
    w = tensor("weight").flatten(1)
    power = (w * y.square()).sum(1, keepdim=True)
    if not bool((torch.isfinite(power) & (power > 0)).all()):
        raise ValueError("invalid stamp power")
    return y, (w / power).sqrt(), tensor("phase")


def solve(x, y):
    fit = torch.linalg.lstsq(x, y[..., None], driver="gelsy")
    if not bool((fit.rank == x.shape[-1]).all()):
        raise ValueError("singular fit")
    return fit.solution


def spline(batch, settings):
    """Fit pre-pixel intensities directly to training stars with local offsets."""
    y, root, phase = rows(batch, slice(None))
    side = settings["side"]
    axis = (torch.arange(side, dtype=y.dtype) - (side - 1) / 2) * settings["pitch"]
    radius = axis[:, None].square() + axis.square()
    initial = torch.exp(-0.5 * radius / settings["initial_sigma"] ** 2)
    amplitude = (initial / initial.sum()).sqrt().requires_grad_()
    shift = torch.zeros_like(phase, requires_grad=True)
    sampling = round(1 / settings["pitch"])

    def response():
        m = amplitude.square()
        return SplinePixelResponse(m / m.sum(), sampling, center_on_mass=True)

    optimizer = torch.optim.LBFGS(
        [amplitude, shift], max_iter=settings["steps"], line_search_fn="strong_wolfe"
    )
    history = []

    def objective():
        optimizer.zero_grad()
        pos = phase + settings["shift_limit"] * shift.tanh()
        p = response()(wir.GRID[None] - pos[:, None, None, :]).flatten(1)
        design = torch.cat((p[..., None], cross.PLANE.expand(len(y), -1, -1)), 2)
        x = design * root[..., None]
        z = y * root
        # The residual is orthogonal to the fitted columns. Differentiating
        # through their least-squares coefficients gives zero contribution.
        coeff = solve(x.detach(), z)
        err = (x @ coeff).squeeze(-1) - z
        loss = err.square().sum() / len(y)
        if not bool(torch.isfinite(loss)):
            raise ValueError("nonfinite template objective")
        loss.backward()
        history.append(float(loss.detach()))
        return loss

    optimizer.step(objective)
    objective()
    if history[-1] > history[0]:
        raise ValueError("template optimization failed")
    with torch.no_grad():
        return response(), dict(
            initial=history[0],
            final=history[-1],
            calls=len(history),
            steps=optimizer.state[amplitude]["n_iter"],
        )


def linearize(template, phase, step):
    if isinstance(template, torch.Tensor):
        return cross.astrometric_design(
            template.expand(len(phase), -1, -1), phase, step=step
        )

    def model(position):
        # Preserve any finite-stamp losses of the analytic pixel integral.
        p = template(wir.GRID[None] - position[:, None, None, :])
        _, modes = cross.design(p, position)
        return p.flatten(1), modes * p.sum((1, 2))[:, None, None]

    p, d = model(phase)
    main = [p]
    changes = [d]
    for delta in torch.eye(2, dtype=phase.dtype) * step:
        hi, high = model(phase + delta)
        lo, low = model(phase - delta)
        main.append((hi - lo) / (2 * step))
        changes.append((high - low) / (2 * step))
    a = torch.cat((torch.stack(main, 2), cross.PLANE.expand(len(phase), -1, -1)), 2)
    return a, torch.stack(changes, 2)


def calibrate(batch, template, foreign, step):
    """Fit only on the second dither. Each foreign vector remains immutable."""
    y, root, phase = rows(batch, slice(None))
    a, d = linearize(template, phase, step)
    full = torch.cat((a, d.flatten(2), y[..., None]), -1)
    block = torch.linalg.qr(full * root[..., None], mode="r").R
    return dict(
        base=y.new_zeros(5),
        **foreign,
        local=cross.fit(block),
        **{"adapt_" + k: cross.fit(block, v) for k, v in foreign.items()},
    )


def measure(batch, template, parameters, step):
    out = {k: [] for k in parameters}
    for i in range(0, len(batch["y"]), 64):
        y, root, phase = rows(batch, slice(i, i + 64))
        a, d = linearize(template, phase, step)
        z = y * root
        for key, theta in parameters.items():
            design = a.clone()
            design[:, :, :3] += d @ theta
            x = design * root[..., None]
            error = torch.zeros_like(y[:, 0])
            for test in (cross.PARITY, ~cross.PARITY):
                coeff = solve(x[:, ~test], z[:, ~test])
                residual = (x[:, test] @ coeff).squeeze(-1) - z[:, test]
                error += residual.square().sum(1)
            result = solve(x, z)[:, :, 0]
            shift = result[:, 1:3] / result[:, :1]
            values = torch.cat((error.sqrt()[:, None], result[:, :1], shift), 1)
            out[key].append(values.numpy())
    return {
        k: np.concatenate(v).reshape(*batch["y"].shape[:2], 4) for k, v in out.items()
    }


def sky_scores(batch, measured, wcs):
    """Apply native shift cuts before mapping centres onto common axes."""
    first, last = wcs
    xy = batch["xy"]

    def project(v):
        p = v.copy()
        world = last.all_pix2world(xy[:, 1] + v[:, 1, 2:], 0)
        p[:, 1, 2:] = first.all_world2pix(world, 0) - xy[:, 0]
        return p

    valid = {k: (v[:, :, 1] > 0).all(1) for k, v in measured.items()}
    good = {
        k: valid[k] & (np.linalg.norm(v[:, :, 2:], axis=-1) <= 1).all(1)
        for k, v in measured.items()
    }
    positive = np.logical_and.reduce(list(valid.values()))
    quality = np.logical_and.reduce(list(good.values()))
    chips = batch["chip"]
    if not positive.any() or not quality.any() or set(chips) != {1, 2, 3, 4}:
        raise ValueError("insufficient common support or detector coverage")
    scores = {}
    for k, v in measured.items():
        mapped = project(v)
        if not np.isfinite(mapped).all():
            raise ValueError("invalid sky measurement")
        deltas = cross.paired(mapped[positive])
        scores[k] = dict(
            positive_count=int(valid[k].sum()),
            retained=int(good[k].sum()),
            last_pixel=dict(
                median=float(np.median(v[:, 1, 0])),
                p90=float(np.quantile(v[:, 1, 0], 0.9)),
            ),
            positive=wir.metrics(deltas),
            quality=wir.metrics(cross.paired(mapped[quality])),
            quadrants={
                str(c): wir.metrics(deltas[chips[positive] == c]) for c in (1, 2, 3, 4)
            },
        )
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cfg, foreign = locked()
    template, cal, held, wcs, meta = load(args.input_dir, cfg)
    empirical, n = wir.profile(
        template["y"][:, 0],
        template["phase"][:, 0],
        template["weight"][:, 0] > 0,
        np.ones(len(template["y"]), bool),
    )
    continuous, history = spline(template, cfg["pixel_spline"])
    parameters = {}
    measurements = {}
    step = cfg["shift_derivative_step"]
    for name, t in zip(cfg["models"], (empirical, continuous), strict=True):
        params = calibrate(cal, t, foreign, step)
        if set(params) != set(cfg["arms"]):
            raise ValueError("changed correction set")
        values = measure(held, t, params, step)
        for key, theta in params.items():
            parameters[name + "_" + key] = theta.tolist()
            measurements[name + "_" + key] = values[key]
    result = dict(
        protocol=LOCK,
        subject=identify_subject(),
        inputs=meta,
        parameters=parameters,
        code={
            p.name: sha256(p)
            for p in map(
                Path, (__file__, cross.__file__, native.__file__, wir.__file__)
            )
        },
        templates=dict(bicubic_count=n, integrated=history),
        scores=sky_scores(held, measurements, wcs),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
