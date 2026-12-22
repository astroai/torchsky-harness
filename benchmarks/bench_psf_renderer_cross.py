"""Cross the source and target PSF renderers on the M92 development split."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from benchmarks import bench_psf_cross_camera as cross
from benchmarks import bench_psf_nircam_camera_holdout as prior
from torchsky_harness.subject import identify_subject, sha256

wir = cross.wir
PROTOCOL = (
    Path(__file__).parent / "scorecards/20261214_psf_renderer_cross/protocol.json"
)
LOCK = "e47ba14d95c6b2488525d95a97ea2352594d8124f262c2591ae24cfbed01a59a"
FAILURES = (
    "ok",
    "singular",
    "nonpositive",
    "shift_limit_or_no_descent",
    "iteration_limit",
)


def stamps(xy, images, weights):
    """Format a disjoint native stamp batch as in the locked target run."""
    valid = weights > 0
    outer = np.nanmedian(
        np.where(valid[..., wir.OUTER], images[..., wir.OUTER], np.nan), axis=-1
    )
    return {
        "y": np.where(valid, images - outer[..., None, None], 0),
        "weight": weights,
        "phase": xy - np.rint(xy),
    }


def decam_groups(root, detectors):
    dec = cross.dec
    cards = prior.ROOT / "scorecards"
    groups, _, held, _, _, _ = dec.load(
        root,
        cards / "20261211_decam_r_repeat",
        root / "mesh-extra.npz",
        cards / "20261212_psf_residual_learning/decam",
    )
    learning, _ = dec.repeat.match(
        {key: dict(group, held=~group["held"]) for key, group in groups.items()}
    )
    for chip in detectors:
        base_rows, learn_rows = [], []
        for side, visit in zip(("first", "second"), dec.repeat.VISITS, strict=True):
            group = groups[visit, chip]
            ids = group["number"]
            learn = np.isin(ids, learning[side][learning[side][:, 0] == chip, 1])
            test = np.isin(ids, held[side][held[side][:, 0] == chip, 1])
            xy = group["xy"]
            order = {int(number): i for i, number in enumerate(ids)}
            paired = [order[n] for c, n in learning[side] if c == chip]
            base = ~group["held"] & ~learn & cross.separate(xy[:, None], learn | test)
            images = group["mesh"][:, 3:-3, 3:-3]
            weights = group["weight"][:, 3:-3, 3:-3]
            base_rows.append(
                stamps(xy[base, None], images[base, None], weights[base, None])
            )
            learn_rows.append((xy[paired], images[paired], weights[paired]))
        yield (
            str(chip),
            base_rows,
            stamps(*(np.stack(z, 1) for z in zip(*learn_rows, strict=True))),
        )


def wircam_groups(root, n_visits):
    w = cross.w
    pairs = w.verified_pairs(root)
    for chip, name in enumerate(w.DETECTORS, 1):
        image, live = w.read_chip(pairs[0][1], chip)
        spectrum = w.spectrum(image, live)
        xy, cal, snr, _, _ = wir.targets(image, live)
        anchor = cal & ((xy[:, 0] // 128) % 2 == 0)
        positions, images, masks = [], [], []
        for _, path, _ in pairs[-w.N_TEST :]:
            image, live = w.read_chip(path, chip)
            pos = wir.align(
                xy, anchor, w.shift(spectrum, w.spectrum(image, live)), image, live
            )
            positions.append(pos)
            images.append(wir.extract(image, pos))
            masks.append(wir.extract(live, pos))
        mask = np.stack(masks, 1)
        support = prior.supported(mask).all(1)
        xy = np.stack(positions, 1)
        base, learn = cross.partition(
            xy,
            anchor & (snr > 10) & (snr < 30) & support,
            cal & ~anchor & support,
            ~cal & support,
        )
        images = np.stack(images, 1)
        base_rows = [
            stamps(xy[base, j : j + 1], images[base, j : j + 1], mask[base, j : j + 1])
            for j in range(n_visits)
        ]
        yield (
            name,
            base_rows,
            stamps(
                xy[learn, :n_visits], images[learn, :n_visits], mask[learn, :n_visits]
            ),
        )


def bicubic_lattice(kernel: Tensor, position: Tensor) -> Tensor:
    """Keys cubic convolution with PyTorch's a=-0.75 and zero extension."""
    axis = torch.arange(-wir.R, wir.R + 1, dtype=position.dtype, device=position.device)
    size = kernel.shape[0]
    coordinates = axis[None, None, :] + size // 2 - position[:, :, None]
    neighbors = coordinates.floor().long()[..., None] + torch.arange(
        -1, 3, device=position.device
    )
    distance = (coordinates[..., None] - neighbors).abs()
    a = -0.75
    weights = torch.where(
        distance <= 1,
        ((a + 2) * distance - (a + 3)) * distance.square() + 1,
        ((a * distance - 5 * a) * distance + 8 * a) * distance - 4 * a,
    )
    weights = weights * ((neighbors >= 0) & (neighbors < size))
    x, y = neighbors.clamp(0, size - 1).unbind(1)
    wx, wy = weights.unbind(1)
    samples = kernel[y[:, :, None, :, None], x[:, None, :, None, :]]
    return (samples * wy[:, :, None, :, None] * wx[:, None, :, None, :]).sum((-2, -1))


@dataclass(frozen=True)
class Renderers:
    continuous: object
    sampled: Tensor
    empirical: Tensor

    def pixels(self, name, position):
        if name == "integrated":
            return self.continuous(wir.GRID[None] - position[:, None, None, :])
        return bicubic_lattice(getattr(self, name), position)

    def response(self, name, position, theta):
        p = self.pixels(name, position)
        _, modes = cross.design(p, position)
        return p.flatten(1) + (modes @ theta) * p.sum((1, 2))[:, None]


def templates(batch, settings):
    continuous, history = prior.spline(batch, settings)
    empirical, count = wir.profile(
        batch["y"][:, 0],
        batch["phase"][:, 0],
        batch["weight"][:, 0] > 0,
        np.ones(len(batch["y"]), dtype=bool),
    )
    i = torch.arange(-wir.R - 2, wir.R + 3, dtype=wir.GRID.dtype)
    y, x = torch.meshgrid(i, i, indexing="ij")
    sampled = continuous(torch.stack((x, y), -1))
    return Renderers(continuous, sampled, empirical), {
        "candidates": len(batch["y"]),
        "empirical_positive": count,
        "spline": history,
    }


def local_design(renderer, name, position, step):
    """Learn the same five stencil coordinates for every rendering arm."""

    def evaluate(pos):
        p = renderer.pixels(name, pos)
        _, d = cross.design(p, pos)
        return p.flatten(1), d * p.sum((1, 2))[:, None, None]

    p, d = evaluate(position)
    columns, modes = [p], [d]
    for direction in torch.eye(2, dtype=position.dtype) * step:
        hi, high = evaluate(position + direction)
        lo, low = evaluate(position - direction)
        columns.append((hi - lo) / (2 * step))
        modes.append((high - low) / (2 * step))
    design = torch.cat((torch.stack(columns, 2), cross.PLANE.expand(len(p), -1, -1)), 2)
    return design, torch.stack(modes, 2)


def compress(batch, renderer, name, step):
    y, root, phase = prior.rows(batch, slice(None))
    a, d = local_design(renderer, name, phase, step)
    full = torch.cat((a, d.flatten(2), y[..., None]), -1)
    return torch.linalg.qr(full * root[..., None], mode="r").R


def ground(groups, config, step):
    groups = list(groups)
    sizes = [len(learn["y"]) for _, _, learn in groups]
    order = np.random.default_rng(config["seed"]).permutation(sum(sizes))
    chosen = order[: config["ground_correction_stars_per_camera"]]
    if len(chosen) < config["ground_correction_stars_per_camera"]:
        raise ValueError("missing matched ground calibration stars")
    blocks = {name: [] for name in config["renderers"]}
    details = {}
    offset = 0
    for (chip, base, learn), count in zip(groups, sizes, strict=True):
        selected = np.sort(
            chosen[(chosen >= offset) & (chosen < offset + count)] - offset
        )
        offset += count
        if not len(selected):
            continue
        print("ground templates", chip, "calibration stars", len(selected), flush=True)
        details[chip] = {"correction_stars": len(selected), "templates": []}
        for visit, data in enumerate(base):
            ids = np.random.default_rng(config["seed"]).permutation(len(data["y"]))
            ids = ids[: config["ground_template_cap_per_detector_visit"]]
            model, meta = templates(
                {k: v[ids] for k, v in data.items()}, config["spline"]
            )
            details[chip]["templates"].append(meta)
            cal = {k: v[selected, visit : visit + 1] for k, v in learn.items()}
            for name, tables in blocks.items():
                tables.append(compress(cal, model, name, step))
    return {k: torch.cat(v) for k, v in blocks.items()}, details


def weighted_fit(design, y, root):
    """Solve independent postage stamps while keeping each rank result."""
    x = design * root[..., None]
    z = y * root
    fit = torch.linalg.lstsq(x, z[..., None], driver="gelsy")
    return fit.solution[..., 0], fit.rank == design.shape[-1]


def stellar_result(p, y, root):
    design = torch.cat((p[..., None], cross.PLANE.expand(len(y), -1, -1)), 2)
    coeff, valid = weighted_fit(design, y, root)
    residual = ((design @ coeff[..., None])[..., 0] - y) * root
    return coeff[:, 0], residual.square().sum(1), valid


def shift_status(flux, good, shift, limit):
    status = torch.zeros(len(flux), dtype=torch.long)
    status[torch.linalg.vector_norm(shift, dim=1) > limit] = 3
    status[flux <= 0] = 2
    status[~good | ~torch.isfinite(flux) | ~torch.isfinite(shift).all(1)] = 1
    return status


def one_step(design, y, root, limit):
    coeff, valid = weighted_fit(design, y, root)
    offset = coeff[:, 1:3] / coeff[:, :1]
    status = shift_status(coeff[:, 0], valid, offset, limit)
    error = torch.zeros_like(y[:, 0])
    for held in (cross.PARITY, ~cross.PARITY):
        coeff_half, ranked = weighted_fit(design[:, ~held], y[:, ~held], root[:, ~held])
        prediction = (design[:, held] @ coeff_half[..., None])[..., 0]
        error += ((prediction - y[:, held]) * root[:, held]).square().sum(1)
        error[~ranked] = torch.nan
    return torch.cat(
        (
            coeff[:, :1],
            offset,
            design[:, :, 0].amin(1, keepdim=True),
            error.sqrt()[:, None],
        ),
        1,
    ), status


def iterate(response, y, root, phase, settings):
    """Profile flux and a plane and take damped exact centroid steps."""
    position = phase.clone()
    flux = torch.full_like(y[:, 0], torch.nan)
    minimum = flux.clone()
    status = torch.full((len(y),), 4, dtype=torch.long)
    eye = torch.eye(2, dtype=phase.dtype)
    for _ in range(settings["steps"]):
        active = torch.where(status == 4)[0]
        if not len(active):
            break
        pos, image, weight = position[active], y[active], root[active]
        p = response(pos)
        f, loss, valid = stellar_result(p, image, weight)
        flux[active], minimum[active] = f, p.amin(1)
        good = valid & (f > 0) & torch.isfinite(f)
        status[active[~good]] = shift_status(
            f[~good],
            valid[~good],
            pos[~good] - phase[active[~good]],
            settings["shift_limit"],
        )
        if not bool(good.any()):
            continue
        active, pos, image, weight, p, f, loss = (
            v[good] for v in (active, pos, image, weight, p, f, loss)
        )
        derivatives = [
            torch.func.jvp(response, (pos,), (e.expand_as(pos),))[1] for e in eye
        ]
        design = torch.cat(
            (torch.stack((p, *derivatives), 2), cross.PLANE.expand(len(p), -1, -1)), 2
        )
        coeff, valid = weighted_fit(design, image, weight)
        delta = coeff[:, 1:3] / f[:, None]
        valid &= torch.isfinite(delta).all(1)
        done = valid & (
            torch.linalg.vector_norm(delta, dim=1) <= settings["position_tolerance"]
        )
        status[active[~valid]] = 1
        status[active[done]] = 0
        line = valid & ~done
        active, pos, image, weight, loss, delta = (
            v[line] for v in (active, pos, image, weight, loss, delta)
        )
        for fraction in (1, 0.5, 0.25, 0.125, 0.0625, 0.03125):
            if not len(active):
                break
            trial = pos + fraction * delta
            within = (
                torch.linalg.vector_norm(trial - phase[active], dim=1)
                <= settings["shift_limit"]
            )
            candidate = torch.where(within[:, None], trial, pos)
            shape = response(candidate)
            amplitude, score, rank = stellar_result(shape, image, weight)
            accept = within & rank & (amplitude > 0) & (score < loss)
            accepted = active[accept]
            position[accepted] = trial[accept]
            flux[accepted], minimum[accepted] = amplitude[accept], shape[accept].amin(1)
            active, pos, image, weight, loss, delta = (
                v[~accept] for v in (active, pos, image, weight, loss, delta)
            )
        status[active] = 3
    result = torch.cat((flux[:, None], position - phase, minimum[:, None]), 1)
    return result, status


def measure(batch, renderer, name, arms, step, settings):
    linear = {key: [] for key in arms}
    refined = {key: [] for key in arms if key != "fixed_slope"}
    limit = settings["shift_limit"]
    for start in range(0, len(batch["y"]), 64):
        y, root, phase = prior.rows(batch, slice(start, start + 64))
        a, d = local_design(renderer, name, phase, step)
        for key, theta in arms.items():
            design = a.clone()
            k = 1 if key == "fixed_slope" else 3
            design[:, :, :k] += d[:, :, :k] @ theta
            linear[key].append(one_step(design, y, root, limit))
            if key in refined:

                def response(pos, theta=theta):
                    return renderer.response(name, pos, theta)

                refined[key].append(iterate(response, y, root, phase, settings))

    def concatenate(results):
        shape = batch["y"].shape[:2]
        return {
            key: (
                torch.cat([data for data, _ in v]).numpy().reshape(*shape, -1),
                torch.cat([status for _, status in v]).numpy().reshape(shape),
            )
            for key, v in results.items()
        }

    return concatenate(linear), concatenate(refined)


def quantiles(data):
    if not len(data):
        return None
    med, p90, p99 = np.percentile(data, [50, 90, 99])
    return {"median": float(med), "p90": float(p90), "p99": float(p99)}


def summarize(batch, measurements, wcs):
    first, last = wcs
    xy = batch["xy"]
    usable = {key: (status == 0).all(1) for key, (_, status) in measurements.items()}
    common = np.logical_and.reduce(list(usable.values()))
    scores = {}
    for key, (values, status) in measurements.items():
        own = usable[key]
        mapped = np.pad(values[..., :3], ((0, 0), (0, 0), (1, 0)))
        world = last.all_pix2world(xy[own, 1] + values[own, 1, 1:3], 0)
        mapped[own, 1, 2:] = first.all_world2pix(world, 0) - xy[own, 0]

        def metrics(selection, mapped=mapped):
            if not selection.any():
                return {"stars": 0}
            paired = cross.paired(mapped[selection])[:, 0]
            return {
                "stars": len(paired),
                "mmag": quantiles(paired[:, 0]),
                "pixels": quantiles(paired[:, 1]),
            }

        score = {
            "attempted": len(values),
            "successful": int(own.sum()),
            "exposure_failures": {
                label: int((status == code).sum())
                for code, label in enumerate(FAILURES)
            },
            "negative_profile_stamps": int((values[..., 3] < -1e-12).sum()),
            "own": metrics(own),
            "common": metrics(common),
            "quadrants": {
                str(c): metrics(common & (batch["chip"] == c)) for c in range(1, 5)
            },
        }
        if values.shape[-1] == 5:
            error = values[:, 1, 4]
            score["one_step_pixel_last"] = quantiles(error[np.isfinite(error)])
        scores[key] = score
    return scores


def ground_parameters(tables, names):
    result = {}
    for name in names:
        decam, wircam = (tables[c][name] for c in ("decam", "wircam"))
        blocks = [row / np.sqrt(len(row)) for row in (decam, wircam)]
        result[name] = {
            "decam": cross.fit(blocks[0]),
            "wircam": cross.fit(blocks[1]),
            "pooled": cross.fit(torch.cat(blocks)),
        }
    return result


def run(args):
    start = time.monotonic()
    if sha256(PROTOCOL) != LOCK:
        raise ValueError("changed development protocol")
    config = json.loads(PROTOCOL.read_text())
    previous, _ = prior.locked()
    if config["parent"] != prior.LOCK:
        raise ValueError("changed M92 development split")
    step = previous["shift_derivative_step"]
    names = config["renderers"]
    groups = {
        "decam": decam_groups(args.decam, config["decam_detectors"]),
        "wircam": wircam_groups(args.wircam, config["ground_visits_per_star"]),
    }
    tables, budgets = {}, {}
    for camera, source in groups.items():
        tables[camera], budgets[camera] = ground(source, config, step)
    foreign = ground_parameters(tables, names)

    base, cal, held, wcs, inputs = prior.load(args.input_dir, previous)
    renderer, target_budget = templates(base, config["spline"])
    parameters, measured = {}, {}
    for target in names:
        print("M92 renderer", target, flush=True)
        blocks = compress(cal, renderer, target, step)
        arms = {
            "base": blocks.new_zeros(5),
            "local": cross.fit(blocks),
            "decam_matched": foreign[target]["decam"],
            "wircam_matched": foreign[target]["wircam"],
        }
        for source, corrections in foreign.items():
            theta = corrections["pooled"]
            arms[f"pooled_{source}"] = theta
            arms[f"adapt_{source}"] = cross.fit(blocks, theta)
        arms["fixed_slope"] = arms["pooled_" + target]
        parameters[target] = {key: theta.tolist() for key, theta in arms.items()}
        linear, iterative = measure(
            held, renderer, target, arms, step, config["iterative"]
        )
        for fitter, results in (("linear", linear), ("iterative", iterative)):
            measured.update(
                {f"{fitter}/{target}/{key}": pair for key, pair in results.items()}
            )

    output = {
        "protocol": LOCK,
        "code": sha256(Path(__file__)),
        "subject": identify_subject(),
        "inputs": inputs,
        "ground_budgets": budgets,
        "target_budget": target_budget,
        "target_correction_stars": len(cal["y"]),
        "ground_coefficients": {
            k: {camera: th.tolist() for camera, th in v.items()}
            for k, v in foreign.items()
        },
        "parameters": parameters,
        "scores": summarize(held, measured, wcs),
        "elapsed_seconds": time.monotonic() - start,
        "torch_threads": torch.get_num_threads(),
    }
    # JSON scorecard is compact. Keep per-star signed measurements separately.
    args.output.mkdir(parents=True, exist_ok=False)
    artifact = args.output / "attempts.json.gz"
    with gzip.open(artifact, "wt") as file:
        json.dump(
            {
                "fields": [
                    "flux",
                    "dx",
                    "dy",
                    "minimum_psf",
                    "one_step_pixel_error_if_present",
                ],
                "statuses": FAILURES,
                "xy": held["xy"].tolist(),
                "quadrant": held["chip"].tolist(),
                "arms": {
                    k: {
                        "values": np.where(
                            np.isfinite(v), v.astype(object), None
                        ).tolist(),
                        "status": s.tolist(),
                    }
                    for k, (v, s) in measured.items()
                },
            },
            file,
            allow_nan=False,
        )
    output["attempts_sha256"] = sha256(artifact)
    (args.output / "scores.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("decam", "wircam", "input-dir", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
