"""Reciprocal WIRCam / DECam transfer of a correction to a local empirical PSF."""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.nn.functional import grid_sample
import torchfits
from torchsky.map.operators.stellar_photometry import (
    fit_shared_response,
    stellar_shape_modes,
)
from torchsky_harness.subject import identify_subject, sha256

from benchmarks import bench_psf_decam_sky_cadence as dec
from benchmarks import bench_psf_wircam_stars as wir

w = wir.w
SEED = 20261213
BUDGETS = (32, 128)
PLANE = torch.cat((torch.ones_like(wir.GRID[..., :1]), wir.GRID), -1).reshape(-1, 3)
PARITY = torch.from_numpy(((wir.X + wir.Y) % 2 == 0).ravel())


def separate(centers, reference):
    """Exclude a shared native pixel in any visit, including diagonal contact."""
    clear = np.ones(len(centers), bool)
    for j in range(centers.shape[1]):
        other = np.rint(centers[reference, j])
        distance = cKDTree(other).query(np.rint(centers[:, j]), p=np.inf)[0]
        clear &= distance > 2 * wir.R
    return clear


def partition(xy, base, learn, test):
    """Separate the three roles and thin overlapping training cutouts."""
    if np.any(base.astype(int) + learn + test > 1):
        raise ValueError("overlapping star roles")
    learn = learn & separate(xy, test)
    keep = np.zeros(len(xy), bool)
    ids = np.flatnonzero(learn)
    # One training example per intersecting footprint. Always keep the
    # visits of a given star together. Score all supported test stars.
    allowed = np.ones(len(ids), bool)
    centers = np.rint(xy[ids])
    trees = [cKDTree(v) for v in centers.transpose(1, 0, 2)]
    for i in np.random.default_rng(SEED).permutation(len(ids)):
        if allowed[i]:
            keep[ids[i]] = True
            for j, tree in enumerate(trees):
                allowed[tree.query_ball_point(centers[i, j], 2 * wir.R, p=np.inf)] = (
                    False
                )
    return base & separate(xy, test | keep), keep


def stamp_batch(xy, data, weights, templates, chip):
    phase = xy - np.rint(xy)
    live = weights > 0
    outer = np.nanmedian(
        np.where(live[..., wir.OUTER], data[..., wir.OUTER], np.nan), axis=-1
    )
    y = np.where(live, data - outer[..., None, None], 0.0)
    return dict(
        y=y,
        weight=weights,
        phase=phase,
        xy=xy,
        template=np.broadcast_to(torch.stack(templates).numpy(), data.shape).copy(),
        chip=np.full(len(y), chip, dtype=int),
    )


def stack(rows):
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def empirical(xy, data, weight, base, learn, test, chip):
    """Build a detector/visit template using only the disjoint base sample."""
    base, learn = partition(xy, base, learn, test)
    kernel = []
    for j in range(xy.shape[1]):
        delta = xy[:, j] - np.rint(xy[:, j])
        p, _ = wir.profile(data[:, j], delta, weight[:, j] > 0, base)
        kernel.append(p)

    def take(sel):
        return stamp_batch(xy[sel], data[sel], weight[sel], kernel, chip)

    return take(learn), take(test), int(base.sum())


def wircam(root):
    pairs = w.verified_pairs(root)
    train, held, meta = [], [], {}
    for chip, name in enumerate(w.DETECTORS, 1):
        image, live = w.read_chip(pairs[0][1], chip)
        spec = w.spectrum(image, live)
        xy, cal, snr, _, _ = wir.targets(image, live)
        anchor = cal & ((xy[:, 0] // 128) % 2 == 0)
        positions, data, weights = [], [], []
        for _, path, _ in pairs[-w.N_TEST :]:
            x, m = w.read_chip(path, chip)
            pred = wir.align(xy, anchor, w.shift(spec, w.spectrum(x, m)), x, m)
            positions.append(pred)
            data.append(wir.extract(x, pred))
            weights.append(wir.extract(m, pred))
        mask = np.stack(weights, 1)
        ok = mask[..., wir.R2 <= 16].all((1, 2)) & (
            mask[..., wir.OUTER].mean(-1) > 0.9
        ).all(1)
        init = anchor & (snr > 10) & (snr < 30) & ok
        a, b, n = empirical(
            np.stack(positions, 1),
            np.stack(data, 1),
            mask,
            init,
            cal & ~anchor & ok,
            ~cal & ok,
            chip,
        )
        train.append(a)
        held.append(b)
        meta[name] = dict(
            base=n, train=len(a["y"]), test=len(b["y"]), candidates=int(sum(~cal))
        )
    return (
        stack(train),
        stack(held),
        dict(visits=list(wir.SCORE), counts=meta, manifest=sha256(w.MANIFEST)),
    )


def decam(work):
    cards = Path("benchmarks/scorecards")
    cache = work / "mesh-extra.npz"
    groups, _, test_ids, _, _, _ = dec.load(
        work,
        cards / "20261211_decam_r_repeat",
        cache,
        cards / "20261212_psf_residual_learning/decam",
    )
    pairs, _ = dec.repeat.match(
        {k: dict(g, held=~g["held"]) for k, g in groups.items()}
    )
    for cohort in pairs, test_ids:
        np.testing.assert_array_equal(cohort["first"][:, 0], cohort["second"][:, 0])
    train, held, meta = [], [], {}
    for chip in dec.repeat.pilot.CHIPS:
        rows = []
        for v, visit in zip(("first", "second"), dec.repeat.VISITS, strict=True):
            group = groups[visit, chip]
            lookup = {int(n): i for i, n in enumerate(group["number"])}

            def indices(ids):
                return [lookup[int(n)] for c, n in ids[v] if c == chip]

            learn = indices(pairs)
            test = indices(test_ids)
            base = ~group["held"]
            base[learn] = False
            # Base stars need no cross-visit match. Only the other rows do.
            rows.append((group, learn, test, base))
        templates = []
        for g, learn, test, base in rows:
            xy = g["xy"]
            base &= separate(xy[:, None], np.isin(np.arange(len(xy)), learn + test))
            if not base.any():
                raise ValueError("missing template stars")
            p, _ = wir.profile(
                g["mesh"][:, 3:-3, 3:-3],
                xy - np.rint(xy),
                g["weight"][:, 3:-3, 3:-3] > 0,
                base,
            )
            templates.append(p)

        def take(field):
            coords, images, weights = [], [], []
            for row in rows:
                g = row[0]
                idx = row[field]
                x = g["xy"][idx]
                coords.append(x)
                images.append(g["mesh"][idx, 3:-3, 3:-3])
                weights.append(g["weight"][idx, 3:-3, 3:-3])
            return stamp_batch(
                *(np.stack(z, 1) for z in (coords, images, weights)), templates, chip
            )

        a, b = take(1), take(2)
        joined = np.concatenate((a["xy"], b["xy"]))
        if not separate(joined, np.arange(len(joined)) >= len(a["xy"]))[
            : len(a["xy"])
        ].all():
            raise ValueError("overlap between DECam calibration and evaluation pixels")
        train.append(a)
        held.append(b)
        meta[str(chip)] = dict(
            base=[int(row[3].sum()) for row in rows],
            train=len(a["y"]),
            test=len(b["y"]),
        )
    a, b = stack(train), stack(held)
    if len(a["y"]) != 925 or len(b["y"]) != 301:
        raise ValueError("changed DECam calibration or evaluation sample")
    return (
        a,
        b,
        dict(
            visits=list(dec.repeat.VISITS),
            counts=meta,
            manifest=sha256(dec.repeat.MANIFEST),
            cache=sha256(cache),
        ),
    )


def design(psf, phase):
    """A shared stencil on native pixels with exact stamp moment constraints."""
    p = psf / psf.sum((-2, -1), keepdim=True)
    dx, dy, xx, yy, _ = stellar_shape_modes(p).unbind(1)
    tangent = torch.stack((p, dx, dy), dim=-1).flatten(1, 2)

    def diff(a, dim):
        z = torch.nn.functional.pad(a, (1, 1, 1, 1))
        if dim == -1:
            return (z[:, 1:-1, :-2] - z[:, 1:-1, 2:]) / 2, z[:, 1:-1, :-2] + z[
                :, 1:-1, 2:
            ] - 2 * a
        return (z[:, :-2, 1:-1] - z[:, 2:, 1:-1]) / 2, z[:, :-2, 1:-1] + z[
            :, 2:, 1:-1
        ] - 2 * a

    xxx, xxxx = diff(xx, -1)
    yyy, yyyy = diff(yy, -2)
    angle = phase[..., None, None] * (2 * torch.pi)
    cx, cy = angle.cos().unbind(1)
    sx, sy = angle.sin().unbind(1)
    # Even and odd derivative orders share the parity of their phase term.
    basis = torch.stack(
        (
            xx + yy,
            xxxx + yyyy,
            cx * xx + cy * yy,
            sx * xxx + sy * yyy,
            cx * xxxx + cy * yyyy,
        ),
        -1,
    ).flatten(1, 2)
    # Remove changes in total flux and centroid even at truncated edges.
    modes = basis - tangent @ torch.linalg.solve(PLANE.T @ tangent, PLANE.T @ basis)
    a = torch.cat((tangent, PLANE.expand(len(p), -1, -1)), 2)
    return a, modes


def render(template, phase):
    grid = (wir.GRID[None] - phase[:, None, None, :]) / wir.R
    shifted = grid_sample(template[:, None], grid, mode="bicubic", align_corners=True)[
        :, 0
    ]
    return design(shifted, phase)


def astrometric_design(template, phase, *, step):
    """Linearize the complete response, including the phase-dependent residual."""
    nominal, modes = render(template, phase)
    if step is None:
        return nominal, modes.unsqueeze(-2)
    changes = [modes]
    for j, d in enumerate(torch.eye(2, dtype=phase.dtype) * step):
        plus, high = render(template, phase + d)
        minus, low = render(template, phase - d)
        nominal[:, :, j + 1] = (plus[:, :, 0] - minus[:, :, 0]) / (2 * step)
        changes.append((high - low) / (2 * step))
    return nominal, torch.stack(changes, dim=2)


def chunks(batch, step):
    for start in range(0, len(batch["y"]), 128):

        def tensor(name):
            return torch.as_tensor(
                batch[name][start : start + 128], dtype=torch.float64
            ).flatten(0, 1)

        a, modes = astrometric_design(tensor("template"), tensor("phase"), step=step)
        y = tensor("y").flatten(1)
        weight = tensor("weight").flatten(1)
        power = (weight * y.square()).sum(1, keepdim=True)
        if not bool((torch.isfinite(power) & (power > 0)).all()):
            raise ValueError("invalid stamp power")
        yield y, (weight / power).sqrt(), a, modes


def compress(batch, step):
    """Preserve all local and shared objectives, including the constant."""
    blocks = []
    for y, root, a, modes in chunks(batch, step):
        full = torch.cat((a, modes.flatten(2), y[..., None]), -1)
        blocks.append(torch.linalg.qr(full * root[..., None], mode="r").R)
    return torch.cat(blocks).reshape(*batch["y"].shape[:2], *blocks[0].shape[-2:])


def fit(block, frozen=None):
    """Adapt the static response alone when phase coefficients are frozen."""
    a = block[:, :, :6].clone()
    modes = block[:, :, 6:-1].unflatten(-1, (-1, 5))
    if frozen is not None:
        a[:, :, : modes.shape[2]] += modes[..., 2:] @ frozen[2:]
        modes = modes[..., :2]
    y = block[:, :, -1]
    model = fit_shared_response(
        y, a, modes, inverse_variance=torch.ones_like(y), max_steps=4
    )
    return model.response if frozen is None else torch.cat((model.response, frozen[2:]))


def learn(tables):
    """Only training blocks enter this function. Shuffle by star, never by stamp."""
    ordered = {}
    for name, table in tables.items():
        if len(table) < max(BUDGETS):
            raise ValueError("insufficient calibration budget")
        ordered[name] = table[np.random.default_rng(SEED).permutation(len(table))]

    def balanced(rows):
        # Equal total weight per camera independent of number of visits or stars.
        return torch.cat(
            [r.flatten(0, 1) / (r.shape[0] * r.shape[1]) ** 0.5 for r in rows]
        )

    full = {k: fit(balanced([r])) for k, r in ordered.items()}
    pooled = fit(balanced(ordered.values()))
    models = {}
    for name, other in (("decam", "wircam"), ("wircam", "decam")):
        foreign = full[other]
        arms = dict(
            base=torch.zeros_like(foreign),
            foreign=foreign,
            local=full[name],
            pooled=pooled,
            adapt=fit(balanced([ordered[name]]), foreign),
        )
        for n in BUDGETS:
            part = ordered[name][:n]
            arms[f"local_{n}"] = fit(balanced([part]))
            arms[f"pooled_{n}"] = fit(balanced([part, ordered[other]]))
            arms[f"adapt_{n}"] = fit(balanced([part]), foreign)
        models[name] = arms
    return models


def measure(batch, models, step):
    """Two-way pixel prediction and independent full-stamp flux and shift fits."""
    result = {name: [] for name in models}
    for y, root, a, modes in chunks(batch, step):
        for name, theta in models.items():
            design = a.clone()
            design[:, :, : modes.shape[2]] += modes @ theta
            x = design * root[..., None]
            z = (y * root)[..., None]

            def solve(mask):
                sol = torch.linalg.lstsq(x[:, mask], z[:, mask], driver="gelsy")
                if not bool((sol.rank == x.shape[-1]).all()):
                    raise ValueError("singular photometry")
                return sol.solution

            error = torch.zeros_like(y[:, 0])
            for held in (PARITY, ~PARITY):
                diff = x[:, held] @ solve(~held) - z[:, held]
                error += diff.square().sum((1, 2))
            b = solve(slice(None))[:, :, 0]
            shift = b[:, 1:3] / b[:, :1]
            result[name].append(
                torch.cat((error.sqrt()[:, None], b[:, :1], shift), 1).numpy()
            )
    return {
        k: np.concatenate(v).reshape(*batch["y"].shape[:2], 4)
        for k, v in result.items()
    }


def reference_offsets(batch, values, work):
    """Evaluate DECam offsets in first-visit pixel axes using the archive WCS."""
    from astropy.wcs import WCS, FITSFixedWarning
    from benchmarks.stage_psf_decam_mosaic import download_product, inspect_product

    manifest = json.loads(dec.repeat.MANIFEST.read_text())
    visits = {v["exposure_id"]: v for v in manifest["visits"]}
    transforms = []
    for visit in dec.repeat.VISITS:
        meta = visits[visit]["products"]["image"]
        if not (work / "input" / meta["filename"]).is_file():
            raise FileNotFoundError(meta["filename"])
        path = download_product(meta, work / "input")
        ccd = inspect_product(path, visit, set(dec.repeat.pilot.CHIPS))["ccd"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)
            transforms.append(
                {
                    i: WCS(
                        dict(torchfits.read_header(str(path), hdu=c["hdu"]))
                    ).celestial
                    for i, c in ccd.items()
                }
            )
    for chip in np.unique(batch["chip"]):
        ids = batch["chip"] == chip
        xy = batch["xy"][ids]
        first, second = [m[chip] for m in transforms]
        for value in values.values():
            native = xy[:, 1] + value[ids, 1, 2:]
            world = second.all_pix2world(native, 0)
            value[ids, 1, 2:] = first.all_world2pix(world, 0) - xy[:, 0]


def paired(values):
    """Per-pair median centering scores only relative repeatability."""
    log = np.log(values[:, :, 1])
    pos = values[:, :, 2:]
    out = []
    for a, b in combinations(range(log.shape[1]), 2):
        flux = (log[:, a] - log[:, b]) * 2500 / np.log(10)
        xy = pos[:, a] - pos[:, b]
        out.append(
            np.stack(
                (
                    abs(flux - np.median(flux)),
                    np.linalg.norm(xy - np.median(xy, axis=0), axis=1),
                ),
                axis=1,
            )
        )
    return np.stack(out, 1)


def summarize(batch, values, work=None):
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("nonfinite prediction")
    positive = {k: (v[:, :, 1] > 0).all(1) for k, v in values.items()}
    uncensored = np.logical_and.reduce(list(positive.values()))
    good = {
        k: positive[k] & (np.linalg.norm(v[:, :, 2:], axis=-1) <= 1).all(1)
        for k, v in values.items()
    }
    common = np.logical_and.reduce(list(good.values()))
    if not common.any():
        raise ValueError("empty common cohort")
    if work is not None:
        values = {k: v.copy() for k, v in values.items()}
        reference_offsets(batch, values, work)
    chips = batch["chip"]
    if set(chips[uncensored]) != set(chips):
        raise ValueError("no positive-flux common cohort on a detector")
    scores = {}
    for k, v in values.items():
        diff = paired(v[common])
        all_positive = paired(v[uncensored])
        pixel = v[:, :, 0]
        star = wir.metrics(diff)
        detectors = {}
        for c in np.unique(chips):
            test = chips == c
            rows = test[common]
            detectors[str(c)] = dict(
                pixel=float(np.median(pixel[test])),
                quality=wir.metrics(diff[rows]),
                positive=wir.metrics(all_positive[test[uncensored]]),
            )
        scores[k] = dict(
            pixel=dict(
                median=float(np.median(pixel)), p90=float(np.quantile(pixel, 0.9))
            ),
            positive=wir.metrics(all_positive),
            positive_count=int(positive[k].sum()),
            missing_quality_chips=np.setdiff1d(chips, chips[common]).tolist(),
            retained=int(good[k].sum()),
            detectors=detectors,
            **star,
        )
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decam", type=Path, required=True)
    parser.add_argument("--wircam", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--fixed-slope",
        action="store_true",
        help="Use the same original PSF derivative before and after changing its shape.",
    )
    args = parser.parse_args()
    provenance = dict(
        subject=identify_subject(),
        seed=SEED,
        sources={
            p.name: sha256(p)
            for p in map(Path, (__file__, wir.__file__, dec.__file__, w.__file__))
        },
    )
    samples = dict(decam=decam(args.decam), wircam=wircam(args.wircam))
    step = None if args.fixed_slope else 0.001
    provenance["step"] = step
    models = learn({k: compress(v[0], step) for k, v in samples.items()})
    for name, (_, held, meta) in samples.items():
        values = measure(held, models[name], step)
        meta["scores"] = summarize(
            held, values, args.decam if name == "decam" else None
        )
        meta["parameters"] = {k: v.tolist() for k, v in models[name].items()}
        provenance[name] = meta
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
