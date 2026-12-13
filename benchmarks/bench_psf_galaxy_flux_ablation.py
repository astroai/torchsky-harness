"""Post-hoc 2x2 replay of the frozen galaxy flux experiment at equal fit budget."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torchfits

from benchmarks import bench_psf_galaxy_flux as experiment
from torchsky_harness.subject import identify_subject, sha256


def _inputs(directory, record):
    if any(
        sha256(directory / name) != digest
        for name, digest in record["input_sha256"].items()
    ):
        raise ValueError("frozen calibration or science files changed")
    with torchfits.open(str(directory / "stars.ldac")) as hdus:
        stars = hdus["LDAC_OBJECTS"].read(mmap=False)
    keep = np.asarray(stars["FLAGS"]) == 0
    positions = np.column_stack((stars["X_IMAGE"], stars["Y_IMAGE"]))[keep]
    images = (
        np.asarray(stars["VIGNET"])[keep]
        .reshape(-1, experiment.SIZE, experiment.SIZE)
        .astype(float)
    )
    if hashlib.sha256(images.tobytes()).hexdigest() != record["star_stamps_sha256"]:
        raise ValueError("changed calibration stamps")
    anchors = np.asarray(record["anchors"])
    xy = anchors[:, None, None, :] + experiment.GRID
    image = np.asarray(torchfits.read(str(directory / "galaxies.fits")))
    return (
        torch.from_numpy(images),
        torch.from_numpy(positions.astype(float) - 1),
        anchors,
        image[xy[..., 1], xy[..., 0]],
    )


def _initial_mass(observed, pooled):
    if pooled:
        return experiment.wing_reference(observed.numpy(), experiment.NOISE)
    # Same unpooled stack, interpolation and noise floor as the baseline.
    radius = experiment.KNOT_RADIUS_PX
    margin = experiment.SIZE // 2 - radius
    flux = observed.sum((-2, -1))
    stack = (observed[:, margin:-margin, margin:-margin] * flux[:, None, None]).sum(
        0
    ) / flux.square().sum()
    side = 2 * radius * experiment.OVERSAMPLING + 1
    return torch.nn.functional.interpolate(
        stack[None, None], size=(side, side), mode="bilinear", align_corners=True
    )[0, 0].clamp_min(experiment.NOISE / flux.norm())


def _fit(observed, xy, anchors, *, pooled, blocks):
    reference = _initial_mass(observed, pooled)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(469)
        model = experiment.EmpiricalNeuralPSF(
            knot_shape=reference.shape,
            oversampling=experiment.OVERSAMPLING,
            reference_mass_yx=reference,
            hidden_features=24,
            detector_bounds_xy=xy.new_tensor(
                [[0, 0], [experiment.SIDE, experiment.SIDE]]
            ),
        )
    grid = torch.from_numpy(experiment.GRID)
    pixels = xy.round()[:, None, None, :] + grid
    correction = torch.zeros_like(xy, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [*model.parameters(), correction],
        max_iter=experiment.OPTIMIZER_ITERATIONS,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
    )

    def closure():
        optimizer.zero_grad()
        p = experiment._rectangular_pixels(model, pixels, xy + correction)
        amp = ((p * observed).sum((-2, -1)) / p.square().sum((-2, -1))).clamp_min(0)
        residual = p * amp[:, None, None] - observed
        loss = residual.square().mean()
        if blocks:
            side = experiment.BLOCK_SIDE
            z = torch.nn.functional.avg_pool2d(residual, side, stride=side) * side
            loss = loss + z.square().mean()
        loss = loss / experiment.NOISE**2
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        centres = torch.from_numpy(anchors).double()[:, None, None, :]
        return model.pixel_fractions(centres + grid, centres).numpy()


def run(work, original, destination):
    protocol = json.loads((original / "protocol.json").read_text())
    provenance = json.loads((original / "provenance.json").read_text())
    archived = json.loads((original / "measurements.json").read_text())
    if (
        protocol["subject_package_sha256"]
        != identify_subject()["package_content_sha256"]
        or protocol["scripts_sha256"] != experiment._script_digests()
        or provenance["protocol_sha256"] != sha256(original / "protocol.json")
        or [r["seed"] for r in provenance["fields"]] != protocol["seeds"]
        or experiment.summarize(archived)
        != json.loads((original / "scores.json").read_text())
    ):
        raise ValueError(
            "require the original installed subject, scripts and scorecard"
        )
    comparisons = {
        "ordinary_pixels": (False, False),
        "ordinary_blocks": (False, True),
        "pooled_pixels": (True, False),
        "pooled_blocks": (True, True),
    }
    errors = {key: [] for key in comparisons}
    fields = {}
    for record in provenance["fields"]:
        seed = str(record["seed"])
        observed, xy, anchors, stamps = _inputs(work / seed, record)
        oracle = experiment._render(anchors)
        reference = archived[seed]["reference"]
        fields[seed] = {}
        for name, (pooled, blocks) in comparisons.items():
            kernels = _fit(observed, xy, anchors, pooled=pooled, blocks=blocks)
            shift, _ = experiment._psf_diagnostics(kernels, oracle)
            predictions = [
                experiment._galaxy_fit(s, p)
                for s, p in zip(stamps, kernels, strict=True)
            ]
            rows = experiment._photocentres(predictions, shift)
            delta = experiment._errors(reference, rows)
            if pooled and blocks:
                # The double-positive arm must reproduce the frozen challenger.
                np.testing.assert_allclose(
                    delta,
                    experiment._errors(
                        reference, archived[seed]["torchsky_pooled_wings"]
                    ),
                    rtol=1e-7,
                    atol=1e-9,
                )
            errors[name].append(delta)
            fields[seed][name] = experiment._metrics(delta)
            print(seed, name, fields[seed][name]["flux_rms_percent"], flush=True)
    experiment._write(
        destination,
        dict(
            post_hoc=True,
            optimizer_max_iterations=experiment.OPTIMIZER_ITERATIONS,
            script_sha256=sha256(Path(__file__)),
            original_sha256={
                name: sha256(original / name)
                for name in (
                    "protocol.json",
                    "measurements.json",
                    "scores.json",
                    "provenance.json",
                )
            },
            fields=fields,
            pooled={
                k: experiment._metrics(np.concatenate(v)) for k, v in errors.items()
            },
            pooled_blocks_minus_ordinary_pixels=experiment._flux_comparison(
                [d[:, 0] for d in errors["pooled_blocks"]],
                [d[:, 0] for d in errors["ordinary_pixels"]],
            ),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    args = parser.parse_args()
    run(args.work, args.original, args.destination)
