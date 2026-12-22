"""Compare native spline stamps with Cartesian contractions at fixed model and pixels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torchsky.map.operators.empirical_psf import EmpiricalNeuralPSF
from torchsky_harness.subject import identify_subject, sha256

from benchmarks.bench_psf_device_scale import _timed


def trial(size, device, repeats):
    model = EmpiricalNeuralPSF(
        knot_shape=(41, 41),
        oversampling=2,
        hidden_features=32,
        initial_core_sigma=1.6,
        detector_count=122,
        condition_features=7,
        detector_feature_indices=(0, 1, 2, 3, 4),
    ).to(device)
    with torch.no_grad():
        model.output_layer.weight.normal_(std=0.05)
        model.detector_embedding.weight.normal_(std=0.1)
    axis = torch.arange(-10, 11, device=device, dtype=torch.float32)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    coords = torch.stack([x, y], dim=-1)
    xy = (torch.rand(size, 2, device=device) - 0.5).requires_grad_(True)
    c = torch.randn(size, 7, device=device)
    chips = torch.arange(size, device=device) % 122
    probe = torch.randn(size, 21, 21, device=device)

    def gradients(method):
        if method == "grid":
            image = model.pixel_grid(axis, axis, xy, condition=c, detector_index=chips)
        else:
            image = model(
                coords,
                xy[:, None, None],
                condition=c[:, None, None],
                detector_index=chips[:, None, None],
            )
        grads = torch.autograd.grad(image, (xy, *model.parameters()), probe)
        return (image.detach(), *grads)

    timing = {}
    results = {}
    for method in ("points", "grid"):
        results[method], info = _timed(lambda: gradients(method), device, repeats)
        timing[method] = dict(**info, stamps_per_second=size / info["seconds_median"])
    diffs = []
    for ref, got in zip(results["points"], results["grid"], strict=True):
        torch.testing.assert_close(got, ref, atol=2e-5, rtol=1e-4)
        diffs.append(float((ref - got).abs().amax()))
    return dict(
        batch=size,
        max_abs_pixel=diffs[0],
        max_abs_gradient=max(diffs[1:]),
        timing=timing,
    )


def run(device, out):
    torch.manual_seed(78261)
    torch.set_float32_matmul_precision("highest")
    subject = identify_subject()
    timing = [trial(n, torch.device(device), 7) for n in (8, 192, 1024)]
    for item in timing:
        print(
            item["batch"],
            [round(v["stamps_per_second"]) for v in item["timing"].values()],
        )
    data = dict(
        timing=timing,
        subject=subject,
        torch=torch.__version__,
        device=device,
        threads=torch.get_num_threads(),
        script_sha256=sha256(Path(__file__)),
        model_sha256=sha256(
            Path(subject["import_path"]).parent / "map/operators/empirical_psf.py"
        ),
    )
    with out.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    run(**vars(parser.parse_args()))
