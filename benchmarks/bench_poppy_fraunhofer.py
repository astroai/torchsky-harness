"""Compare coherent propagation with installed POPPY and a direct DFT."""

from __future__ import annotations

import argparse
from importlib.metadata import distribution, version
import json
from pathlib import Path

import numpy as np

from torchsky_harness.subject import identify_subject, sha256

CASE = "optical_propagation"
TRACK = "fraunhofer_common_grid"
CHANNEL = "pixel_flux_fraction"
SIZE = 64
PITCH_M = 0.09
ABS_TOL = 2e-12


def _fixtures():
    coords = (np.arange(SIZE) - SIZE // 2) * PITCH_M
    y, x = np.meshgrid(coords, coords, indexing="ij")
    pupil = (x**2 + y**2 <= 1.3**2).astype(float)
    asymmetric = pupil * (1 - 0.25 * (x > 0)) * (1 - 0.3 * (y > 0.51))
    opd = (0.15 * x - 0.09 * y + 0.04 * x * y + 0.08 * (x**2 - y**2)) * 1e-6
    j = np.arange(SIZE) - SIZE // 2
    fy, fx = np.meshgrid(j, j, indexing="ij")
    blocked = (fx**2 + fy**2 <= 2**2) | ((fx == -3) & (fy == 1))
    phase = 0.22 * np.exp(-((fx - 4) ** 2 + fy**2) / 9)
    mask = (~blocked) * np.exp(1j * phase)
    stop = ((x**2 + y**2 <= 1.14**2) & (x >= -0.92)).astype(float)
    for name, wave, amp, path, xy, corona in (
        ("round_j", 1.25e-6, pupil, np.zeros_like(x), (0, 0), False),
        ("aberrated_k", 2.20e-6, asymmetric, opd, (0.44, -0.69), False),
        ("coronagraph_star", 1.60e-6, asymmetric, opd, (0, 0), True),
        ("coronagraph_companion", 1.60e-6, asymmetric, opd, (4.29, -2.38), True),
    ):
        direction = np.asarray(xy) * wave / (PITCH_M * SIZE)
        yield (
            name,
            wave,
            amp,
            path,
            direction,
            direction[0] * x + direction[1] * y,
            mask if corona else None,
            stop if corona else None,
        )


def _direct(field, mask, stop):
    j = np.arange(SIZE) - SIZE // 2
    dft = np.exp(-2j * np.pi * np.outer(j, j) / SIZE) / np.sqrt(SIZE)
    image = dft @ field @ dft.T
    if mask is not None:
        image *= mask
    if stop is not None:
        image = dft @ ((dft.conj().T @ image @ dft.conj()) * stop) @ dft.T
    return np.abs(image) ** 2


def _poppy(poppy, wavelength, pupil, total_path, mask, stop):
    from astropy import units as u

    wave = poppy.Wavefront(
        wavelength=wavelength * u.m,
        npix=SIZE,
        diam=SIZE * PITCH_M * u.m,
        oversample=1,
        dtype=np.complex128,
    )
    planes = poppy.poppy_core.PlaneType
    # POPPY uses exp(+i phase) and an inverse FFT for outward propagation.
    # Conjugate entrance and image-plane transmissions to preserve sky axes.
    wave *= poppy.ArrayOpticalElement(
        transmission=pupil,
        opd=-total_path,
        planetype=planes.pupil,
    )
    focal = poppy.optics.ScalarTransmission(planetype=planes.image)
    wave.propagate_to(focal)
    if mask is not None:
        wave *= poppy.ArrayOpticalElement(
            transmission=np.abs(mask),
            opd=-np.angle(mask) * wavelength / (2 * np.pi),
            planetype=planes.image,
        )
    if stop is not None:
        lyot = poppy.ArrayOpticalElement(transmission=stop, planetype=planes.pupil)
        wave.propagate_to(lyot)
        wave *= lyot
        wave.propagate_to(focal)
    pitch = wave.pixelscale.to_value(u.arcsec / u.pixel) / u.rad.to(u.arcsec)
    np.testing.assert_allclose(pitch, wavelength / (SIZE * PITCH_M), rtol=1e-14)
    return np.asarray(wave.intensity)


def _write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def measure(output, *, wheel_sha256):
    import poppy
    import torch
    from torchsky.map.operators.waveoptics import fraunhofer_image

    origin = distribution("poppy").read_text("direct_url.json")
    installed_sha = (
        json.loads(origin).get("archive_info", {}).get("hashes", {}).get("sha256")
        if origin
        else None
    )
    if installed_sha != wheel_sha256:
        raise ValueError("install POPPY from the recorded wheel before measuring")

    fixtures = list(_fixtures())
    output.mkdir(exist_ok=False, parents=True)
    _write_json(
        output / "input.json",
        {
            "generator_sha256": sha256(Path(__file__)),
            "pupil_pitch_m": PITCH_M,
            "grid_size": SIZE,
            "fixtures": [
                {"name": name, "wavelength_m": wave, "source_direction_xy": xy.tolist()}
                for name, wave, _, _, xy, *_ in fixtures
            ],
        },
    )
    _write_json(output / "split.json", {"evaluation": [row[0] for row in fixtures]})
    _write_json(
        output / "protocol.json",
        {
            "precision": "float64",
            "device": "cpu",
            "normalization": "Divide intensities by the entrance pupil energy before any focal mask or Lyot stop",
            "absolute_pixel_fraction_tolerance": ABS_TOL,
            "grid": "FFT angle bins y,x. Direction cosine increment lambda/(64*pupil_pitch_m).",
            "reference": "Explicit complex matrix DFT with no FFT or POPPY calls",
            "method_versions": {tool: version(tool) for tool in ("torchsky", "poppy")},
            "poppy_wheel_sha256": wheel_sha256,
        },
    )
    common = {
        "case": CASE,
        "track": TRACK,
        **{
            name + "_sha256": sha256(output / (name + ".json"))
            for name in ("input", "split", "protocol")
        },
    }
    samples, evidence = [], []
    for name, wave, pupil, opd, xy, tilt, mask, stop in fixtures:
        as_tensor = torch.from_numpy
        measured = fraunhofer_image(
            as_tensor(pupil),
            as_tensor(opd),
            torch.tensor(wave, dtype=torch.float64),
            pupil_pitch_m=PITCH_M,
            source_direction_xy=as_tensor(xy),
            focal_plane_mask=None if mask is None else as_tensor(mask),
            lyot_stop=None if stop is None else as_tensor(stop),
        )
        inc = (pupil**2).sum()
        entrance = pupil * np.exp(2j * np.pi * (opd + tilt) / wave)
        independent = _poppy(poppy, wave, pupil, opd + tilt, mask, stop)
        truth = _direct(entrance, mask, stop)
        np.testing.assert_allclose(
            np.diff(measured.direction_x.numpy()), wave / (SIZE * PITCH_M), rtol=1e-14
        )
        subject, peer, exact = (
            measured.intensity.numpy() / inc,
            independent / inc,
            truth / inc,
        )
        samples.append((subject, peer, exact))
        evidence.append(
            {
                "fixture": name,
                "torchsky_retained_fraction": float(subject.sum()),
                "poppy_retained_fraction": float(peer.sum()),
                "torchsky_poppy_max_absolute_difference": float(
                    np.max(np.abs(subject - peer))
                ),
                "torchsky_dft_max_absolute_difference": float(
                    np.max(np.abs(subject - exact))
                ),
                "poppy_dft_max_absolute_difference": float(
                    np.max(np.abs(peer - exact))
                ),
            }
        )
    arrays = dict(
        zip(
            ("torchsky", "poppy", "direct_dft"),
            map(np.stack, zip(*samples, strict=True)),
            strict=True,
        )
    )
    grid = np.stack(
        [(np.arange(SIZE) - SIZE // 2) * row[1] / (SIZE * PITCH_M) for row in fixtures]
    )
    np.save(output / "direction_cosines.npy", grid)
    contract = {
        "unit": "1",
        "grid_sha256": sha256(output / "direction_cosines.npy"),
        "shape": list(arrays["torchsky"].shape),
    }
    products = {}
    for tool, array in arrays.items():
        path = output / (tool + ".npy")
        np.save(path, array)
        products[tool] = {**contract, "path": path.name, "sha256": sha256(path)}
    identity = identify_subject()
    for tool, source in (
        ("torchsky", identity["import_path"]),
        ("poppy", poppy.__file__),
    ):
        _write_json(
            output / (tool + ".json"),
            {
                **common,
                "tool": tool,
                "version": version(tool),
                "source": source,
                "channels": {CHANNEL: products[tool]},
            },
        )
    _write_json(
        output / "reference.json",
        {
            **common,
            "channels": {CHANNEL: {**contract, "truth": products["direct_dft"]}},
        },
    )
    passes = all(
        error <= ABS_TOL
        for row in evidence
        for metric, error in row.items()
        if metric.endswith("max_absolute_difference")
    )
    _write_json(
        output / "execution.json",
        {"passed": passes, "fixtures": evidence, "subject": identity},
    )
    _write_json(
        output / "runs.json",
        {
            "batches": [
                {
                    "case": CASE,
                    "track": TRACK,
                    "reference": "reference.json",
                    "subject": "torchsky.json",
                    "comparators": {"poppy": "poppy.json"},
                }
            ]
        },
    )
    return passes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--poppy-wheel", required=True, type=Path)
    args = parser.parse_args()
    return 0 if measure(args.out, wheel_sha256=sha256(args.poppy_wheel)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
