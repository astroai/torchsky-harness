"""Compare long-exposure PSF synthesis with P3 from its residual AO spectrum."""

from __future__ import annotations

import argparse
from importlib.metadata import distribution, version
import json
import os
from pathlib import Path

import numpy as np

from torchsky_harness.subject import identify_subject, sha256

DIAMETER_M = 4.0
PUPIL_SIZE = 32
SIZE = 2 * PUPIL_SIZE
RAD_TO_MAS = 180 * 3600 * 1000 / np.pi
WAVELENGTHS_M = (1.65e-6, 2.20e-6)
CONDITIONS = (
    ("clear_faster_loop", 0.55, 1200.0, 1, 1600.0),
    ("blurred_slower_loop", 1.2, 500.0, 3, 500.0),
)
ABS_TOL = 2e-12


def _configuration(wavelength, seeing, frame_rate, delay, photons):
    return {
        "telescope": {
            "TelescopeDiameter": DIAMETER_M,
            "ObscurationRatio": 0.17,
            "Resolution": PUPIL_SIZE,
            "ZenithAngle": 20.0,
        },
        "atmosphere": {
            "Wavelength": 500e-9,
            "L0": 25.0,
            "Seeing": seeing,
            "Cn2Weights": [0.6, 0.4],
            "Cn2Heights": [0, 9500],
            "WindSpeed": [12.0, 23.0],
            "WindDirection": [0.0, 48.0],
        },
        "sources_science": {
            "Wavelength": [wavelength],
            "Zenith": [0.0],
            "Azimuth": [0.0],
        },
        "sources_HO": {
            "Wavelength": 750e-9,
            "Height": 0.0,
            "Zenith": [0.0],
            "Azimuth": [0.0],
        },
        "sensor_science": {
            "PixelScale": wavelength * RAD_TO_MAS / (2 * DIAMETER_M),
            "FieldOfView": SIZE,
        },
        "sensor_HO": {
            "WfsType": "Shack-Hartmann",
            "NumberLenslets": [16],
            "PixelScale": 550,
            "FieldOfView": 6,
            "NumberPhotons": [photons],
        },
        "DM": {
            "NumberActuators": [12],
            "DmPitchs": [DIAMETER_M / 12],
            "DmHeights": [0.0],
            "AoArea": "circle",
        },
        "RTC": {
            "LoopGain_HO": 0.3,
            "SensorFrameRate_HO": frame_rate,
            "LoopDelaySteps_HO": delay,
        },
    }


def _torch_psf(pupil, psd_nm2, wavelength, pupil_pitch_m):
    import torch
    from torchsky.map.operators.waveoptics import fraunhofer_image

    amplitude = torch.from_numpy(pupil)
    spectrum = torch.from_numpy(psd_nm2)
    # The P3 spectrum contains variance per Fourier bin in nm².
    # The unnormalized forward transform gives the sampled OPD covariance.
    covariance = torch.fft.fft2(torch.fft.ifftshift(spectrum)).real
    phase_factor = (2 * np.pi * 1e-9 / wavelength) ** 2
    atmosphere_otf = torch.exp(-phase_factor * (covariance[0, 0] - covariance))
    diffraction = fraunhofer_image(
        amplitude,
        torch.zeros_like(amplitude),
        amplitude.new_tensor(wavelength),
        pupil_pitch_m=pupil_pitch_m,
    )
    dl = diffraction.intensity / amplitude.square().sum()
    telescope_otf = torch.fft.fft2(torch.fft.ifftshift(dl))
    image = torch.fft.fftshift(torch.fft.ifft2(telescope_otf * atmosphere_otf)).real
    return image.numpy(), diffraction.direction_x.numpy()


def _pair_reference(pupil, psd_nm2, wavelength):
    n = pupil.shape[-1]
    index = np.arange(n) - n // 2
    basis = np.exp(-2j * np.pi * np.outer(index, index) / n)
    covariance = (basis @ psd_nm2 @ basis.T).real
    phase_factor = (2 * np.pi * 1e-9 / wavelength) ** 2
    y, x = np.nonzero(pupil)
    dy = (y[:, None] - y + n // 2) % n
    dx = (x[:, None] - x + n // 2) % n
    amplitude = pupil[y, x]
    coherence = np.exp(
        -phase_factor * (covariance[n // 2, n // 2] - covariance[dy, dx])
    )
    power = amplitude[:, None] * amplitude * coherence
    otf = (
        np.bincount(
            (dy * n + dx).ravel(), weights=power.ravel(), minlength=n * n
        ).reshape(pupil.shape)
        / np.square(amplitude).sum()
    )
    psf = (basis.conj() @ otf @ basis.conj().T).real / n**2
    return psf


def _write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def measure(output, *, wheel_sha256):
    import torch
    from p3.aoSystem import gpuEnabled
    from p3.aoSystem import fourierModel

    if gpuEnabled:
        raise RuntimeError("P3 must run in its CPU backend for this comparison")
    origin = distribution("astro-p3").read_text("direct_url.json")
    installed_sha = (
        json.loads(origin).get("archive_info", {}).get("hashes", {}).get("sha256")
        if origin
        else None
    )
    if installed_sha != wheel_sha256:
        raise ValueError("install astro-p3 from the recorded wheel before measuring")

    products = {tool: [] for tool in ("torchsky", "p3", "pupil_pairs")}
    grids, configurations, spectra, pupils, evidence = [], [], [], [], []
    for label, *conditions in CONDITIONS:
        for wavelength in WAVELENGTHS_M:
            config = _configuration(wavelength, *conditions)
            model = fourierModel.fourierModel(
                None, config_dict=config, display=False, nyquistSampling=True
            )
            pupil = np.pad(
                model.ao.tel.pupil * model.ao.tel.apodizer,
                (SIZE - PUPIL_SIZE) // 2,
            )
            psd = model.PSD[:, :, 0]
            p3_image = model.PSF[:, :, 0, 0]
            pupil_pitch = DIAMETER_M / PUPIL_SIZE
            torch_image, grid = _torch_psf(pupil, psd, wavelength, pupil_pitch)
            oracle = _pair_reference(pupil, psd, wavelength)
            np.testing.assert_allclose(
                np.diff(grid) * RAD_TO_MAS, model.freq.psInMas[0], rtol=2e-14
            )
            peak = (pupil.sum() / SIZE) ** 2 / np.square(pupil).sum()
            images = dict(zip(products, (torch_image, p3_image, oracle), strict=True))
            for tool, image in images.items():
                products[tool].append(image)
            evidence.append(
                {
                    "condition": label,
                    "wavelength_m": wavelength,
                    "psd_min_nm2": float(psd.min()),
                    "residual_opd_rms_nm": float(np.sqrt(psd.sum())),
                    "torchsky_vs_p3_max_abs": float(
                        np.abs(torch_image - p3_image).max()
                    ),
                    "torchsky_vs_pupil_pairs_max_abs": float(
                        np.abs(torch_image - oracle).max()
                    ),
                    "p3_vs_pupil_pairs_max_abs": float(np.abs(p3_image - oracle).max()),
                    "flux_max_abs_error": max(
                        abs(float(image.sum()) - 1) for image in images.values()
                    ),
                    "minimum_pixel_flux_fraction": min(
                        float(image.min()) for image in images.values()
                    ),
                    "sampled_strehl": {
                        tool: float(image[SIZE // 2, SIZE // 2] / peak)
                        for tool, image in images.items()
                    },
                    "p3_reported_strehl": float(model.SR[0, 0] / 100),
                }
            )
            grids.append(grid)
            configurations.append(config)
            pupils.append(pupil)
            spectra.append(psd)

    output.mkdir(exist_ok=False, parents=True)
    assets = {}
    for name, array in (
        ("pupil_amplitude", pupils),
        ("residual_opd_spectrum_nm2", spectra),
    ):
        path = output / (name + ".npy")
        np.save(path, np.stack(array))
        assets[name] = {"path": path.name, "sha256": sha256(path)}
    _write_json(
        output / "input.json",
        {
            "fixture_source_sha256": sha256(Path(__file__)),
            "kind": "synthetic on-axis single-conjugate adaptive optics",
            "p3_configurations": configurations,
            "shared_assets": assets,
        },
    )
    _write_json(
        output / "split.json",
        {
            "evaluation": [
                {"condition": row["condition"], "wavelength_m": row["wavelength_m"]}
                for row in evidence
            ]
        },
    )
    versions = {
        **{name: version(name) for name in ("torchsky", "torch", "numpy", "scipy")},
        "p3": version("astro-p3"),
    }
    _write_json(
        output / "protocol.json",
        {
            "method_versions": versions,
            "p3_wheel_sha256": wheel_sha256,
            "device": "cpu",
            "precision": "float64",
            "torch_threads": torch.get_num_threads(),
            "p3_options": {"nyquistSampling": True, "addOtfPixel": False},
            "boundary": "P3 provides the pupil and AO residual OPD spectrum. All arms use the same arrays.",
            "subject": "Torchsky diffraction and stationary Gaussian OTF reconstruction using torch",
            "reference": "Explicit discrete covariance transform and direct pupil pair sums for the mutual intensity",
            "grid": "Pixel angles on the Nyquist-sampled common grid in the tracked source frame",
            "unit": "pixel flux fraction",
            "absolute_tolerance": ABS_TOL,
        },
    )
    np.save(output / "direction_cosines.npy", np.stack(grids))
    identity = identify_subject()
    common = {
        "case": "atmospheric_field",
        "track": "common_grid",
        **{
            name + "_sha256": sha256(output / (name + ".json"))
            for name in ("input", "split", "protocol")
        },
    }
    manifests = {}
    for tool, images in products.items():
        array = np.stack(images)
        path = output / (tool + ".npy")
        np.save(path, array)
        manifests[tool] = {
            "unit": "1",
            "shape": list(array.shape),
            "path": path.name,
            "sha256": sha256(path),
            "grid_sha256": sha256(output / "direction_cosines.npy"),
        }
    channel = "pixel_flux_fraction"
    for tool, source in (
        ("torchsky", identity["import_path"]),
        ("p3", fourierModel.__file__),
    ):
        _write_json(
            output / (tool + ".json"),
            {
                **common,
                "tool": tool,
                "version": versions[tool],
                "source": source,
                "channels": {channel: manifests[tool]},
            },
        )
    pair_manifest = manifests["pupil_pairs"]
    _write_json(
        output / "reference.json",
        {
            **common,
            "channels": {channel: {**pair_manifest, "truth": pair_manifest}},
        },
    )
    _write_json(
        output / "runs.json",
        {
            "batches": [
                {
                    "case": common["case"],
                    "track": common["track"],
                    "reference": "reference.json",
                    "subject": "torchsky.json",
                    "comparators": {"p3": "p3.json"},
                }
            ]
        },
    )
    passed = all(
        max(
            value
            for key, value in row.items()
            if key.endswith(("_max_abs", "_max_abs_error"))
        )
        <= ABS_TOL
        and row["psd_min_nm2"] >= 0
        and row["minimum_pixel_flux_fraction"] >= -ABS_TOL
        and abs(row["p3_reported_strehl"] - row["sampled_strehl"]["torchsky"])
        <= ABS_TOL
        for row in evidence
    )
    _write_json(
        output / "execution.json",
        {"passed": passed, "subject": identity, "trials": evidence},
    )
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--p3-wheel", required=True, type=Path)
    args = parser.parse_args()
    os.environ["P3_DISABLE_GPU"] = "TRUE"
    return 0 if measure(args.out, wheel_sha256=sha256(args.p3_wheel)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
