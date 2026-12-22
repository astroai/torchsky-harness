"""Match long-exposure AO PSFs against HCIPy on synthetic telemetry."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import distribution, version
from pathlib import Path
import argparse
import json

import numpy as np

from torchsky_harness.subject import identify_subject, sha256

SIZE = 64
SCREEN_SIZE = 128
PITCH_M = 0.125
DIAMETER_M = 4.0
OUTER_SCALE_M = 25.0
ALTITUDE_M = 9500.0
FRAME_TIME_S = 0.004
# Wind expressed in (y, x) samples per frame on the shared pupil lattice.
WIND_PIXELS = ((0, 1), (-1, 1))
LAYER_RMS_M = (450e-9, 320e-9)
WAVELENGTHS_M = (1.65e-6, 2.20e-6)
# Upper-layer footprints in (y, x) relative to the guide star.
OFFSETS = ((0, 0), (2, -1), (-4, 6), (9, 7))
CALIBRATION_SEEDS = (17001, 17002)
EVALUATION_SEEDS = (22001, 22002, 22003)
CALIBRATION_NOISE_SEED = 4367
TRUE_GAIN = 0.76
MAX_GAIN = 1.5
GUIDE_ELECTRONS = 50_000_000
APERTURES_ARCSEC = np.array([0.05, 0.1, 0.2, 0.4])
RAD_TO_ARCSEC = 180 * 3600 / np.pi
ABS_TOL = 2e-12
MAX_GAIN_ERROR = 0.01
MAX_STREHL_ERROR = 0.01
MAX_EE_ERROR = 0.01


@dataclass(frozen=True)
class Exposure:
    atmosphere_m: np.ndarray
    commands_m: np.ndarray
    weights: np.ndarray


def _coordinates(size, pitch):
    return (np.arange(size) - size // 2) * pitch


def _aperture():
    y, x = np.meshgrid(*([_coordinates(SIZE, PITCH_M)] * 2), indexing="ij")
    x, y = 2 * x / DIAMETER_M, 2 * y / DIAMETER_M
    radius2 = x * x + y * y
    pupil = ((radius2 <= 1) & (radius2 >= 0.17**2)).astype(float)
    pupil[(abs(y) <= 0.035) & (x > 0)] = 0
    # Unitless modal shapes. Least squares determine the OPD coefficient in metres.
    modes = np.stack(
        (
            x,
            y,
            2 * radius2 - 1,
            x * x - y * y,
            2 * x * y,
            (3 * radius2 - 2) * x,
            (3 * radius2 - 2) * y,
        )
    )
    good = pupil.astype(bool)
    modes -= modes[:, good].mean(axis=1)[:, None, None]
    return pupil, modes


def _phase_screens(rng):
    # Filtering white-noise amplitudes by sqrt(PSD) gives a von Karman shape.
    # Each finite periodic OPD realization is scaled to the stated full-screen RMS.
    f = np.fft.fftfreq(SCREEN_SIZE, PITCH_M)
    power = (f[:, None] ** 2 + f[None, :] ** 2 + OUTER_SCALE_M**-2) ** (-11 / 12)
    power[0, 0] = 0
    screens = np.fft.ifft2(
        np.fft.fft2(rng.standard_normal((2, SCREEN_SIZE, SCREEN_SIZE))) * power
    ).real
    return (
        screens * (np.asarray(LAYER_RMS_M) / screens.std(axis=(-2, -1)))[:, None, None]
    )


def _exposure(seed, pupil, modes):
    screens = _phase_screens(np.random.default_rng(seed))
    # One lost camera read and partial integrations at both endpoints.
    weights = np.array([0.5, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0.75])
    weights /= weights.sum()
    footprint = (SCREEN_SIZE - SIZE) // 2 + np.arange(SIZE)

    def sample(layer, frame, offset):
        dy, dx = WIND_PIXELS[layer]
        oy, ox = offset
        ys = (footprint + oy - frame * dy) % SCREEN_SIZE
        xs = (footprint + ox - frame * dx) % SCREEN_SIZE
        return screens[layer][np.ix_(ys, xs)]

    ground = np.stack([sample(0, t, (0, 0)) for t in range(len(weights))])
    atmosphere = np.stack(
        [
            ground + np.stack([sample(1, t, offset) for t in range(len(weights))])
            for offset in OFFSETS
        ]
    )
    good = pupil.astype(bool)
    guide = atmosphere[0][:, good]
    projected = np.linalg.lstsq(modes[:, good].T, guide.T, rcond=None)[0].T
    # Model a one-frame delay. The first exposure sample uses the pre-roll command.
    previous_guide = (sample(0, -1, (0, 0)) + sample(1, -1, (0, 0)))[good]
    initial = np.linalg.lstsq(modes[:, good].T, previous_guide, rcond=None)[0]
    return Exposure(atmosphere, np.vstack((initial, projected[:-1])), weights)


def _mean_intensity_torch(
    pupil, modes, atmosphere, commands, weights, wavelength, gain
):
    from torchsky.map.operators.waveoptics import fraunhofer_image

    dm_opd = (commands @ modes.flatten(1)).unflatten(-1, pupil.shape)
    intensity = fraunhofer_image(
        pupil,
        atmosphere - gain * dm_opd,
        pupil.new_tensor(wavelength),
        pupil_pitch_m=PITCH_M,
    ).intensity
    return (intensity * weights[:, None, None]).sum(dim=-3) / pupil.square().sum()


def _mean_intensity_dft(pupil, opd, weights, wavelength):
    n = pupil.shape[-1]
    bins = _coordinates(n, 1)
    basis = np.exp(-2j * np.pi * np.outer(bins, bins) / n) / np.sqrt(n)
    field = pupil * np.exp((2j * np.pi / wavelength) * opd)
    intensity = np.abs(basis @ field @ basis.T) ** 2
    return np.sum(intensity * weights[:, None, None], axis=-3) / np.square(pupil).sum()


def _hcipy_model(hcipy, pupil, modes, wavelength):
    n = pupil.shape[-1]
    pupil_grid = hcipy.make_uniform_grid((n, n), n * PITCH_M, has_center=True)
    focal_grid = hcipy.make_uniform_grid((n, n), wavelength / PITCH_M, has_center=True)
    for axis in pupil_grid.separated_coords:
        np.testing.assert_allclose(axis, _coordinates(n, PITCH_M), atol=1e-15)
    for axis in focal_grid.separated_coords:
        np.testing.assert_allclose(
            axis, _coordinates(n, wavelength / (n * PITCH_M)), atol=1e-15
        )
    mirror = hcipy.DeformableMirror(
        hcipy.ModeBasis(modes.reshape(len(modes), -1).T, pupil_grid)
    )
    propagate = hcipy.FraunhoferPropagator(pupil_grid, focal_grid)
    entrance_power = np.square(pupil).sum() * pupil_grid.weights

    def predict(atmosphere, commands, weights, gain):
        intensity = np.zeros_like(pupil)
        for screen, command, weight in zip(atmosphere, commands, weights, strict=True):
            field = pupil * np.exp((2j * np.pi / wavelength) * screen)
            wavefront = hcipy.Wavefront(
                hcipy.Field(field.ravel(), pupil_grid), wavelength
            )
            mirror.actuators = -0.5 * gain * command
            focal = propagate(mirror(wavefront))
            intensity += weight * focal.intensity.shaped
        return intensity * focal_grid.weights / entrance_power

    return predict


def _calibrate(pupil, modes, exposures, targets):
    import torch

    traces = [
        tuple(torch.from_numpy(a) for a in (e.atmosphere_m[0], e.commands_m, e.weights))
        for e in exposures
    ]
    observed = torch.from_numpy(np.stack(targets) / GUIDE_ELECTRONS)
    raw_gain = torch.tensor(0.0, dtype=pupil.dtype, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [raw_gain],
        max_iter=36,
        tolerance_grad=1e-13,
        tolerance_change=1e-15,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()
        gain = MAX_GAIN * raw_gain.sigmoid()
        prediction = torch.stack(
            [
                _mean_intensity_torch(pupil, modes, *trace, WAVELENGTHS_M[0], gain)
                for trace in traces
            ]
        )
        loss = (prediction - observed * prediction.clamp_min(1e-18).log()).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return (MAX_GAIN * raw_gain.sigmoid()).item()


def _diagnostics(images, pupil, wavelength):
    n = pupil.shape[-1]
    pixel_angle = wavelength / (n * PITCH_M) * RAD_TO_ARCSEC
    axis = _coordinates(n, pixel_angle)
    radial = np.hypot(axis[:, None], axis[None, :])
    masks = radial <= APERTURES_ARCSEC[:, None, None]
    peak = np.square(pupil.sum() / n) / np.square(pupil).sum()
    return {
        "strehl_at_nominal_center": (images[..., n // 2, n // 2] / peak).tolist(),
        "encircled_energy": np.einsum("...yx,ayx->...a", images, masks).tolist(),
    }


def _forecast_errors(trials):
    result = {}
    for tool in ("calibrated", "nominal", "open_loop"):
        errors = {}
        for diagnostic in ("strehl_at_nominal_center", "encircled_energy"):
            delta = np.array(
                [
                    np.asarray(row["methods"][tool][diagnostic])
                    - np.asarray(row["methods"]["direct_dft"][diagnostic])
                    for row in trials
                ]
            )
            errors[diagnostic] = {
                "max_abs": float(np.abs(delta).max()),
                "rmse": float(np.sqrt(np.mean(delta**2))),
            }
        result[tool] = errors
    return result


def _write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def measure(output, *, wheel_sha256):
    import hcipy
    import torch

    origin = distribution("hcipy").read_text("direct_url.json")
    installed_sha = (
        json.loads(origin).get("archive_info", {}).get("hashes", {}).get("sha256")
        if origin
        else None
    )
    if installed_sha != wheel_sha256:
        raise ValueError("install HCIPy from the recorded wheel before measuring")

    pupil, modes = _aperture()
    subject_pupil, subject_modes = map(torch.from_numpy, (pupil, modes))
    calibration = [_exposure(seed, pupil, modes) for seed in CALIBRATION_SEEDS]
    evaluation = [_exposure(seed, pupil, modes) for seed in EVALUATION_SEEDS]
    peers = [_hcipy_model(hcipy, pupil, modes, wave) for wave in WAVELENGTHS_M]
    rng = np.random.default_rng(CALIBRATION_NOISE_SEED)
    counts = [
        rng.poisson(
            GUIDE_ELECTRONS
            * peers[0](e.atmosphere_m[0], e.commands_m, e.weights, TRUE_GAIN)
        )
        for e in calibration
    ]
    fitted_gain = _calibrate(subject_pupil, subject_modes, calibration, counts)

    trials = []
    products = {tool: [] for tool in ("torchsky", "hcipy", "direct_dft")}
    for seed, e in zip(EVALUATION_SEEDS, evaluation, strict=True):
        arrays = tuple(
            torch.from_numpy(a) for a in (e.atmosphere_m, e.commands_m, e.weights)
        )
        mirror = np.einsum("tk,kyx->tyx", e.commands_m, modes)
        for wave, peer in zip(WAVELENGTHS_M, peers, strict=True):
            oracle = _mean_intensity_dft(
                pupil, e.atmosphere_m - TRUE_GAIN * mirror, e.weights, wave
            )
            samples = {
                "direct_dft": oracle,
                "hcipy": np.stack(
                    [
                        peer(atmosphere, e.commands_m, e.weights, TRUE_GAIN)
                        for atmosphere in e.atmosphere_m
                    ]
                ),
            }
            for tool, gain in (
                ("torchsky", TRUE_GAIN),
                ("calibrated", fitted_gain),
                ("nominal", 1.0),
                ("open_loop", 0.0),
            ):
                samples[tool] = _mean_intensity_torch(
                    subject_pupil, subject_modes, *arrays, wave, gain
                ).numpy()
            measured = {
                tool: _diagnostics(images, pupil, wave)
                for tool, images in samples.items()
            }
            for tool, images in products.items():
                images.append(samples[tool])
            for i, (dy, dx) in enumerate(OFFSETS):
                trials.append(
                    {
                        "seed": seed,
                        "wavelength_m": wave,
                        "field_angle_xy_arcsec": [
                            dx * PITCH_M / ALTITUDE_M * RAD_TO_ARCSEC,
                            dy * PITCH_M / ALTITUDE_M * RAD_TO_ARCSEC,
                        ],
                        "torchsky_dft_max_abs": float(
                            np.abs(samples["torchsky"][i] - oracle[i]).max()
                        ),
                        "hcipy_dft_max_abs": float(
                            np.abs(samples["hcipy"][i] - oracle[i]).max()
                        ),
                        "torchsky_hcipy_max_abs": float(
                            np.abs(samples["torchsky"][i] - samples["hcipy"][i]).max()
                        ),
                        "energy_max_abs": max(
                            abs(float(img[i].sum()) - 1) for img in samples.values()
                        ),
                        "methods": {
                            tool: {
                                name: value[i] for name, value in diagnostics.items()
                            }
                            for tool, diagnostics in measured.items()
                        },
                    }
                )

    output.mkdir(exist_ok=False, parents=True)
    _write_json(
        output / "input.json",
        {
            "fixture_source_sha256": sha256(Path(__file__)),
            "pupil_grid_size": SIZE,
            "pupil_pitch_m": PITCH_M,
            "pupil_diameter_m": DIAMETER_M,
            "screen_grid_size": SCREEN_SIZE,
            "outer_scale_m": OUTER_SCALE_M,
            "layer_heights_m": [0, ALTITUDE_M],
            "layer_opd_rms_m": LAYER_RMS_M,
            "frame_time_s": FRAME_TIME_S,
            "wind_yx_pixels_per_frame": WIND_PIXELS,
            "upper_footprint_offsets_yx_pixels": OFFSETS,
            "wavelengths_m": WAVELENGTHS_M,
            "normalized_exposure_weights": evaluation[0].weights.tolist(),
            "guide_expected_electrons_per_exposure": GUIDE_ELECTRONS,
            "guide_poisson_seed": CALIBRATION_NOISE_SEED,
        },
    )
    _write_json(
        output / "split.json",
        {
            "calibration_seeds": CALIBRATION_SEEDS,
            "evaluation_seeds": EVALUATION_SEEDS,
            "calibration_wavelength_m": WAVELENGTHS_M[0],
            "calibration_field_offset_yx": [0, 0],
        },
    )
    identity = identify_subject()
    versions = {
        tool: version(tool) for tool in ("torchsky", "torch", "hcipy", "numpy", "scipy")
    }
    _write_json(
        output / "protocol.json",
        {
            "method_versions": versions,
            "hcipy_wheel_sha256": wheel_sha256,
            "hcipy_installed_distributions": {
                name: version(name)
                for name in (
                    "asdf",
                    "asdf-standard",
                    "imageio",
                    "numexpr",
                    "xxhash",
                    "tqdm",
                    "semantic-version",
                )
            },
            "device": "cpu",
            "precision": "float64",
            "torch_threads": torch.get_num_threads(),
            "guide_control": "Ideal modal projection without sensor noise, one-frame delay, reflection factor two",
            "optical_model": "Scalar monochromatic far-field samples with separate angular grids by wavelength",
            "exposure": "Weighted sum of intensities on each field direction's tracked local focal grid",
            "oracle": "Unitary matrix DFT of the net OPD on the common grid",
            "calibration": "Poisson fit of one DM gain using HCIPy-generated on-guide counts and known screens",
            "true_dm_gain": TRUE_GAIN,
            "fit_dm_gain_bounds": [0, MAX_GAIN],
            "apertures_arcsec": APERTURES_ARCSEC.tolist(),
            "tolerances": {
                "pixel_fraction": ABS_TOL,
                "total_fraction": ABS_TOL,
                "gain": MAX_GAIN_ERROR,
                "strehl": MAX_STREHL_ERROR,
                "encircled_energy": MAX_EE_ERROR,
            },
            "scope": "Finite periodic synthetic screens and known idealized commands",
        },
    )
    _write_json(
        output / "coordinates.json",
        {
            "rows": [
                {
                    key: row[key]
                    for key in ("seed", "wavelength_m", "field_angle_xy_arcsec")
                }
                for row in trials
            ],
            "focal_axis_direction_cosine": {
                str(wave): _coordinates(SIZE, wave / (SIZE * PITCH_M)).tolist()
                for wave in WAVELENGTHS_M
            },
        },
    )

    common = {
        "case": "atmospheric_field",
        "track": "common_grid",
        **{
            name + "_sha256": sha256(output / (name + ".json"))
            for name in ("input", "split", "protocol")
        },
    }
    manifests = {}
    for tool, arrays in products.items():
        array = np.concatenate(arrays)
        path = output / (tool + ".npy")
        np.save(path, array)
        manifests[tool] = {
            "unit": "1",
            "shape": list(array.shape),
            "path": path.name,
            "sha256": sha256(path),
            "grid_sha256": sha256(output / "coordinates.json"),
        }
    channel = "pixel_flux_fraction"
    for tool, source in (
        ("torchsky", identity["import_path"]),
        ("hcipy", hcipy.__file__),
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
    _write_json(
        output / "reference.json",
        {
            **common,
            "channels": {
                channel: {
                    **manifests["direct_dft"],
                    "truth": manifests["direct_dft"],
                }
            },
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
                    "comparators": {"hcipy": "hcipy.json"},
                }
            ]
        },
    )

    forecast = _forecast_errors(trials)
    off_axis = [row for row in trials if any(row["field_angle_xy_arcsec"])]
    optical_errors = {
        metric: max(row[metric] for row in trials)
        for metric in (
            "torchsky_dft_max_abs",
            "hcipy_dft_max_abs",
            "torchsky_hcipy_max_abs",
            "energy_max_abs",
        )
    }
    passes = (
        all(value <= ABS_TOL for value in optical_errors.values())
        and abs(TRUE_GAIN - fitted_gain) <= MAX_GAIN_ERROR
        and forecast["calibrated"]["strehl_at_nominal_center"]["max_abs"]
        <= MAX_STREHL_ERROR
        and forecast["calibrated"]["encircled_energy"]["max_abs"] <= MAX_EE_ERROR
    )
    _write_json(
        output / "execution.json",
        {
            "passed": passes,
            "subject": identity,
            "fitted_dm_gain": fitted_gain,
            "true_dm_gain": TRUE_GAIN,
            "optical_errors": optical_errors,
            "forecast_errors": forecast,
            "off_axis_forecast_errors": _forecast_errors(off_axis),
            "trials": trials,
            "images": manifests,
        },
    )
    return passes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--hcipy-wheel", required=True, type=Path)
    args = parser.parse_args()
    return 0 if measure(args.out, wheel_sha256=sha256(args.hcipy_wheel)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
