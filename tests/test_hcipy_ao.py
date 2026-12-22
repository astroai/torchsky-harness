import numpy as np
import pytest
import torch

from benchmarks.bench_hcipy_ao import (
    CALIBRATION_SEEDS,
    EVALUATION_SEEDS,
    GUIDE_ELECTRONS,
    PITCH_M,
    TRUE_GAIN,
    WAVELENGTHS_M,
    _aperture,
    _calibrate,
    _coordinates,
    _diagnostics,
    _exposure,
    _hcipy_model,
    _mean_intensity_dft,
    _mean_intensity_torch,
)


def test_weighted_exposure_uses_intensity_and_preserves_direction():
    wavelength = WAVELENGTHS_M[0]
    pupil, modes = _aperture()
    n = pupil.shape[-1]
    x = _coordinates(n, PITCH_M)
    zero = np.zeros_like(pupil)
    # A +2-bin x tilt moves the coherent PSF right. Piston on frame 2
    # leaves its intensities invariant, so coherent averaging would be wrong.
    opd = np.stack(
        (zero, zero + wavelength / 4, zero + 2 * wavelength * x / (n * PITCH_M))
    )
    weights = np.array([0.25, 0.25, 0.5])
    commands = np.zeros((len(weights), len(modes)))
    clear = _mean_intensity_dft(pupil, opd[:1], np.ones(1), wavelength)
    expected = 0.5 * (clear + np.roll(clear, 2, axis=-1))
    tensors = map(torch.from_numpy, (pupil, modes, opd, commands, weights))
    image = _mean_intensity_torch(*tensors, wavelength, TRUE_GAIN).numpy()
    np.testing.assert_allclose(image, expected, rtol=0, atol=2e-12)
    assert image.sum() == pytest.approx(1)
    assert _diagnostics(clear, pupil, wavelength)[
        "strehl_at_nominal_center"
    ] == pytest.approx(1)


def test_delayed_guide_projection_and_off_axis_footprints():
    pupil, modes = _aperture()
    exposure = _exposure(EVALUATION_SEEDS[0], pupil, modes)
    good = pupil.astype(bool)
    previous = exposure.atmosphere_m[0, :-1][:, good]
    correction = exposure.commands_m[1:] @ modes[:, good]
    # The residual is orthogonal to each commanded mode on the illuminated pupil.
    np.testing.assert_allclose(
        (previous - correction) @ modes[:, good].T, 0, atol=1e-17
    )
    assert not np.allclose(
        exposure.atmosphere_m[0], exposure.atmosphere_m[-1], atol=1e-12
    )
    assert exposure.weights[4] == 0
    assert exposure.weights.sum() == pytest.approx(1)


def test_gain_fit_recovers_known_dm_response_from_independent_image():
    pupil, modes = _aperture()
    exposure = _exposure(CALIBRATION_SEEDS[0], pupil, modes)
    mirror = exposure.commands_m @ modes.reshape(len(modes), -1)
    opd = exposure.atmosphere_m[0] - TRUE_GAIN * mirror.reshape(
        exposure.atmosphere_m[0].shape
    )
    image = _mean_intensity_dft(pupil, opd, exposure.weights, WAVELENGTHS_M[0])
    fitted = _calibrate(
        torch.from_numpy(pupil),
        torch.from_numpy(modes),
        [exposure],
        [image * GUIDE_ELECTRONS],
    )
    assert fitted == pytest.approx(TRUE_GAIN, abs=1e-6)


def test_hcipy_reflective_mirror_uses_same_path_and_power_weights():
    hcipy = pytest.importorskip("hcipy")
    pupil, modes = _aperture()
    exposure = _exposure(EVALUATION_SEEDS[1], pupil, modes)
    expected = _mean_intensity_dft(
        pupil,
        exposure.atmosphere_m[-1]
        - TRUE_GAIN * np.einsum("tk,kyx->tyx", exposure.commands_m, modes),
        exposure.weights,
        WAVELENGTHS_M[1],
    )
    predict = _hcipy_model(hcipy, pupil, modes, WAVELENGTHS_M[1])
    measured = predict(
        exposure.atmosphere_m[-1], exposure.commands_m, exposure.weights, TRUE_GAIN
    )
    np.testing.assert_allclose(measured, expected, rtol=0, atol=2e-12)
    assert measured.sum() == pytest.approx(1, abs=2e-12)
