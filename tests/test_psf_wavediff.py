"""Native-grid and photon-weight contracts for the WaveDiff comparison."""

import json

import numpy as np
import pytest

from benchmarks.bench_psf_wavediff import Q, SIZE, _pixels, prepare, read_throughput


def test_visible_throughput_feeds_common_positive_photon_weights(tmp_path):
    throughput = tmp_path / "fixture.xml"
    throughput.write_text(
        """<VOTABLE><RESOURCE><PARAM name="filterID" value="Euclid/VIS.vis"/>
        <TABLE><FIELD name="Wavelength" unit="Angstrom"/>
        <FIELD name="Transmission" unit=""/><DATA><TABLEDATA>
        <TR><TD>4500</TD><TD>0</TD></TR><TR><TD>6500</TD><TD>0.8</TD></TR>
        <TR><TD>9500</TD><TD>0</TD></TR></TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>"""
    )
    wave, transmission = read_throughput(throughput)
    np.testing.assert_allclose(wave, [0.45, 0.65, 0.95])
    np.testing.assert_allclose(transmission, [0, 0.8, 0])
    output = tmp_path / "products"
    prepare(output, throughput)
    with np.load(output / "input.npz", allow_pickle=False) as data:
        np.testing.assert_allclose(data["weights"].sum(-1), 1, atol=1e-7)
        assert np.all(data["weights"] >= 0)
        assert len(data["positions"]) == 138 and len(data["train"]) == 96
    truth = np.load(output / "truth.npy", allow_pickle=False)
    np.testing.assert_allclose(truth.sum((-2, -1)), 1, atol=1e-13)
    assert (
        json.loads((output / "protocol.json").read_text())["reserved"]
        == len(truth)
        == 42
    )
    throughput.write_text(throughput.read_text().replace("Angstrom", "nm"))
    with pytest.raises(ValueError, match="Angstroms"):
        read_throughput(throughput)


def test_pixel_integral_keeps_fft_origin_and_dispersion_axes():
    fine = np.zeros((2, 96, 96))
    center = fine.shape[-1] // 2
    fine[0, center, center + Q] = 0.3
    fine[1, center - Q, center] = 0.6
    native = _pixels(fine)
    np.testing.assert_array_equal(native.sum((-2, -1)), [0.3, 0.6])
    assert native[0, SIZE // 2, SIZE // 2 + 1] == 0.3
    assert native[1, SIZE // 2 - 1, SIZE // 2] == 0.6


def test_independent_cubic_optics_changes_shape_and_preserves_pupil_energy():
    from benchmarks.bench_psf_wavediff import _intensity, _pupil

    pupil = _pupil()
    locations = np.array([[0.81, -0.57], [-0.69, 0.24]])
    coefficients = np.zeros((4, 4))
    coefficients[2, 2] = 0.025
    baseline = _intensity(locations, pupil, 0.65, 200)
    perturbed = _intensity(locations, pupil, 0.65, 200, coefficients)
    np.testing.assert_allclose(
        perturbed.sum((-2, -1)), baseline.sum((-2, -1)), rtol=1e-12
    )
    assert (
        np.linalg.norm(_pixels(perturbed) - _pixels(baseline))
        / np.linalg.norm(_pixels(baseline))
        > 0.01
    )


@pytest.mark.parametrize("staged", [False, True])
def test_shared_pupil_fit_keeps_every_held_source_in_native_units(staged):
    from benchmarks._psf_wavefront_fit import fit_wavefront

    rng = np.random.default_rng(317)
    axis = np.linspace(-1, 1, 12, dtype=np.float32)
    radius2 = axis[:, None] ** 2 + axis[None, :] ** 2
    pupil = (radius2 < 1).astype(np.float32)
    wave = np.array([0.6, 0.8], dtype=np.float32)
    phase_size = np.array([40, 54])
    native = []
    for wavelength, size in zip(wave, phase_size, strict=True):
        phase = pupil * np.exp(2j * np.pi * 0.042 * radius2 / wavelength)
        image = abs(np.fft.fftshift(np.fft.fft2(phase, s=(size, size)))) ** 2
        crop = image[size // 2 - 13 : size // 2 + 14, size // 2 - 13 : size // 2 + 14]
        pixel = crop.reshape(9, 3, 9, 3).sum((1, 3))
        native.append(pixel / pixel.sum())
    weights = np.array([[0.75, 0.25], [0.25, 0.75]] * 8, dtype=np.float32)
    stars = (weights[:12] @ np.asarray(native).reshape(2, -1)).reshape(12, 9, 9)
    data = {
        "positions": rng.uniform(-0.9, 0.9, (16, 2)).astype(np.float32),
        "weights": weights,
        "wave_um": wave,
        "phase_size": phase_size,
        "train": stars.astype(np.float32),
        "pupil": pupil,
    }
    predicted, meta = fit_wavefront(
        data,
        1,
        pixel_samples=3,
        stamp_size=9,
        seed=317,
        residual=True,
        polish_steps=1,
        staged=staged,
    )
    assert predicted.shape == (4, 9, 9) and np.isfinite(predicted).all()
    np.testing.assert_allclose(predicted.sum((-2, -1)), 1, atol=2e-7)
    selection_key = (
        "physical_selection_calibration_mse" if staged else "warmup_calibration_mse"
    )
    starts = meta[selection_key]
    assert len(starts) == 3
    assert (
        meta["selected_initial_focus_um_rms"]
        == meta["focus_initializations_um_rms"][np.argmin(starts)]
    )
    assert all(np.isfinite(meta["training_mse"]))
    assert np.isfinite(meta["calibration_mse_after_polish"])


def test_pupil_residual_projection_preserves_only_orthogonal_opd():
    import torch

    from benchmarks._psf_wavefront_fit import _project_pupil_residual

    mask = torch.tensor([[True, False, True], [True, True, True]])
    x = torch.arange(3, dtype=torch.float64).repeat(2, 1)[mask]
    basis = torch.linalg.qr(torch.stack((torch.ones_like(x), x), dim=1)).Q
    correction = torch.arange(12, dtype=torch.float64).reshape(2, 2, 3).requires_grad_()
    projected = _project_pupil_residual(correction, mask, basis)

    # Subtract a least-squares line as an independent calculation.
    original = correction.detach().numpy()[:, mask.numpy()]
    expected = np.stack(
        [
            values - np.polyval(np.polyfit(x.numpy(), values, 1), x.numpy())
            for values in original
        ]
    )
    np.testing.assert_allclose(
        projected.detach().numpy()[:, mask.numpy()], expected, atol=1e-14
    )
    torch.testing.assert_close(
        projected[:, ~mask], torch.zeros_like(projected[:, ~mask])
    )
    torch.testing.assert_close(
        projected[:, mask] @ basis, torch.zeros(2, 2, dtype=basis.dtype)
    )
    projected.square().sum().backward()
    torch.testing.assert_close(correction.grad, 2 * projected)
