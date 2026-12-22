import numpy as np
import pytest

from benchmarks.bench_psf_direct_imaging import (
    RANK,
    detector_positions,
    independent_psf,
    nominal_psf,
    optics,
    peaks,
    pyklip_fm,
    reference_indices,
    threshold,
    torch_klip,
)
from benchmarks.bench_psf_direct_imaging_naco import trajectory_models


def test_independent_coronagraph_matches_nominal_response_and_preserves_axes():
    instrument = optics()
    rotation = np.array([0, np.pi / 2])
    sky = np.array([[0, 0], [8, 2]])
    detector = detector_positions(sky, rotation)
    np.testing.assert_allclose(detector[1], [[8, 2], [-2, 8]], atol=1e-14)
    independent = independent_psf(instrument, 0, detector)
    nominal = nominal_psf(instrument, sky, rotation)
    np.testing.assert_allclose(nominal, independent, atol=1e-14, rtol=1e-12)
    throughput = independent.sum(axis=(-2, -1))
    assert (throughput[0] < throughput[1]).all()
    assert (throughput <= 1).all()
    peak = np.array(
        np.unravel_index(independent[1, 0].argmax(), instrument.pupil.shape)
    )
    np.testing.assert_array_equal(peak[::-1] - len(instrument.coords) // 2, [8, 2])


def reduction_fixture():
    rng = np.random.default_rng(542)
    data = rng.normal(size=(9, 43))
    models = rng.normal(size=(3, 9, 43))
    refs = reference_indices(np.deg2rad(np.linspace(-60, 60, len(data))))
    return data, models, refs


def independent_svd_klip(data, refs):
    data = data - data.mean(axis=-1, keepdims=True)
    residual = []
    for science, refs_idx in zip(data, refs, strict=True):
        _, _, right = np.linalg.svd(data[refs_idx], full_matrices=False)
        basis = right[:RANK]
        residual.append(science - science @ basis.T @ basis)
    return np.stack(residual)


def test_torch_forward_response_matches_finite_difference():
    data, models, refs = reduction_fixture()
    residual, response, fixed = torch_klip(data, models, refs)
    np.testing.assert_allclose(residual, independent_svd_klip(data, refs), atol=5e-14)
    step = 1e-5
    expected = np.stack(
        [
            (
                independent_svd_klip(data + step * model, refs)
                - independent_svd_klip(data - step * model, refs)
            )
            / (2 * step)
            for model in models
        ]
    )
    np.testing.assert_allclose(response, expected, atol=5e-8, rtol=5e-8)
    assert np.linalg.norm(fixed - expected) > 1


def test_installed_pyklip_matches_full_torch_derivative():
    pytest.importorskip("pyklip.fm")
    data, models, refs = reduction_fixture()
    tx, tmodel, _ = torch_klip(data, models, refs)
    px, pmodel = pyklip_fm(data, models, refs)
    np.testing.assert_allclose(tx, px, atol=1e-13)
    np.testing.assert_allclose(tmodel, pmodel, atol=1e-12)


def test_threshold_and_peak_suppression_use_separate_fields_and_keep_false_alarms():
    with pytest.raises(ValueError, match="nine blank sequences"):
        threshold(np.arange(8))
    cutoff = threshold(np.arange(19))
    assert 17 < cutoff < 18
    neighbors = np.array(
        [[True, True, False], [True, True, False], [False, False, True]]
    )
    assert peaks(neighbors, np.array([25, 30, 24]), cutoff) == [1, 2]
    assert peaks(neighbors, np.array([14, 15, 16]), cutoff) == []


def test_naco_detector_trajectory_preserves_position_and_flux():
    y, x = np.mgrid[-4:5, -4:5]
    psf = np.exp(-(x**2 + y**2) / 2)
    psf[[0, -1], :] = 0
    psf[:, [0, -1]] = 0
    psf /= psf.sum()
    y, x = np.mgrid[-9:10, -9:10]
    xy = np.column_stack((x.ravel(), y.ravel()))
    positions = np.array([[[2.0, -3.0], [-4.0, 3.0]]])
    linear = trajectory_models(psf, xy, positions)
    cubic = trajectory_models(psf, xy, positions, cubic=True)
    for rendered in (linear, cubic):
        np.testing.assert_allclose(rendered.sum(-1), 1, atol=1e-10)
        np.testing.assert_array_equal(xy[rendered.argmax(-1)], positions)
