"""Analytic checks for the shared calibration on ragged catalogues."""

from dataclasses import replace

import pytest
import torch

from benchmarks import bench_psf_blind_width as width
from benchmarks import bench_psf_variable_blends as sim


def profiled(scene, capacity, extent):
    args = width.patch(
        width.scaled(scene.training, 1.03), scene.positions, capacity, extent=extent
    )
    y, design, mode, precision = args
    return width.fit_shared_response(
        y[None], design[None], mode[None], inverse_variance=precision[None]
    )


@pytest.mark.parametrize("extent", [False, True])
def test_padding_preserves_response_and_information(extent):
    one = sim.simulate(2, None, noisy=False)
    pair = sim.simulate(3, 1.65, noisy=False)
    first = width.patch(one.training, one.positions, 2, extent=extent)
    second = width.patch(pair.training, pair.positions, 2, extent=extent)
    y, design, mode, precision = [
        torch.stack(rows) for rows in zip(first, second, strict=True)
    ]
    fit = width.fit_shared_response(y, design, mode, inverse_variance=precision)
    assert abs(float(fit.response[0])) < 1e-12
    assert float(fit.chi2.sum()) < 1e-19
    for scene in (one, pair):
        small = profiled(scene, len(scene.positions), extent)
        padded = profiled(scene, 4, extent)
        assert float(padded.response[0]) == pytest.approx(-0.03, abs=0.005)
        for key in ("response", "response_covariance", "chi2"):
            torch.testing.assert_close(getattr(small, key), getattr(padded, key))


def test_modes_match_independent_finite_differences():
    scene = sim.simulate(0, 2.6, noisy=False)
    epochs = scene.training
    xy = scene.positions
    _, design, jac, _ = width.patch(epochs, xy, 2, extent=True)

    def vary(h, *, extent):
        columns = []
        for image in epochs:
            sigma = image.response.sigma_xy
            sigma = (
                (sigma**2 + h).sqrt()
                if extent
                else sigma * torch.exp(sigma.new_tensor(h))
            )
            offset = image.stamp.pixel_xy.reshape(
                -1, 1, 2
            ) - image.reference_to_detector(xy)
            columns.append(replace(image.response, sigma_xy=sigma)(offset))
        return torch.cat(columns)

    h = 1e-5
    for extent in (False, True):
        exact = (vary(h, extent=extent) - vary(-h, extent=extent)) / (2 * h)
        simulated = design[:, 6:8] if extent else jac[:, :6:3, 0]
        torch.testing.assert_close(simulated[: len(exact)], exact, atol=1e-9, rtol=1e-8)
    assert not jac[:, 6:].any()


def test_no_truth_catalogue_needed_for_width_update():
    data = [width.scaled(sim.simulate(9, None, noisy=False).training, 1.08)]
    history = width.calibrate(data)
    assert history[-1]["counts"] == [1]
    assert 1.08 * history[-1]["correction"] == pytest.approx(1.0, abs=0.001)
    assert width.CALIBRATION_SEED != width.search.SEED


def test_injection_controls_are_disjoint_and_symmetric_in_log_scale():
    from benchmarks import bench_psf_width_bias as bias

    seeds = (*bias.INJECTION_SEEDS, width.CALIBRATION_SEED, width.search.SEED)
    assert len(set(seeds)) == len(seeds)
    controls = [[{"correction": x}] for x in (1.2, 1.0 / 1.2)]
    assert bias.geometric_bias(controls) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="positive finite"):
        bias.geometric_bias([[{"correction": float("nan")}]])
