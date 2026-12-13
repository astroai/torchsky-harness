from importlib import metadata

import numpy as np
import pytest
import torch

from benchmarks.bench_psf_trippy import (
    ALPHA,
    BETA,
    EXPOSURE_S,
    SHAPE,
    fit_trippy_pill,
    fit_trippy_tsf,
    import_trippy,
    numpy_trail,
    torch_trail,
    trippy_template,
)


def test_trail_quadrature_conserves_flux_and_projects_shutter_covariance():
    xy = np.indices(SHAPE, dtype=float)[::-1].transpose(1, 2, 0)
    center = np.array([24.25, 23.8])
    offsets = xy - center
    velocity = np.array([1.7, -2.0])
    stationary = numpy_trail(xy, center, np.zeros(2))
    moving = numpy_trail(xy, center, velocity)
    # The image contains a circle of radius 22 px about every shutter position.
    # A normalized radial Moffat model has this analytic flux outside the circle.
    outside = (1 + (22 / ALPHA) ** 2) ** (1 - BETA)
    assert 1 - outside < stationary.sum() < 1
    assert 1 - outside < moving.sum() < 1
    # The shutter is uniform in time, so the added xy covariance is vx * vy
    # times its time variance. The finite image excludes weak Moffat wings.
    measured = np.sum((moving - stationary) * offsets[..., 0] * offsets[..., 1])
    expected = velocity.prod() * EXPOSURE_S**2 / 12
    assert measured == pytest.approx(expected, abs=2e-4)
    np.testing.assert_allclose(
        torch_trail(velocity)(torch.from_numpy(offsets)).numpy(),
        moving,
        rtol=2e-5,
        atol=1e-9,
    )


def test_installed_trippy_tsf_and_pill_recover_own_template_flux():
    try:
        trippy, _, _ = import_trippy()
    except metadata.PackageNotFoundError:
        pytest.skip("TRIPPy is an optional comparator")
    center = np.array([24.2, 23.8])
    velocity = np.array([1.7, -1.4])
    template, length, angle = trippy_template(trippy, center, velocity)
    assert template.sum() == pytest.approx(1)
    assert length == pytest.approx(np.linalg.norm(velocity) * EXPOSURE_S)
    assert angle < 0
    offsets = np.indices(SHAPE, dtype=float)[::-1].transpose(1, 2, 0) - center
    assert np.sum(template * offsets[..., 0] * offsets[..., 1]) < 0
    flux = 8_000.0
    image = 17 + flux * template
    assert fit_trippy_tsf(image, template) == pytest.approx(flux)
    assert fit_trippy_pill(
        trippy, image, template, center, length, angle
    ) == pytest.approx(flux)
