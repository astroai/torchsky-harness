import numpy as np

from benchmarks.bench_psf_accelerated_trails import (
    CASES,
    native_template,
    reference_pixel_image,
)


def test_field_psf_follows_the_curved_shutter_weighted_path():
    case = CASES[-1]
    midpoint = np.array([24.37, 24.1])
    expected = reference_pixel_image(case, midpoint, time_order=56, pixel_order=10)
    model = native_template(case)(midpoint)
    np.testing.assert_allclose(model, expected, rtol=4e-5, atol=3e-8)
    assert 0.999 < model.sum() < 1
