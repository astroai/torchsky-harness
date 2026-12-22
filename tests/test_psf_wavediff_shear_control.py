import numpy as np

from benchmarks.bench_psf_wavediff import SIZE
from benchmarks.bench_psf_wavediff_shear_control import NativeGaussianModel


def test_forward_shear_fit_matches_an_independently_sampled_gaussian():
    psf = np.zeros((SIZE, SIZE))
    psf[SIZE // 2, SIZE // 2] = 1
    axis = np.arange(SIZE) - SIZE // 2
    x, y = np.meshgrid(axis, axis)
    xy = np.stack((x, y), axis=-1)
    covariance = np.array([[3.2, -0.6], [-0.6, 4.1]])
    exponential = np.einsum("...i,ij,...j->...", xy, np.linalg.inv(covariance), xy)
    stamp = 170 * np.exp(-0.5 * exponential) + 13
    fit = NativeGaussianModel(psf).fit(stamp)
    expected = np.array([-0.9, -1.2]) / covariance.trace()
    np.testing.assert_allclose(fit, expected, atol=1e-6, rtol=0)
