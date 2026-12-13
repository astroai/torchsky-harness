import torch

from benchmarks.bench_psf_repeated_crowded import profile


def test_sky_measurement_matches_an_augmented_weighted_fit():
    sources = torch.tensor(
        [[[0.3, 0.5, 0.2, 0.0], [0.0, 0.2, 0.5, 0.3]]], dtype=torch.float64
    )
    intensity = torch.tensor([[12.0, 18.0, 20.0, 13.0]], dtype=torch.float64)
    inverse_variance = torch.tensor([[0.5, 0.25, 0.8, 0.5]], dtype=torch.float64)
    prior = torch.tensor([[10.25, 8.0]], dtype=torch.float64)
    flux, objective = profile(sources, intensity, inverse_variance, prior)
    design = torch.cat((sources[0].T, torch.ones(4, 1, dtype=sources.dtype)), dim=1)
    shape = torch.cat((design, sources.new_tensor([[0, 0, 1]])))
    signal = torch.cat((intensity[0], prior[:, 0]))
    root_precision = torch.cat((inverse_variance[0], prior[:, 1])).sqrt()
    coefficients = torch.linalg.lstsq(
        shape * root_precision[:, None], signal * root_precision
    ).solution
    torch.testing.assert_close(flux[0], coefficients[:2])
    torch.testing.assert_close(
        objective[0],
        ((shape @ coefficients - signal) * root_precision).square().sum()
        / intensity.shape[-1],
    )
