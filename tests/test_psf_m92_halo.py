from astropy.wcs import WCS
import torch

from benchmarks.bench_psf_m92_halo import compare_patch
from torchsky.catalogs import CrowdedEPSFField, CrowdedFieldExposure
from torchsky.map.operators.epsf import GaussianPixelResponse, NativePixelStamp


def test_halo_fits_outside_star_without_moving_reserved_pixels():
    axis = torch.arange(-16, 17, dtype=torch.float64)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    grid = torch.stack((xx, yy), -1)
    sources = grid.new_tensor([[3.1, -0.3], [10.3, 0.45]])
    fluxes = grid.new_tensor([8.0, 1800.0])
    gaussian = GaussianPixelResponse(grid.new_tensor(1.25))

    class Response:
        def pixel_fractions(self, pixels, centers):
            return gaussian(pixels - centers)

    response = Response()
    shots = []
    for shift in ([0.1, 0.2], [-0.3, 0.1], [0.2, -0.35]):
        shift = grid.new_tensor(shift)

        def transform(points, shift=shift):
            return points + shift

        data = response.pixel_fractions(grid[..., None, :], transform(sources)) @ fluxes
        stamp = NativePixelStamp(data + 1.5, torch.full_like(data, 0.01**2), grid)
        shots.append((stamp, transform))
    core_axis = torch.arange(-6.0, 6.1, 0.5, dtype=axis.dtype)
    field = CrowdedEPSFField(
        lambda psf: [
            CrowdedFieldExposure(stamp, psf, transform)
            for stamp, transform in shots[:2]
        ],
        torch.cartesian_prod(core_axis, core_axis),
    )
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    result = compare_patch(field, shots[2], response, wcs, core_cap=1, halo_cap=2)
    arms = result["methods"]
    assert len({m["scores"]["pixels"] for m in arms.values()}) == 1
    assert arms["core_only"]["scores"]["chi2"] > 1.0
    for name in ("fixed_halo", "joint_halo"):
        assert arms[name]["scores"]["chi2"] < 1e-7
        outside = [row for row in arms[name]["sources"] if row["outside_core_search"]]
        [star] = outside
        assert abs(star["flux_ujy"] / 1800 - 1) < 1e-6
