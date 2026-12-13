import numpy as np
import pytest

from benchmarks import bench_psf_megacam_focal_plane as mosaic
from scipy.spatial import cKDTree


def test_fits_geometry_handles_reversed_axes_and_active_area():
    origin, sign, active = mosaic.focal_geometry(
        {
            "DETSEC": "[4160:2113,19351:14740]",
            "DATASEC": "[33:2080,1:4612]",
        }
    )
    np.testing.assert_array_equal(origin, [4159, 19350])
    np.testing.assert_array_equal(sign, [-1, -1])
    np.testing.assert_array_equal(
        origin + sign * (active[1] - active[0]), [2112, 14739]
    )


def test_any_missing_ccd_or_method_prediction_fails_coverage():
    stars = [
        {
            "ccd": chip,
            "id": f"{chip}:{quadrant}:{index}",
            "quadrant": quadrant,
            "gmag": 16 + index / 100,
        }
        for chip in mosaic.CCD_IDS
        for quadrant in range(4)
        for index in range(8)
    ]
    training, reserved, coverage = mosaic.partition(stars)
    assert list(coverage.values()) == [[24, 8]] * 40
    predictions = {row["id"]: None for row in reserved}
    mosaic.validate_coverage(reserved, {"piff": predictions})
    predictions.pop(reserved[0]["id"])
    with pytest.raises(ValueError, match="does not predict every reserved star"):
        mosaic.validate_coverage(reserved, {"piff": predictions})
    with pytest.raises(ValueError, match="ccd39"):
        mosaic.partition([row for row in stars if row["ccd"] != "ccd39"])
    assert not {row["id"] for row in training} & {row["id"] for row in reserved}


def test_equal_ccd_weighting_cannot_be_dominated_by_a_rich_chip(monkeypatch):
    base = [
        {"ccd": ccd, "id": ccd, "stamp": 0, "focal": [100 * i, 0]}
        for i, ccd in enumerate(mosaic.CCD_IDS)
    ]
    rows = base + [
        {"ccd": "ccd00", "id": f"extra{i}", "stamp": 0, "focal": [0, i]}
        for i in range(100)
    ]
    values = {row["id"]: float(row["ccd"] == "ccd39") for row in rows}
    monkeypatch.setattr(mosaic, "shape_errors", lambda obs, pred, peer: [pred] * 4)
    score = mosaic.summarize(rows, {"model": values}, None)["model"]
    assert score["full_focal_plane_complete"]
    assert score["equal_ccd_rms"] == pytest.approx([1 / np.sqrt(40)] * 4)
    assert score["worst_ccd_rms"] == [1] * 4
    assert sum(row["pairs"] for row in score["rho1"]["within_ccd"]) == 5050
    assert sum(row["pairs"] for row in score["rho1"]["across_ccds"]) == 4680


@pytest.mark.parametrize("axis", [0, 1])
def test_forced_companion_recovers_matched_aperture_flux(axis):
    centre = np.array([7.8, 8.2])
    delta = mosaic.XY - centre
    stamp = np.exp(-0.5 * np.square(delta / [1.4, 1.5]).sum(-1))
    variance = 0.001 + 0.0001 * stamp
    row = {"centre": centre, "stamp": stamp, "variance": variance}
    for separation in (1, 2, 3):
        assert mosaic.forced_companion_error(
            row, 2 * stamp, axis, separation
        ) == pytest.approx(0, abs=1e-14)
    broader = np.exp(-0.5 * np.square(delta / [2.0, 2.2]).sum(-1))
    assert abs(mosaic.forced_companion_error(row, broader, axis, 2)) > 0.05


def test_blank_sky_uses_pixel_support_disjoint_from_stars():
    rng = np.random.default_rng(731)
    pixels = rng.normal(100, 2, (111, 111))
    yy, xx = np.indices(pixels.shape)
    centre = np.array([54.4, 55.1])
    neighbour = np.array([81, 56])
    for point in (centre, neighbour):
        pixels[np.hypot(xx - point[0], yy - point[1]) < 9] += 3000
    active = np.array([[0, 0], [110, 110]])
    catalog = cKDTree([centre, neighbour])
    background, variance = mosaic._blank_sky(pixels, centre, active, catalog)
    assert background == pytest.approx(100, abs=0.14)
    assert 0 < variance < 0.02
    assert mosaic._blank_sky(np.zeros_like(pixels), centre, active, catalog) is None


def test_missing_peer_shapes_preserve_full_plane_candidate_support():
    rows = [{"id": chip, "ccd": chip} for chip in mosaic.CCD_IDS]
    good = dict.fromkeys(mosaic.CCD_IDS, [0.0] * 4)
    incomplete = {star: value for star, value in good.items() if star != "ccd39"}
    metrics = {
        "core": {"star_residuals": good},
        "peer": {"star_residuals": incomplete},
        "wings": {"star_residuals": good},
    }
    selected, excluded = mosaic._full_plane_shape_methods(
        rows, metrics, ("core", "wings", "peer")
    )
    assert selected == ["core", "wings"]
    assert excluded == {"peer": ["ccd39"]}
