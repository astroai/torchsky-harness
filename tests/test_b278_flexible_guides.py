from types import SimpleNamespace

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS

from benchmarks._b278_flexible_guides import build_guide_stamps
from benchmarks.audit_b278_native_information import tangent_positions
from benchmarks.bench_b278_injection_stress import corrected_map


def test_stamps_use_frozen_geometry_and_disjoint_exterior_pixels():
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [158.5, 158.5]
    wcs.wcs.crval = [30, -20]
    wcs.wcs.cdelt = [-0.50 / 3600, 0.50 / 3600]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    tangent = SkyCoord(30, -20, unit="deg").skyoffset_frame()
    anchors = np.array(
        [[-42, -42], [42, 42], [-42, 42], [42, -42], [37.5, 30.3], [0, 0]]
    )
    settings = {
        "exterior_arcsec": 37.0,
        "outer_arcsec": 70.0,
        "stamp_radius_arcsec": 4.0,
        "tile_arcsec": 30.0,
        "isolation_fwhm": 1.8,
        "min_peak_snr": 12.0,
        "max_guides_per_tile": 22,
        "match_radius_arcsec": 0.8,
    }
    calibration = {"settings": settings, "reference_frame": "w1", "frames": {}}
    frames = []
    row, col = np.indices((316, 316))
    rng = np.random.default_rng(234)
    for e, name in enumerate(("w1", "w2", "v1", "v2")):
        coefficients = e * np.array([[0.3, -0.25], [0.006, 0.003], [-0.004, 0.002]])
        guide = {
            "prior_core_sigma_xy_pixel": [1.0, 1.0],
            "registration_coefficients": coefficients,
        }
        calibration["frames"][name] = guide
        frame = SimpleNamespace(name=name, wcs=wcs, correction=e * np.array([0.1, 0.2]))
        frame.peaks = corrected_map(frame, anchors, tangent, guide)
        frame.image = rng.standard_normal(row.shape)
        frame.live = np.ones(row.shape, dtype=bool)
        for x, y in frame.peaks:
            frame.image += 150 * np.exp(-0.5 * ((col - x) ** 2 + (row - y) ** 2))
            frame.live[round(y) + 2, round(x)] = False
        frames.append(frame)

    data = build_guide_stamps(frames, tangent, calibration, stars_per_fold=2)
    assert len(data.train) == len(data.held) == 8
    assert {s.star_id for s in data.train}.isdisjoint(s.star_id for s in data.held)
    assert data.diagnostics["complete_candidate_group_counts"] == {
        "train": 2,
        "held": 2,
    }
    for parity, fold in enumerate((data.train, data.held)):
        assert len({tuple(stamp.field_xy) for stamp in fold}) == 2
        for stamp in fold:
            frame = frames[stamp.exposure]
            guide = calibration["frames"][frame.name]
            center = corrected_map(frame, stamp.field_xy[None], tangent, guide)[0]
            pixels = stamp.pixel_xy + center
            np.testing.assert_allclose(pixels, np.rint(pixels), atol=1e-10)
            ij = tuple(np.rint(pixels[:, ::-1]).astype(int).T)
            assert frame.live[ij].all()
            coefficients = guide["registration_coefficients"]
            raw = tangent_positions(frame, pixels, tangent)
            sky = (raw - coefficients[0]) @ np.linalg.inv(np.eye(2) + coefficients[1:])
            assert np.all(np.max(abs(sky), axis=1) > 37)
            assert np.all(np.floor(sky / 30) == np.floor(stamp.field_xy / 30))
            assert int(np.floor(stamp.field_xy / 30).sum()) % 2 == parity
            probe = np.array([[0.004, -0.003]])
            mapped = corrected_map(frame, stamp.field_xy + probe, tangent, guide)
            np.testing.assert_allclose(
                mapped - center, probe @ stamp.jacobian.T, atol=1e-7
            )
