import numpy as np
from scipy.optimize import lsq_linear
import torch

from benchmarks import _psf_megacam_ablation_fit as ablation
from benchmarks.bench_psf_megacam_focal_plane import XY


def test_joint_flux_and_sky_match_an_augmented_bounded_least_squares():
    rng = np.random.default_rng(715)
    profile = rng.uniform(0, 0.25, (4, 3, 3))
    profile[-1] = 0.123
    stamp = profile * np.array([1.5, 0.9, -1, 0.2])[:, None, None] + 0.03
    stamp += rng.normal(0, 0.02, stamp.shape)
    weights = rng.uniform(50, 100, stamp.shape)
    sky = np.array([0.02, 0.00, 0.05, 0.00])
    sky_precision = np.array([250, 0, 80, 0])
    flux, background = ablation._profile_flux_sky(
        *(
            torch.as_tensor(array)
            for array in (profile, stamp, weights, sky, sky_precision)
        )
    )
    for i in range(3):
        design = np.column_stack((np.r_[profile[i].ravel(), 0], np.ones(10)))
        sqrt_weight = np.sqrt(np.r_[weights[i].ravel(), sky_precision[i]])
        weighted_data = np.r_[stamp[i].ravel(), sky[i]] * sqrt_weight
        expected = lsq_linear(
            design * sqrt_weight[:, None],
            weighted_data,
            bounds=([0, -np.inf], [np.inf, np.inf]),
        ).x
        np.testing.assert_allclose([flux[i], background[i]], expected, atol=1e-9)
    assert flux[2] == 0
    assert flux[3] == 0
    np.testing.assert_allclose(
        background[3], np.average(stamp[3], weights=weights[3]), atol=1e-12
    )


def test_huber_reduces_the_influence_of_one_bad_calibration_pixel():
    profile = torch.tensor([[[0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]])
    data = profile * 2 + 0.1
    data[:, :, -1] = 1.1
    weights = torch.full_like(data, 1e4)
    sky = torch.tensor([0.1])
    sky_precision = torch.tensor([1e4])
    gaussian, gaussian_chi2, _ = ablation._calibration_terms(
        profile, data, weights, sky, sky_precision, False
    )
    robust, robust_chi2, outliers = ablation._calibration_terms(
        profile, data, weights, sky, sky_precision, True
    )
    assert robust < gaussian / 10
    assert robust_chi2 > gaussian_chi2  # The robust fit refuses to minimize chi-square.
    assert outliers == 1


def test_fit_keeps_heldout_data_and_centres_out_of_calibration():
    training = []
    for i, centre in enumerate((np.array([7.7, 8.2]), np.array([8.3, 7.7]))):
        focal = np.array([4500 + 200 * i, 3000 + 200 * i])
        true_centre = centre + [0.22, -0.12]
        profile = np.exp(-0.5 * np.square((XY - true_centre) / [1.25, 1.45]).sum(-1))
        training.append(
            {
                "centre": centre,
                "focal": focal,
                "ccd": f"ccd0{i}",
                "colour": 1.0 + 0.3 * i,
                "stamp": profile / profile.sum() + 0.001,
                "variance": np.full(profile.shape, 1e-8),
                "sky_anchor": (0.001, 1e-10) if i == 0 else None,
            }
        )
    reserved = [
        {key: row[key] for key in ("centre", "focal", "ccd", "colour")}
        for row in training
    ]
    reserved[0]["centre"] = np.array([7.9, 7.8])
    saved_centres = [row["centre"].copy() for row in (*training, *reserved)]
    options = {
        "device": "cpu",
        "steps": 5,
        "detector_offsets": True,
        "wings": True,
        "sky_anchor": True,
        "refine_centres": True,
        "robust": True,
    }
    output, provenance = ablation.fit_ablation(training, reserved, **options)
    assert output.shape == (2, *XY.shape[:2])
    assert np.isfinite(output).all()
    assert (output >= 0).all()
    assert (output.sum(axis=(1, 2)) > 0.95).all()
    assert provenance["calibration_sky_anchors"] == 1
    assert 0 < provenance["centre_shift_median_px"] < 0.15
    assert provenance["held_centres"] == "registered"
    assert 0 < provenance["calibration_huber_downweighted_fraction"] < 1
    empty_held_data = [
        dict(row, stamp=None, variance=None, sky_anchor=None) for row in reserved
    ]
    reversed_output, _ = ablation.fit_ablation(
        training, empty_held_data[::-1], **options
    )
    np.testing.assert_array_equal(reversed_output, output[::-1])
    _, delayed = ablation.fit_ablation(
        training, reserved, **options, centre_warmup_steps=4
    )
    assert delayed["centre_warmup_steps"] == 4
    assert 0 < delayed["centre_shift_max_px"] < 0.015
    for row, expected in zip((*training, *reserved), saved_centres, strict=True):
        np.testing.assert_array_equal(row["centre"], expected)
