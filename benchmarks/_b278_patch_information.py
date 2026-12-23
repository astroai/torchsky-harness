"""Local identifiability of prescribed input contrasts on measured B278 supports."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import ndtr

from benchmarks._b278_native_covariance import covariance_matrix
from benchmarks._b278_profile_rank import profile_rank


def integrate_gaussian(pixel_xy, detector_centers, sigma):
    """Detector-aligned circular Gaussian integrated over native square pixels."""
    delta = pixel_xy[:, None, :] - detector_centers[None, :, :]
    width = np.asarray(sigma)[None, :, None]
    return (ndtr((delta + 0.5) / width) - ndtr((delta - 0.5) / width)).prod(axis=2)


def derivatives(patch, protocol, variance):
    xy = patch["native_xy"]
    xy_sky = patch["sky_coordinates"]
    to_detector: Callable = patch["map_to_detector"]
    spec = protocol["fiducial"]
    centers = np.asarray(spec["centers_arcsec"])
    components = len(centers)
    amp = np.asarray(spec["component_flux_over_native_rms"]) * np.sqrt(variance)
    intrinsic = np.array([0.0] * (components - 1) + [spec["diffuse_sigma_arcsec"] ** 2])
    centroids = to_detector(centers)
    h = 1e-3
    reference = to_detector(np.vstack((np.eye(2) * h, -np.eye(2) * h)))
    jacobian = ((reference[:2] - reference[2:]) / (2 * h)).T
    scale = np.sqrt(abs(np.linalg.det(jacobian)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("on-patch native angular scale is invalid")
    optical_var = (spec["fwhm_arcsec"][patch["camera"]] / np.sqrt(8 * np.log(2))) ** 2
    wing_fraction = spec["wing_fraction"]

    def render(origin, common_variance=0.0, wings=wing_fraction):
        cv = optical_var + intrinsic + common_variance
        wv = cv + spec["wing_extra_sigma_arcsec"] ** 2
        core = integrate_gaussian(xy, origin, scale * np.sqrt(cv))
        halo = integrate_gaussian(xy, origin, scale * np.sqrt(wv))
        return amp * ((1 - wings) * core + wings * halo)

    rendered = render(centroids)
    shifts = np.stack(
        [
            (
                render(to_detector(centers + h * axis))
                - render(to_detector(centers - h * axis))
            )
            / (2 * h)
            for axis in np.eye(2)
        ],
        axis=2,
    )
    psf_centroid = np.stack(
        [
            (render(centroids + h * axis) - render(centroids - h * axis)) / (2 * h)
            for axis in jacobian.T
        ],
        axis=2,
    ).sum(axis=1)
    # Use the same centre convention for local affine registration and PSF shift.
    # The other position derivatives above use the exact header map.
    variance_step = spec["psf_variance_step_arcsec2"]
    width = (
        (render(centroids, h) - render(centroids, -h)).sum(1) * variance_step / (2 * h)
    )
    wing = (render(centroids, wings=1.0) - render(centroids, wings=0.0)).sum(1) * spec[
        "wing_fraction_step"
    ]
    position_step = spec["position_step_arcsec"]
    flux_step = spec["log_flux_step"]
    ratio = amp[1] / amp[0]
    fraction_secondary = ratio / (1 + ratio)
    flux_ratio = (
        -fraction_secondary * rendered[:, 0] + (1 - fraction_secondary) * rendered[:, 1]
    )
    science = np.column_stack(
        (
            flux_step * rendered[:, :2].sum(1),
            flux_step * flux_ratio,
            position_step * (shifts[:, 1] - shifts[:, 0]) / 2,
            flux_step * rendered[:, -1],
        )
    )
    sky_nuisance = np.column_stack(
        (
            flux_step * rendered[:, 2:-1],
            position_step * shifts[:, 2:-1].reshape(len(xy), -1),
            position_step * shifts[:, :2].sum(axis=1),
        )
    )
    plane = np.sqrt(variance) * np.column_stack(
        (
            np.ones(len(xy)),
            xy_sky / protocol["rank_half_side_arcsec"],
        )
    )
    return {
        "science": science,
        "sky_nuisance": sky_nuisance,
        "detector_plane": plane,
        "detector_physics": np.column_stack((width, wing)),
        "rotation_free_local_shift": position_step * psf_centroid,
        "common_blur": width[:, None],
        "component_gain": rendered * flux_step,
        "component_shift": shifts.reshape(len(xy), -1) * position_step,
        "native_pixels_per_arcsec": float(scale),
    }


def combine(blocks, keys, private):
    """Stack global columns vertically and append private columns block-diagonally."""
    from scipy.linalg import block_diag

    global_columns = np.vstack(
        [
            np.column_stack([item[k] for k in keys]) if keys else item["science"][:, :0]
            for item in blocks
        ]
    )
    if not private:
        return global_columns
    private_columns = block_diag(
        *[np.column_stack([item[k] for k in private]) for item in blocks]
    )
    return np.column_stack((global_columns, private_columns))


def all_shifts_except_reference(blocks):
    from scipy.linalg import block_diag

    return block_diag(
        blocks[0]["rotation_free_local_shift"][:, :0],
        *[block["rotation_free_local_shift"] for block in blocks[1:]],
    )


def analysis_arms(blocks, cameras):
    labels = [
        "pair_total",
        "pair_log_ratio",
        "separation_east",
        "separation_north",
        "diffuse_contrast",
    ]
    scene = combine(blocks, ("science",), ())
    fixed = combine(blocks, ("sky_nuisance",), ("detector_plane",))
    staged = np.column_stack((fixed, all_shifts_except_reference(blocks)))
    free = np.column_stack((staged, combine(blocks, (), ("detector_physics",))))
    results = {
        "fixed_response": profile_rank(scene, fixed, labels),
        "free_registration": profile_rank(scene, staged, labels),
        "free_registration_width_wings": profile_rank(scene, free, labels),
    }
    if len(set(cameras)) > 1:
        changes = np.vstack(
            [
                np.column_stack((item["component_gain"], item["component_shift"]))
                * (camera == "v")
                for item, camera in zip(blocks, cameras, strict=True)
            ]
        )
        results["also_free_cross_camera_colour_and_position_changes"] = profile_rank(
            scene, np.column_stack((free, changes)), labels
        )
    return results


def known_nulls(blocks, cameras):
    """Structural controls evaluated on the actual retained, whitened native rows."""
    target = blocks[-1]
    v_colour = np.vstack(
        [
            block["component_gain"] * (camera == "v")
            for block, camera in zip(blocks, cameras, strict=True)
        ]
    )
    v_kinematics = np.vstack(
        [
            block["rotation_free_local_shift"] * (camera == "v")
            for block, camera in zip(blocks, cameras, strict=True)
        ]
    )
    return {
        "registration_against_optical_centroid": profile_rank(
            target["rotation_free_local_shift"],
            target["rotation_free_local_shift"],
            ["registration_east", "registration_north"],
        ),
        "relative_log_gain_against_free_source_colours": profile_rank(
            v_colour.sum(1, keepdims=True), v_colour, ["relative_v_gain"]
        ),
        "common_registration_against_common_motion_two_epoch_limit": profile_rank(
            v_kinematics, v_kinematics, ["relative_v_east", "relative_v_north"]
        ),
        "sky_zero_and_gradients_in_local_affine_limit": profile_rank(
            combine(blocks, ("detector_plane",), ()),
            combine(blocks, (), ("detector_plane",)),
            ["sky_zero", "sky_east", "sky_north"],
        ),
        "common_intrinsic_blur_against_free_optical_blur": profile_rank(
            combine(blocks, ("common_blur",), ()),
            combine(blocks, (), ("common_blur",)),
            ["common_angular_variance"],
        ),
    }


def wing_halo_exchange():
    """Finite exact control for a shared, shift-invariant angular wing kernel."""
    axis = np.arange(-12, 13)
    wing = np.exp(-0.5 * (axis / 3) ** 2)
    wing /= wing.sum()
    point = (axis == 0).astype(float)
    h, d = 0.1, 0.3
    first = np.convolve((1 - h) * point + h * wing, (1 - d) * point + d * wing)
    second = np.convolve((1 - d) * point + d * wing, (1 - h) * point + h * wing)
    return {
        "optical_and_sky_fractions": [h, d],
        "swapped": [d, h],
        "maximum_unit_flux_pixel_difference": float(abs(first - second).max()),
    }


def audit_information(patches, protocol):
    radius = str(protocol["source_mask_native_radii"][-1])
    weighted = {"diagonal": [], "tapered_covariance": []}
    metric = {}
    for patch in patches:
        report = patch["backgrounds_by_native_mask_radius"][radius]
        covariance, diag = covariance_matrix(patch["native_xy"], report)
        variance = report["variance"]
        local = derivatives(patch, protocol, variance)
        metric[patch["frame"]] = {
            "covariance_diagnostics": diag,
            "native_pixels_per_arcsec": local.pop("native_pixels_per_arcsec"),
        }
        columns = np.concatenate(list(local.values()), axis=1)
        widths = np.cumsum([entry.shape[1] for entry in local.values()])[:-1]
        whitened = solve_triangular(
            cholesky(covariance, lower=True), columns, lower=True
        )
        for key, array in (
            ("diagonal", columns / np.sqrt(variance)),
            ("tapered_covariance", whitened),
        ):
            weighted[key].append(
                dict(zip(local, np.split(array, widths, axis=1), strict=True))
            )
    cameras = [row["camera"] for row in patches]
    results = {}
    for name, matrices in weighted.items():
        results[name] = {
            "all_four_frames": analysis_arms(matrices, cameras),
            "first_frame_per_camera": analysis_arms(matrices[::2], cameras[::2]),
            "wircam_repeats_only": analysis_arms(matrices[:2], cameras[:2]),
            "vircam_repeats_only": analysis_arms(matrices[2:], cameras[2:]),
            "exact_null_controls_all_four": known_nulls(matrices, cameras),
        }
    return {
        "native_metric": metric,
        "results": results,
        "idealized_wing_halo_exchange": wing_halo_exchange(),
    }
