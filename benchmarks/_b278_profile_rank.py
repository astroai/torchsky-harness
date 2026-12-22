"""Rank diagnostics for a small whitened native-pixel design."""

import numpy as np


def profile_rank(science: np.ndarray, nuisance: np.ndarray, labels: list[str]) -> dict:
    """Profile nuisance columns from the whitened, step-scaled science design.

    Each row of ``right_null_basis`` is a unit science direction. The matching
    row of ``null_nuisance_compensation`` gives the minimum-norm nuisance step
    that cancels its component in the retained nuisance span. Coordinate sigmas
    use unit whitened noise and are expressed in units of the given steps.
    """
    science = np.asarray(science, dtype=np.float64)
    nuisance = np.asarray(nuisance, dtype=np.float64)
    if science.ndim != 2 or nuisance.ndim != 2 or science.shape[0] != nuisance.shape[0]:
        raise ValueError(
            "science and nuisance must be matrices with the same row count"
        )
    n_rows, n_science = science.shape
    if len(labels) != n_science or len(set(labels)) != n_science:
        raise ValueError("each science column must have a unique label")
    if not np.isfinite(science).all() or not np.isfinite(nuisance).all():
        raise ValueError("science and nuisance must contain only finite values")

    epsilon = np.finfo(np.float64).eps
    nuisance_left, nuisance_singular, nuisance_right = np.linalg.svd(
        nuisance, full_matrices=False
    )
    nuisance_tolerance = (
        epsilon * max(nuisance.shape) * nuisance_singular.max(initial=0.0)
    )
    nuisance_rank = int(np.count_nonzero(nuisance_singular > nuisance_tolerance))
    nuisance_basis = nuisance_left[:, :nuisance_rank]
    science_in_nuisance = nuisance_basis.T @ science
    projected = (
        science - nuisance_basis @ science_in_nuisance if nuisance_rank else science
    )

    unprojected_singular = np.linalg.svd(science, compute_uv=False)
    coordinate_tolerance = epsilon * max(science.shape)
    absolute_tolerance = coordinate_tolerance * unprojected_singular.max(initial=0.0)
    # Economy SVD already returns every right vector for a tall design.
    _, projected_singular, science_right = np.linalg.svd(
        projected, full_matrices=n_rows < n_science
    )
    rank = int(np.count_nonzero(projected_singular > absolute_tolerance))
    right_null = science_right[rank:]
    null_projection = np.linalg.norm(right_null, axis=0)
    compensation = (
        -((right_null @ science_in_nuisance.T) / nuisance_singular[:nuisance_rank])
        @ nuisance_right[:nuisance_rank]
    )

    science_norm = np.hypot.reduce(science, axis=0)
    projected_norm = np.hypot.reduce(projected, axis=0)
    sigma_by_label = {}
    projected_norm_fraction_by_label = {}
    for index, label in enumerate(labels):
        sigma_by_label[label] = (
            float(
                np.hypot.reduce(science_right[:rank, index] / projected_singular[:rank])
            )
            if null_projection[index] <= coordinate_tolerance
            else None
        )
        projected_norm_fraction_by_label[label] = (
            float(projected_norm[index] / science_norm[index])
            if science_norm[index]
            else None
        )

    structural_zeros = [0.0] * max(n_science - n_rows, 0)
    return {
        "n_rows": n_rows,
        "science_labels": list(labels),
        "projected_singular_values": projected_singular.tolist() + structural_zeros,
        "unprojected_singular_values": unprojected_singular.tolist() + structural_zeros,
        "absolute_tolerance": float(absolute_tolerance),
        "rank": rank,
        "nuisance_rank": nuisance_rank,
        "right_null_basis": right_null.tolist(),
        "null_nuisance_compensation": compensation.tolist(),
        "sigma_by_label": sigma_by_label,
        "projected_norm_fraction_by_label": projected_norm_fraction_by_label,
        "relative_null_projection_by_label": dict(
            zip(labels, null_projection.tolist(), strict=True)
        ),
    }
