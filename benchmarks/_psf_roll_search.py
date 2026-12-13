"""Fit shared training images once and score each roll arm on native pixels."""

from __future__ import annotations

import numpy as np

from ._psf_blind_search import (
    TRAIN_DITHERS,
    Profile,
    TemplateBank,
    predict_scene,
    search_path,
    select_scene,
)

__all__ = ["candidate_path", "ranked_path", "select_scene"]


def candidate_path(train_pixels, dithers, profile: Profile, bank: TemplateBank, noise):
    """Return the common candidate fits from the three zero-roll training images.

    The frozen search API requires a fourth image. Its proposal generation and
    fits use only the first three images, so an all-zero placeholder and zero
    shift satisfy the interface. The placeholder scores are discarded before
    the fits are returned. No selection image or selection PSF enters this step.
    """
    train_pixels = np.asarray(train_pixels, dtype=float)
    dithers = np.asarray(dithers, dtype=float)
    if train_pixels.shape != (TRAIN_DITHERS, *bank.shape) or dithers.shape != (
        TRAIN_DITHERS,
        2,
    ):
        raise ValueError(
            "candidate search requires exactly three training images and offsets"
        )
    candidates = search_path(
        np.concatenate((train_pixels, np.zeros((1, *bank.shape)))),
        np.vstack((dithers, [0, 0])),
        profile,
        bank,
        noise,
    )
    for scene in candidates:
        del scene["selection_chi2"]
    return candidates


def ranked_path(
    candidates,
    selection_pixels,
    selection_dither,
    sky_aligned_profile: Profile,
    shape,
    noise,
):
    """Attach selection chi-square in original path order without refitting.

    The supplied profile accepts sky-aligned offsets and implements the arm's
    detector orientation. Use ``select_scene`` to apply the source-count penalty.
    """
    shape = tuple(shape)
    pixels = np.asarray(selection_pixels, dtype=float)
    dither = np.asarray(selection_dither, dtype=float)
    if len(shape) != 2 or pixels.shape != shape or dither.shape != (2,):
        raise ValueError("selection requires one native image and one (x, y) offset")
    if not np.isfinite(pixels).all() or not np.isfinite(dither).all():
        raise ValueError("selection pixels and offset must be finite")
    if not np.isfinite(noise) or noise <= 0:
        raise ValueError(
            "noise must be a positive finite Gaussian pixel standard deviation"
        )

    path = []
    for scene in candidates:
        prediction = predict_scene(scene, dither[None], sky_aligned_profile, shape)[0]
        chi2 = float(np.square((pixels - prediction) / noise).sum())
        if not np.isfinite(chi2):
            raise ValueError("the selection PSF must yield a finite pixel chi-square")
        path.append(dict(scene, selection_chi2=chi2))
    return path
