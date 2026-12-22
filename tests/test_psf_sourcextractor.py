"""Check native model parameter conversion and missing-anchor bookkeeping."""

import numpy as np
import pytest

from benchmarks._psf_sourcextractor import _measurements


def test_sourcextractor_parameters_match_image_covariance_and_nominal_anchor():
    anchors = np.array([[23, 22], [40, 30], [90, 99]])
    angle = np.deg2rad(35.0)
    cat = {
        "assoc_values": np.array([[91, 100, 2, 1e4], [24, 23, 0, 1e4]]),
        "fmf_flags": np.array([1 << 7, 0]),
        "fit_x": np.array([91.0, 24.25]),
        "fit_y": np.array([100.0, 22.5]),
        "fit_flux": np.array([1.0, 3.4e4]),
        "fit_major_radius": np.array([2.0, 3.0]),
        "fit_axis_ratio": np.array([0.6, 0.45]),
        "fit_angle": np.array([0.0, angle]),
    }
    fit, missing, failed = _measurements(cat, anchors)
    major, minor = 3.0, 3.0 * 0.45
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    covariance = rotation @ np.diag([major**2, minor**2]) @ rotation.T
    assert fit == pytest.approx(
        dict(
            status="fit",
            flux=3.4e4,
            east_mas=50.0,
            north_mas=-100.0,
            half_light_radius_arcsec=np.linalg.det(covariance) ** 0.25 * 0.2,
            e1=(covariance[0, 0] - covariance[1, 1]) / np.trace(covariance),
            e2=2 * covariance[0, 1] / np.trace(covariance),
            flags=0,
        )
    )
    assert missing["status"] == "missing" and missing["flux"] is None
    assert failed["status"] == "fit_failed" and failed["flux"] is None
    assert failed["flags"] == 1 << 7


def test_duplicate_sourcextractor_association_cannot_overwrite_a_row():
    anchors = np.array([[1, 1]])
    cat = {
        "assoc_values": np.array([[2, 2, 0, 1], [2, 2, 0, 1]]),
        "fmf_flags": np.array([0, 0]),
        "fit_x": np.array([2, 2]),
        "fit_y": np.array([2, 2]),
        "fit_flux": np.ones(2),
        "fit_major_radius": np.ones(2),
        "fit_axis_ratio": np.ones(2),
        "fit_angle": np.zeros(2),
    }
    with pytest.raises(ValueError, match="duplicate"):
        _measurements(cat, anchors)


def test_assoc_preserves_fractional_flux_after_an_integral_first_row(
    tmp_path, monkeypatch
):
    import subprocess
    import sys

    import torch
    import torchfits

    from benchmarks._psf_sourcextractor import fit_sourcextractor

    image = torch.full((64, 96), 100.0)
    image[32, 20] += 1800
    image[32, 70] += 1975.5
    path = tmp_path / "galaxies.fits"
    torchfits.write(
        str(path),
        image,
        header=dict(
            CTYPE1="RA---TAN",
            CTYPE2="DEC--TAN",
            CRPIX1=48.0,
            CRPIX2=32.0,
            CRVAL1=15.0,
            CRVAL2=0.0,
            CDELT1=0.2 / 3600,
            CDELT2=0.2 / 3600,
        ),
    )
    psf = tmp_path / "model.psf"
    psf.touch()

    def inspect_input(command, **options):
        if "--version" in command:
            return subprocess.CompletedProcess(command, 0, stdout="test")
        lines = (options["cwd"] / "anchors.txt").read_text().splitlines()
        fluxes = [line.split()[3] for line in lines]
        assert "." in fluxes[0] and list(map(float, fluxes)) == [1800.0, 1975.5]
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(subprocess, "run", inspect_input)
    with pytest.raises(RuntimeError, match="did not produce"):
        fit_sourcextractor(
            path,
            psf,
            np.array([[20, 32], [70, 32]]),
            tmp_path / "native",
            executable=sys.executable,
        )
