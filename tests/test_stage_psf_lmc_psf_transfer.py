from copy import deepcopy

import pytest

from benchmarks.stage_psf_lmc_psf_transfer import _compare_duplicate


def test_transfer_requires_identical_duplicate_pixels_and_registration():
    row = {
        "file": {"path": "/first/cal.fits", "bytes": 6, "sha256": "cal"},
        "cutout": {"path": "/first/native.npz", "bytes": 3, "sha256": "pixels"},
        "registration": {"component": 0, "relative_shift_mas_east_north": [0, 0]},
    }
    other = deepcopy(row)
    other["file"]["path"] = "/second/cal.fits"
    other["cutout"]["path"] = "/second/native.npz"
    _compare_duplicate("fit", (row, b"abc"), (other, b"abc"))
    with pytest.raises(ValueError, match="duplicate cutout bytes differ"):
        _compare_duplicate("fit", (row, b"abc"), (other, b"xyz"))
    other["registration"]["component"] = 1
    with pytest.raises(ValueError, match="duplicate native product metadata differ"):
        _compare_duplicate("fit", (row, b"abc"), (other, b"abc"))
