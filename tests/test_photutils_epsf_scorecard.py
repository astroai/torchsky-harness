import json
from pathlib import Path

import pytest

from torchsky_harness.benchmarks.bench_photutils_epsf import load_measured_scorecard


CARD = (
    Path(__file__).resolve().parents[1]
    / "benchmarks/scorecards/20261127_photutils_epsf.json"
)


def test_measured_binary_scorecard():
    summary = load_measured_scorecard(CARD)
    assert summary["case"] == "photutils-epsf-dithered-binary-v1"
    assert summary["status"] == "OK"
    assert (
        summary["results"]["photutils"]["fixture_sha256"] == summary["fixture_sha256"]
    )
    assert summary["peer_version"]


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (["case"], "psf-from-unidentified-inputs"),
        (["subject", "package_content_sha256"], "unknown"),
        (["peer", "method"], "analytic surrogate"),
        (["peer", "import_path"], "photutils/__init__.py"),
        (["absolute_error_limits", "separation_bias_pix"], 100),
        (["status"], "FAILED"),
        (["fixture", "truth_flux_electrons"], [1000.0, 280.0]),
        (["results", "photutils", "fixture_sha256"], "a" * 64),
        (["results", "photutils", "binary_fit_ms"], float("nan")),
        (["results", "photutils", "calibration_ms"], False),
        (["results", "photutils", "centers_xy_pix"], [[7.42, 8.19], [1, 1]]),
        (["results", "photutils", "flux_ratio_fractional_bias"], 0.0),
        (["results", "torchsky", "flux_electrons"], [0.0, 270.0]),
    ],
)
def test_corrupt_scorecard_rejected(tmp_path, path, value):
    card = json.loads(CARD.read_text())
    field = card
    for key in path[:-1]:
        field = field[key]
    field[path[-1]] = value
    altered = tmp_path / "bad.json"
    altered.write_text(json.dumps(card))
    with pytest.raises(ValueError):
        load_measured_scorecard(altered)
