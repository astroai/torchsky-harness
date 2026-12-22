import numpy as np
import pytest

from benchmarks.bench_poppy_wide_field import (
    AMPLITUDE_RATIO,
    _longitudinal_phases,
    _relative_intensity,
)


def test_helmholtz_oracle_recovers_paraxial_limit_and_high_angle_error():
    exact, paraxial = _longitudinal_phases(1e-4, 24)
    assert exact == pytest.approx(paraxial, rel=1e-8)
    # At direction cosine sqrt(3)/2 the longitudinal direction cosine is 1/2.
    exact, paraxial = _longitudinal_phases(np.sqrt(3) / 2, 1)
    assert exact == pytest.approx(-np.pi)
    assert paraxial == pytest.approx(-0.75 * np.pi)
    with pytest.raises(ValueError, match="propagating"):
        _longitudinal_phases(1.0, 1)


def test_two_wave_intensity_stays_normalized():
    angle = np.linspace(0, 2 * np.pi, 128, endpoint=False)
    intensity = _relative_intensity(angle, np.pi / 2)
    assert intensity.mean() == pytest.approx(1)
    assert intensity.min() == pytest.approx(
        (1 - AMPLITUDE_RATIO) ** 2 / (1 + AMPLITUDE_RATIO**2)
    )
