"""Protect valid sources and log failed optional confirmation fits."""

import pytest

from benchmarks import bench_psf_confirmation_recovery as recovery


def test_companion_failure_cannot_discard_a_confirmed_primary(monkeypatch):
    scene = recovery.previous.simulate("constant", 18, 20262221)
    positions = scene.positions.new_tensor(
        [[0.37933242285, 0.09005223811], [-0.31552271281, 0.45290993745]]
    )
    original = recovery.merge.centroid.with_primary_fit

    def fail_pair(visits, sources, primary, bound):
        if len(sources) == 2:
            raise RuntimeError("failed optional companion")
        return original(visits, sources, primary, bound)

    monkeypatch.setattr(recovery.merge.centroid, "with_primary_fit", fail_pair)
    result = recovery.hypotheses(scene, positions, 0.5)
    assert list(result.failures.values()) == ["failed optional companion"]
    assert result.for_arm("guarded").accept(40).shape == (1, 2)
    assert result.for_arm("strict").accept(40).shape == (0, 2)
    assert result.for_arm("guarded").accept(1e6).shape == (0, 2)


def test_failed_companion_does_not_stop_the_next_candidate(monkeypatch):
    scene = recovery.previous.simulate(2.6, 18, 20262221)
    positions = recovery.torch.cat((scene.positions, scene.positions[0:1] + 3))
    original = recovery.merge.centroid.with_primary_fit

    def fail_outlier(visits, sources, primary, bound):
        if len(sources) == 2 and float(sources[1].max()) > 2.7:
            raise RuntimeError("outlier refinement")
        return original(visits, sources, primary, bound)

    monkeypatch.setattr(recovery.merge.centroid, "with_primary_fit", fail_outlier)
    result = recovery.hypotheses(scene, positions, 0.5)
    assert result.failures == {"companion_2": "outlier refinement"}
    guarded = result.for_arm("guarded")
    assert guarded.companion_gain > 0
    assert guarded.accept(guarded.companion_gain / 2).shape == (2, 2)
    assert result.for_arm("strict").accept(0).shape == (0, 2)


def test_rank_valid_fixed_anchor_survives_failed_recentering(monkeypatch):
    scene = recovery.previous.simulate("constant", 0, 20262221)

    def fail_optimizer(*args):
        raise RuntimeError("no descent")

    monkeypatch.setattr(recovery.merge.centroid, "with_primary_fit", fail_optimizer)
    result = recovery.hypotheses(scene, scene.positions, 0.5)
    assert result.failures == {
        "discovery_centroid": "no descent",
        "confirmation_centroid": "no descent",
    }
    assert result.for_arm("guarded").anchor_gain > 40
    assert result.for_arm("strict").anchor_gain == 0


def test_pair_flux_failure_falls_back_to_the_accepted_anchor(monkeypatch):
    scene = recovery.previous.simulate(2.6, 3, 20262221)
    model = recovery.merge.Hypotheses(scene.positions[:1], scene.positions, 100.0, 25.0)
    original = recovery.previous.confirm

    def fail_flux(scene, positions, *args):
        if len(positions) == 2:
            raise ValueError("rank deficient flux")
        return original(scene, positions, *args)

    monkeypatch.setattr(recovery.previous, "confirm", fail_flux)
    row, failures = recovery.predict(scene, model, 10, "test", guarded=True)
    assert "0" in row["flux_errors"]
    assert row["confirmed"] == 1
    assert failures == {"selected_flux_refit": "rank deficient flux"}


@pytest.mark.parametrize("draw", [3, 14])
def test_successful_guarded_hypotheses_reproduce_the_frozen_control(draw):
    scene = recovery.previous.simulate(2.6, draw, 20262221)
    expected = recovery.merge.hypotheses(scene, scene.positions, 0.5)
    actual = recovery.hypotheses(scene, scene.positions, 0.5)
    assert bool(actual.failures) == bool(expected.failure)
    strict = actual.for_arm("strict")
    recovery.torch.testing.assert_close(strict.single, expected.single)
    recovery.torch.testing.assert_close(strict.pair, expected.pair)
    assert strict.anchor_gain == pytest.approx(expected.anchor_gain)
    assert strict.companion_gain == pytest.approx(expected.companion_gain)
