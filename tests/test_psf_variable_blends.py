import numpy as np
import torch

from benchmarks.bench_psf_variable_blends import (
    HELD_PHASE,
    TRAIN_PHASE,
    evaluate_case,
    match_positions,
    predict,
    simulate,
    source_modes,
)


def test_noiseless_blend_recovers_held_flux_and_constant_companion():
    scene = simulate(9, 0.95, noisy=False)
    result = predict(scene.training, scene.positions, varying=True)
    np.testing.assert_allclose(result.held_flux, scene.held_truth, atol=1e-9)
    np.testing.assert_allclose(
        result.amplitude, np.linalg.norm(scene.modes, axis=1), atol=1e-9
    )
    wrong = predict(scene.training, scene.positions, varying=False)
    assert np.all(np.ptp(wrong.held_flux, axis=0) == 0)
    assert np.max(np.abs(wrong.held_flux[:, 0] - scene.held_truth[:, 0])) > 300


def test_held_sigma_matches_independent_weighted_design():
    scene = simulate(3, 1.65)
    pos = scene.positions
    training_modes = source_modes(TRAIN_PHASE, pos).numpy()
    held_modes = source_modes(HELD_PHASE, pos).numpy()
    count = len(pos)
    design, data = [], []
    for i, exposure in enumerate(scene.training):
        stamp = exposure.stamp
        xy = stamp.pixel_xy.flatten(0, 1)[:, None, :]
        light = exposure.response(xy - exposure.reference_to_detector(pos)).numpy()
        sky = np.broadcast_to(
            np.eye(len(scene.training))[i], (len(xy), len(scene.training))
        )
        matrix = np.column_stack((light, light @ training_modes[i], sky))
        precision = 1 / np.sqrt(stamp.variance.flatten().numpy())
        design.append(matrix * precision[:, None])
        data.append(stamp.data.flatten().numpy() * precision)
    matrix = np.concatenate(design)
    truth_beta = np.linalg.lstsq(matrix, np.concatenate(data), rcond=None)[0]
    cov_beta = np.linalg.inv(matrix.T @ matrix)
    held_rows = np.concatenate(
        (
            np.broadcast_to(np.eye(count), (len(HELD_PHASE), count, count)),
            held_modes,
            np.zeros((len(HELD_PHASE), count, len(scene.training))),
        ),
        axis=-1,
    )
    fit = predict(scene.training, pos, varying=True)
    np.testing.assert_allclose(fit.held_flux, held_rows @ truth_beta, rtol=1e-11)
    np.testing.assert_allclose(
        fit.held_sigma**2,
        np.einsum("esk,kl,esl->es", held_rows, cov_beta, held_rows),
        rtol=1e-11,
    )


def test_discovery_scores_misses_and_unmatched_detections():
    truth_xy = torch.tensor([[1.0, 1.0], [2.0, 1.0]])
    detections = torch.tensor([[1.1, 1.0], [0.95, 1.0], [4.0, 4.0]])
    assert match_positions(truth_xy, detections) == {0: 1}
    assert match_positions(truth_xy, detections[:0]) == {}

    control = evaluate_case(None, 2)
    assert control["scenes"] == 2
    models = control["models"]
    assert models["independent_varying"] == models["joint_varying"]
    assert models["joint_varying"]["variable"]["scored_visits"] == 2 * len(HELD_PHASE)
    assert models["discovered_varying"]["variable"]["matched_scenes"] <= 2
    assert sum(control["discovery"]["stop_reasons"].values()) == 2


def test_temporal_discovery_comparison_pairs_identical_fixtures():
    from benchmarks.bench_psf_variable_blend_search import (
        CONFIRMATION_SEED,
        evaluate_case,
    )

    result = evaluate_case(1.65, 2, CONFIRMATION_SEED, (0, 1))
    assert [case["max_topology_steps"] for case in result["cases"]] == [0, 1]
    for case in result["cases"]:
        for name, pairing in case["pairing_by_source"].items():
            counts = pairing["matched_scenes"]
            static = case["static_discovery"]["models"][name]
            temporal = case["temporal_discovery"]["models"][name]
            assert sum(counts.values()) == 2
            assert counts["both"] + counts["static_only"] == static["matched_scenes"]
            assert (
                counts["both"] + counts["temporal_only"] == temporal["matched_scenes"]
            )
            assert (
                pairing["temporal_minus_static_relative_rmse"]["paired_scenes"]
                == counts["both"]
            )


def test_guarded_search_replay_rejects_negative_training_flux():
    from benchmarks.bench_psf_nonnegative_visit_search import (
        CONFIRMATION_SEED,
        REPLAY_INDEX,
        REPLAY_SEPARATION_PX,
        evaluate_case,
    )

    result = evaluate_case(REPLAY_SEPARATION_PX, REPLAY_INDEX + 1, CONFIRMATION_SEED)
    replay = result["false_split_replay"]
    guard_minima = replay["guarded"]["minimum_fitted_training_flux"]
    assert guard_minima
    assert min(guard_minima) >= 0
    assert result["guarded_discovery"]["detections_with_negative_training_flux"] == 0
    assert result["pairing_by_source"]["variable"]["matched_scenes"]["both"] >= 1
