import numpy as np
import pytest

from app.research import depth
from app.research.noise_robust import load_comparison
from app.research.reliability import PooledReliability
from test_noise_robust import comparison_fixture


def expert_cells(n=40, seed=1):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 4, (n, 12)), rng.integers(0, 2, (n, 12)).astype(float)


def test_registered_pooling_level_is_the_registered_estimator():
    states, gold = expert_cells()
    registered = PooledReliability().fit(states, gold, list(range(len(states)))).mean_
    assert np.array_equal(depth.reliability_means(states, gold, 8.0), registered)


def test_pooling_extremes_bracket_partial_pooling():
    states, gold = expert_cells()
    none = depth.reliability_means(states, gold, 'none'); complete = depth.reliability_means(states, gold, 'complete')
    partial = depth.reliability_means(states, gold, 8.0)
    assert np.allclose(complete, complete[:1])            # one value per state, shared by every finding
    assert np.ptp(none, axis=0).min() > 0                 # findings differ when nothing is shared
    cell = (states[:, 3] == 2)
    assert none[3, 2] == pytest.approx((gold[cell, 3].sum() + .5) / (cell.sum() + 1))
    low, high = np.minimum(none, complete), np.maximum(none, complete)
    assert ((partial >= low - 0.05) & (partial <= high + 0.05)).all()
    # Stronger pooling moves every finding toward the shared value.
    assert np.abs(depth.reliability_means(states, gold, 128.0) - complete).max() < np.abs(partial - complete).max()


def test_unseen_state_falls_back_to_a_prior_not_a_crash():
    states, gold = expert_cells(); states[states == 2] = 1
    assert np.allclose(depth.reliability_means(states, gold, 'none')[:, 2], 0.5)
    with pytest.raises(ValueError, match='complete expert labels'):
        depth.reliability_means(states, np.where(states == 0, np.nan, gold), 'none')


def test_image_evidence_moves_targets_only_through_expert_supported_adjustment():
    rng = np.random.default_rng(5); n = 300
    states = np.full((n, 12), 3); estimate = np.arange(n) < 120; train = ~estimate
    evidence = rng.random((n, 12))
    gold = np.where(estimate[:, None], (evidence > 0.6).astype(float), np.nan)   # truth follows image evidence
    target, detail = depth.image_informed_targets(states, gold, evidence, train, estimate)
    high = evidence[train] > np.quantile(evidence[train], 2 / 3, axis=0); low = evidence[train] <= np.quantile(evidence[train], 1 / 3, axis=0)
    assert target[high].mean() > target[low].mean() + 0.3
    assert np.array(detail['adjustment'])[3, 2] > 0 > np.array(detail['adjustment'])[3, 0]
    assert np.array(detail['expert_cells'])[3].sum() == 120 * 12
    # With evidence unrelated to truth the adjustment is shrunk close to zero and targets stay near the base rate.
    unrelated = np.where(estimate[:, None], rng.integers(0, 2, (n, 12)).astype(float), np.nan)
    flat, _ = depth.image_informed_targets(states, unrelated, evidence, train, estimate)
    assert np.ptp(flat) < 0.15


def test_teacher_evidence_is_out_of_fold_and_gold_free(tmp_path):
    data = load_comparison(comparison_fixture(tmp_path))
    train = (data['folds'] != 0) & ~data['expert']; estimate = (data['folds'] != 0) & data['expert']
    evidence = depth.teacher_evidence(data, train, estimate, 0, 1, 2, 'cpu')
    assert np.isfinite(evidence[train | estimate]).all() and np.isnan(evidence[data['folds'] == 0]).all()
    flipped = dict(data, gold=np.where(np.isfinite(data['gold']), 1 - data['gold'], np.nan))
    assert np.array_equal(evidence, depth.teacher_evidence(flipped, train, estimate, 0, 1, 2, 'cpu'), equal_nan=True)
    with pytest.raises(ValueError, match='exclude the outer held-out fold'):
        depth.teacher_evidence(data, data['folds'] >= 0, estimate, 0, 1, 2, 'cpu')


def test_held_out_expert_labels_never_change_that_folds_predictions(tmp_path):
    data = load_comparison(comparison_fixture(tmp_path)); expert_folds = data['folds'][data['expert']]
    before, _ = depth.image_informed(data, [1], 2, 'cpu', log=lambda _: None)
    changed = dict(data, gold=data['gold'].copy())
    held = (data['folds'] == 0) & data['expert']; changed['gold'][held] = 1 - changed['gold'][held]
    after, _ = depth.image_informed(changed, [1], 2, 'cpu', log=lambda _: None)
    assert np.array_equal(before[0][expert_folds == 0], after[0][expert_folds == 0])
    assert not np.array_equal(before[0][expert_folds != 0], after[0][expert_folds != 0])


def test_full_depth_run_writes_every_study(tmp_path):
    root = comparison_fixture(tmp_path)
    result = depth.run_depth(root, tmp_path / 'out', seeds=[1], bootstrap_iterations=10, log=lambda _: None,
                             efficiency_sizes=(2, 4))
    assert [r['expert_studies_for_reliability'] for r in result['label_efficiency']['rows']] == [2, 4, 6]
    assert [r['pooling'] for r in result['pooling_ablation']['rows']] == list(depth.POOLING_LEVELS)
    assert set(result['image_informed']['image_informed_minus_pooled']) == {'brier', 'macro_auc'}
    assert (tmp_path / 'out' / 'results.json').exists() and not (tmp_path / 'out' / 'results.partial.json').exists()


def test_requesting_more_expert_studies_than_available_fails(tmp_path):
    data = load_comparison(comparison_fixture(tmp_path))
    with pytest.raises(ValueError, match='more expert studies'):
        depth.label_efficiency(data, 1, 2, 'cpu', sizes=(50,), log=lambda _: None)
