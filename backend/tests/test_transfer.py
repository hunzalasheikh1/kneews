import json

import numpy as np
import pytest

from app.research import transfer as tr
from test_external_validation import experiment_fixture


def test_specificity_threshold_keeps_the_target_and_is_the_lowest_such_threshold():
    y = np.array([0] * 10 + [1] * 4); p = np.array([.1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .85, .92, .97, .99])
    threshold = tr.threshold_for_specificity(y, p, 0.9)
    assert threshold == pytest.approx(0.9)  # one false positive in ten may remain
    point = tr.operating_point(y, p, threshold)
    assert point['specificity'] == pytest.approx(0.9) and point['sensitivity'] == pytest.approx(0.75)
    assert tr.operating_point(y, p, 0.89)['specificity'] < 0.9  # any lower threshold breaks the target
    with pytest.raises(ValueError, match='negative'):
        tr.threshold_for_specificity(np.ones(3), np.ones(3))


def test_sensitivity_threshold_keeps_the_target_and_is_the_highest_such_threshold():
    y = np.array([1] * 10 + [0] * 5); p = np.array([.2, .3, .4, .5, .6, .7, .8, .9, .95, .99, .1, .25, .35, .45, .55])
    threshold = tr.threshold_for_sensitivity(y, p, 0.9)
    point = tr.operating_point(y, p, threshold)
    assert point['sensitivity'] == pytest.approx(0.9) and point['specificity'] == pytest.approx(0.4)
    assert tr.operating_point(y, p, 0.3)['sensitivity'] < 0.9
    assert tr.threshold_for_sensitivity(np.array([1, 1, 0]), np.array([.2, .9, .5]), 0.9) < 0.2  # nothing lies below the lowest positive


def test_operating_point_counts_and_undefined_ratios():
    point = tr.operating_point([1, 1, 0, 0], [.9, .2, .8, .1], 0.5)
    assert (point['true_positives'], point['false_positives'], point['false_negatives'], point['true_negatives']) == (1, 1, 1, 1)
    assert point['positive_predictive_value'] == 0.5
    assert tr.operating_point([1, 0], [.1, .2], 0.5)['positive_predictive_value'] is None  # nothing called positive


def test_roc_points_and_decile_bins():
    rng = np.random.default_rng(1); y = rng.integers(0, 2, 500); p = np.clip(y * .3 + rng.random(500) * .7, 0, 1)
    points = tr.roc_points(y, p, limit=20)
    assert len(points) <= 20 and points[0] == dict(false_positive_rate=0.0, true_positive_rate=0.0)
    assert points[-1] == dict(false_positive_rate=1.0, true_positive_rate=1.0)
    bins = tr.decile_bins(y, p)
    assert [b['count'] for b in bins] == [50] * 10
    assert all(a['mean_probability'] <= b['mean_probability'] for a, b in zip(bins, bins[1:]))


def test_draw_exams_selects_whole_exams_with_both_classes():
    clusters = np.repeat(np.arange(40), 2); y = (np.arange(80) % 8 == 0).astype(float)
    chosen = tr.draw_exams(clusters, y, 10, np.random.default_rng(0))
    assert chosen.sum() == 20 and len(set(clusters[chosen])) == 10 and 0 < y[chosen].sum() < 20
    with pytest.raises(ValueError, match='leave exams'):
        tr.draw_exams(clusters, y, 40, np.random.default_rng(0))
    with pytest.raises(ValueError, match='both classes'):
        tr.draw_exams(clusters, np.zeros(80), 10, np.random.default_rng(0))


def synthetic_cohort(n=240, seed=3):
    """External cohort where the 12 model outputs carry the signal and the embedding carries a weaker copy."""
    rng = np.random.default_rng(seed); y = rng.integers(0, 2, n).astype(float)
    signal = y + rng.normal(0, 0.8, n)
    pooled = 1 / (1 + np.exp(-(rng.normal(0, 1, (n, 12)) - 2))); pooled[:, tr.ACL] = 1 / (1 + np.exp(-(signal - 3)))
    binary = pooled.copy(); binary[:, tr.ACL] = 1 / (1 + np.exp(-(y + rng.normal(0, 2.0, n) - 3)))
    features = rng.normal(0, 1, (n, 32)).astype('float32'); features[:, 0] += 0.6 * y
    return y, features, dict(pooled=pooled, binary=binary), np.arange(n)


def test_adaptation_draw_never_scores_its_own_labelled_exams():
    y, features, outputs, clusters = synthetic_cohort()
    train = tr.draw_exams(clusters, y, 40, np.random.default_rng(1))
    result = tr.adaptation_draw(train, y, features, outputs)
    assert set(result) == set(tr.METHODS) | {'calibrated_threshold', 'recalibration_slope_negative'} and not result['recalibration_slope_negative']
    # Recalibration is monotone in the zero-shot score, so it cannot change the ranking on the test exams.
    assert result['recalibrated']['auc'] == pytest.approx(result['zero_shot']['auc'])
    # The zero-shot scores are far below 0.5, so nothing is called; recalibration with labels fixes that.
    assert result['zero_shot']['sensitivity'] == 0 and result['recalibrated']['sensitivity'] > 0.3
    assert result['recalibrated']['brier'] < result['zero_shot']['brier']
    assert result['zero_shot']['auc'] == pytest.approx(tr.auc(y[~train], outputs['pooled'][~train, tr.ACL]))


def test_few_label_curve_is_reproducible_and_reports_every_size():
    y, features, outputs, clusters = synthetic_cohort()
    first = tr.few_label_adaptation(features, outputs, y, clusters, sizes=(10, 40), repeats=4, log=lambda _: None)
    again = tr.few_label_adaptation(features, outputs, y, clusters, sizes=(10, 40), repeats=4, log=lambda _: None)
    assert first == again and [r['labelled_exams'] for r in first['rows']] == [10, 40]
    row = first['rows'][1]
    assert set(row['methods']) == set(tr.METHODS) and set(row['methods']['from_scratch']) == set(tr.SUMMARY_KEYS)
    spread = row['methods']['kneews_outputs']['auc']
    assert spread['low'] <= spread['mean'] <= spread['high']
    assert 0 <= row['kneews_minus_scratch_auc']['share_of_draws_kneews_higher'] <= 1
    assert 0.6 < row['calibrated_threshold']['specificity']['mean'] <= 1


def test_run_transfer_writes_results_from_saved_embeddings(tmp_path):
    artifacts, root = experiment_fixture(tmp_path)
    manifest = json.loads((root / 'manifest.json').read_text())
    external = tmp_path / 'kneemri'; (external / 'download').mkdir(parents=True)
    rng = np.random.default_rng(5); n = 60; diagnosis = rng.integers(0, 3, n)
    lines = ['examId,seriesNo,aclDiagnosis,kneeLR,roiX,roiY,roiZ,roiHeight,roiWidth,roiDepth,volumeFilename']
    lines += [f'{i},1,{diagnosis[i]},0,1,1,1,1,1,1,v{i}.pck' for i in range(n)]
    (external / 'download' / 'metadata.csv').write_text('\n'.join(lines) + '\n')
    output = artifacts / 'external' / 'kneemri'; output.mkdir(parents=True)
    np.savez_compressed(output / 'features-primary.npz', features=rng.normal(size=(n, 8)).astype('float32'),
                        ids=np.asarray([f'v{i}.pck' for i in range(n)]), signature=np.asarray(manifest['feature_signature']))
    result = tr.run_transfer(external, artifacts, 'exp', iterations=20, log=lambda _: None, sizes=(12,), repeats=3)
    assert json.loads((output / 'transfer.json').read_text()) == result
    assert set(result['operating_points']) == {'pooled', 'binary'}  # the fixture has no final model
    pooled = result['operating_points']['pooled']
    assert pooled['internal_threshold']['chosen_on']['specificity'] >= tr.TARGET
    assert len(pooled['ranking']['sensitivity_interval']) == 2 and result['adaptation']['rows'][0]['labelled_exams'] == 12
    np.savez_compressed(output / 'features-primary.npz', features=np.zeros((n, 8), 'float32'),
                        ids=np.asarray([f'v{i}.pck' for i in range(n)]), signature=np.asarray('other'))
    with pytest.raises(ValueError, match='different encoder'):
        tr.run_transfer(external, artifacts, 'exp', iterations=0, log=lambda _: None)
