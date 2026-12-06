import json

import numpy as np
import pytest
import torch

from app.research import latent_truth as lt
from app.research.training import SlotHead, fit_head, predict


def simulated_reports(n=4000, seed=0, omission=0.4):
    """Truth and four-state reports with a known class-conditional emission table."""
    rng = np.random.default_rng(seed); truth = (rng.random((n, 12)) < 0.3).astype(float)
    emission = np.array([[0.05, 0.60, 0.05, 0.30], [1 - omission - 0.10, 0.02, 0.08, omission]])  # rows: absent, present
    states = np.array([[rng.choice(4, p=emission[int(y)]) for y in row] for row in truth])
    return truth, states, emission


def test_class_emissions_are_distributions_and_recover_a_known_table():
    truth, states, emission = simulated_reports()
    estimated = lt.class_emissions(states, truth)
    assert estimated.shape == (12, 2, 4) and np.allclose(estimated.sum(2), 1)
    assert np.abs(estimated - emission[None]).max() < 0.05
    with pytest.raises(ValueError, match='complete binary'):
        lt.class_emissions(states, np.where(truth == 1, np.nan, truth))


def test_a_finding_without_expert_cases_falls_back_to_the_shared_distribution():
    truth, states, _ = simulated_reports(200)
    truth[:, 3] = 0                                   # finding 3 is never present among the expert studies
    estimated = lt.class_emissions(states, truth)
    total = np.stack([[np.bincount(states[truth == y], minlength=4) for y in (0, 1)]])[0]
    shared = (total + .5) / (total.sum(1, keepdims=True) + 2)
    assert np.allclose(estimated[3, 1], shared[1])


def test_prevalence_is_pulled_toward_the_shared_rate():
    gold = np.zeros((10, 12)); gold[:, 0] = 1
    pooled = lt.prevalence(gold)
    assert 1 / 12 < pooled[0] < 1 and 0 < pooled[1] < 1 / 12


def test_thoroughness_counts_only_the_other_findings():
    states = np.full((2, 12), lt.UNMENTIONED); states[0, :5] = 0
    value = lt.thoroughness(states)
    assert value[0, 0] == pytest.approx(np.log(4.5 / 7.5)) and value[0, 11] == pytest.approx(np.log(5.5 / 6.5))
    assert np.allclose(value[1], np.log(0.5 / 11.5))


def test_site_habit_leaves_the_study_out_and_separates_sites():
    rng = np.random.default_rng(1); states = np.full((200, 12), lt.UNMENTIONED); sites = np.repeat(['a', 'b'], 100)
    states[:100, 0] = 0                               # site a always mentions finding 0, site b never does
    states[:, 1] = rng.integers(0, 4, 200)
    habit = lt.site_habit(states, sites)
    assert habit[:100, 0].min() > 1 and habit[100:, 0].max() < -1
    changed = states.copy(); changed[5, 0] = lt.UNMENTIONED
    again = lt.site_habit(changed, sites)
    # A study's own report moves its own habit only through the tiny all-report rate, and its site-mates directly.
    assert abs(again[5, 0] - habit[5, 0]) < 0.02 and again[6, 0] < habit[6, 0] - 0.02
    with pytest.raises(ValueError, match='One site'):
        lt.site_habit(states, sites[:10])


def test_style_emissions_sum_to_one_and_follow_a_thoroughness_effect():
    rng = np.random.default_rng(2); n = 3000
    truth = (rng.random((n, 12)) < 0.3).astype(float); thorough = rng.normal(size=(n, 12)); habit = np.zeros((n, 12))
    mention = rng.random((n, 12)) < lt.expit(-0.5 + 1.5 * truth + 1.2 * thorough)
    states = np.where(mention, np.where(truth == 1, 0, 1), lt.UNMENTIONED)
    model = lt.StyleEmissions().fit(states, truth, thorough, habit)
    total = sum(model.likelihoods(np.full((n, 12), s), thorough, habit) for s in range(4))
    assert np.allclose(total, 1)
    slopes = model.coefficients()['thoroughness_slope']
    assert 0.9 < slopes['absent'] < 1.5 and 0.9 < slopes['present'] < 1.5
    # An unmentioned finding is more likely to be truly present in a terse report than in a thorough one.
    like = model.likelihoods(np.full((2, 12), lt.UNMENTIONED), np.array([[-2.0] * 12, [2.0] * 12]), np.zeros((2, 12)))
    trust = lt.posterior(0.3, like)
    assert (trust[0] > trust[1]).all()


def test_posterior_is_bayes_rule():
    like = np.array([[[0.2, 0.6]]])                   # chance of the observed state when absent, when present
    assert lt.posterior(0.25, like)[0, 0] == pytest.approx(0.25 * 0.6 / (0.25 * 0.6 + 0.75 * 0.2))


def test_compression_line_keeps_the_mean_and_decompression_inverts_it():
    truth, states, emission = simulated_reports(20000)
    emissions = np.tile(emission[None], (12, 1, 1)); rate = 0.3
    reliability = rate * emissions[:, 1] / (rate * emissions[:, 1] + (1 - rate) * emissions[:, 0])   # Bayes target per state
    slope, offset = lt.compression(reliability, emissions)
    assert np.allclose(offset + slope * rate, rate)              # correct on average
    assert (slope > 0).all() and (slope < 1).all()               # but squeezed
    # The mean reliability target among truly present and truly absent cells is the two ends of the line.
    target = reliability[np.arange(12)[None, :], states]
    assert target[truth == 1].mean() == pytest.approx((offset + slope)[0], abs=0.01)
    assert target[truth == 0].mean() == pytest.approx(offset[0], abs=0.01)
    p = np.linspace(0.05, 0.95, 12)
    assert np.allclose(lt.decompress(offset + slope * p, slope, offset), p)
    binary_slope, binary_offset = lt.compression(lt.BINARY_TARGET, emissions)
    assert np.allclose(binary_slope, emission[1, 0] - emission[0, 0]) and np.allclose(binary_offset, emission[0, 0])
    assert lt.decompress(0.5, 0.0, 0.2) == pytest.approx(0.999)  # a slope below the floor is not divided out fully


def features_for(truth, seed=3, noise=1.0):
    rng = np.random.default_rng(seed); n = len(truth)
    x = rng.normal(scale=noise, size=(n, 6, 16)).astype('float32'); x[:, :, :12] += truth[:, None, :].astype('float32') * 2
    return x, np.ones((n, 6), bool)


def test_forward_loss_with_exact_labels_is_the_registered_binary_arm():
    truth, _, _ = simulated_reports(60)
    x, mask = features_for(truth); y = truth.astype('float32')
    registered, _ = fit_head(x, mask, y, np.ones_like(y), epochs=3)
    like = np.stack([1 - truth, truth], -1)
    forward, history = lt.fit_forward(x, mask, like, epochs=3)
    assert np.allclose(predict(registered, x, mask), predict(forward, x, mask), atol=1e-4)
    again, _ = lt.fit_forward(x, mask, like, epochs=3)
    assert np.array_equal(predict(forward, x, mask), predict(again, x, mask)) and len(history) == 3


def test_forward_training_estimates_truth_where_the_binary_target_underestimates_it():
    truth, states, emission = simulated_reports(1500, omission=0.5)
    x, mask = features_for(truth)
    like = lt.class_likelihoods(np.tile(emission[None], (12, 1, 1)), states)
    forward, _ = lt.fit_forward(x, mask, like, epochs=8)
    reported = (states == 0).astype('float32')
    binary, _ = fit_head(x, mask, reported, np.ones_like(reported), epochs=8)
    held_truth, _, _ = simulated_reports(1500, seed=9); held_x, held_mask = features_for(held_truth, seed=10)
    p_forward, p_binary = predict(forward, held_x, held_mask), predict(binary, held_x, held_mask)
    assert abs(p_forward.mean() - held_truth.mean()) < 0.05           # the forward head is right on average
    assert p_binary.mean() < held_truth.mean() - 0.1                 # the binary head inherits the omissions
    assert lt.calibration_line(held_truth, p_forward)['slope'] < lt.calibration_line(held_truth, p_binary)['slope'] + 0.5


def test_fit_forward_rejects_bad_inputs():
    truth, _, _ = simulated_reports(20); x, mask = features_for(truth)
    like = np.stack([1 - truth, truth], -1)
    with pytest.raises(ValueError, match='shapes'):
        lt.fit_forward(x, mask, like[:, :, 0])
    with pytest.raises(ValueError, match='not both zero'):
        lt.fit_forward(x, mask, np.zeros_like(like))


def test_calibration_line_reads_under_confidence_as_a_slope_above_one():
    rng = np.random.default_rng(4); z = rng.normal(size=20000); truth = (rng.random(20000) < lt.expit(z)).astype(float)
    assert lt.calibration_line(truth, lt.expit(z))['slope'] == pytest.approx(1, abs=0.06)
    assert lt.calibration_line(truth, lt.expit(z / 2))['slope'] == pytest.approx(2, abs=0.12)


def test_stratified_concordance_ignores_differences_between_strata():
    truth = np.array([1, 0, 0, 1, 1, 0]); strata = np.array([0, 0, 0, 1, 1, 1])
    per_stratum = np.array([0.9, 0.9, 0.9, 0.1, 0.1, 0.1])            # a per-state target: one number per stratum
    assert lt.stratified_concordance(truth, per_stratum, strata) == dict(concordance=0.5, pairs=4)
    perfect = np.array([0.5, 0.1, 0.2, 0.3, 0.4, 0.0])
    assert lt.stratified_concordance(truth, perfect, strata)['concordance'] == 1.0
    assert lt.stratified_concordance(np.ones(3), np.arange(3.0), np.zeros(3)) == dict(concordance=None, pairs=0)
    with_missing = np.array([np.nan, 0.1, 0.2, 0.3, 0.4, 0.0])
    assert lt.stratified_concordance(truth, with_missing, strata)['pairs'] == 2


def test_expected_top_hits_average_over_ties():
    truth = np.array([1, 0, 1, 0, 0, 0]); score = np.array([0.9, 0.5, 0.5, 0.5, 0.1, 0.1])
    assert lt.expected_top_hits(truth, score, sizes=(1, 2, 4, 9)) == {'1': 1.0, '2': pytest.approx(1 + 1 / 3), '4': 2.0}


def test_group_interval_resamples_whole_groups():
    values = np.array([0.0, 0.0, 10.0, 10.0]); groups = np.array(['a', 'a', 'b', 'b'])
    low, high = lt.group_interval(lambda index: float(values[index].mean()), groups, iterations=200)
    assert low == 0.0 and high == 10.0                                 # a group is either wholly in or wholly out


def make_experiment(tmp_path, gold_flip_fold=None, name='exp'):
    """A small completed comparison: 80 studies, 4 folds, 24 expert studies, saved binary and pooled heads."""
    root = tmp_path / name; root.mkdir(parents=True)
    rng = np.random.default_rng(11); n = 80
    records = [dict(id=f's{i:02d}', fold=i % 4, is_gold=i < 24, leakage_group=f'g{i % 8}', site_group=f'site{i % 8}',
                    language=('en', 'es', 'tr')[i % 3]) for i in range(n)]
    folds = np.array([r['fold'] for r in records]); expert = np.arange(n) < 24
    truth = (rng.random((n, 12)) < 0.35).astype(float)
    mention = rng.random((n, 12)) < np.where(truth == 1, 0.75, 0.55)
    states = np.where(mention, np.where(truth == 1, 0, 1), 3); states[rng.random((n, 12)) < 0.08] = 2
    gold = np.where(expert[:, None], truth, np.nan)
    if gold_flip_fold is not None:
        flip = expert & (folds == gold_flip_fold); gold[flip] = 1 - gold[flip]
    x, masks = features_for(truth, seed=12); x = x[:, :, :8]
    llm = np.where(states == 3, np.nan, rng.random((n, 12)))
    np.savez_compressed(root / 'training-inputs.npz', features=x, masks=masks, states=states, gold=gold, llm_probabilities=llm,
                        study_ids=np.asarray([r['id'] for r in records]))
    (root / 'manifest.json').write_text(json.dumps(dict(folds=records, seeds=[1], epochs=2, arms=['binary', 'pooled'], feature_signature='sig')))
    predictions = {arm: np.zeros((24, 12)) for arm in ('binary', 'pooled')}
    for arm in predictions:
        for fold in range(4):
            torch.manual_seed(fold + len(arm)); head = SlotHead(8); torch.save(head.state_dict(), root / f'{arm}-seed1-fold{fold}.pt')
            held = expert & (folds == fold); predictions[arm][held[:24]] = predict(head, x[held], masks[held])
    (root / 'results-seed1.json').write_text(json.dumps(dict(study_ids=[r['id'] for r in records[:24]],
                                                             predictions={arm: p.tolist() for arm, p in predictions.items()})))
    return root, folds


def test_run_writes_every_analysis_and_all_study_scores(tmp_path):
    root, folds = make_experiment(tmp_path)
    result = lt.run_latent_truth(root, tmp_path / 'out', iterations=10)
    assert set(result['arms']) == {'binary', 'pooled', 'forward', 'forward_style', 'pooled_decompressed', 'binary_decompressed'}
    assert max(result['control']['max_abs_prediction_difference'].values()) < 1e-6
    assert 'arm_minus_pooled' in result['arms']['forward'] and 'arm_minus_pooled' not in result['arms']['pooled']
    assert len(result['theory']['findings']) == 12 and result['theory']['findings'][0]['slope_A'] > 0
    # A per-state target cannot separate cells of the same finding and state; its concordance is exactly chance.
    assert set(result['beyond_report']) >= {'image_forward', 'fused_style', 'trust_style', 'language_model_probability'}
    assert result['target_quality']['registered_target']['macro_auc'] is not None
    assert result['detection']['omitted']['cells'] > 0 and 'fused_style' in result['detection']['omitted']['top_hits']
    assert {r['language'] for r in result['omission_atlas']['rows']} == {'all', 'en', 'es', 'tr'}
    assert len(result['omission_atlas']['expert_check']) == 12
    cells = np.load(tmp_path / 'out' / 'cells.npz')
    assert cells['fused_style'].shape == (80, 12) and np.isfinite(cells['fused_style']).all()
    assert ((cells['fused_style'] > 0) & (cells['fused_style'] < 1)).all()
    assert (tmp_path / 'out' / 'forward_style-seed1-fold3.pt').exists()
    json.loads((tmp_path / 'out' / 'results.json').read_text())
    again = lt.run_latent_truth(root, tmp_path / 'out', iterations=0)     # saved heads are reused, not retrained
    assert again['arms']['forward']['seed_ensemble']['brier'] == result['arms']['forward']['seed_ensemble']['brier']


def test_held_out_expert_labels_cannot_change_a_study_s_own_scores(tmp_path):
    root, folds = make_experiment(tmp_path)
    flipped, _ = make_experiment(tmp_path, gold_flip_fold=0, name='flipped')
    lt.run_latent_truth(root, tmp_path / 'a', iterations=0); lt.run_latent_truth(flipped, tmp_path / 'b', iterations=0)
    a, b = np.load(tmp_path / 'a' / 'cells.npz'), np.load(tmp_path / 'b' / 'cells.npz')
    held = folds == 0
    for name in ('fused_style', 'fused_class_conditional', 'image_forward', 'image_forward_style', 'trust_style', 'registered_target'):
        assert np.array_equal(a[name][held], b[name][held]), name          # fold 0 never sees its own expert labels
        assert not np.array_equal(a[name][~held], b[name][~held]), name    # the other folds are fitted on them


def test_external_check_scores_the_new_heads_next_to_the_registered_ones(tmp_path):
    from test_external_validation import experiment_fixture
    artifacts, root = experiment_fixture(tmp_path)
    manifest = json.loads((root / 'manifest.json').read_text())
    external = tmp_path / 'kneemri'; (external / 'download').mkdir(parents=True)
    rng = np.random.default_rng(5); n = 60; diagnosis = rng.integers(0, 3, n)
    lines = ['examId,seriesNo,aclDiagnosis,kneeLR,roiX,roiY,roiZ,roiHeight,roiWidth,roiDepth,volumeFilename']
    lines += [f'{i},1,{diagnosis[i]},0,1,1,1,1,1,1,v{i}.pck' for i in range(n)]
    (external / 'download' / 'metadata.csv').write_text('\n'.join(lines) + '\n')
    saved = artifacts / 'external' / 'kneemri'; saved.mkdir(parents=True)
    np.savez_compressed(saved / 'features-primary.npz', features=rng.normal(size=(n, 8)).astype('float32'),
                        ids=np.asarray([f'v{i}.pck' for i in range(n)]), signature=np.asarray(manifest['feature_signature']))
    with pytest.raises(ValueError, match='run latent-truth first'):
        (artifacts / 'trust_v2' / 'exp').mkdir(parents=True); lt.external_check(external, artifacts, 'exp', iterations=0)
    for arm in lt.NEW_ARMS:
        for fold in (0, 1):
            torch.manual_seed(fold + len(arm)); torch.save(SlotHead(8).state_dict(), artifacts / 'trust_v2' / 'exp' / f'{arm}-seed1-fold{fold}.pt')
    result = lt.external_check(external, artifacts, 'exp', iterations=20)
    arms = result['outcomes']['any_injury_vs_healthy']
    assert set(arms) == {'pooled', 'binary', 'forward', 'forward_style'}
    assert 'reference_minus_arm_interval' in arms['forward'] and 'reference_minus_arm_interval' not in arms['pooled']
    assert 'internal_threshold' in result['operating_points']['forward_style']
    assert json.loads((artifacts / 'trust_v2' / 'exp' / 'external.json').read_text()) == result


def test_calibration_map_recovers_a_known_distortion_and_shrinks_offsets():
    rng = np.random.default_rng(6); z = rng.normal(size=(4000, 12)); truth = (rng.random((4000, 12)) < lt.expit(z)).astype(float)
    overconfident = lt.expit(2 * z)                                    # twice as extreme as the truth
    theta = lt.fit_calibration(truth, overconfident)
    assert theta[1] == pytest.approx(0.5, abs=0.04) and np.abs(theta[2:]).max() < 0.1
    assert np.abs(lt.apply_calibration(theta, overconfident) - lt.expit(z)).mean() < 0.02
    shifted = truth.copy(); shifted[:, 0] = 1                          # finding 0 is always present: it needs its own offset
    assert lt.fit_calibration(shifted, overconfident)[2] > 2


def test_recalibration_study_fits_on_training_fold_experts_only(tmp_path):
    root, folds = make_experiment(tmp_path); output = tmp_path / 'out'
    lt.run_latent_truth(root, output, iterations=0)
    result = lt.recalibration_study(root, output, iterations=5, log=lambda _: None)
    assert set(result['arms']) == {'binary', 'pooled', 'forward', 'forward_style'}
    assert 'arm_minus_recalibrated_pooled' in result['arms']['forward'] and 'arm_minus_recalibrated_pooled' not in result['arms']['pooled']
    assert result['arms']['forward']['fitted_slope']['fits'] == 4      # one seed, four folds
    flipped, _ = make_experiment(tmp_path, gold_flip_fold=0, name='flipped'); other = tmp_path / 'other'
    lt.run_latent_truth(flipped, other, iterations=0)
    again = lt.recalibration_study(flipped, other, iterations=0, log=lambda _: None)
    # Flipping the expert labels of fold 0 changes the maps of the other folds, never the map applied to fold 0 itself.
    assert again['arms']['binary']['fitted_slope'] != result['arms']['binary']['fitted_slope']


def test_followup_groups_by_fold_so_report_only_values_score_exactly_half(tmp_path):
    root, _ = make_experiment(tmp_path); output = tmp_path / 'out'
    lt.run_latent_truth(root, output, iterations=0)
    result = lt.followup_study(root, output, iterations=5, log=lambda _: None)
    within = result['beyond_report_within_fold']
    # A value that is one number per report state inside a fold cannot order cells of one group.
    for name in ('registered_target', 'trust_class_conditional'):
        assert within[name]['all_states']['concordance'] == pytest.approx(0.5) and within[name]['unmentioned']['concordance'] == pytest.approx(0.5)
    assert within['image_binary']['all_states']['pairs'] == within['registered_target']['all_states']['pairs'] > 0
    assert len(within['fused_style_recalibrated']['all_states']['interval']) == 2
    quality = result['target_quality']
    assert 'score_minus_registered_target' in quality['fused_style_recalibrated'] and 'score_minus_registered_target' not in quality['registered_target']
    assert set(result['detection']['omitted']['top_hits']) == {'registered_target', 'fused_style', 'fused_style_recalibrated'}
