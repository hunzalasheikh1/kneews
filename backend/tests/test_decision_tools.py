"""Report assistant, read planner, review band and site calibration (AMENDMENT-010)."""
import json

import numpy as np
import pytest

from app.research import latent_truth as lt
from app.research import read_planner as rp
from app.research import report_assistant as ra
from app.research import review_band as rb
from app.research import site_calibration as sc
from test_latent_truth import make_experiment


# --- site calibration ---------------------------------------------------------------------------

def test_threshold_keeps_the_target_specificity_on_the_labelled_scans():
    rng = np.random.default_rng(1); y = (rng.random(200) < 0.3).astype(int); p = np.clip(rng.normal(0.3 + 0.2 * y, 0.15), 0, 1)
    result = sc.calibrate(y, p, 0.90, resamples=200)
    assert result['on_these_scans']['specificity'] >= 0.90
    low, high = result['threshold_interval']
    assert low <= result['threshold'] <= high and not result['warnings']
    assert result['scans'] == 200 and result['positives'] + result['negatives'] == 200


def test_calibration_warns_on_few_negatives_and_rejects_bad_input():
    result = sc.calibrate([0, 0, 0, 1], [0.1, 0.2, 0.3, 0.8], resamples=50)
    assert any('3 scans without' in w for w in result['warnings'])
    assert any('No scan with the finding' in w for w in sc.calibrate([0, 0], [0.1, 0.2], resamples=10)['warnings'])
    for labels, scores in (([1, 1], [0.2, 0.3]), ([0, 2], [0.2, 0.3]), ([0, 1], [0.2, 1.3]), ([0, 1], [0.2])):
        with pytest.raises(ValueError):
            sc.calibrate(labels, scores)
    with pytest.raises(ValueError):
        sc.calibrate([0, 1], [0.2, 0.3], target=1.0)


def test_held_out_check_sets_the_threshold_on_drawn_exams_only():
    rng = np.random.default_rng(2); exams = np.repeat(np.arange(150), 2); diagnosis = np.repeat(rng.random(150) < 0.3, 2).astype(int)
    scores = np.clip(rng.normal(0.2 + 0.3 * diagnosis, 0.1), 0, 1)
    result = sc.held_out_check(scores, diagnosis, exams, 0.90, sizes=(10, 80), repeats=30)
    small, large = result['rows']
    assert [r['labelled_exams'] for r in result['rows']] == [10, 80]
    assert large['specificity']['high'] - large['specificity']['low'] < small['specificity']['high'] - small['specificity']['low']
    assert abs(large['specificity']['mean'] - 0.90) < 0.05
    assert sc.exam_of('329637-8.pck') == '329637'


def test_example_scans_are_drawn_by_exam_with_both_classes(tmp_path):
    folder = tmp_path / 'external' / 'kneemri'; folder.mkdir(parents=True); rng = np.random.default_rng(6)
    ids = np.asarray([f'{100 + i // 2}-{i % 2}.pck' for i in range(120)]); diagnosis = np.repeat(rng.random(60) < 0.3, 2).astype(int)
    np.savez(folder / 'predictions-primary.npz', ids=ids, diagnosis=diagnosis, final_pooled=rng.random(120).astype(np.float32))
    result = sc.example_scans(tmp_path, 20)
    labels = [r['label'] for r in result['rows']]
    assert result['scans'] == 40 and len(labels) == 40 and 0 < sum(labels) < 40 and all(0 <= r['score'] <= 1 for r in result['rows'])
    assert sc.example_scans(tmp_path, 20) == result                 # the same draw every time
    with pytest.raises(ValueError):
        sc.example_scans(tmp_path / 'missing', 20)


# --- review band --------------------------------------------------------------------------------

def test_band_edges_keep_each_call_within_the_target():
    rng = np.random.default_rng(3); p = rng.random(4000); y = (rng.random(4000) < p).astype(float)
    band = rb.fit_band(y, p, 0.10); call = rb.apply_band(p, **band); result = rb.outcome(y, call)
    assert 0 < band['lower'] < band['upper'] < 1
    assert result['miss_rate_when_called_absent'] <= 0.10 + 1e-9 and result['false_rate_when_called_present'] <= 0.10 + 1e-9
    wider = rb.fit_band(y, p, 0.20)
    assert wider['lower'] >= band['lower'] and wider['upper'] <= band['upper']       # a looser target decides more
    assert result['decided'] == result['called_absent'] + result['called_present']


def test_band_side_without_enough_cells_is_left_undecided():
    y = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0]); p = np.linspace(0.05, 0.95, 12)
    band = rb.fit_band(y, p, 0.10)
    assert band['lower'] is None                                    # the low scores are all truly present
    assert (rb.apply_band(p, None, None) == rb.REVIEW).all()
    with pytest.raises(ValueError):
        rb.fit_band(y, p, 0.6)


def test_cross_fitted_calls_never_use_the_held_out_fold():
    rng = np.random.default_rng(4); p = rng.random((60, 12)); y = (rng.random((60, 12)) < p).astype(float); folds = np.arange(60) % 5
    before = rb.cross_fitted_calls(y, p, folds, 0.15, False)
    flipped = y.copy(); flipped[folds == 0] = 1 - flipped[folds == 0]
    after = rb.cross_fitted_calls(flipped, p, folds, 0.15, False)
    assert np.array_equal(before[folds == 0], after[folds == 0])   # fold 0's labels cannot move fold 0's band
    assert not np.array_equal(before[folds != 0], after[folds != 0])


def test_review_band_study_writes_comparison_curves_and_bands(tmp_path):
    root, _ = make_experiment(tmp_path)
    result = rb.run_review_band(root, tmp_path / 'band', iterations=5, log=lambda _: None)
    assert result['fixed']['lower'] == 0.2 and result['fixed']['upper'] == 0.8
    assert [r['target_error'] for r in result['comparison']] == list(rb.TARGETS)
    assert len(result['bands']) == len(rb.SLIDER) and len(result['bands'][0]['per_finding']) == 12
    assert set(result['curves']) == {'symmetric_fixed', 'one_band', 'band_per_finding'}
    json.loads((tmp_path / 'band' / 'results.json').read_text())


# --- report assistant ---------------------------------------------------------------------------

def test_prompts_are_unmentioned_findings_above_the_floor_highest_first():
    percentile = np.linspace(0.5, 0.99, 12); states = np.full(12, 3); states[11] = 0; states[10] = 1
    prompts = ra.prompts_for(states, percentile, 0.90)
    assert [p['finding'] for p in prompts] == [ra.FINDINGS[9]]      # 10 and 11 are mentioned, the rest are below the floor
    assert ra.prompts_for(states, percentile, 0.80)[0]['image_share_scored_lower'] >= ra.prompts_for(states, percentile, 0.80)[-1]['image_share_scored_lower']
    scores = np.arange(40, dtype=float).reshape(10, 4).repeat(3, axis=1)
    assert ra.percentiles(scores)[:, 0].tolist() == [i / 10 for i in range(10)]


def test_assistant_reads_a_new_report_and_keeps_expert_labels_out(tmp_path):
    root, _ = make_experiment(tmp_path); output = tmp_path / 'out'
    lt.run_latent_truth(root, output, iterations=0, log=lambda _: None)
    stored = ra.assist(output, 's30')
    assert stored['reader'] == 'stored' and stored['replay'] is None and len(stored['findings']) == 12
    read = ra.assist(output, 's30', 'Complete ACL tear. No joint effusion.', floor=0.5)
    states = {f['finding']: f['state'] for f in read['findings']}
    assert read['reader'] == 'rules' and states['ACL'] == 'present' and states['Effusion'] == 'absent' and states['Fracture'] == 'unmentioned'
    assert all(states[p['finding']] == 'unmentioned' and p['image_share_scored_lower'] >= 0.5 for p in read['prompts'])
    assert 'ACL' not in {p['finding'] for p in read['prompts']}
    for bad in (dict(study_id='missing', report='x'), dict(study_id='s30', report='   '), dict(study_id='s30', report='x', floor=0.2)):
        with pytest.raises(ValueError):
            ra.assist(output, **bad)


def test_replay_counts_prompts_against_expert_labels(tmp_path):
    root, _ = make_experiment(tmp_path); output = tmp_path / 'out'
    lt.run_latent_truth(root, output, iterations=0, log=lambda _: None)
    result = ra.run_replay(root, output, iterations=5, log=lambda _: None)
    cells = np.load(output / 'cells.npz'); expert = cells['expert']
    assert [r['floor'] for r in result['floors']] == list(ra.FLOORS)
    for row in result['floors']:
        assert row['prompts'] == sum(f['prompts'] for f in row['per_finding']) and row['truly_present'] <= row['prompts']
        assert row['missed_findings'] == sum(f['missed'] for f in row['per_finding'])
    assert result['floors'][0]['prompts'] >= result['floors'][-1]['prompts']        # a higher floor prompts less
    assert sum(f['unmentioned'] for f in result['floors'][0]['per_finding']) == int((cells['states'][expert] == 3).sum())
    assert ra.assist(output, 's30')['replay']['expert_studies'] == 24


# --- read planner -------------------------------------------------------------------------------

def test_plan_prefers_entries_with_few_reads_and_never_repeats_a_study():
    states = np.zeros((30, 12), int); states[20:] = 3                # 20 common studies, 10 whose findings are all unmentioned
    weight = rp.usage(states); mean = np.full((12, 4), 0.5); total = np.full((12, 4), 8.0); total[:, 0] = 200.0   # 'present' is already well read
    chosen, path = rp.plan(states, np.arange(30), mean, total, weight, 6)
    assert len(set(chosen)) == 6 and all(c >= 20 for c in chosen)
    assert all(b < a for a, b in zip(path, path[1:]))               # every read lowers the objective
    assert path[0] < rp.objective(mean, total, weight)
    with pytest.raises(ValueError):
        rp.plan(states, np.arange(5), mean, total, weight, 6)


def test_planned_reads_are_never_worse_than_the_average_random_reads():
    rng = np.random.default_rng(5); states = rng.choice(4, (200, 12), p=[.2, .3, .05, .45])
    weight = rp.usage(states); mean = np.full((12, 4), 0.3); total = np.full((12, 4), 8.0)
    _, path = rp.plan(states, np.arange(200), mean, total, weight, 40)
    chance = rp.random_path(states, np.arange(200), mean, total, weight, 40, draws=10)
    assert path[-1] <= chance[-1] and abs(weight.sum() - 1) < 1e-12


def test_planner_recommends_report_only_studies_and_saves_its_experiment(tmp_path):
    root, _ = make_experiment(tmp_path); output = tmp_path / 'out'
    lt.run_latent_truth(root, output, iterations=0, log=lambda _: None)
    result = rp.run_read_planner(root, output, draws=3, splits=5, budgets=(10,), omission_shifts=(0.0,), pool_size=16, chosen_size=8, log=lambda _: None)
    assert result['simulation']['cells'][0]['expert_reads'] == 10 and set(result['replay']) >= {'brier', 'log_loss'}
    listed = rp.recommend(output, root, budget=12, listed=12)
    expert_ids = {f's{i:02d}' for i in range(24)}
    assert len(listed['rows']) == 12 and not expert_ids & {r['study_id'] for r in listed['rows']}
    assert listed['curve'][-1]['reads'] == 12 and listed['curve'][-1]['planned'] <= listed['curve'][-1]['random'] < 1
    assert listed['experiment']['source_experiment'] == 'exp' and len(listed['rows'][0]['informs']) == 3
    with pytest.raises(ValueError):
        rp.recommend(output, root, budget=0)
