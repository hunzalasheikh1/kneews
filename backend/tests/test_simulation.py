import json

import numpy as np
import pytest

from app.research import simulation as sim
from app.research.latent_truth import UNMENTIONED
from app.research.noise_robust import load_comparison
from test_latent_truth import make_experiment

BASE = np.tile(np.array([[0.05, 0.60, 0.05, 0.30], [0.50, 0.02, 0.08, 0.40]])[None], (12, 1, 1))  # absent, present


def test_synthetic_emissions_shift_only_what_each_axis_names():
    truth = np.array([[0] * 12, [1] * 12, [1] * 12]); sites = np.array(['a', 'a', 'b'])
    plain = sim.synthetic_emissions(BASE, truth, sites, 0.0, dict(a=0.0, b=0.0))
    assert np.allclose(plain[0], BASE[:, 0]) and np.allclose(plain[1], BASE[:, 1])
    shifted = sim.synthetic_emissions(BASE, truth, sites, 1.0, dict(a=0.0, b=-2.0))
    assert np.allclose(shifted.sum(-1), 1)
    assert np.allclose(shifted[0], BASE[:, 0])                                  # absent findings ignore the omission shift
    assert (shifted[1, :, UNMENTIONED] > BASE[:, 1, UNMENTIONED]).all()          # present findings go unmentioned more often
    assert (shifted[2, :, UNMENTIONED] < shifted[1, :, UNMENTIONED]).all()       # a thorough site mentions more
    assert np.allclose(shifted[1, :, 0] / shifted[1, :, 1], BASE[:, 1, 0] / BASE[:, 1, 1])  # other states keep their proportions


def test_drawn_states_follow_the_requested_frequencies():
    rng = np.random.default_rng(0); probabilities = np.tile(np.array([0.1, 0.2, 0.3, 0.4]), (20000, 12, 1))
    states = sim.draw_states(probabilities, rng)
    assert np.allclose(np.bincount(states.ravel(), minlength=4) / states.size, [0.1, 0.2, 0.3, 0.4], atol=0.01)


def test_synthetic_experts_keep_the_real_share_per_fold():
    folds = np.repeat(np.arange(4), 50); expert = np.zeros(200, bool); expert[[0, 1, 2, 50, 100, 101]] = True
    chosen = sim.draw_experts(folds, expert, 12, np.random.default_rng(1))
    assert [int(chosen[folds == f].sum()) for f in range(4)] == [6, 2, 4, 0]


def test_population_quantities_match_a_direct_count():
    rng = np.random.default_rng(2); truth = (rng.random((5000, 12)) < 0.3).astype(float)
    states = sim.draw_states(sim.synthetic_emissions(BASE, truth, np.zeros(5000, int), 0.0, {0: 0.0}), rng)
    emissions, reliability, slope = sim.population(truth, states)
    assert np.abs(emissions - BASE).max() < 0.05
    assert reliability[0, 0] == pytest.approx(truth[states[:, 0] == 0, 0].mean())
    assert (slope > 0).all() and (slope < 1).all()


def test_one_draw_scores_every_method_against_the_known_truth(tmp_path):
    root, _ = make_experiment(tmp_path); data = load_comparison(root)
    sites = np.asarray([r['site_group'] for r in data['manifest']['folds']])
    row = sim.simulate(data, sites, BASE, 1.0, 1.0, 24, 0, epochs=1)
    assert set(row['methods']) == set(sim.METHODS) and row['expert_studies'] == 24
    assert all(0 <= m['macro_auc'] <= 1 and np.isfinite(m['calibration_slope']) for m in row['methods'].values())
    assert 0 <= row['interval_coverage'] <= 1 and row['slope_error'] >= 0
    again = sim.simulate(data, sites, BASE, 1.0, 1.0, 24, 0, epochs=1)
    assert again['methods']['forward_style'] == row['methods']['forward_style']   # a draw is reproducible


def test_run_resumes_from_its_journal_and_writes_the_three_checks(tmp_path):
    root, _ = make_experiment(tmp_path); output = tmp_path / 'sim'
    arguments = dict(workers=1, omission_shifts=(0.0,), site_spreads=(0.0, 1.0), expert_sizes=(24,), replicates=2, epochs=1,
                     methods=('oracle', 'binary', 'pooled', 'pooled_decompressed', 'forward', 'forward_style'))
    result = sim.run_simulation(root, output, **arguments)
    assert len(result['cells']) == 2 and result['cells'][0]['replicates'] == 2
    assert set(result['checks']) == {'S1', 'S2', 'S3'}
    assert [r['site_spread'] for r in result['checks']['S2']['by_site_spread']] == [0.0, 1.0]
    lines = (output / 'rows.jsonl').read_text().splitlines(); assert len(lines) == 4
    logged = []
    again = sim.run_simulation(root, output, log=logged.append, **arguments)   # nothing left to run
    assert logged == [] and again['cells'] == result['cells']
    json.loads((output / 'results.json').read_text())


def test_recalibrated_outputs_are_added_without_changing_the_uncorrected_ones(tmp_path):
    from test_latent_truth import make_experiment
    root, _ = make_experiment(tmp_path)
    settings = dict(workers=1, omission_shifts=(1.0,), site_spreads=(1.0,), expert_sizes=(24,), replicates=1, epochs=2, methods=('oracle', 'binary', 'forward_style'),
                    log=lambda _: None)
    plain = sim.run_simulation(root, tmp_path / 'plain', **settings)
    again = sim.run_simulation(root, tmp_path / 'recalibrated', recalibrate=True, **settings)
    assert again['methods'] == ['oracle', 'binary', 'forward_style', 'oracle_recalibrated', 'binary_recalibrated', 'forward_style_recalibrated'] and again['recalibrated']
    first, second = plain['cells'][0]['methods'], again['cells'][0]['methods']
    for method in ('oracle', 'binary', 'forward_style'):   # same synthetic draw and seeds: the uncorrected numbers repeat exactly
        assert second[method]['brier']['mean'] == pytest.approx(first[method]['brier']['mean'], abs=1e-9)
        assert second[f'{method}_recalibrated']['brier']['mean'] != second[method]['brier']['mean']
    assert 'R' not in plain['checks'] and 'R' not in again['checks']   # the follow-up check needs both the style and the pooled method
    full = sim.run_simulation(root, tmp_path / 'full', recalibrate=True, **{**settings, 'methods': ('pooled', 'forward_style')})
    row = full['checks']['R']['by_site_spread'][0]
    cell = full['cells'][0]['methods']
    assert row['style_minus_pooled_brier']['mean'] == pytest.approx(cell['forward_style_recalibrated']['brier']['mean'] - cell['pooled_recalibrated']['brier']['mean'])
    assert row['share_of_draws_style_ranks_better'] in (0.0, 1.0) and set(full['checks']['R']['calibration_slope']) == {'pooled_recalibrated', 'forward_style_recalibrated'}
