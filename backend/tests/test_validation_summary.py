import json

from app.research.validation_summary import summarize

M = dict(macro_auc=.7, worst_finding_auc=.6, brier=.2, ece=.1, per_finding_auc={'ACL': .7})
D = dict(brier=dict(delta_interval=[-.02, -.01], metric='brier'), macro_auc=dict(delta_interval=[-.01, .02], metric='macro_auc'))


def test_missing_sections_are_reported_unavailable_not_invented(tmp_path):
    out = summarize(tmp_path, 'exp')
    assert [out[k]['available'] for k in ('baselines', 'depth', 'external')] == [False, False, False]


def test_sections_are_trimmed_from_saved_results(tmp_path):
    (tmp_path / 'sota_baselines' / 'exp').mkdir(parents=True)
    (tmp_path / 'sota_baselines' / 'exp' / 'results.json').write_text(json.dumps(dict(
        seeds=[1], epochs=2, expert_studies=58, independent_groups=37, protocol='p', control=dict(max_abs_prediction_difference=0.0),
        reference=dict(binary=dict(seed_ensemble=M), pooled=dict(seed_ensemble=M)),
        baselines=dict(bce_control=dict(per_seed=[M], seed_ensemble=M, pooled_minus_baseline_ensemble=D),
                       gce=dict(name='Generalized cross-entropy', reference='Zhang and Sabuncu, NeurIPS 2018', params=dict(q=.7),
                                per_seed=[M], seed_ensemble=M, pooled_minus_baseline_ensemble=D)))))
    (tmp_path / 'depth' / 'exp').mkdir(parents=True)
    (tmp_path / 'depth' / 'exp' / 'results.json').write_text(json.dumps(dict(
        seeds=[1], reference=dict(binary=dict(seed_ensemble=M), pooled=dict(seed_ensemble=M)),
        pooling_ablation=dict(note='n', rows=[dict(pooling=8.0, registered=True, seed_ensemble=M, per_seed=[M])]),
        label_efficiency=dict(note='n', rows=[dict(expert_studies_for_reliability=5)]),
        image_informed=dict(seed_ensemble=M, per_seed=[M], image_informed_minus_pooled=D, image_informed_minus_binary=D,
                            bins=3, concentration=8.0, note='n', diagnostics=[dict(secret='large')]))))
    out = summarize(tmp_path, 'exp')
    gce = [r for r in out['baselines']['rows'] if r['key'] == 'gce'][0]
    assert gce['pooled_minus_baseline'] == dict(brier=[-.02, -.01], macro_auc=[-.01, .02]) and 'per_finding_auc' not in gce['seed_ensemble']
    assert out['baselines']['rows'][0]['name'].startswith('Binary targets')
    assert out['depth']['pooling'][0]['registered'] and 'diagnostics' not in out['depth']['image_informed']
    assert out['external'] == dict(available=False)
