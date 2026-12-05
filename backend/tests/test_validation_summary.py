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
    assert gce['pooled_minus_baseline'] == dict(brier=[-.02, -.01], macro_auc=[-.01, .02]) and 'per_finding_auc' not in gce['seed_ensemble'] and gce['per_finding_auc'] == {'ACL': .7}
    assert out['baselines']['rows'][0]['name'].startswith('Binary targets')
    assert out['depth']['pooling'][0]['registered'] and 'diagnostics' not in out['depth']['image_informed']
    assert out['external'] == dict(available=False)


def test_new_sections_are_unavailable_until_run_and_trimmed_when_present(tmp_path):
    out = summarize(tmp_path, 'exp')
    assert [out[k] for k in ('transfer', 'attribution', 'encoders')] == [dict(available=False)] * 3
    external = tmp_path / 'external' / 'kneemri'; external.mkdir(parents=True)
    (external / 'transfer.json').write_text(json.dumps(dict(
        target=.9, outcome='o', volumes=9, exams=8, operating_points=dict(pooled=dict(at_half=dict(sensitivity=.01))),
        adaptation=dict(rows=[dict(labelled_exams=10)], note='n'), bootstrap=dict(iterations=5), module_sha256='x')))
    (external / 'encoders.json').write_text(json.dumps(dict(
        encoders=dict(a=dict(name='A')), unavailable={}, reference='a', outcomes=dict(any_injury_vs_healthy=dict(a=dict(auc=.7))), probe={},
        preprocessing={}, bootstrap={}, limits=['l'], control_max_difference_from_deployed_embeddings=0.0, module_sha256='x', dataset='KneeMRI')))
    finding = dict(per_finding_auc={'ACL': .7}, evaluable_findings=12, macro_auc=.7, available_macro_auc=.7)
    (tmp_path / 'attribution' / 'exp').mkdir(parents=True)
    (tmp_path / 'attribution' / 'exp' / 'results.json').write_text(json.dumps(dict(
        bootstrap=dict(iterations=5), slice_evidence=dict(all=dict(volumes=9)),
        sequence_ablation=dict(expert_studies=58, note='n', arms=dict(pooled=dict(full=finding, slots=[
            dict(slot=0, name='Sagittal non-fluid-sensitive', expert_studies_with_slot=0, mean_attention_when_present=None),
            dict(slot=1, name='Sagittal fluid-sensitive', expert_studies_with_slot=56, mean_attention_when_present=.3, only=finding,
                 full_input_same_studies=finding, hidden=dict(**finding, studies_changed=56),
                 full_minus_hidden=dict(macro_auc=[.01, .05], brier=[-.01, 0])),
        ]))))))
    out = summarize(tmp_path, 'exp')
    assert out['transfer']['available'] and 'module_sha256' not in out['transfer'] and out['transfer']['adaptation']['rows'][0]['labelled_exams'] == 10
    assert out['encoders']['reference'] == 'a' and 'module_sha256' not in out['encoders']
    slots = out['attribution']['arms']['pooled']['slots']
    assert 'only_macro_auc' not in slots[0] and slots[1]['full_minus_hidden']['macro_auc'] == [.01, .05] and slots[1]['studies_changed'] == 56
    assert out['attribution']['slice_evidence']['all']['volumes'] == 9
