import json

import numpy as np
import pytest
import torch

from app.research import attribution as at
from app.research.external_validation import checkpoint_sets, load_head
from app.research.imaging import sample_indices
from app.research.training import SlotHead, predict
from test_external_validation import experiment_fixture


def heads(count=2, dimension=8):
    models = []
    for seed in range(count):
        torch.manual_seed(seed); model = SlotHead(dimension)
        with torch.no_grad():
            model.attention.weight.normal_(0, 2)  # the default initialisation gives nearly uniform attention
        models.append(model.eval())
    return models


def test_slot_names_follow_the_encoder_slot_order():
    assert at.SLOT_NAMES[at.SAGITTAL_FLUID_SLOT] == 'Sagittal fluid-sensitive'
    assert at.SLOT_NAMES[4] == 'Axial non-fluid-sensitive' and len(at.SLOT_NAMES) == 6


def test_sample_indices_cover_the_middle_of_the_volume():
    assert sample_indices(31, 16).tolist() == np.rint(np.linspace(3, 27, 16)).astype(int).tolist()
    assert sample_indices(1, 16).tolist() == [0] * 16


def test_attention_sums_to_one_over_available_slots():
    rng = np.random.default_rng(0); x = rng.normal(size=(3, 6, 8)).astype('float32')
    mask = np.ones((3, 6), bool); mask[1, [0, 2]] = False
    weights = at.attention_weights(heads(), x, mask)
    assert np.allclose(weights.sum(1), 1) and np.allclose(weights[1, [0, 2]], 0) and (weights[0] > 0).all()


def test_sequence_occlusion_matches_a_direct_prediction_with_the_slot_hidden():
    rng = np.random.default_rng(1); features = rng.normal(size=(6, 8)).astype('float32')
    mask = np.array([True, True, False, True, False, False]); models = heads(); run = at.ensemble_predictor(models)
    baseline, occluded = at.sequence_occlusion(run, features, mask)
    assert [o['slot'] for o in occluded] == [0, 1, 3]
    hidden = mask.copy(); hidden[1] = False
    direct = np.mean([predict(m, features[None], hidden[None])[0] for m in models], axis=0)
    assert np.allclose(occluded[1]['change'], baseline - direct, atol=1e-6)
    only = np.array([False, True, False, False, False, False])
    assert at.sequence_occlusion(run, features, only)[1] == []  # nothing can be hidden from a single sequence
    with pytest.raises(ValueError, match='at least one'):
        at.sequence_occlusion(run, features, np.zeros(6, bool))


def test_slice_scores_use_one_slice_and_no_other_sequence():
    rng = np.random.default_rng(2); embeddings = rng.normal(size=(5, 8)).astype('float32'); models = heads(); run = at.ensemble_predictor(models)
    scores = at.slice_scores(run, embeddings, 1)
    x = np.zeros((1, 6, 8), 'float32'); x[0, 1] = embeddings[3]; mask = np.zeros((1, 6), bool); mask[0, 1] = True
    assert scores.shape == (5, 12) and np.allclose(scores[3], run(x, mask)[0], atol=1e-6)


def test_explain_study_payload():
    rng = np.random.default_rng(3); features = rng.normal(size=(6, 8)).astype('float32')
    mask = np.array([False, True, False, True, False, False]); embeddings = rng.normal(size=(4, 8)).astype('float32')
    slices = {1: dict(embeddings=embeddings, series_id='series-a', axis=0, indices=[3, 9, 15, 21])}
    payload = at.explain_study(heads(), features, mask, slices)
    assert [s['slot'] for s in payload['sequences']] == [1, 3] and payload['sequences'][0]['series_id'] == 'series-a'
    assert sum(s['attention'] for s in payload['sequences']) == pytest.approx(1)
    assert set(payload['sequences'][0]['change_when_hidden']) == set(at.FINDINGS) and not payload['single_sequence']
    profile = payload['slices'][0]
    assert profile['positions'] == [3, 9, 15, 21] and len(profile['scores']['ACL']) == 4
    assert profile['top_position']['ACL'] == profile['positions'][int(np.argmax(profile['scores']['ACL']))]
    json.dumps(payload)  # must be storable as a job result
    alone = at.explain_study(heads(), features, np.array([False, True, False, False, False, False]))
    assert alone['single_sequence'] and alone['sequences'][0]['change_when_hidden'] is None and alone['slices'] == []


def ablation_inputs(tmp_path):
    artifacts, root = experiment_fixture(tmp_path)
    manifest = json.loads((root / 'manifest.json').read_text())
    with np.load(root / 'training-inputs.npz') as saved:
        data = dict(features=saved['features'], masks=saved['masks'], gold=saved['gold'])
    data['folds'] = np.asarray([r['fold'] for r in manifest['folds']]); data['expert'] = np.isfinite(data['gold']).all(1)
    data['groups'] = [r['leakage_group'] for r, e in zip(manifest['folds'], data['expert']) if e]
    return data, checkpoint_sets(artifacts, 'exp')[0], root


def test_out_of_fold_uses_the_head_that_did_not_train_on_the_study(tmp_path):
    data, sets, root = ablation_inputs(tmp_path)
    scored = at.out_of_fold(sets['pooled'], data['features'], data['masks'], data['folds'], data['expert'])
    for study in (0, 1):  # fold 0 and fold 1
        held_out = predict(load_head(root / f'pooled-seed1-fold{study % 2}.pt', 8), data['features'][[study]], data['masks'][[study]])[0]
        assert np.allclose(scored[study], held_out, atol=1e-6)


def test_sequence_ablation_reports_every_slot_and_respects_availability(tmp_path):
    data, sets, _ = ablation_inputs(tmp_path)
    result = at.sequence_ablation(data, sets, iterations=20)
    pooled = result['arms']['pooled']
    assert set(result['arms']) == {'pooled', 'binary'} and len(pooled['slots']) == 6 and result['expert_studies'] == 8
    sagittal = pooled['slots'][at.SAGITTAL_FLUID_SLOT]
    assert sagittal['expert_studies_with_slot'] == 7 and sagittal['hidden']['studies_changed'] == 7  # one expert study lacks it
    assert pooled['slots'][0]['expert_studies_with_slot'] == 8
    assert set(sagittal['full_minus_hidden']) == {'brier', 'macro_auc'} and len(sagittal['full_minus_hidden']['macro_auc']) == 2
    assert set(sagittal['only']['per_finding_auc']) == set(at.FINDINGS)
    # Hiding a slot that no study has changes nothing.
    data['masks'][:, 5] = False
    absent = at.sequence_ablation(data, sets, arms=('pooled',), iterations=0)['arms']['pooled']['slots'][5]
    assert absent['expert_studies_with_slot'] == 0 and 'hidden' not in absent


def test_localisation_hit_rates_chance_and_distance():
    indices = np.tile(np.array([2, 6, 10, 14, 18, 22]), (4, 1))
    scores = np.zeros((4, 6)); scores[0, 2] = 1; scores[1, 2] = 1; scores[2, 0] = 1; scores[3, 5] = 1
    start = [10, 11, 10, 7]; depth = [2, 2, 2, 2]  # ranges 10-11, 11-12, 10-11, 7-8
    out = at.localisation(scores, indices, start, depth, [0, 1, 2, 2], ['a', 'b', 'c', 'd'], iterations=50)
    # Volume 0: top centre 10 is inside. Volume 1: centre 10 is outside but input slice 11 is inside.
    assert out['all']['centre_slice']['hit_rate'] == pytest.approx(0.25)
    assert out['all']['any_input_slice']['hit_rate'] == pytest.approx(0.5)
    assert out['all']['centre_slice']['chance_rate'] == pytest.approx((1 / 6 + 0 + 1 / 6 + 0) / 4)
    assert out['volumes_without_sampled_position_in_range'] == 2
    assert out['by_diagnosis']['healthy']['volumes'] == 1 and out['by_diagnosis']['complete_rupture']['centre_slice']['hit_rate'] == 0
    assert out['all']['distance_slices']['top_position'] == pytest.approx((0.5 + 1.5 + 8.5 + 14.5) / 4)
    assert out['all']['distance_slices']['top_position'] > 0 and len(out['mean_score_by_position']['healthy']) == 6
    assert len(out['all']['centre_slice']['hit_minus_chance_interval']) == 2


def test_slice_evidence_scores_each_volume_with_the_pooled_ensemble(tmp_path):
    data, sets, _ = ablation_inputs(tmp_path)
    rng = np.random.default_rng(4); embeddings = rng.normal(size=(5, 16, 8)).astype('float32')
    indices = np.tile(sample_indices(31, 16), (5, 1))
    rows = [dict(roiZ='12', roiDepth='3', aclDiagnosis=str(i % 3), examId=str(i)) for i in range(5)]
    evidence, scores = at.slice_evidence(rows, embeddings, indices, sets['pooled'], iterations=10)
    assert scores.shape == (5, 16) and ((scores > 0) & (scores < 1)).all()
    assert evidence['all']['volumes'] == 5 and 0 <= evidence['all']['centre_slice']['hit_rate'] <= 1
