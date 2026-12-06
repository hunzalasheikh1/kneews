import json
import pickle

import numpy as np
import pytest
import torch

from app.research import external_validation as ev
from app.research.training import SlotHead


def test_volume_loader_accepts_arrays_and_refuses_code(tmp_path):
    good = tmp_path / 'good.pck'; good.write_bytes(pickle.dumps(np.arange(27, dtype=np.uint16).reshape(3, 3, 3), protocol=2))
    assert ev.load_volume(good).shape == (3, 3, 3)

    class Payload:
        def __reduce__(self):
            return (print, ('executed',))
    bad = tmp_path / 'bad.pck'; bad.write_bytes(pickle.dumps(Payload()))
    with pytest.raises(pickle.UnpicklingError, match='Refusing'):
        ev.load_volume(bad)
    flat = tmp_path / 'flat.pck'; flat.write_bytes(pickle.dumps(np.zeros((4, 4), np.uint16)))
    with pytest.raises(ValueError, match='three-dimensional'):
        ev.load_volume(flat)


def test_sagittal_orientation_and_assumed_spacing():
    volume = np.zeros((4, 10, 20), np.uint16)
    volume[1, 0, 0] = 7  # second slice, most superior row, most anterior column
    image = ev.sagittal_image(volume, field_of_view_mm=160)
    data = image.get_fdata()
    assert data.shape == (4, 20, 10)  # canonical axes: left-right, posterior-anterior, inferior-superior
    assert data[1, -1, -1] == 7       # anterior and superior are the high ends in RAS
    assert np.allclose(image.header.get_zooms(), (3.0, 8.0, 8.0))
    assert ev.sagittal_image(volume, reverse_slices=True).get_fdata()[2, -1, -1] == 7
    with pytest.raises(ValueError, match='geometry'):
        ev.sagittal_image(volume, field_of_view_mm=0)


def test_single_slot_inputs_mask_every_other_sequence():
    x, mask = ev.single_slot_inputs(np.ones((2, 8), np.float32))
    assert mask.sum(1).tolist() == [1, 1] and mask[:, ev.SAGITTAL_FLUID_SLOT].all()
    assert x[:, ev.SAGITTAL_FLUID_SLOT].all() and not x[:, [0, 2, 3, 4, 5]].any()


def test_auc_matches_scikit_learn_including_ties():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(4); y = rng.integers(0, 2, 60); p = np.round(rng.random(60), 1)
    assert ev.auc(y, p) == pytest.approx(roc_auc_score(y, p))
    assert ev.auc(np.ones(5), np.arange(5)) is None


def test_bootstrap_resamples_whole_exams_and_reports_paired_difference():
    rng = np.random.default_rng(2); y = rng.integers(0, 2, 200)
    strong = np.clip(y * 0.6 + rng.random(200) * 0.4, 0, 1); weak = rng.random(200)
    clusters = np.repeat(np.arange(100), 2)
    out = ev.cluster_bootstrap(y, dict(strong=strong, weak=weak), clusters, 'strong', iterations=200)
    assert out['strong']['auc_interval'][0] > out['weak']['auc_interval'][1]
    assert out['weak']['reference_minus_arm_interval'][0] > 0 and 'reference_minus_arm_interval' not in out['strong']
    # A lower Brier score is better, so strong minus weak is below zero.
    assert out['weak']['reference_minus_arm_brier_interval'][1] < 0 and out['strong']['brier_interval'][1] < out['weak']['brier_interval'][0]


def test_outcome_definitions_select_the_right_exams():
    diagnosis = np.array([0, 0, 1, 1, 2, 2]); p = {'pooled': np.array([.1, .2, .6, .4, .9, .8])}
    out = ev.evaluate_outcomes(diagnosis, p, np.arange(6), 'pooled', 0)
    assert out['any_injury_vs_healthy']['pooled']['n'] == 6 and out['any_injury_vs_healthy']['pooled']['auc'] == 1
    assert out['complete_rupture_vs_healthy']['pooled']['n'] == 4 and out['partial_injury_vs_healthy']['pooled']['positives'] == 2


def experiment_fixture(tmp_path):
    root = tmp_path / 'experiments' / 'exp'; root.mkdir(parents=True)
    rng = np.random.default_rng(7); n = 12
    records = [dict(id=f's{i}', fold=i % 2, is_gold=i < 8, leakage_group=f'g{i % 4}') for i in range(n)]
    gold = np.where(np.arange(n)[:, None] < 8, rng.integers(0, 2, (n, 12)).astype(float), np.nan)
    gold[:8, ev.ACL] = [0, 1, 0, 1, 1, 0, 1, 0]
    masks = np.ones((n, 6), bool); masks[7, ev.SAGITTAL_FLUID_SLOT] = False
    np.savez_compressed(root / 'training-inputs.npz', features=rng.normal(size=(n, 6, 8)).astype('float32'), masks=masks,
                        gold=gold, states=np.zeros((n, 12), int), study_ids=np.asarray([r['id'] for r in records]))
    (root / 'manifest.json').write_text(json.dumps(dict(folds=records, seeds=[1], arms=['binary', 'pooled', 'llm_probability'],
                                                        feature_signature='sig')))
    for arm in ('binary', 'pooled', 'llm_probability'):
        for fold in (0, 1):
            torch.manual_seed(fold + len(arm)); torch.save(SlotHead(8).state_dict(), root / f'{arm}-seed1-fold{fold}.pt')
    return tmp_path, root


def test_checkpoint_sets_exclude_the_invalid_arm_and_require_every_head(tmp_path):
    artifacts, root = experiment_fixture(tmp_path)
    sets, excluded, _ = ev.checkpoint_sets(artifacts, 'exp')
    assert set(sets) == {'binary', 'pooled'} and 'llm_probability' in excluded
    (root / 'pooled-seed1-fold1.pt').unlink()
    with pytest.raises(ValueError, match='Missing saved heads'):
        ev.checkpoint_sets(artifacts, 'exp')


def test_internal_reference_scores_each_study_with_its_held_out_head(tmp_path):
    artifacts, root = experiment_fixture(tmp_path)
    sets, _, _ = ev.checkpoint_sets(artifacts, 'exp')
    reference = ev.internal_single_sequence_reference(root, sets, iterations=0)
    assert reference['expert_studies_with_sequence'] == 7  # one expert study lacks the sequence
    assert set(reference['arms']['pooled']) == {'single_sequence', 'all_sequences'}
    with np.load(root / 'training-inputs.npz') as saved:
        features, masks = saved['features'], saved['masks']
    held_out = ev.predict(ev.load_head(root / 'pooled-seed1-fold0.pt', 8), features[[0]], masks[[0]])[0, ev.ACL]
    other = ev.predict(ev.load_head(root / 'pooled-seed1-fold1.pt', 8), features[[0]], masks[[0]])[0, ev.ACL]
    assert held_out != other
    y = np.array([0, 1, 0, 1, 1, 0, 1], float)
    p = np.array([ev.predict(ev.load_head(root / f'pooled-seed1-fold{i % 2}.pt', 8), features[[i]], masks[[i]])[0, ev.ACL] for i in range(7)])
    assert reference['arms']['pooled']['all_sequences']['auc'] == pytest.approx(ev.auc(y, p))


def test_ensemble_averages_folds_then_seeds(tmp_path):
    paths = {}
    for seed in (1, 2):
        for fold in (0, 1):
            torch.manual_seed(seed * 10 + fold); path = tmp_path / f'h-{seed}-{fold}.pt'
            torch.save(SlotHead(8).state_dict(), path); paths.setdefault(seed, {})[fold] = path
    x, mask = ev.single_slot_inputs(np.random.default_rng(1).normal(size=(3, 8)).astype('float32'))
    each = np.array([[ev.predict(ev.load_head(p, 8), x, mask) for p in folds.values()] for folds in paths.values()])
    assert np.allclose(ev.ensemble_probabilities(paths, x, mask), each.mean(1).mean(0))
