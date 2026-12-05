import json

import numpy as np
import pytest
import torch

from app.research.noise_robust import (BASELINES, CONTROL, crossfit_baseline, element_loss, fit_noise_robust,
                                       run_baselines, small_loss_mask)
from app.research.training import fit_head, predict


def synthetic(n=24, seed=3):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 6, 8)).astype('float32')
    mask = np.ones((n, 6), bool)
    y = (rng.random((n, 12)) < 0.3).astype('float32')
    return x, mask, y


def test_plain_bce_matches_the_registered_trainer_exactly():
    x, mask, y = synthetic()
    registered, registered_history = fit_head(x, mask, y, np.ones_like(y), epochs=3)
    matched, history = fit_noise_robust('bce', x, mask, y, epochs=3)
    assert history == registered_history
    assert np.array_equal(predict(registered, x, mask), predict(matched, x, mask))


@pytest.mark.parametrize('method', sorted(BASELINES))
def test_every_baseline_trains_to_finite_probabilities(method):
    x, mask, y = synthetic()
    model, history = fit_noise_robust(method, x, mask, y, epochs=3)
    p = predict(model, x, mask)
    assert p.shape == (24, 12) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    assert len(history) == 3 and all(np.isfinite(h) for h in history)
    again, _ = fit_noise_robust(method, x, mask, y, epochs=3)
    assert np.array_equal(p, predict(again, x, mask))


def test_unknown_method_and_invalid_targets_are_rejected():
    x, mask, y = synthetic()
    with pytest.raises(ValueError, match='Unknown'):
        fit_noise_robust('made_up', x, mask, y)
    with pytest.raises(ValueError, match='probability targets'):
        fit_noise_robust('gce', x, mask, y + 1)


def test_loss_formulas_match_their_definitions():
    logits = torch.tensor([[2.0, -1.0]]); y = torch.tensor([[1.0, 1.0]])
    p = torch.sigmoid(logits); bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, reduction='none')
    gce = element_loss('gce', logits, y, dict(q=0.7))
    assert torch.allclose(gce, (1 - p ** 0.7) / 0.7)
    sce = element_loss('sce', logits, y, dict(alpha=0.1, beta=1.0, log_zero=-4.0))
    assert torch.allclose(sce, 0.1 * bce + 4 * (1 - p))
    smooth = element_loss('label_smoothing', logits, y, dict(epsilon=0.1))
    assert torch.allclose(smooth, torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.full_like(y, 0.95), reduction='none'))
    # Hard bootstrapping moves the target toward the model's own decision where it disagrees.
    boot = element_loss('bootstrap_hard', logits, y, dict(beta=0.8))
    assert torch.allclose(boot[0, 0], bce[0, 0]) and boot[0, 1] < bce[0, 1]
    # Asymmetric loss with no focusing and no margin is plain BCE.
    assert torch.allclose(element_loss('asl', logits, y, dict(gamma_pos=0.0, gamma_neg=0.0, margin=0.0)), bce, atol=1e-6)


def test_generalized_cross_entropy_bounds_the_penalty_for_confident_disagreement():
    logits = torch.tensor([[-12.0]]); y = torch.tensor([[1.0]])
    bce = element_loss('bce', logits, y, {})
    assert element_loss('gce', logits, y, dict(q=0.7)) <= 1 / 0.7 < bce


def test_early_learning_memory_tracks_predictions_and_requires_state():
    logits = torch.tensor([[3.0]]); y = torch.tensor([[0.0]])
    with pytest.raises(ValueError, match='memory'):
        element_loss('elr', logits, y, dict(beta=0.7, lam=3.0))
    memory = torch.zeros(1, 1, 2); index = torch.tensor([0])
    first = element_loss('elr', logits, y, dict(beta=0.7, lam=3.0), memory, index)
    assert torch.allclose(memory[0, 0], 0.3 * torch.stack([torch.sigmoid(logits[0, 0]), 1 - torch.sigmoid(logits[0, 0])]))
    # The regularizer rewards agreement with the remembered prediction, so it lowers the loss.
    assert first < element_loss('bce', logits, y, {})


def test_small_loss_selection_is_per_finding():
    losses = torch.tensor([[3.0, 0.1], [1.0, 0.2], [2.0, 0.3]])
    assert small_loss_mask(losses, 2).tolist() == [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0]]


def comparison_fixture(tmp_path, seeds=(1, 2)):
    rng = np.random.default_rng(9)
    folds = np.repeat(np.arange(3), 12)
    expert = np.tile(np.arange(12) < 3, 3)
    n = len(folds)
    features = rng.normal(size=(n, 6, 8)).astype('float32'); masks = np.ones((n, 6), bool)
    states = rng.integers(0, 4, size=(n, 12))
    gold = np.where(expert[:, None], rng.integers(0, 2, size=(n, 12)).astype(float), np.nan)
    ids = [f's{i}' for i in range(n)]
    records = [dict(id=ids[i], fold=int(folds[i]), is_gold=bool(expert[i]), leakage_group=f'g{folds[i]}') for i in range(n)]
    root = tmp_path / 'parent'; root.mkdir()
    (root / 'manifest.json').write_text(json.dumps(dict(folds=records, seeds=list(seeds), epochs=2,
                                                        feature_signature='sig', label_version='v')))
    np.savez_compressed(root / 'training-inputs.npz', features=features, masks=masks, states=states, gold=gold,
                        study_ids=np.asarray(ids))
    report = (states == 0).astype('float32')
    for seed in seeds:
        stored = np.full(gold.shape, np.nan)
        for fold in range(3):
            train = (folds != fold) & ~expert; held = (folds == fold) & expert
            model, _ = fit_head(features[train], masks[train], report[train], np.ones_like(report[train]), epochs=2, seed=seed)
            stored[held] = predict(model, features[held], masks[held])
        (root / f'results-seed{seed}.json').write_text(json.dumps(dict(
            study_ids=[i for i, e in zip(ids, expert) if e],
            predictions=dict(binary=stored[expert].tolist(), pooled=stored[expert].tolist()))))
    return root


def test_matched_run_reproduces_the_binary_arm_and_saves_every_head(tmp_path):
    root = comparison_fixture(tmp_path)
    result = run_baselines(root, tmp_path / 'out', methods=('gce', 'coteaching'), bootstrap_iterations=20, log=lambda _: None)
    assert result['control']['max_abs_prediction_difference'] == 0
    assert set(result['baselines']) == {CONTROL, 'gce', 'coteaching'}
    assert result['baselines']['gce']['reference'] == BASELINES['gce']['reference']
    assert len(list((tmp_path / 'out').glob('gce-seed*-fold*.pt'))) == 6
    # A second call resumes from the saved folds and returns identical metrics.
    again = run_baselines(root, tmp_path / 'out', methods=('gce', 'coteaching'), bootstrap_iterations=20, log=lambda _: None)
    assert again['baselines']['gce']['seed_ensemble'] == result['baselines']['gce']['seed_ensemble']


def test_baselines_never_read_expert_labels(tmp_path):
    from app.research.noise_robust import load_comparison
    data = load_comparison(comparison_fixture(tmp_path))
    before, _ = crossfit_baseline(data, 'elr', 1, 2, 'cpu')
    data['gold'] = np.where(np.isfinite(data['gold']), 1 - data['gold'], np.nan)
    after, _ = crossfit_baseline(data, 'elr', 1, 2, 'cpu')
    assert np.array_equal(before, after)


def test_misaligned_stored_predictions_are_refused(tmp_path):
    root = comparison_fixture(tmp_path)
    path = root / 'results-seed1.json'; saved = json.loads(path.read_text())
    saved['study_ids'] = saved['study_ids'][::-1]; path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match='not aligned'):
        run_baselines(root, tmp_path / 'out', methods=('gce',), log=lambda _: None)
