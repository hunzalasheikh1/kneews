"""Published noisy-label and missing-label losses as matched comparison arms.

Every baseline here trains the same slot-attention head on the same frozen
features, outer folds, seeds, epochs, batch size and optimizer as the registered
comparison. Only the loss changes. All baselines see the plain binary report
target (finding stated present = 1, everything else = 0) and no expert labels,
which is how these methods are defined: they handle label noise without a
trusted subset. Hyperparameters are the defaults published by each method's
authors and are fixed before any expert outcome is read; nothing is tuned on the
58 expert studies.

The original methods are single-label multi-class. Each is applied here to every
finding as an independent two-class problem; `agree` below is the probability the
model gives to the observed report label, the binary counterpart of p_y.
"""
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .metrics import evaluate, paired_group_bootstrap
from .training import SlotHead, predict

BASELINES = {
    'label_smoothing': dict(name='Label smoothing', reference='Szegedy et al., CVPR 2016; Lukasik et al., ICML 2020',
                            params=dict(epsilon=0.1)),
    'bootstrap_hard': dict(name='Hard bootstrapping', reference='Reed et al., ICLR Workshop 2015',
                           params=dict(beta=0.8)),
    'gce': dict(name='Generalized cross-entropy', reference='Zhang and Sabuncu, NeurIPS 2018',
                params=dict(q=0.7)),
    'sce': dict(name='Symmetric cross-entropy', reference='Wang et al., ICCV 2019',
                params=dict(alpha=0.1, beta=1.0, log_zero=-4.0)),
    'coteaching': dict(name='Co-teaching', reference='Han et al., NeurIPS 2018',
                       params=dict(forget_rate=0.2, warmup_epochs=10)),
    'elr': dict(name='Early-learning regularization', reference='Liu et al., NeurIPS 2020',
                params=dict(beta=0.7, lam=3.0)),
    'asl': dict(name='Asymmetric loss', reference='Ridnik et al., ICCV 2021',
                params=dict(gamma_pos=0.0, gamma_neg=4.0, margin=0.05)),
}
CONTROL = 'bce_control'  # plain BCE through this trainer; must reproduce the registered binary arm


def element_loss(method, logits, y, params, memory=None, index=None):
    """Per-study, per-finding loss (N x 12) for one batch."""
    bce = nn.functional.binary_cross_entropy_with_logits
    if method == 'bce':
        return bce(logits, y, reduction='none')
    p = torch.sigmoid(logits)
    agree = (y * p + (1 - y) * (1 - p)).clamp(1e-7, 1)
    if method == 'label_smoothing':
        return bce(logits, y * (1 - params['epsilon']) + params['epsilon'] / 2, reduction='none')
    if method == 'bootstrap_hard':
        own = (p.detach() > 0.5).float()
        return bce(logits, params['beta'] * y + (1 - params['beta']) * own, reduction='none')
    if method == 'gce':
        return (1 - agree ** params['q']) / params['q']
    if method == 'sce':
        # Reverse cross-entropy with log(0) clipped to log_zero reduces to -log_zero * (1 - agree).
        return params['alpha'] * bce(logits, y, reduction='none') - params['beta'] * params['log_zero'] * (1 - agree)
    if method == 'asl':
        shifted = (p - params['margin']).clamp(min=0)
        positive = y * (1 - p) ** params['gamma_pos'] * torch.log(p.clamp(min=1e-7))
        negative = (1 - y) * shifted ** params['gamma_neg'] * torch.log((1 - shifted).clamp(min=1e-7))
        return -(positive + negative)
    if method == 'elr':
        if memory is None or index is None:
            raise ValueError('Early-learning regularization needs the per-study prediction memory')
        both = torch.stack([p, 1 - p], dim=-1)
        bounded = both.detach().clamp(1e-4, 1 - 1e-4)
        memory[index] = params['beta'] * memory[index] + (1 - params['beta']) * bounded
        overlap = (memory[index] * both).sum(-1).clamp(max=1 - 1e-4)
        return bce(logits, y, reduction='none') + params['lam'] * torch.log(1 - overlap)
    raise ValueError('Unknown noise-robust method')


def small_loss_mask(losses, keep):
    """1 for the `keep` smallest-loss studies of each finding, else 0."""
    chosen = torch.topk(losses, keep, dim=0, largest=False).indices
    return torch.zeros_like(losses).scatter_(0, chosen, 1.0)


def fit_noise_robust(method, x, mask, y, weights=None, epochs=30, seed=2026, batch_size=32, lr=1e-3,
                     device='cpu', params=None):
    """Train one head with a noise-robust loss. `method='bce'` matches `training.fit_head` exactly."""
    if method != 'bce' and method not in BASELINES:
        raise ValueError('Unknown noise-robust method')
    params = dict(BASELINES[method]['params'] if method in BASELINES else {}, **(params or {}))
    weights = np.ones_like(y, dtype=np.float32) if weights is None else weights
    if x.ndim != 3 or x.shape[1] != 6 or mask.shape != x.shape[:2] or y.shape != (len(x), 12) or weights.shape != y.shape:
        raise ValueError('Invalid feature/target shapes')
    if not mask.any(1).all() or not all(np.isfinite(a).all() for a in (x, y, weights)):
        raise ValueError('Missing image slots or non-finite training values')
    if (weights < 0).any() or weights.sum() <= 0 or ((y < 0) | (y > 1)).any() or epochs < 1:
        raise ValueError('Training requires supported probability targets and positive weight')
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    models = [SlotHead(x.shape[-1]).to(device)]
    if method == 'coteaching':
        models.append(SlotHead(x.shape[-1]).to(device))
    optimizers = [torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-3) for m in models]
    tensors = [torch.as_tensor(a) for a in (x, mask, y, weights)] + [torch.arange(len(x))]
    generator = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(*tensors), batch_size=batch_size,
                                         shuffle=True, generator=generator)
    memory = torch.zeros(len(x), 12, 2, device=device) if method == 'elr' else None
    history = []
    for epoch in range(epochs):
        for m in models:
            m.train()
        losses = []
        keep_share = 1 - params['forget_rate'] * min(epoch / params['warmup_epochs'], 1) if method == 'coteaching' else 1
        for features, available, target, weight, index in loader:
            features, available, target, weight, index = [a.to(device) for a in (features, available, target, weight, index)]
            if weight.sum() == 0:
                continue
            if method == 'coteaching':
                each = [element_loss('bce', m(features, available), target, params) for m in models]
                keep = max(1, math.ceil(keep_share * len(features)))
                picked = [small_loss_mask(e.detach(), keep) * weight for e in each]
                # Each head is updated on the studies its peer finds easiest.
                totals = [(each[i] * picked[1 - i]).sum() / picked[1 - i].sum().clamp(min=1) for i in (0, 1)]
                for optimizer, total in zip(optimizers, totals):
                    optimizer.zero_grad(); total.backward(); optimizer.step()
                loss = totals[0]
            else:
                loss = (element_loss(method, models[0](features, available), target, params, memory, index) * weight).sum() / weight.sum()
                optimizers[0].zero_grad(); loss.backward(); optimizers[0].step()
            losses.append(float(loss.detach().cpu()))
        history.append(float(np.mean(losses)) if losses else None)
    return models[0], history


def summary(metrics):
    return dict(macro_auc=metrics['macro_auc'], worst_finding_auc=metrics['worst_finding_auc'], brier=metrics['brier'],
                ece=float(np.mean([f['ece'] for f in metrics['per_finding']])),
                per_finding_auc={f['finding']: f['auc'] for f in metrics['per_finding']})


def load_comparison(root):
    """Frozen inputs, folds and stored expert-study predictions of a completed comparison."""
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text())
    with np.load(root / 'training-inputs.npz', allow_pickle=False) as saved:
        arrays = {name: saved[name] for name in ('features', 'masks', 'states', 'gold')}
        ids = saved['study_ids'].tolist()
    if ids != [r['id'] for r in manifest['folds']]:
        raise ValueError('Saved inputs do not match the comparison manifest')
    folds = np.asarray([r['fold'] for r in manifest['folds']])
    expert = np.isfinite(arrays['gold']).all(1)
    if expert.tolist() != [bool(r['is_gold']) for r in manifest['folds']]:
        raise ValueError('Expert cohort differs from the comparison manifest')
    stored = {}
    for seed in manifest['seeds']:
        result = json.loads((root / f'results-seed{seed}.json').read_text())
        if result['study_ids'] != [i for i, e in zip(ids, expert) if e]:
            raise ValueError('Stored predictions are not aligned with the expert cohort')
        stored[seed] = {arm: np.asarray(values) for arm, values in result['predictions'].items()}
    return dict(**arrays, ids=ids, folds=folds, expert=expert, stored=stored, manifest=manifest,
                groups=[r['leakage_group'] for r, e in zip(manifest['folds'], expert) if e])


def crossfit_baseline(data, method, seed, epochs, device, output=None, name=None):
    """Out-of-fold expert-study predictions for one baseline and seed, saving each fold head."""
    name = name or method
    predictions = np.full(data['gold'].shape, np.nan)
    report_target = (data['states'] == 0).astype(np.float32)
    histories = {}
    for fold in sorted(set(data['folds'].tolist())):
        held = (data['folds'] == fold) & data['expert']
        train = (data['folds'] != fold) & ~data['expert']
        record = output / f'{name}-seed{seed}-fold{fold}.json' if output else None
        if record is not None and record.exists() and record.with_suffix('.pt').exists():
            saved = json.loads(record.read_text())
            predictions[held] = np.asarray(saved['predictions']); histories[fold] = saved['history']
            continue
        model, history = fit_noise_robust(method, data['features'][train], data['masks'][train], report_target[train],
                                          epochs=epochs, seed=seed, device=device)
        predictions[held] = predict(model, data['features'][held], data['masks'][held], device)
        histories[fold] = history
        if record is not None:
            torch.save(model.state_dict(), record.with_suffix('.pt'))
            record.write_text(json.dumps(dict(history=history, predictions=predictions[held].tolist(),
                                              study_ids=[i for i, h in zip(data['ids'], held) if h])))
    return predictions[data['expert']], histories


def compare(gold, groups, candidate, reference, iterations):
    """Paired connected-group bootstrap of reference minus candidate (negative Brier favours the reference)."""
    return {metric: paired_group_bootstrap(gold, candidate, reference, groups, iterations=iterations, metric=metric)
            for metric in ('brier', 'macro_auc')}


def run_baselines(source_root, output_root, methods=tuple(BASELINES), device='cpu', seeds=None, epochs=None,
                  bootstrap_iterations=1000, log=print):
    source_root, output_root = Path(source_root), Path(output_root)
    unknown = [m for m in methods if m not in BASELINES]
    if unknown or len(set(methods)) != len(methods):
        raise ValueError(f'Unsupported or repeated baselines: {unknown}')
    data = load_comparison(source_root)
    manifest = data['manifest']
    seeds = list(seeds or manifest['seeds']); epochs = epochs or manifest['epochs']
    if any(seed not in data['stored'] for seed in seeds):
        raise ValueError('Baselines must reuse seeds of the completed comparison')
    output_root.mkdir(parents=True, exist_ok=True)
    gold = data['gold'][data['expert']]
    started = time.time()
    arms = {}
    for name in (CONTROL, *methods):
        method = 'bce' if name == CONTROL else name
        per_seed = []
        for seed in seeds:
            predictions, _ = crossfit_baseline(data, method, seed, epochs, device, output_root, name)
            per_seed.append(predictions)
            log(json.dumps(dict(arm=name, seed=seed, macro_auc=evaluate(gold, predictions, False)['macro_auc'],
                                elapsed=round(time.time() - started))))
        arms[name] = per_seed
    reference = {arm: [data['stored'][seed][arm] for seed in seeds] for arm in ('binary', 'pooled')}
    result = dict(
        source_experiment=source_root.name, parent_manifest_sha256=hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
        feature_signature=manifest['feature_signature'], label_version=manifest['label_version'],
        seeds=seeds, epochs=epochs, device=str(device), expert_studies=int(data['expert'].sum()),
        independent_groups=len(set(data['groups'])), bootstrap_iterations=bootstrap_iterations,
        module_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        protocol='Same frozen features, outer folds, seeds, epochs, head, optimizer and batch size as the completed comparison; '
                 'only the loss differs. Baselines train on binary report targets without expert labels. '
                 'Hyperparameters are published defaults, not tuned on expert studies. Post-outcome exploratory extension.',
        control=dict(description='Plain BCE through this trainer versus the stored binary arm',
                     max_abs_prediction_difference=float(max(np.abs(a - b).max() for a, b in zip(arms[CONTROL], reference['binary'])))),
        reference={arm: dict(per_seed=[summary(evaluate(gold, p, False)) for p in values],
                             seed_ensemble=summary(evaluate(gold, np.mean(values, 0), False)))
                   for arm, values in reference.items()},
        baselines={})
    for name in (CONTROL, *methods):
        values = arms[name]; ensemble = np.mean(values, 0)
        entry = dict(per_seed=[summary(evaluate(gold, p, False)) for p in values],
                     seed_ensemble=summary(evaluate(gold, ensemble, False)),
                     pooled_minus_baseline_ensemble=compare(gold, data['groups'], ensemble, np.mean(reference['pooled'], 0), bootstrap_iterations),
                     pooled_minus_baseline_per_seed=[compare(gold, data['groups'], p, r, bootstrap_iterations)
                                                     for p, r in zip(values, reference['pooled'])])
        if name in BASELINES:
            entry.update(name=BASELINES[name]['name'], reference=BASELINES[name]['reference'], params=BASELINES[name]['params'])
        result['baselines'][name] = entry
    result['elapsed_seconds'] = time.time() - started
    (output_root / 'results.json').write_text(json.dumps(result, indent=1))
    return result
