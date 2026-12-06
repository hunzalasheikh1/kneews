"""Depth studies of the pooled reliability method, on the frozen inputs of a completed comparison.

1. Expert-label efficiency: how the method behaves when the reliability estimator sees fewer
   expert studies than the outer training folds provide.
2. Pooling ablation: from no sharing between findings, through the registered partial pooling,
   to one shared value per report state.
3. Image-informed reliability: an instance-dependent extension. The registered estimator gives
   every study with the same report state the same target. Here the target also depends on
   gold-free image evidence, a nested out-of-fold teacher trained on report labels only, so two
   studies whose reports both leave a finding unmentioned can receive different targets.

Every study reuses the comparison's outer folds, head and optimizer. Reliability is always
fitted on outer-training expert studies only; held-out expert labels are never read. The values
of each varied quantity are fixed below before any run and all of them are reported.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from .metrics import evaluate
from .noise_robust import compare, load_comparison, summary
from .reliability import PooledReliability
from .training import fit_head, predict

EFFICIENCY_SIZES = (5, 10, 20, 30, 40)
EFFICIENCY_REPEATS = 3
POOLING_LEVELS = ('none', 0.5, 2.0, 8.0, 32.0, 128.0, 'complete')
IMAGE_BINS = 3
IMAGE_CONCENTRATION = 8.0


def reliability_means(states, gold, pooling=8.0):
    """12 x 4 probability that a finding is truly present given its report state."""
    states = np.asarray(states); gold = np.asarray(gold, float)
    if pooling not in ('none', 'complete'):
        return PooledReliability(concentration=float(pooling)).fit(states, gold, list(range(len(states)))).mean_
    if states.shape != gold.shape or states.ndim != 2 or states.shape[1] != 12 or not np.isfinite(gold).all():
        raise ValueError('Expected matching N x 12 states and complete expert labels')
    means = np.zeros((12, 4))
    for state in range(4):
        cells = states == state
        shared = (gold[cells].sum() + .5) / (cells.sum() + 1)
        for finding in range(12):
            column = cells[:, finding]
            # No pooling: each finding stands alone with a Jeffreys prior. Complete pooling: one value per state.
            means[finding, state] = shared if pooling == 'complete' else (gold[column, finding].sum() + .5) / (column.sum() + 1)
    return means


def crossfit_targets(data, seed, epochs, device, make_targets):
    """Out-of-fold expert predictions where `make_targets(fold, train, estimate)` supplies training targets."""
    predictions = np.full(data['gold'].shape, np.nan)
    for fold in sorted(set(data['folds'].tolist())):
        held = (data['folds'] == fold) & data['expert']
        train = (data['folds'] != fold) & ~data['expert']
        estimate = (data['folds'] != fold) & data['expert']
        target = make_targets(fold, train, estimate).astype(np.float32)
        model, _ = fit_head(data['features'][train], data['masks'][train], target, np.ones_like(target),
                            epochs=epochs, seed=seed, device=device)
        predictions[held] = predict(model, data['features'][held], data['masks'][held], device)
    return predictions[data['expert']]


def lookup(means, states):
    return means[np.arange(12)[None, :], np.asarray(states).astype(int)]


def label_efficiency(data, seed, epochs, device, sizes=EFFICIENCY_SIZES, repeats=EFFICIENCY_REPEATS, log=print):
    gold = data['gold'][data['expert']]; rows = []
    for size in (*sizes, 'all'):
        runs = []
        for repeat in range(1 if size == 'all' else repeats):
            used = []
            def targets(fold, train, estimate):
                index = np.flatnonzero(estimate)
                if size != 'all':
                    if size > len(index):
                        raise ValueError('Requested more expert studies than the outer training folds contain')
                    index = np.random.default_rng([seed, fold, size, repeat]).choice(index, size, replace=False)
                used.append(len(index))
                return lookup(reliability_means(data['states'][index], data['gold'][index]), data['states'][train])
            runs.append(summary(evaluate(gold, crossfit_targets(data, seed, epochs, device, targets), False)))
            log(json.dumps(dict(study='label_efficiency', expert_studies=size, repeat=repeat, macro_auc=runs[-1]['macro_auc'], brier=runs[-1]['brier'])))
        rows.append(dict(expert_studies_for_reliability=size if size != 'all' else int(np.mean(used)), all_available=size == 'all', repeats=len(runs),
                         **{k: dict(mean=float(np.mean([r[k] for r in runs])), sd=float(np.std([r[k] for r in runs])))
                            for k in ('macro_auc', 'worst_finding_auc', 'brier', 'ece')}))
    return dict(training_seed=seed, rows=rows,
                note='Random subsets of the outer-training expert studies; evaluation always uses all 58 expert studies out of fold')


def pooling_ablation(data, seeds, epochs, device, levels=POOLING_LEVELS, log=print):
    gold = data['gold'][data['expert']]; rows = []
    for level in levels:
        predictions = []
        for seed in seeds:
            targets = lambda fold, train, estimate: lookup(reliability_means(data['states'][estimate], data['gold'][estimate], level), data['states'][train])
            predictions.append(crossfit_targets(data, seed, epochs, device, targets))
            log(json.dumps(dict(study='pooling_ablation', pooling=level, seed=seed, macro_auc=evaluate(gold, predictions[-1], False)['macro_auc'])))
        rows.append(dict(pooling=level, registered=level == 8.0,
                         per_seed=[summary(evaluate(gold, p, False)) for p in predictions],
                         seed_ensemble=summary(evaluate(gold, np.mean(predictions, 0), False))))
    return dict(seeds=list(seeds), rows=rows,
                note="'none' estimates each finding alone (Jeffreys prior); numbers are the prior strength toward the state-wise mean; "
                     "'complete' uses one value per report state for all findings")


def teacher_evidence(data, train, estimate, fold, seed, epochs, device):
    """Gold-free image evidence: P(report says present) from heads that never saw the scored study's fold."""
    report = (data['states'] == 0).astype(np.float32); evidence = np.full(report.shape, np.nan)
    inner = sorted(set(data['folds'][train].tolist()))
    if fold in inner or len(inner) < 2:
        raise ValueError('Teacher folds must exclude the outer held-out fold and leave two or more inner folds')
    for held_fold in inner:
        fit = train & (data['folds'] != held_fold)
        score = (train | estimate) & (data['folds'] == held_fold)
        model, _ = fit_head(data['features'][fit], data['masks'][fit], report[fit], np.ones_like(report[fit]),
                            epochs=epochs, seed=seed, device=device)
        evidence[score] = predict(model, data['features'][score], data['masks'][score], device)
    return evidence


def image_informed_targets(states, gold, evidence, train, estimate, bins=IMAGE_BINS, concentration=IMAGE_CONCENTRATION):
    """Targets logit(m[finding, state]) + shrunken image-evidence adjustment for that state.

    Evidence is cut into per-finding quantile bins using training studies only (no expert labels).
    The adjustment for (state, bin) is estimated on outer-training expert studies pooled across
    findings and shrunk toward no adjustment with the registered concentration.
    """
    logit = lambda p: np.log(p / (1 - p))
    base = reliability_means(states[estimate], gold[estimate])
    edges = np.quantile(evidence[train], np.linspace(0, 1, bins + 1)[1:-1], axis=0)       # (bins-1) x 12
    level = (evidence[None] > edges[:, None, :]).sum(0)                                      # N x 12, values 0..bins-1
    adjustment = np.zeros((4, bins)); counts = np.zeros((4, bins), int)
    for state in range(4):
        cells = estimate[:, None] & (states == state)
        overall = (gold[cells].sum() + .5) / (cells.sum() + 1)
        for b in range(bins):
            chosen = cells & (level == b); counts[state, b] = chosen.sum()
            shrunk = (gold[chosen].sum() + concentration * overall) / (chosen.sum() + concentration)
            adjustment[state, b] = logit(shrunk) - logit(overall)
    score = logit(lookup(base, states[train])) + adjustment[states[train], level[train]]
    return 1 / (1 + np.exp(-score)), dict(adjustment=adjustment.tolist(), expert_cells=counts.tolist(), bin_edges=edges.tolist())


def image_informed(data, seeds, epochs, device, log=print):
    gold = data['gold'][data['expert']]; predictions = []; diagnostics = []
    for seed in seeds:
        def targets(fold, train, estimate):
            evidence = teacher_evidence(data, train, estimate, fold, seed, epochs, device)
            target, detail = image_informed_targets(data['states'], data['gold'], evidence, train, estimate)
            diagnostics.append(dict(seed=seed, fold=int(fold), **detail))
            return target
        predictions.append(crossfit_targets(data, seed, epochs, device, targets))
        log(json.dumps(dict(study='image_informed', seed=seed, macro_auc=evaluate(gold, predictions[-1], False)['macro_auc'])))
    return predictions, diagnostics


def run_depth(source_root, output_root, device='cpu', seeds=None, epochs=None, bootstrap_iterations=1000, log=print,
              efficiency_sizes=EFFICIENCY_SIZES):
    source_root, output_root = Path(source_root), Path(output_root); output_root.mkdir(parents=True, exist_ok=True)
    data = load_comparison(source_root); manifest = data['manifest']
    seeds = list(seeds or manifest['seeds']); epochs = epochs or manifest['epochs']
    gold = data['gold'][data['expert']]; started = time.time()
    stored = {arm: [data['stored'][seed][arm] for seed in seeds] for arm in ('binary', 'pooled')}
    result = dict(source_experiment=source_root.name, seeds=seeds, epochs=epochs, device=str(device),
                  expert_studies=int(data['expert'].sum()), module_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  reference={arm: dict(per_seed=[summary(evaluate(gold, p, False)) for p in values],
                                       seed_ensemble=summary(evaluate(gold, np.mean(values, 0), False))) for arm, values in stored.items()})
    partial = output_root / 'results.partial.json'
    result['pooling_ablation'] = pooling_ablation(data, seeds, epochs, device, log=log); partial.write_text(json.dumps(result, indent=1))
    predictions, diagnostics = image_informed(data, seeds, epochs, device, log=log)
    ensemble = np.mean(predictions, 0)
    np.savez_compressed(output_root / 'image-informed-predictions.npz', predictions=np.asarray(predictions),
                        study_ids=np.asarray([i for i, e in zip(data['ids'], data['expert']) if e]))
    result['image_informed'] = dict(
        per_seed=[summary(evaluate(gold, p, False)) for p in predictions], seed_ensemble=summary(evaluate(gold, ensemble, False)),
        image_informed_minus_pooled=compare(gold, data['groups'], np.mean(stored['pooled'], 0), ensemble, bootstrap_iterations),
        image_informed_minus_binary=compare(gold, data['groups'], np.mean(stored['binary'], 0), ensemble, bootstrap_iterations),
        bins=IMAGE_BINS, concentration=IMAGE_CONCENTRATION, diagnostics=diagnostics,
        note='Negative Brier difference favours the image-informed targets. Teacher evidence is gold-free and out of fold.')
    partial.write_text(json.dumps(result, indent=1))
    result['label_efficiency'] = label_efficiency(data, seeds[0], epochs, device, sizes=efficiency_sizes, log=log)
    result['elapsed_seconds'] = time.time() - started
    (output_root / 'results.json').write_text(json.dumps(result, indent=1)); partial.unlink()
    return result
