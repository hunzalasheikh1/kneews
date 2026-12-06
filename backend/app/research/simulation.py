"""Semi-synthetic study with a known truth (AMENDMENT-009).

The 58 expert studies cannot resolve most differences between training methods. Here the truth
is known for all studies: it is the real report-present label of each finding, so the relation
between image features and label is real. Synthetic four-state reports are then drawn from that
truth with emissions equal to the estimates from the real expert studies, changed along two axes:

- omission shift: added to the log-odds that a truly present finding goes unmentioned;
- site spread: standard deviation of a per-site shift of the log-odds of unmentioned, the same
  for truly present and truly absent findings (a site that writes terse or thorough reports).

A synthetic expert subset with the real per-fold proportions plays the role of the 58 studies.
Folds, head, optimizer, epochs and batch size are those of the registered comparison.
"""
import hashlib
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from .constants import FINDINGS
from .latent_truth import (BINARY_TARGET, PRESENT, UNMENTIONED, StyleEmissions, apply_calibration, calibration_line, class_emissions, class_likelihoods,
                           compression, decompress, fit_calibration, fit_forward, site_habit, thoroughness)
from .metrics import evaluate
from .noise_robust import fit_noise_robust, load_comparison
from .reliability import PooledReliability
from .training import fit_head, predict

OMISSION_SHIFTS = (0.0, 1.0, 2.0)
SITE_SPREADS = (0.0, 1.0, 2.0)
EXPERT_SIZES = (58, 232)
REPLICATES = 4
PUBLISHED = ('gce', 'elr', 'coteaching')
METHODS = ('oracle', 'binary', 'pooled', 'pooled_decompressed', 'forward', 'forward_style', *PUBLISHED)
REPORT_TRAINED = tuple(m for m in METHODS if m != 'oracle')
SEED = 2026
RECALIBRATED = '_recalibrated'
RECALIBRATION_METHODS = ('oracle', 'binary', 'pooled', 'forward', 'forward_style')


def synthetic_emissions(base, truth, sites, omission_shift, site_shift):
    """N x 12 x 4 chance of each report state for every cell, given its truth and its site's shift."""
    truth = np.asarray(truth).astype(int); cell = base[np.arange(12)[None, :], truth]          # N x 12 x 4
    shift = omission_shift * truth + np.asarray([site_shift[s] for s in sites])[:, None]
    unmentioned = expit(logit(cell[..., UNMENTIONED]) + shift)
    output = cell * ((1 - unmentioned) / (1 - cell[..., UNMENTIONED]))[..., None]              # other states keep their proportions
    output[..., UNMENTIONED] = unmentioned
    return output


def draw_states(probabilities, rng):
    edges = np.cumsum(probabilities, -1); edges[..., -1] = 1.0
    return (rng.random(probabilities.shape[:2])[..., None] > edges).sum(-1)


def draw_experts(folds, expert, size, rng):
    """A random expert subset with the real number of expert studies per fold, scaled to `size`."""
    folds = np.asarray(folds); real = int(expert.sum()); chosen = np.zeros(len(folds), bool)
    for fold in np.unique(folds):
        count = int(round((expert & (folds == fold)).sum() * size / real))
        chosen[rng.choice(np.flatnonzero(folds == fold), count, replace=False)] = True
    return chosen


def population(truth, states):
    """Realised emissions, reliabilities and compression slope of one synthetic draw."""
    emissions = np.zeros((12, 2, 4)); reliability = np.full((12, 4), np.nan)
    for f in range(12):
        for y in (0, 1):
            emissions[f, y] = np.bincount(states[truth[:, f] == y, f], minlength=4) / max(1, (truth[:, f] == y).sum())
        for s in range(4):
            cells = states[:, f] == s
            if cells.any():
                reliability[f, s] = truth[cells, f].mean()
    slope, _ = compression(np.nan_to_num(reliability), emissions)
    return emissions, reliability, slope


def score(truth, prediction):
    metrics = evaluate(truth, np.clip(prediction, 0, 1), False); line = calibration_line(truth, prediction)
    return dict(macro_auc=metrics['macro_auc'] if metrics['macro_auc'] is not None else metrics['available_class_macro_auc'],
                brier=metrics['brier'], calibration_slope=line['slope'], mean_prediction_minus_prevalence=float(prediction.mean() - truth.mean()))


def simulate(data, sites, base, omission_shift, site_spread, expert_size, replicate, epochs=30, methods=METHODS, device='cpu', recalibrate=False):
    """One synthetic draw, every method trained with the registered settings, scored against the known truth."""
    rng = np.random.default_rng([SEED, int(round(omission_shift * 10)), int(round(site_spread * 10)), expert_size, replicate])
    truth = (data['states'] == PRESENT).astype(float); folds = data['folds']
    site_shift = {s: float(rng.normal(0, site_spread)) if site_spread else 0.0 for s in sorted(set(sites.tolist()))}
    states = draw_states(synthetic_emissions(base, truth, sites, omission_shift, site_shift), rng)
    expert = draw_experts(folds, data['expert'], expert_size, rng)
    thorough, habit = thoroughness(states), site_habit(states, sites)
    true_emissions, true_reliability, true_slope = population(truth, states)
    x, masks = data['features'], data['masks']; reported = (states == PRESENT).astype(np.float32)
    predictions = {m: np.full(truth.shape, np.nan) for m in methods}
    if recalibrate:   # addendum 3: the same expert-anchored map for every trained method
        predictions.update({f'{m}{RECALIBRATED}': np.full(truth.shape, np.nan) for m in methods if m != 'pooled_decompressed'})
    coverage = []; slope_error = []
    for fold in sorted(set(folds.tolist())):
        estimate = (folds != fold) & expert; train = (folds != fold) & ~expert; held = folds == fold
        reliability = PooledReliability().fit(states[estimate], truth[estimate], np.flatnonzero(estimate).tolist())
        emissions = class_emissions(states[estimate], truth[estimate])
        slope, offset = compression(reliability.mean_, emissions)
        table = reliability.table(); known = np.isfinite(true_reliability).ravel()
        lower = np.asarray([r['lower'] for r in table]); upper = np.asarray([r['upper'] for r in table]); target = true_reliability.ravel()
        coverage.append(float(((lower <= target) & (target <= upper))[known].mean())); slope_error.append(float(np.abs(slope - true_slope).mean()))

        def fit(method):
            ones = np.ones_like(reported[train])
            if method == 'oracle':
                return fit_head(x[train], masks[train], truth[train].astype(np.float32), ones, epochs=epochs, seed=SEED, device=device)[0]
            if method == 'binary':
                return fit_head(x[train], masks[train], reported[train], ones, epochs=epochs, seed=SEED, device=device)[0]
            if method == 'pooled':
                return fit_head(x[train], masks[train], reliability.transform(states[train]).astype(np.float32), ones, epochs=epochs, seed=SEED, device=device)[0]
            if method == 'forward':
                return fit_forward(x[train], masks[train], class_likelihoods(emissions, states[train]), epochs=epochs, seed=SEED, device=device)[0]
            if method == 'forward_style':
                style = StyleEmissions().fit(states[estimate], truth[estimate], thorough[estimate], habit[estimate])
                return fit_forward(x[train], masks[train], style.likelihoods(states[train], thorough[train], habit[train]), epochs=epochs, seed=SEED, device=device)[0]
            return fit_noise_robust(method, x[train], masks[train], reported[train], epochs=epochs, seed=SEED, device=device)[0]
        for method in methods:
            if method == 'pooled_decompressed':
                continue
            head = fit(method); predictions[method][held] = predict(head, x[held], masks[held], device)
            if recalibrate:
                theta = fit_calibration(truth[estimate], predict(head, x[estimate], masks[estimate], device))
                predictions[f'{method}{RECALIBRATED}'][held] = apply_calibration(theta, predictions[method][held])
        if 'pooled_decompressed' in methods:
            predictions['pooled_decompressed'][held] = decompress(predictions['pooled'][held], slope, offset)
    return dict(omission_shift=omission_shift, site_spread=site_spread, expert_studies=int(expert.sum()), replicate=replicate,
                methods={m: score(truth, p) for m, p in predictions.items()},
                interval_coverage=float(np.mean(coverage)), slope_error=float(np.mean(slope_error)),
                omission_rate=float(true_emissions[:, 1, UNMENTIONED].mean()), mean_true_slope=float(true_slope.mean()))


_WORKER = {}


def _start(source_root):
    import torch
    torch.set_num_threads(1)
    data = load_comparison(source_root)
    sites = np.asarray([r.get('site_group') or 'unknown' for r in data['manifest']['folds']])
    _WORKER.update(data=data, sites=sites, base=class_emissions(data['states'][data['expert']], data['gold'][data['expert']]))


def _work(job):
    return simulate(_WORKER['data'], _WORKER['sites'], _WORKER['base'], *job['config'], epochs=job['epochs'], methods=job['methods'],
                    recalibrate=job.get('recalibrate', False))


def _spread(values):
    values = np.asarray(values, float)
    return dict(mean=float(values.mean()), sd=float(values.std(ddof=1)) if len(values) > 1 else 0.0, replicates=len(values))


def summarise(rows, methods=METHODS):
    """Mean and spread over replicates per configuration, and the three checks written in the amendment."""
    keys = sorted({(r['omission_shift'], r['site_spread'], r['expert_studies']) for r in rows}); cells = []
    for omission, spread, experts in keys:
        group = [r for r in rows if (r['omission_shift'], r['site_spread'], r['expert_studies']) == (omission, spread, experts)]
        cells.append(dict(omission_shift=omission, site_spread=spread, expert_studies=experts, replicates=len(group),
                          omission_rate=float(np.mean([r['omission_rate'] for r in group])), mean_true_slope=float(np.mean([r['mean_true_slope'] for r in group])),
                          interval_coverage=_spread([r['interval_coverage'] for r in group]), slope_error=_spread([r['slope_error'] for r in group]),
                          methods={m: {k: _spread([r['methods'][m][k] for r in group]) for k in ('macro_auc', 'brier', 'calibration_slope')}
                                   for m in methods if m in group[0]['methods']}))

    def paired(first, second, key, keep):
        """Mean and spread of first minus second within the same synthetic draw."""
        values = [r['methods'][first][key] - r['methods'][second][key] for r in rows if keep(r) and first in r['methods'] and second in r['methods']]
        return _spread(values) if values else None
    plain = lambda r: r['site_spread'] == 0
    trained = [m for m in REPORT_TRAINED if m in methods]
    checks = dict(
        S1=dict(question='Without site differences, do report-trained methods rank alike, and is only the pooled arm compressed?',
                auc_range_between_methods=_spread([max(r['methods'][m]['macro_auc'] for m in trained) - min(r['methods'][m]['macro_auc'] for m in trained)
                                                   for r in rows if plain(r)]) if any(plain(r) for r in rows) else None,
                oracle_minus_binary_auc=paired('oracle', 'binary', 'macro_auc', plain),
                calibration_slope={m: _spread([r['methods'][m]['calibration_slope'] for r in rows if plain(r)]) for m in trained if any(plain(r) for r in rows)}),
        S2=dict(question='With site differences, does modelling reporting style improve ranking?',
                by_site_spread=[dict(site_spread=s, forward_style_minus_forward_auc=paired('forward_style', 'forward', 'macro_auc', lambda r, s=s: r['site_spread'] == s),
                                     forward_style_minus_pooled_auc=paired('forward_style', 'pooled', 'macro_auc', lambda r, s=s: r['site_spread'] == s),
                                     forward_style_minus_binary_auc=paired('forward_style', 'binary', 'macro_auc', lambda r, s=s: r['site_spread'] == s),
                                     forward_style_minus_forward_brier=paired('forward_style', 'forward', 'brier', lambda r, s=s: r['site_spread'] == s))
                                for s in sorted({r['site_spread'] for r in rows})]),
        S3=dict(question='Do more expert studies improve calibration but not ranking?',
                by_expert_studies=[dict(expert_studies=n, **{f'{m}_{k}': _spread([r['methods'][m][k] for r in rows if r['expert_studies'] == n])
                                                             for m in ('forward', 'pooled') if m in methods for k in ('macro_auc', 'brier')},
                                        interval_coverage=_spread([r['interval_coverage'] for r in rows if r['expert_studies'] == n]))
                                   for n in sorted({r['expert_studies'] for r in rows})]))
    style, pooled = f'forward_style{RECALIBRATED}', f'pooled{RECALIBRATED}'
    if style in methods and pooled in methods:   # addendum 3: the same expert-anchored map applied to every method
        def share_higher(keep):
            values = [r['methods'][style]['macro_auc'] > r['methods'][pooled]['macro_auc'] for r in rows if keep(r)]
            return float(np.mean(values)) if values else None
        checks['R'] = dict(
            question='After the same recalibration on expert studies, does the latent-truth method with reporting style keep its ranking advantage without a worse Brier score?',
            calibration_slope={m: _spread([r['methods'][m]['calibration_slope'] for r in rows]) for m in methods if m.endswith(RECALIBRATED)},
            by_site_spread=[dict(site_spread=s, style_minus_pooled_auc=paired(style, pooled, 'macro_auc', lambda r, s=s: r['site_spread'] == s),
                                 style_minus_pooled_brier=paired(style, pooled, 'brier', lambda r, s=s: r['site_spread'] == s),
                                 share_of_draws_style_ranks_better=share_higher(lambda r, s=s: r['site_spread'] == s),
                                 pooled_change_in_brier=paired(pooled, 'pooled', 'brier', lambda r, s=s: r['site_spread'] == s),
                                 style_change_in_brier=paired(style, 'forward_style', 'brier', lambda r, s=s: r['site_spread'] == s))
                            for s in sorted({r['site_spread'] for r in rows})])
    return dict(cells=cells, checks=checks)


def run_simulation(source_root, output_root, workers=8, omission_shifts=OMISSION_SHIFTS, site_spreads=SITE_SPREADS, expert_sizes=EXPERT_SIZES,
                   replicates=REPLICATES, epochs=None, methods=METHODS, recalibrate=False, log=print):
    source_root, output_root = Path(source_root), Path(output_root); output_root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((source_root / 'manifest.json').read_text()); epochs = epochs or manifest['epochs']; started = time.time()
    configs = [(o, s, n, r) for o in omission_shifts for s in site_spreads for n in expert_sizes for r in range(replicates)]
    journal = output_root / 'rows.jsonl'
    rows = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
    done = {(r['omission_shift'], r['site_spread'], r['requested_expert_studies'], r['replicate']) for r in rows}
    jobs = [dict(config=c, epochs=epochs, methods=tuple(methods), recalibrate=recalibrate) for c in configs if c not in done]
    reported = list(methods) + ([f'{m}{RECALIBRATED}' for m in methods if m != 'pooled_decompressed'] if recalibrate else [])
    def record(job, row, stream):
        row['requested_expert_studies'] = job['config'][2]; rows.append(row)
        stream.write(json.dumps(row) + '\n'); stream.flush()
        log(json.dumps(dict(done=len(rows), total=len(configs), omission_shift=row['omission_shift'], site_spread=row['site_spread'],
                            expert_studies=row['expert_studies'], elapsed=round(time.time() - started))))
    if jobs and workers <= 1:
        _start(str(source_root))
        with journal.open('a') as stream:
            for job in jobs:
                record(job, _work(job), stream)
    elif jobs:
        context = multiprocessing.get_context('spawn')
        with context.Pool(min(workers, len(jobs)), initializer=_start, initargs=(str(source_root),)) as pool, journal.open('a') as stream:
            for job, row in zip(jobs, pool.imap(_work, jobs)):
                record(job, row, stream)
    result = dict(source_experiment=source_root.name, amendment='kneews-amendment-009', truth='Real report-present label of each finding',
                  findings=list(FINDINGS), studies=int(manifest['dataset_count']) if 'dataset_count' in manifest else None, epochs=epochs, training_seed=SEED,
                  omission_shifts=list(omission_shifts), site_spreads=list(site_spreads), expert_sizes=list(expert_sizes), replicates=replicates,
                  methods=reported, recalibrated=recalibrate, module_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), **summarise(rows, reported),
                  note='Every method is scored against the known truth on all studies, each by heads that did not train on its fold. '
                       'Spread is the standard deviation over synthetic draws, not a confidence interval.',
                  elapsed_seconds=time.time() - started)
    (output_root / 'results.json').write_text(json.dumps(result, indent=1, allow_nan=False))
    return result
