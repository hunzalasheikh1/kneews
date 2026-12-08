"""Which studies should an expert read next? (AMENDMENT-010, A2)

The reliability table has one beta posterior per finding and report state. Entries that are
used by many report cells but rest on few expert reads are where a new read helps most. The
planner picks studies by their report states only. It never looks at an image score or an
expert label, so each entry stays an unbiased sample of the cells in its state.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from .constants import FINDINGS, STATES
from .latent_truth import PRESENT, class_emissions
from .noise_robust import load_comparison
from .reliability import PooledReliability
from .simulation import draw_states, population, synthetic_emissions

BUDGETS = (58, 116, 232)
OMISSION_SHIFTS = (0.0, 1.0)
DRAWS = 200
SPLITS = 500
POOL, CHOSEN = 38, 19
SEED = 2026
COLUMNS = np.arange(12)
COLD_START = (np.full((12, 4), 0.5), np.full((12, 4), 8.0))   # before any read: mean one half, the registered pooling strength


def usage(states):
    """Share of all report cells in each (finding, state) entry: how much of the training target rests on it."""
    states = np.asarray(states); counts = np.stack([np.bincount(states[:, f], minlength=4) for f in range(12)]).astype(float)
    return counts / counts.sum()


def objective(mean, total, weight):
    """Usage-weighted expected posterior variance of the table."""
    return float((weight * mean * (1 - mean) / (total + 1)).sum())


def half_width(mean, total, weight):
    """Usage-weighted approximate 95% half-width of the table entries."""
    return float((weight * 1.96 * np.sqrt(mean * (1 - mean) / (total + 1))).sum())


def plan(states, candidates, mean, total, weight, budget):
    """Greedy choice of `budget` candidate rows; each read adds one expected observation to its 12 entries.

    Returns the chosen row indices in order and the objective after each read.
    """
    states = np.asarray(states); candidates = np.asarray(candidates); total = np.array(total, float)
    if budget > len(candidates):
        raise ValueError('The budget exceeds the number of candidate studies')
    unit = weight * mean * (1 - mean); available = np.ones(len(candidates), bool); rows = states[candidates]; chosen = []; path = []
    for _ in range(budget):
        gain = (unit / (total + 1) - unit / (total + 2))[COLUMNS[None, :], rows].sum(1)
        gain[~available] = -1.0; best = int(np.argmax(gain)); available[best] = False
        total[COLUMNS, rows[best]] += 1; chosen.append(int(candidates[best])); path.append(float((unit / (total + 1)).sum()))
    return chosen, path


def random_path(states, candidates, mean, total, weight, budget, draws=20, seed=SEED):
    """Mean objective after each of `budget` random reads."""
    unit = weight * mean * (1 - mean); rng = np.random.default_rng(seed); paths = np.zeros((draws, budget))
    for d in range(draws):
        current = np.array(total, float)
        for step, row in enumerate(rng.choice(candidates, budget, replace=False)):
            current[COLUMNS, states[row]] += 1; paths[d, step] = (unit / (current + 1)).sum()
    return paths.mean(0)


def recommend(root, source_root, budget=50, listed=20):
    """Report-only studies to read next, starting from the table fitted on all expert studies."""
    from .second_look import load_cells
    cells = load_cells(root); data = load_comparison(source_root)
    if cells['study_ids'].tolist() != list(data['ids']):
        raise ValueError('Saved scores do not match the experiment; run latent-truth first')
    states = cells['states']; expert = cells['expert']; candidates = np.flatnonzero(~expert)
    if not 1 <= budget <= 500:
        raise ValueError('The budget must lie between 1 and 500 reads')
    fitted = PooledReliability().fit(states[expert], data['gold'][expert], np.flatnonzero(expert).tolist())
    mean = fitted.mean_; total = fitted.alpha_ + fitted.beta_; weight = usage(states)
    chosen, path = plan(states, candidates, mean, total, weight, budget); chance = random_path(states, candidates, mean, total, weight, budget)
    start = objective(mean, total, weight); after = np.array(total); unit = weight * mean * (1 - mean); rows = []
    for rank, row in enumerate(chosen, start=1):
        gains = (unit / (after + 1) - unit / (after + 2))[COLUMNS, states[row]]; top = np.argsort(-gains)[:3]
        if rank <= listed:
            rows.append(dict(rank=rank, study_id=str(cells['study_ids'][row]), language=str(cells['languages'][row]), site=str(cells['sites'][row]),
                             share_of_remaining_uncertainty=float(gains.sum() / (unit / (after + 1)).sum()),
                             informs=[dict(finding=FINDINGS[f], state=STATES[states[row, f]], expert_reads_so_far=int(fitted.counts_[f, states[row, f]])) for f in top]))
        after[COLUMNS, states[row]] += 1
    steps = sorted({1, *range(10, budget + 1, 10), budget})
    scale = lambda value: float(np.sqrt(value / start))    # half-widths shrink with the square root of the variance
    experiment = Path(root) / 'read_planner.json'
    return dict(budget=budget, candidates=int(len(candidates)), expert_studies=int(expert.sum()),
                mean_half_width_now=half_width(mean, total, weight),
                curve=[dict(reads=n, planned=scale(path[n - 1]), random=scale(chance[n - 1])) for n in steps if n <= budget],
                rows=rows, thin_entries=[dict(finding=FINDINGS[f], state=STATES[s], expert_reads=int(fitted.counts_[f, s]), share_of_report_cells=float(weight[f, s]))
                                         for f, s in zip(*np.unravel_index(np.argsort(-(unit / (total + 1)), axis=None)[:8], unit.shape))],
                experiment=json.loads(experiment.read_text()) if experiment.exists() else None,
                note='The curve is the expected width of the trust intervals relative to today (1.00), weighted by how many report cells use each entry. '
                     'It is a calculation from the current table, not a measured result. Studies are chosen by their report states only.')


def table_error(fitted, truth_table, weight):
    known = np.isfinite(truth_table); error = np.abs(fitted.mean_ - np.nan_to_num(truth_table)); table = fitted.table()
    width = np.asarray([r['upper'] - r['lower'] for r in table]).reshape(12, 4)
    return dict(weighted_error=float((weight * error)[known].sum() / weight[known].sum()), error=float(error[known].mean()), interval_width=float(width[known].mean()))


def simulate(data, base, omission_shift, budget, draw):
    """One synthetic corpus with known truth: the table fitted on planned reads against the table fitted on random reads."""
    rng = np.random.default_rng([SEED, int(round(omission_shift * 10)), budget, draw])
    truth = (data['states'] == PRESENT).astype(float); sites = np.zeros(len(truth), int)
    states = draw_states(synthetic_emissions(base, truth, sites, omission_shift, {0: 0.0}), rng)
    _, truth_table, _ = population(truth.astype(int), states); weight = usage(states); everyone = np.arange(len(truth))
    planned, _ = plan(states, everyone, *COLD_START, weight, budget); chance = rng.choice(everyone, budget, replace=False)
    fit = lambda rows: table_error(PooledReliability().fit(states[rows], truth[rows], list(map(int, rows))), truth_table, weight)
    return dict(omission_shift=omission_shift, budget=budget, draw=draw, planned=fit(np.asarray(planned)), random=fit(chance))


def replay(data, splits=SPLITS, seed=SEED, pool_size=POOL, chosen_size=CHOSEN):
    """On the real expert studies: tables fitted on 19 planned or 19 random reads from a pool of 38, scored on the other 20."""
    expert = np.flatnonzero(data['expert'])
    if not chosen_size <= pool_size < len(expert):
        raise ValueError('The pool must leave expert studies for the test set')
    states = data['states']; gold = data['gold']; weight = usage(states); rng = np.random.default_rng(seed); rows = []
    for _ in range(splits):
        order = rng.permutation(expert); pool, test = order[:pool_size], order[pool_size:]
        planned, _ = plan(states, pool, *COLD_START, weight, chosen_size); chance = rng.choice(pool, chosen_size, replace=False)
        score = {}
        for name, chosen in (('planned', np.asarray(planned)), ('random', chance)):
            target = np.clip(PooledReliability().fit(states[chosen], gold[chosen], list(map(int, chosen))).transform(states[test]), 1e-6, 1 - 1e-6); y = gold[test]
            score[name] = dict(brier=float(((target - y) ** 2).mean()), log_loss=float(-(y * np.log(target) + (1 - y) * np.log(1 - target)).mean()))
        rows.append(score)
    summary = {}
    for key in ('brier', 'log_loss'):
        difference = np.asarray([r['planned'][key] - r['random'][key] for r in rows])
        summary[key] = dict(planned=float(np.mean([r['planned'][key] for r in rows])), random=float(np.mean([r['random'][key] for r in rows])),
                            planned_minus_random=dict(mean=float(difference.mean()), low=float(np.quantile(difference, .025)), high=float(np.quantile(difference, .975))),
                            share_of_splits_planned_lower=float((difference < 0).mean()))
    return dict(splits=splits, pool=pool_size, chosen=chosen_size, test=len(expert) - pool_size, **summary)


def _spread(values):
    values = np.asarray(values, float)
    return dict(mean=float(values.mean()), sd=float(values.std(ddof=1)) if len(values) > 1 else 0.0)


def run_read_planner(source_root, output_root, draws=DRAWS, splits=SPLITS, budgets=BUDGETS, omission_shifts=OMISSION_SHIFTS, pool_size=POOL, chosen_size=CHOSEN, log=print):
    source_root, output_root = Path(source_root), Path(output_root); output_root.mkdir(parents=True, exist_ok=True)
    data = load_comparison(source_root); base = class_emissions(data['states'][data['expert']], data['gold'][data['expert']]); cells = []
    for shift in omission_shifts:
        for budget in budgets:
            rows = [simulate(data, base, shift, budget, d) for d in range(draws)]
            cell = dict(omission_shift=shift, expert_reads=budget, draws=draws,
                        **{arm: {k: _spread([r[arm][k] for r in rows]) for k in ('weighted_error', 'error', 'interval_width')} for arm in ('planned', 'random')},
                        share_of_draws_planned_lower_weighted_error=float(np.mean([r['planned']['weighted_error'] < r['random']['weighted_error'] for r in rows])),
                        share_of_draws_planned_lower_error=float(np.mean([r['planned']['error'] < r['random']['error'] for r in rows])))
            cells.append(cell)
            log(json.dumps(dict(shift=shift, reads=budget, planned=round(cell['planned']['weighted_error']['mean'], 4), random=round(cell['random']['weighted_error']['mean'], 4),
                                share_lower=cell['share_of_draws_planned_lower_weighted_error'])))
    result = dict(source_experiment=source_root.name, amendment='kneews-amendment-010', studies=int(len(data['ids'])), seed=SEED,
                  simulation=dict(truth='Real report-present label of each finding', cells=cells,
                                  note='Error is the absolute difference between the fitted trust value and the realised one, averaged over entries; '
                                       'the weighted version counts each entry by its share of report cells. Spread is the standard deviation over synthetic draws.'),
                  replay=replay(data, splits, pool_size=pool_size, chosen_size=chosen_size), module_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  note='The plan and random reads are compared at the same number of reads. No image head is retrained here, so the effect on the image model is not measured.')
    (output_root / 'read_planner.json').write_text(json.dumps(result, indent=1, allow_nan=False))
    return result
