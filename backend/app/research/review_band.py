"""A review band set from a target error instead of fixed at 0.2 to 0.8 (AMENDMENT-010, A3).

A probability at or below the lower edge is called absent, at or above the upper edge present,
and anything between goes to review. The edges are the widest that keep the error of each call
at or below the target on expert-read studies. Every number reported for a policy comes from
studies that did not set its band.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from .abstention import POLICY
from .constants import FINDINGS
from .latent_truth import group_interval
from .noise_robust import load_comparison

TARGETS = (0.05, 0.10, 0.15, 0.20)
SLIDER = tuple(round(0.02 + 0.01 * i, 2) for i in range(29))      # 0.02 to 0.30
SYMMETRIC = tuple(round(0.02 * i, 2) for i in range(1, 25))       # reference family: band c to 1 - c
MINIMUM_CELLS = 10
ARM = 'pooled'
REVIEW, ABSENT, PRESENT = -1, 0, 1


def _edge(truth_wrong, score, target, minimum):
    """Furthest score, walking from the confident end, at which the share of wrong calls so far is within the target."""
    order = np.argsort(score, kind='stable'); score = score[order]; wrong = np.cumsum(truth_wrong[order]); count = np.arange(1, len(score) + 1)
    last = np.r_[score[1:] != score[:-1], True]                   # a threshold takes every tied cell with it
    allowed = last & (count >= minimum) & (wrong / count <= target + 1e-12)
    return float(score[np.flatnonzero(allowed)[-1]]) if allowed.any() else None


def fit_band(truth, probability, target, minimum=MINIMUM_CELLS):
    """Lower and upper edge for one target error; an edge is None when no threshold with enough cells meets it."""
    y = np.asarray(truth, float).ravel(); p = np.asarray(probability, float).ravel()
    if y.shape != p.shape or not np.isin(y, [0, 1]).all() or not np.isfinite(p).all():
        raise ValueError('Expected binary expert labels and finite probabilities of the same shape')
    if not 0 < target < 0.5:
        raise ValueError('The target error must lie between 0 and 0.5')
    lower = _edge(y, p, target, minimum); upper = _edge(1 - y, -p, target, minimum)
    upper = -upper if upper is not None else None
    if lower is not None and upper is not None and lower >= upper:   # both calls would claim the same cells: keep the calls apart
        lower = float(np.nextafter(upper, -np.inf))
    return dict(lower=lower, upper=upper)


def apply_band(probability, lower, upper):
    p = np.asarray(probability, float); call = np.full(p.shape, REVIEW)
    if lower is not None:
        call[p <= lower] = ABSENT
    if upper is not None:
        call[p >= upper] = PRESENT
    return call


def outcome(truth, call):
    """Decided share and error rates of a set of calls."""
    y = np.asarray(truth, float); absent, present = call == ABSENT, call == PRESENT; decided = absent | present
    missed = float((absent & (y == 1)).sum()); false = float((present & (y == 0)).sum())
    ratio = lambda a, b: float(a / b) if b else None
    return dict(cells=int(y.size), decided=int(decided.sum()), decided_share=float(decided.mean()), error=ratio(missed + false, decided.sum()),
                miss_rate_when_called_absent=ratio(missed, absent.sum()), false_rate_when_called_present=ratio(false, present.sum()),
                called_absent=int(absent.sum()), called_present=int(present.sum()))


def cross_fitted_calls(truth, probability, folds, target, per_finding):
    """Calls for every expert cell from a band that was set on the other folds."""
    call = np.full(truth.shape, REVIEW)
    for fold in np.unique(folds):
        held = folds == fold
        if per_finding:
            for f in range(truth.shape[1]):
                band = fit_band(truth[~held, f], probability[~held, f], target); call[held, f] = apply_band(probability[held, f], **band)
        else:
            band = fit_band(truth[~held], probability[~held], target); call[held] = apply_band(probability[held], **band)
    return call


def _with_intervals(truth, call, groups, iterations):
    row = outcome(truth, call)
    if iterations:
        for key in ('decided_share', 'error'):
            row[key + '_interval'] = group_interval(lambda index, key=key: outcome(truth[index], call[index])[key], groups, iterations)
    return row


def expert_predictions(data, arm=ARM):
    return np.mean([data['stored'][seed][arm] for seed in data['manifest']['seeds']], axis=0)


def study(truth, probability, folds, groups, iterations=1000, targets=TARGETS, slider=SLIDER):
    truth = np.asarray(truth, float); probability = np.asarray(probability, float); folds = np.asarray(folds)
    fixed = _with_intervals(truth, apply_band(probability, POLICY['lower'], POLICY['upper']), groups, iterations)
    comparison = []
    for target in targets:
        comparison.append(dict(target_error=target,
                               one_band=_with_intervals(truth, cross_fitted_calls(truth, probability, folds, target, False), groups, iterations),
                               band_per_finding=_with_intervals(truth, cross_fitted_calls(truth, probability, folds, target, True), groups, iterations)))
    curves = dict(
        symmetric_fixed=[dict(lower=c, upper=round(1 - c, 2), **{k: v for k, v in outcome(truth, apply_band(probability, c, 1 - c)).items() if k in ('decided_share', 'error')})
                         for c in SYMMETRIC],
        one_band=[dict(target_error=t, **{k: v for k, v in outcome(truth, cross_fitted_calls(truth, probability, folds, t, False)).items() if k in ('decided_share', 'error')})
                  for t in slider],
        band_per_finding=[dict(target_error=t, **{k: v for k, v in outcome(truth, cross_fitted_calls(truth, probability, folds, t, True)).items() if k in ('decided_share', 'error')})
                          for t in slider])
    bands = []
    for target in slider:   # fitted on every expert study: what the application shows; evidence for them is the cross-fitted rows above
        rows = []
        for f, name in enumerate(FINDINGS):
            band = fit_band(truth[:, f], probability[:, f], target); result = outcome(truth[:, f], apply_band(probability[:, f], **band))
            rows.append(dict(finding=name, **band, decided_share=result['decided_share'], expert_cases=int(truth[:, f].sum())))
        bands.append(dict(target_error=target, one_band=fit_band(truth, probability, target), per_finding=rows))
    return dict(fixed=dict(lower=POLICY['lower'], upper=POLICY['upper'], **fixed), comparison=comparison, curves=curves, bands=bands)


def run_review_band(source_root, output_root, iterations=1000, log=print):
    source_root, output_root = Path(source_root), Path(output_root); output_root.mkdir(parents=True, exist_ok=True)
    data = load_comparison(source_root); expert = data['expert']
    result = dict(source_experiment=source_root.name, amendment='kneews-amendment-010', arm=ARM, expert_studies=int(expert.sum()),
                  independent_groups=len(set(data['groups'])), minimum_cells=MINIMUM_CELLS, bootstrap_iterations=iterations,
                  **study(data['gold'][expert], expert_predictions(data), data['folds'][expert], data['groups'], iterations),
                  module_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  note='Probabilities are out-of-fold seed means of the registered pooled arm on the expert studies. Rows of the comparison are cross-fitted: '
                       'the band applied to a study was set without it. The bands listed for the application are fitted on all expert studies and are '
                       'not themselves evidence. With 58 studies a band per finding rests on a few dozen cells.')
    (output_root / 'results.json').write_text(json.dumps(result, indent=1, allow_nan=False))
    for row in result['comparison']:
        log(json.dumps(dict(target=row['target_error'], one_band=[row['one_band']['decided_share'], row['one_band']['error']],
                            per_finding=[row['band_per_finding']['decided_share'], row['band_per_finding']['error']])))
    return result
