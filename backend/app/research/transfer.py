"""External operating points and few-label adaptation on KneeMRI (AMENDMENT-008).

AMENDMENT-007 found that the zero-shot ACL output ranks external exams moderately well but
calls almost none positive at 0.5. Two follow-up questions are answered here from the saved
external embeddings, without touching any training data:

1. Operating points. What sensitivity and specificity are available at a sensible threshold,
   and does a threshold chosen on the internal expert studies carry over to the new hospital?
2. Few-label adaptation. Given k labelled external exams, is the weakly supervised model a
   better starting point than fitting the frozen embeddings from scratch?

Every size, target and hyperparameter is a module constant fixed before the first run.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .external_validation import (ACL, auc, checkpoint_sets, describe, ensemble_probabilities, internal_acl_predictions,
                                  read_metadata, single_slot_inputs)

TARGET = 0.90                      # specificity target and sensitivity target
ADAPT_SIZES = (10, 20, 40, 80, 160, 320)
ADAPT_REPEATS = 50
OPERATING_ARMS = ('pooled', 'binary', 'final_pooled')
METHODS = ('zero_shot', 'recalibrated', 'kneews_outputs', 'binary_outputs', 'from_scratch')
SUMMARY_KEYS = ('auc', 'brier', 'ece', 'sensitivity', 'specificity')


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def threshold_for_specificity(y, p, target=TARGET):
    """Lowest threshold t such that calling `p > t` positive keeps specificity at or above the target."""
    negatives = np.sort(np.asarray(p, float)[np.asarray(y) == 0])[::-1]
    if not len(negatives):
        raise ValueError('A specificity threshold needs negative cases')
    allowed = int(np.floor((1 - target) * len(negatives) + 1e-9))  # false positives that may remain
    return float(negatives[min(allowed, len(negatives) - 1)])


def threshold_for_sensitivity(y, p, target=TARGET):
    """Highest threshold t such that calling `p > t` positive keeps sensitivity at or above the target."""
    positives = np.sort(np.asarray(p, float)[np.asarray(y) == 1])
    if not len(positives):
        raise ValueError('A sensitivity threshold needs positive cases')
    allowed = int(np.floor((1 - target) * len(positives) + 1e-9))  # positives that may be missed
    below = positives[allowed]                                     # the lowest positive that must be called
    lower = np.asarray(p, float)[np.asarray(p, float) < below]
    return float(lower.max()) if len(lower) else float(below) - 1e-9


def operating_point(y, p, threshold):
    y = np.asarray(y) == 1; called = np.asarray(p, float) > threshold
    tp = int((called & y).sum()); fp = int((called & ~y).sum()); fn = int((~called & y).sum()); tn = int((~called & ~y).sum())
    ratio = lambda a, b: float(a / b) if b else None
    return dict(threshold=float(threshold), sensitivity=ratio(tp, tp + fn), specificity=ratio(tn, tn + fp),
                positive_predictive_value=ratio(tp, tp + fp), negative_predictive_value=ratio(tn, tn + fn),
                true_positives=tp, false_positives=fp, false_negatives=fn, true_negatives=tn)


def roc_points(y, p, limit=80):
    false_positive, true_positive, _ = roc_curve(np.asarray(y, int), np.asarray(p, float))
    keep = np.unique(np.rint(np.linspace(0, len(false_positive) - 1, min(limit, len(false_positive)))).astype(int))
    return [dict(false_positive_rate=float(false_positive[i]), true_positive_rate=float(true_positive[i])) for i in keep]


def decile_bins(y, p, bins=10):
    """Reliability bins with equal numbers of exams; equal-width bins are empty when scores cluster low."""
    y = np.asarray(y, float); p = np.asarray(p, float); order = np.argsort(p, kind='stable')
    return [dict(count=len(part), mean_probability=float(p[part].mean()), observed_frequency=float(y[part].mean()))
            for part in np.array_split(order, bins) if len(part)]


def _exam_bootstrap(y, p, clusters, statistic, iterations, seed=2026):
    clusters = np.asarray(clusters); unique = np.unique(clusters)
    members = [np.flatnonzero(clusters == c) for c in unique]
    rng = np.random.default_rng(seed); draws = []
    for _ in range(iterations):
        index = np.concatenate([members[i] for i in rng.integers(0, len(unique), len(unique))])
        if 0 < y[index].sum() < len(index):
            draws.append(statistic(y[index], p[index]))
    return np.quantile(draws, [.025, .975]).tolist() if draws else None


def sensitivity_at_specificity(y, p, target=TARGET):
    return operating_point(y, p, threshold_for_specificity(y, p, target))['sensitivity']


def specificity_at_sensitivity(y, p, target=TARGET):
    return operating_point(y, p, threshold_for_sensitivity(y, p, target))['specificity']


def operating_points(y, clusters, external, internal_y, internal, iterations=1000):
    """Per arm: the fixed 0.5 threshold, an internally chosen threshold applied externally, and the external ROC."""
    y = np.asarray(y, float); output = {}
    for arm, p in external.items():
        entry = dict(at_half=operating_point(y, p, 0.5), roc=roc_points(y, p), reliability=decile_bins(y, p),
                     ranking=dict(
                         sensitivity_at_target_specificity=sensitivity_at_specificity(y, p),
                         specificity_at_target_sensitivity=specificity_at_sensitivity(y, p),
                         sensitivity_interval=_exam_bootstrap(y, p, clusters, sensitivity_at_specificity, iterations) if iterations else None,
                         specificity_interval=_exam_bootstrap(y, p, clusters, specificity_at_sensitivity, iterations) if iterations else None,
                         note='Read from the external ROC curve itself: a property of the ranking, not a deployable threshold'))
        if arm in internal:
            threshold = threshold_for_specificity(internal_y, internal[arm])
            entry['internal_threshold'] = dict(
                chosen_on=operating_point(internal_y, internal[arm], threshold), applied_externally=operating_point(y, p, threshold),
                note='Threshold giving the target specificity on the internal expert studies (single-sequence input), applied unchanged')
        output[arm] = entry
    return output


def _fit_predict(train_x, train_y, test_x, c):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))
    return model.fit(train_x, train_y).predict_proba(test_x)[:, 1]


def _score(y, p):
    described = describe(y, p)
    return dict(auc=described['auc'], brier=described['brier'], ece=described['ece'],
                sensitivity=described['sensitivity_at_half'], specificity=described['specificity_at_half'])


def draw_exams(clusters, y, size, rng, attempts=200):
    """Volumes of `size` randomly chosen exams, redrawn until both classes are present."""
    clusters = np.asarray(clusters); unique = np.unique(clusters)
    if size >= len(unique):
        raise ValueError('The labelled set must leave exams for evaluation')
    for _ in range(attempts):
        chosen = np.isin(clusters, rng.choice(unique, size, replace=False))
        if 0 < y[chosen].sum() < chosen.sum():
            return chosen
    raise ValueError('Could not draw a labelled set containing both classes')


def adaptation_draw(train, y, features, outputs):
    """All methods for one labelled draw; `train` marks the labelled volumes, the rest are the test set."""
    test = ~train; zero = outputs['pooled'][:, ACL]; result = {}
    result['zero_shot'] = _score(y[test], zero[test])
    platt = LogisticRegression(C=1e4, max_iter=2000).fit(logit(zero[train])[:, None], y[train])
    result['recalibrated'] = _score(y[test], platt.predict_proba(logit(zero[test])[:, None])[:, 1])
    result['recalibration_slope_negative'] = bool(platt.coef_[0, 0] < 0)  # a fitted negative slope reverses the ranking
    result['kneews_outputs'] = _score(y[test], _fit_predict(logit(outputs['pooled'][train]), y[train], logit(outputs['pooled'][test]), 1.0))
    result['binary_outputs'] = _score(y[test], _fit_predict(logit(outputs['binary'][train]), y[train], logit(outputs['binary'][test]), 1.0))
    result['from_scratch'] = _score(y[test], _fit_predict(features[train], y[train], features[test], 0.01))
    point = operating_point(y[test], zero[test], threshold_for_specificity(y[train], zero[train]))
    result['calibrated_threshold'] = dict(sensitivity=point['sensitivity'], specificity=point['specificity'])
    return result


def _spread(values):
    values = np.asarray([v for v in values if v is not None], float)
    if not len(values):
        return None
    return dict(mean=float(values.mean()), low=float(np.quantile(values, .025)), high=float(np.quantile(values, .975)))


def few_label_adaptation(features, outputs, diagnosis, clusters, sizes=ADAPT_SIZES, repeats=ADAPT_REPEATS, seed=2026, log=print):
    y = (np.asarray(diagnosis) > 0).astype(float); rows = []
    for size in sizes:
        draws = [adaptation_draw(draw_exams(clusters, y, size, np.random.default_rng([seed, size, repeat])), y, features, outputs)
                 for repeat in range(repeats)]
        row = dict(labelled_exams=size, draws=repeats,
                   methods={m: {k: _spread([d[m][k] for d in draws]) for k in SUMMARY_KEYS} for m in METHODS},
                   calibrated_threshold={k: _spread([d['calibrated_threshold'][k] for d in draws]) for k in ('sensitivity', 'specificity')})
        row['recalibration_negative_slope_draws'] = int(sum(d['recalibration_slope_negative'] for d in draws))
        difference = [d['kneews_outputs']['auc'] - d['from_scratch']['auc'] for d in draws]
        row['kneews_minus_scratch_auc'] = dict(**_spread(difference), share_of_draws_kneews_higher=float(np.mean(np.asarray(difference) > 0)))
        rows.append(row)
        log(json.dumps(dict(labelled_exams=size, kneews=round(row['methods']['kneews_outputs']['auc']['mean'], 3),
                            scratch=round(row['methods']['from_scratch']['auc']['mean'], 3))))
    return dict(rows=rows, sizes=list(sizes), repeats=repeats,
                note='Low and high are the 2.5 and 97.5 percentiles across random labelled draws: variation across label draws, '
                     'not a population confidence interval. Each draw is evaluated on all exams outside it. Recalibration fits a slope and an '
                     'intercept; on very few exams the fitted slope is sometimes negative, which reverses the ranking in that draw and '
                     'lowers the mean AUC below the zero-shot value. The count of such draws is reported per size.')


def run_transfer(external_root, artifact_root, experiment_id, iterations=1000, log=print, sizes=ADAPT_SIZES, repeats=ADAPT_REPEATS):
    external_root = Path(external_root); artifact_root = Path(artifact_root); output = artifact_root / 'external' / 'kneemri'
    rows = read_metadata(external_root / 'download' / 'metadata.csv')
    with np.load(output / 'features-primary.npz', allow_pickle=False) as saved:
        if saved['ids'].tolist() != [r['volumeFilename'] for r in rows]:
            raise ValueError('Saved external embeddings do not match the metadata; run external-kneemri first')
        features = saved['features']; signature = str(saved['signature'])
    sets, _, manifest = checkpoint_sets(artifact_root, experiment_id)
    if signature != manifest['feature_signature']:
        raise ValueError('External embeddings were produced by a different encoder configuration')
    diagnosis = np.asarray([int(r['aclDiagnosis']) for r in rows]); clusters = np.asarray([r['examId'] for r in rows])
    y = (diagnosis > 0).astype(float); x, mask = single_slot_inputs(features)
    outputs = {arm: ensemble_probabilities(sets[arm], x, mask) for arm in OPERATING_ARMS if arm in sets}  # no final model: two arms
    internal_y, _, internal = internal_acl_predictions(artifact_root / 'experiments' / experiment_id, {a: sets[a] for a in ('pooled', 'binary')})
    result = dict(
        source_experiment=experiment_id, dataset='KneeMRI', outcome='Any ACL injury versus healthy', volumes=len(rows),
        exams=len(set(clusters.tolist())), target=TARGET,
        operating_points=operating_points(y, clusters, {arm: p[:, ACL] for arm, p in outputs.items()}, internal_y,
                                          {arm: internal[(arm, 'single_sequence')] for arm in ('pooled', 'binary')}, iterations),
        adaptation=few_label_adaptation(features, outputs, diagnosis, clusters, sizes, repeats, log=log),
        bootstrap=dict(iterations=iterations, unit='exam', seed=2026),
        module_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (output / 'transfer.json').write_text(json.dumps(result, indent=1))
    return result
