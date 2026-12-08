"""Site calibration: a threshold for a target specificity from a few locally labelled scans (AMENDMENT-010, A4).

A fixed threshold does not carry over to a new hospital (AMENDMENT-008). This module sets the
threshold from k local scans, states how uncertain it is, and checks the procedure on KneeMRI
by setting it on k drawn exams and measuring it on all the others.
"""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .transfer import draw_exams, operating_point, threshold_for_specificity

SIZES = (10, 20, 40, 80, 160, 320)
REPEATS = 200
RESAMPLES = 1000
SEED = 2026
SCORE = 'final_pooled'     # the deployed model; the cross-validated pooled arm when it is missing
MINIMUM_NEGATIVES = 10


def _clean(labels, scores):
    y = np.asarray(labels, float); p = np.asarray(scores, float)
    if y.ndim != 1 or y.shape != p.shape or not len(y):
        raise ValueError('Expected one label and one score per scan')
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Labels must be 0 or 1 and scores must lie between 0 and 1')
    if not (y == 0).any():
        raise ValueError('A specificity threshold needs at least one scan without the finding')
    return y, p


def calibrate(labels, scores, target=0.90, resamples=RESAMPLES, seed=SEED):
    """Threshold for the target specificity on the given scans, with the spread of the threshold over resamples."""
    y, p = _clean(labels, scores)
    if not 0.5 <= target < 1:
        raise ValueError('The target specificity must be at least 0.5 and below 1')
    threshold = threshold_for_specificity(y, p, target); rng = np.random.default_rng(seed); draws = []
    for _ in range(resamples):
        index = rng.integers(0, len(y), len(y))
        if (y[index] == 0).any():
            draws.append(threshold_for_specificity(y[index], p[index], target))
    negatives = int((y == 0).sum()); warnings = []
    if negatives < MINIMUM_NEGATIVES:
        warnings.append(f'Only {negatives} scans without the finding: the specificity can move in steps of {100 / negatives:.0f} points.')
    if not (y == 1).any():
        warnings.append('No scan with the finding: the sensitivity at this threshold is unknown.')
    return dict(target_specificity=target, threshold=threshold, threshold_interval=np.quantile(draws, [.025, .975]).tolist() if draws else None,
                scans=len(y), positives=int((y == 1).sum()), negatives=negatives, on_these_scans=operating_point(y, p, threshold), warnings=warnings,
                note='The interval is the spread of the threshold over resamples of these scans. The specificity on these scans is how the '
                     'threshold was chosen, so it is not evidence; the check on KneeMRI below shows what to expect on new scans.')


def _spread(values):
    values = np.asarray([v for v in values if v is not None], float)
    return dict(mean=float(values.mean()), low=float(np.quantile(values, .025)), high=float(np.quantile(values, .975))) if len(values) else None


def held_out_check(scores, diagnosis, clusters, target=0.90, sizes=SIZES, repeats=REPEATS, seed=SEED):
    """Threshold set on k drawn exams, measured on all other exams; spread over random draws."""
    y = (np.asarray(diagnosis) > 0).astype(float); p = np.asarray(scores, float); clusters = np.asarray(clusters); rows = []
    for size in sizes:
        thresholds, specificity, sensitivity = [], [], []
        for repeat in range(repeats):
            chosen = draw_exams(clusters, y, size, np.random.default_rng([seed, size, repeat]))
            threshold = threshold_for_specificity(y[chosen], p[chosen], target); point = operating_point(y[~chosen], p[~chosen], threshold)
            thresholds.append(threshold); specificity.append(point['specificity']); sensitivity.append(point['sensitivity'])
        rows.append(dict(labelled_exams=size, draws=repeats, threshold=_spread(thresholds), specificity=_spread(specificity), sensitivity=_spread(sensitivity),
                         share_of_draws_within_five_points=float(np.mean(np.abs(np.asarray(specificity) - target) <= 0.05))))
    fixed = operating_point(y, p, 0.5)
    return dict(target_specificity=target, rows=rows, at_half=dict(specificity=fixed['specificity'], sensitivity=fixed['sensitivity']),
                note='Low and high are the 2.5 and 97.5 percentiles over random draws of the labelled exams: variation over draws, not a confidence interval.')


def exam_of(volume_id):
    return str(volume_id).split('-')[0]


@lru_cache(maxsize=8)
def _kneemri(path, modified, target):
    with np.load(path, allow_pickle=False) as saved:
        name = SCORE if SCORE in saved.files else 'pooled'
        scores, diagnosis, ids = saved[name], saved['diagnosis'], saved['ids']
    clusters = np.asarray([exam_of(i) for i in ids])
    return dict(dataset='KneeMRI', finding='ACL', outcome='Any ACL injury versus healthy', score=name, volumes=len(ids), exams=len(set(clusters.tolist())),
                **held_out_check(scores, diagnosis, clusters, target), module_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def kneemri_check(artifact_root, target=0.90):
    path = Path(artifact_root) / 'external' / 'kneemri' / 'predictions-primary.npz'
    if not path.exists():
        raise ValueError('The external validation has not been run')
    if round(target, 2) not in (0.80, 0.85, 0.90, 0.95):
        raise ValueError('The check is available for target specificities 0.80, 0.85, 0.90 and 0.95')
    return _kneemri(str(path), path.stat().st_mtime_ns, round(target, 2))


def example_scans(artifact_root, exams=40, seed=SEED):
    """Model scores and reference labels of `exams` randomly drawn KneeMRI exams (both classes present)."""
    path = Path(artifact_root) / 'external' / 'kneemri' / 'predictions-primary.npz'
    if not path.exists():
        raise ValueError('The external validation has not been run')
    with np.load(path, allow_pickle=False) as saved:
        scores = saved[SCORE if SCORE in saved.files else 'pooled']; diagnosis = saved['diagnosis']; ids = saved['ids']
    y = (diagnosis > 0).astype(float); chosen = draw_exams(np.asarray([exam_of(i) for i in ids]), y, exams, np.random.default_rng([seed, exams]))
    return dict(dataset='KneeMRI', finding='ACL', exams=exams, scans=int(chosen.sum()),
                rows=[dict(score=round(float(s), 4), label=int(v)) for s, v in zip(scores[chosen], y[chosen])])


def run(artifact_root):
    """Save the declared check at the declared target."""
    result = kneemri_check(artifact_root, 0.90)
    (Path(artifact_root) / 'external' / 'kneemri' / 'site-calibration.json').write_text(json.dumps(result, indent=1, allow_nan=False))
    return result
