"""Second-look worklist: report-only studies whose report and images disagree (AMENDMENT-009).

Reads the out-of-fold scores saved by the latent-truth study. Every study was scored by heads and
emission estimates that excluded its fold, so no score is in-sample. Expert-labelled studies are
left out of the list; they are what the list is checked against.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .constants import FINDINGS, STATES
from .latent_truth import PRESENT, UNMENTIONED

KINDS = {'omitted': (UNMENTIONED, 'Report does not mention the finding; report style and images suggest it is present'),
         'unconfirmed': (PRESENT, 'Report states the finding; the images do not support it')}


@lru_cache(maxsize=4)
def _cells(path, modified):
    with np.load(path, allow_pickle=False) as saved:
        return {name: saved[name] for name in saved.files}


def load_cells(root):
    path = Path(root) / 'cells.npz'
    return _cells(str(path), path.stat().st_mtime_ns)


def verdict(check):
    """Rough reading of one finding's expert check; fewer than ten pairs is too few to judge."""
    if check['pairs'] == 0 or check['concordance'] is None:
        return 'not_checked'
    if check['pairs'] < 10:
        return 'too_few'
    return 'held_up' if check['concordance'] >= 0.7 else 'weak' if check['concordance'] > 0.55 else 'not_held'


def worklist(root, kind='omitted', finding=None, language=None, limit=50, checked_only=False):
    if kind not in KINDS:
        raise ValueError('Unknown worklist kind')
    if finding is not None and finding not in FINDINGS:
        raise ValueError('Unknown finding')
    root = Path(root); cells = load_cells(root); results = json.loads((root / 'results.json').read_text())
    state, description = KINDS[kind]; states = cells['states']; mentioned = states != UNMENTIONED
    eligible = (states == state) & ~cells['expert'][:, None]
    checked = root / 'worklist_check.json'; checks = None
    if checked.exists():
        checks = [dict(c, verdict=verdict(c)) for c in json.loads(checked.read_text())[kind]]
    held_up = [c['finding'] for c in checks or [] if c['verdict'] == 'held_up']
    if checked_only and finding is None and checks is not None:
        eligible[:, [f for f, name in enumerate(FINDINGS) if name not in held_up]] = False
    if finding is not None:
        eligible[:, [f for f, name in enumerate(FINDINGS) if name != finding]] = False
    if language:
        eligible &= (cells['languages'] == language)[:, None]
    fused = cells['fused_style']; score = np.where(eligible, fused if kind == 'omitted' else 1 - fused, -1.0)
    order = np.argsort(-score, axis=None, kind='stable')[:max(0, min(limit, int(eligible.sum())))]
    rows = []; image = cells['image_forward_style']
    for rank, (study, f) in enumerate(zip(*np.unravel_index(order, score.shape)), start=1):
        same_site = cells['sites'] == cells['sites'][study]
        rows.append(dict(rank=rank, image_share_scored_lower=float((image[:, f] < image[study, f]).mean()), study_id=str(cells['study_ids'][study]), finding=FINDINGS[f], report_state=STATES[states[study, f]],
                         language=str(cells['languages'][study]), site=str(cells['sites'][study]),
                         probability_present=float(fused[study, f]), image_probability=float(cells['image_forward_style'][study, f]),
                         report_trust=float(cells['trust_style'][study, f]), registered_target=float(cells['registered_target'][study, f]),
                         other_findings_mentioned=int(mentioned[study].sum() - mentioned[study, f]),
                         site_mention_share=float(mentioned[same_site, f].mean()), site_studies=int(same_site.sum())))
    check = results['detection'][kind]; stratum = 'unmentioned' if kind == 'omitted' else 'present'
    followup = root / 'followup.json'   # corrected grouping (finding, report state and fold); see addendum 2 of the amendment
    concordance = (json.loads(followup.read_text())['beyond_report_within_fold'] if followup.exists() else results['beyond_report'])['fused_style'][stratum]
    return dict(kind=kind, description=description, eligible_cells=int(eligible.sum()), rows=rows, findings=list(FINDINGS),
                finding_check=checks, held_up=held_up,
                languages=sorted(set(cells['languages'].tolist())),
                expert_check=dict(cells=check['cells'], positives=check['positives'], base_rate=check['base_rate'],
                                  top_hits={name: check['top_hits'][name] for name in ('fused_style', 'registered_target')},
                                  within_state_concordance=concordance),
                note='Research flag from out-of-fold scores of a model trained on reports. Not a clinical finding. The score is over-confident and '
                     'is a ranking, not a calibrated probability. Checked only against the expert-read studies summarised here.')
