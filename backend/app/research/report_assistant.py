"""Report completion assistant (AMENDMENT-010, A1).

Reads a report into the four states and lists the findings it does not mention although the
images rank them high. The image score of a study is the out-of-fold output saved by the
latent-truth study, so no score comes from a model that trained on that study, and the
percentile that decides a prompt uses no expert label.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from .constants import FINDINGS, STATES
from .labelling import rule_labels
from .latent_truth import UNMENTIONED, group_interval
from .noise_robust import load_comparison
from .second_look import load_cells

FLOORS = (0.80, 0.90, 0.95)
DEFAULT_FLOOR = 0.90
SCORE = 'image_forward_style'
COMPARISON = 'fused_style'


def percentiles(scores):
    """Share of all studies with a lower score, per finding (N x 12)."""
    scores = np.asarray(scores, float); ordered = np.sort(scores, axis=0)
    return np.stack([np.searchsorted(ordered[:, f], scores[:, f], side='left') for f in range(scores.shape[1])], axis=1) / len(scores)


def prompts_for(states, percentile, floor=DEFAULT_FLOOR):
    """Findings of one study that the report leaves out and the images rank at or above the floor, highest first."""
    states = np.asarray(states); percentile = np.asarray(percentile, float)
    chosen = [f for f in np.argsort(-percentile, kind='stable') if states[f] == UNMENTIONED and percentile[f] >= floor]
    return [dict(finding=FINDINGS[f], image_share_scored_lower=float(percentile[f])) for f in chosen]


def read_report(report, url=None, model=None):
    """Four states per finding: the rule labeller, or the local language model when an endpoint is given."""
    if not report or not report.strip():
        raise ValueError('The report is empty')
    if url:
        from .labelling import label_local
        labelled, _ = label_local(report, url, model)
        return {name: dict(state=labelled[name]['state'], evidence=labelled[name]['evidence']) for name in FINDINGS}, 'local_llm'
    return {name: dict(state=item['state'], evidence=item['evidence']) for name, item in rule_labels(report).items()}, 'rules'


def assist(root, study_id, report=None, floor=DEFAULT_FLOOR, url=None, model=None):
    """States of the given report (or the stored states when no report is given) and the prompts for this study."""
    if not 0.5 <= floor < 1:
        raise ValueError('The percentile floor must be at least 0.5 and below 1')
    cells = load_cells(root); index = np.flatnonzero(cells['study_ids'] == study_id)
    if not len(index):
        raise ValueError('This study has no saved image scores')
    row = int(index[0]); percentile = percentiles(cells[SCORE])[row]
    if report is None:
        states = cells['states'][row]; reader = 'stored'; findings = [dict(finding=name, state=STATES[states[f]], evidence=[]) for f, name in enumerate(FINDINGS)]
    else:
        read, reader = read_report(report, url, model); states = np.asarray([STATES.index(read[name]['state']) for name in FINDINGS])
        findings = [dict(finding=name, **read[name]) for name in FINDINGS]
    for f, item in enumerate(findings):
        item['image_share_scored_lower'] = float(percentile[f])
    replay = Path(root) / 'report_assistant.json'
    return dict(study_id=study_id, expert_read=bool(cells['expert'][row]), language=str(cells['languages'][row]), reader=reader, floor=floor,
                findings=findings, prompts=prompts_for(states, percentile, floor),
                replay=json.loads(replay.read_text()) if replay.exists() else None,
                note='A prompt is a reminder to look again, not a finding. It appears when the report does not mention a finding and the image model '
                     'scores that finding higher than the stated share of all studies. Research use only.')


def _replay(gold, states, percentile, groups, floor, iterations):
    unmentioned = states == UNMENTIONED; prompted = unmentioned & (percentile >= floor); present = gold == 1
    chance = float(present[unmentioned].mean())

    def lift(index):
        chosen = prompted[index]; eligible = unmentioned[index]
        return float(present[index][chosen].mean() - present[index][eligible].mean()) if chosen.any() and eligible.any() else None
    hits = int((prompted & present).sum()); missed = int((unmentioned & present).sum())
    return dict(floor=floor, prompts=int(prompted.sum()), truly_present=hits, share_truly_present=float(hits / prompted.sum()) if prompted.any() else None,
                chance=chance, share_of_missed_findings_prompted=float(hits / missed) if missed else None, missed_findings=missed,
                prompts_per_study=float(prompted.sum() / len(gold)), studies_with_a_prompt=int(prompted.any(1).sum()),
                minus_chance_interval=group_interval(lift, groups, iterations) if iterations else None,
                per_finding=[dict(finding=name, unmentioned=int(unmentioned[:, f].sum()), missed=int((unmentioned & present)[:, f].sum()),
                                  prompts=int(prompted[:, f].sum()), truly_present=int((prompted & present)[:, f].sum()))
                             for f, name in enumerate(FINDINGS)])


def run_replay(source_root, output_root, iterations=1000, log=print):
    """Replay the prompt rule on the expert studies and save how often a prompt is a truly missed finding."""
    source_root, output_root = Path(source_root), Path(output_root); data = load_comparison(source_root)
    with np.load(output_root / 'cells.npz', allow_pickle=False) as saved:
        cells = {name: saved[name] for name in ('study_ids', 'states', 'expert', SCORE, COMPARISON)}
    if cells['study_ids'].tolist() != list(data['ids']):
        raise ValueError('Saved scores do not match the experiment; run latent-truth first')
    expert = cells['expert']; gold = data['gold'][expert]; states = cells['states'][expert]
    scores = {name: percentiles(cells[name])[expert] for name in (SCORE, COMPARISON)}
    result = dict(source_experiment=source_root.name, amendment='kneews-amendment-010', expert_studies=int(expert.sum()), studies_ranked=int(len(expert)),
                  score=SCORE, default_floor=DEFAULT_FLOOR, bootstrap_iterations=iterations,
                  floors=[_replay(gold, states, scores[SCORE], data['groups'], floor, iterations) for floor in FLOORS],
                  comparison={COMPARISON: [{k: v for k, v in _replay(gold, states, scores[COMPARISON], data['groups'], floor, 0).items() if k != 'per_finding'}
                                           for floor in FLOORS]},
                  module_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  note='Chance is the share of all unmentioned expert cells that are truly present: what a prompt on a random unmentioned finding would give. '
                       'Cells are pooled over findings, so part of the gain is knowing which findings are left out often. The replay uses the stored '
                       'language-model reading of each report. Per-finding counts are small.')
    (output_root / 'report_assistant.json').write_text(json.dumps(result, indent=1, allow_nan=False))
    for row in result['floors']:
        log(json.dumps({k: row[k] for k in ('floor', 'prompts', 'truly_present', 'share_truly_present', 'chance', 'minus_chance_interval')}))
    return result
