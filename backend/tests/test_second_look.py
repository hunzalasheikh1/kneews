import numpy as np
import pytest

from app.research import latent_truth as lt
from app.research import second_look as sl
from test_latent_truth import make_experiment


def test_worklist_ranks_report_only_cells_and_never_lists_expert_studies(tmp_path):
    root, _ = make_experiment(tmp_path); output = tmp_path / 'out'
    lt.run_latent_truth(root, output, iterations=5)
    cells = np.load(output / 'cells.npz')
    listed = sl.worklist(output, 'omitted', limit=15)
    assert len(listed['rows']) == 15 and listed['eligible_cells'] == int(((cells['states'] == 3) & ~cells['expert'][:, None]).sum())
    scores = [r['probability_present'] for r in listed['rows']]
    assert scores == sorted(scores, reverse=True) and all(r['report_state'] == 'unmentioned' for r in listed['rows'])
    expert_ids = set(cells['study_ids'][cells['expert']].tolist())
    assert not expert_ids & {r['study_id'] for r in listed['rows']}
    assert listed['expert_check']['cells'] > 0 and set(listed['expert_check']['top_hits']) == {'fused_style', 'registered_target'}
    declared = listed['expert_check']['within_state_concordance']['pairs']
    lt.followup_study(root, output, iterations=0, log=lambda _: None)   # once the corrected grouping exists it is the one shown
    assert sl.worklist(output, 'omitted', limit=1)['expert_check']['within_state_concordance']['pairs'] < declared
    assert [r['rank'] for r in listed['rows']] == list(range(1, 16)) and listed['finding_check'] is None
    lt.worklist_check(root, output)
    check = sl.worklist(output, 'omitted', limit=1)['finding_check']
    assert [c['finding'] for c in check] == list(sl.FINDINGS) and sum(c['expert_cells'] for c in check) == listed['expert_check']['cells']
    assert sum(c['true_cases'] for c in check) == listed['expert_check']['positives']
    assert sum(c['report_only_cells'] for c in check) == listed['eligible_cells']
    assert all(c['verdict'] == sl.verdict(c) for c in check)
    restricted = sl.worklist(output, 'omitted', limit=200, checked_only=True)
    assert {r['finding'] for r in restricted['rows']} <= set(restricted['held_up'])
    assert restricted['eligible_cells'] == sum(c['report_only_cells'] for c in check if c['verdict'] == 'held_up')
    row = listed['rows'][0]; study = cells['study_ids'].tolist().index(row['study_id']); f = sl.FINDINGS.index(row['finding'])
    assert row['probability_present'] == pytest.approx(float(cells['fused_style'][study, f]))
    assert row['image_share_scored_lower'] == pytest.approx(float((cells['image_forward_style'][:, f] < cells['image_forward_style'][study, f]).mean()))
    assert row['other_findings_mentioned'] == int((cells['states'][study] != 3).sum())   # the flagged finding itself is unmentioned
    # The mirror list: findings a report states that the model does not support, least supported first.
    unconfirmed = sl.worklist(output, 'unconfirmed', finding='ACL', language='en', limit=5)
    assert all(r['finding'] == 'ACL' and r['language'] == 'en' and r['report_state'] == 'present' for r in unconfirmed['rows'])
    low = [r['probability_present'] for r in unconfirmed['rows']]; assert low == sorted(low)
    with pytest.raises(ValueError, match='kind'):
        sl.worklist(output, 'other')
    with pytest.raises(ValueError, match='finding'):
        sl.worklist(output, 'omitted', finding='Elbow')


def test_verdict_needs_ten_pairs_before_judging():
    assert sl.verdict(dict(pairs=0, concordance=None)) == 'not_checked' and sl.verdict(dict(pairs=9, concordance=1.0)) == 'too_few'
    assert [sl.verdict(dict(pairs=20, concordance=c)) for c in (0.7, 0.6, 0.55, 0.3)] == ['held_up', 'weak', 'not_held', 'not_held']
