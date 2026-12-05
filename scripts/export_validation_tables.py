"""Write the post-defence extension results as CSV tables for the report.

Reads the saved result files only; nothing is recomputed. A study that has not been run is
skipped and named on the console instead of being written with placeholder numbers.

    PYTHONPATH=backend .venv312/bin/python scripts/export_validation_tables.py <experiment-id> [output-dir]
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))
from app.config import settings  # noqa: E402
from app.research.validation_summary import summarize  # noqa: E402

FINDINGS = ['ACL', 'MCL', 'Medial Meniscus', 'Lateral Meniscus', 'Medial OA', 'Lateral OA', 'PF OA', 'Effusion', 'Synovitis', "Baker's",
            'Contusion', 'Fracture']
ARMS = dict(pooled='Pooled reliability (proposed)', binary='Binary report targets', masked='Masked targets', reserve='Gold-free reserve',
            final_pooled='Final all-study pooled model', label_smoothing='Label smoothing', bootstrap_hard='Hard bootstrapping',
            gce='Generalized cross-entropy', sce='Symmetric cross-entropy', coteaching='Co-teaching', elr='Early-learning regularization',
            asl='Asymmetric loss')
f3 = lambda v: '' if v is None else f'{v:.3f}'
pct = lambda v: '' if v is None else f'{100 * v:.0f}%'
rng = lambda i, d=3: '' if not i else f'[{i[0]:.{d}f}, {i[1]:.{d}f}]'
spread = lambda v: '' if not v else f"{v['mean']:.3f} ({v['low']:.2f}-{v['high']:.2f})"


def supported(interval, positive, negative):
    if not interval:
        return ''
    return positive if interval[0] > 0 else negative if interval[1] < 0 else 'No supported difference'


def write(directory, name, header, rows):
    with (directory / name).open('w', newline='') as stream:
        writer = csv.writer(stream); writer.writerow(header); writer.writerows(rows)
    print(f'wrote {name} ({len(rows)} rows)')


def export(experiment_id, directory):
    directory.mkdir(parents=True, exist_ok=True); data = summarize(settings.artifact_root, experiment_id)
    b = data['baselines']
    if b['available']:
        rows = [[ARMS['pooled'], 'This project', *[f3(b['reference']['pooled'][k]) for k in ('macro_auc', 'worst_finding_auc', 'brier', 'ece')], 'Reference', 'Reference']]
        for r in b['rows']:
            m = r['seed_ensemble']
            rows.append([r['name'], r['reference'] or 'Registered baseline', f3(m['macro_auc']), f3(m['worst_finding_auc']), f3(m['brier']), f3(m['ece']),
                         rng(r['pooled_minus_baseline']['brier'], 4) + ' ' + supported(r['pooled_minus_baseline']['brier'], 'Proposed worse', 'Proposed better'),
                         rng(r['pooled_minus_baseline']['macro_auc']) + ' ' + supported(r['pooled_minus_baseline']['macro_auc'], 'Proposed better', 'Proposed worse')])
        write(directory, 'final_sota_baselines.csv', ['Method', 'Source', 'Macro AUC', 'Worst-finding AUC', 'Brier', 'ECE', 'Proposed - method (Brier), 95% interval',
                                                      'Proposed - method (AUC), 95% interval'], rows)
        per = [(ARMS['pooled'], b['reference_per_finding_auc']['pooled']), (ARMS['binary'], b['reference_per_finding_auc']['binary'])] + \
              [(r['name'], r['per_finding_auc']) for r in b['rows'] if r['key'] != 'bce_control']
        write(directory, 'final_sota_per_finding_auc.csv', ['Method', *FINDINGS], [[name, *[f3(v.get(f)) for f in FINDINGS]] for name, v in per if v])
    else:
        print('skipped: baselines not run')
    d = data['depth']
    if d['available']:
        write(directory, 'final_depth_pooling_ablation.csv', ['Pooling strength', 'Registered', 'Macro AUC', 'Worst-finding AUC', 'Brier', 'ECE'],
              [[r['pooling'], 'yes' if r['registered'] else '', f3(r['macro_auc']), f3(r['worst_finding_auc']), f3(r['brier']), f3(r['ece'])] for r in d['pooling']])
        write(directory, 'final_depth_label_efficiency.csv', ['Expert studies used for reliability', 'Macro AUC (mean +/- sd)', 'Brier (mean +/- sd)', 'ECE (mean +/- sd)'],
              [[r['expert_studies_for_reliability'], *[f"{r[k]['mean']:.3f} +/- {r[k]['sd']:.3f}" for k in ('macro_auc', 'brier', 'ece')]] for r in d['efficiency']])
        i = d['image_informed']
        write(directory, 'final_depth_image_informed.csv', ['Method', 'Macro AUC', 'Worst-finding AUC', 'Brier', 'ECE', 'Brier difference from pooled, 95% interval',
                                                           'AUC difference from pooled, 95% interval'],
              [['Image-informed pooled reliability', *[f3(i['seed_ensemble'][k]) for k in ('macro_auc', 'worst_finding_auc', 'brier', 'ece')],
                rng(i['minus_pooled']['brier'], 4), rng(i['minus_pooled']['macro_auc'])],
               *[[ARMS[a], *[f3(d['reference'][a][k]) for k in ('macro_auc', 'worst_finding_auc', 'brier', 'ece')], '', ''] for a in ('pooled', 'binary')]])
    else:
        print('skipped: depth studies not run')
    e = data['external']
    if e['available']:
        rows = []
        for outcome, arms in e['outcomes'].items():
            for arm, m in sorted(arms.items(), key=lambda kv: -kv[1]['auc']):
                if arm == 'bce_control':
                    continue
                rows.append([outcome.replace('_', ' '), ARMS.get(arm, arm), m['n'], m['positives'], f3(m['auc']), rng(m.get('auc_interval')),
                             '' if arm == 'pooled' else rng(m.get('reference_minus_arm_interval')), f3(m['brier']), f3(m['ece']),
                             f3(m['sensitivity_at_half']), f3(m['specificity_at_half'])])
        write(directory, 'final_external_kneemri.csv', ['Outcome', 'Method', 'Volumes', 'Positives', 'AUC', 'AUC 95% interval', 'Proposed - method (AUC)', 'Brier', 'ECE',
                                                        'Sensitivity at 0.5', 'Specificity at 0.5'], rows)
        ref = e['internal_reference']['arms']['pooled']; probe = e['in_domain_probe']; ext = e['outcomes']['any_injury_vs_healthy']['pooled']
        write(directory, 'final_external_context.csv', ['Setting', 'Volumes', 'ACL AUC', '95% interval'],
              [['Internal expert studies, all sequences', ref['all_sequences']['n'], f3(ref['all_sequences']['auc']), rng(ref['all_sequences'].get('auc_interval'))],
               ['Internal expert studies, one sequence', ref['single_sequence']['n'], f3(ref['single_sequence']['auc']), rng(ref['single_sequence'].get('auc_interval'))],
               ['External (KneeMRI), zero-shot, one sequence', ext['n'], f3(ext['auc']), rng(ext.get('auc_interval'))],
               ['External, supervised probe on the same frozen features', probe['n'], f3(probe['auc']), rng(probe.get('auc_interval'))],
               *[[f"Published: {l['source']} - {l['setting']}", '', f3(l['auc']), rng(l['interval'])] for l in e['literature']]])
    else:
        print('skipped: external validation not run')
    t = data['transfer']
    if t['available']:
        rows = []
        for arm in ('pooled', 'binary'):
            p = t['operating_points'][arm]; name = ARMS[arm]
            rows.append(['Fixed 0.5', name, '0.50', pct(p['at_half']['sensitivity']), pct(p['at_half']['specificity'])])
            a = p['internal_threshold']['applied_externally']
            rows.append(['Set on internal expert studies (90% specificity there)', name, f"{a['threshold']:.2f}", pct(a['sensitivity']), pct(a['specificity'])])
            rows.append(['Best at 90% specificity (external ROC)', name, '', f"{pct(p['ranking']['sensitivity_at_target_specificity'])} {rng(p['ranking']['sensitivity_interval'], 2)}", '90%'])
        write(directory, 'final_external_operating_points.csv', ['Threshold rule', 'Method', 'Threshold', 'Sensitivity', 'Specificity'], rows)
        write(directory, 'final_external_few_label_adaptation.csv',
              ['Labelled external exams', 'Zero-shot AUC', 'Recalibrated AUC', 'Proposed outputs + labels AUC', 'Binary outputs + labels AUC', 'From scratch AUC',
               'Proposed - scratch (AUC)', 'Share of draws proposed higher', 'Threshold from these exams: sensitivity', 'specificity'],
              [[r['labelled_exams'], *[spread(r['methods'][m]['auc']) for m in ('zero_shot', 'recalibrated', 'kneews_outputs', 'binary_outputs', 'from_scratch')],
                spread(r['kneews_minus_scratch_auc']), pct(r['kneews_minus_scratch_auc']['share_of_draws_kneews_higher']),
                pct(r['calibrated_threshold']['sensitivity']['mean']), pct(r['calibrated_threshold']['specificity']['mean'])] for r in t['adaptation']['rows']])
    else:
        print('skipped: transfer studies not run')
    a = data['attribution']
    if a['available']:
        rows = []
        for arm, value in a['arms'].items():
            for s in value['slots']:
                interval = (s.get('full_minus_hidden') or {}).get('macro_auc')
                rows.append([ARMS[arm], s['name'], s['expert_studies_with_slot'], pct(s['mean_attention_when_present']), f3(s.get('only_macro_auc')),
                             f3(s.get('hidden_macro_auc')), f3(value['full_macro_auc']), rng(interval), supported(interval, 'Sequence matters', 'Better without it')])
        write(directory, 'final_sequence_ablation.csv', ['Method', 'Sequence', 'Expert studies with it', 'Mean attention', 'Macro AUC with only this sequence',
                                                         'Macro AUC with it hidden', 'Macro AUC with all sequences', 'All - hidden (AUC), 95% interval', 'Verdict'], rows)
        pooled = a['arms']['pooled']
        write(directory, 'final_sequence_only_per_finding_auc.csv', ['Finding', *[s['name'] for s in pooled['slots']], 'All sequences'],
              [[f, *[f3((s.get('only_per_finding_auc') or {}).get(f)) for s in pooled['slots']], f3(pooled['full_per_finding_auc'][f])] for f in FINDINGS])
        if a['slice_evidence']:
            ev = a['slice_evidence']; groups = [('All volumes', ev['all']), *[(k.replace('_', ' ').capitalize(), v) for k, v in ev['by_diagnosis'].items()]]
            write(directory, 'final_slice_evidence_negative.csv', ['Group', 'Volumes', 'Top slice inside marked ACL region', 'Chance rate', 'Hit - chance, 95% interval',
                                                                   'Slices from region centre: top position', 'average position'],
                  [[name, v['volumes'], pct(v['centre_slice']['hit_rate']), pct(v['centre_slice']['chance_rate']), rng(v['centre_slice']['hit_minus_chance_interval']),
                    f"{v['distance_slices']['top_position']:.1f}", f"{v['distance_slices']['any_position']:.1f}"] for name, v in groups])
    else:
        print('skipped: attribution studies not run')
    n = data['encoders']
    if n['available']:
        anyi = n['outcomes']['any_injury_vs_healthy']; rupture = n['outcomes']['complete_rupture_vs_healthy']
        write(directory, 'final_encoder_benchmark.csv', ['Encoder', 'Pretraining', 'Feature size', 'Any ACL injury AUC', '95% interval', 'Deployed - encoder (AUC), 95% interval',
                                                         'Verdict', 'Complete rupture AUC', '95% interval'],
              [[v['name'], v['pretraining'], v['embedding_dimension'], f3(anyi[k]['auc']), rng(anyi[k].get('auc_interval')),
                'Reference' if k == n['reference'] else rng(anyi[k].get('reference_minus_arm_interval')),
                '' if k == n['reference'] else supported(anyi[k].get('reference_minus_arm_interval'), 'Worse than deployed', 'Better than deployed'),
                f3(rupture[k]['auc']), rng(rupture[k].get('auc_interval'))] for k, v in n['encoders'].items()])
    else:
        print('skipped: encoder benchmark not run')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    export(sys.argv[1], Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / 'Report-Pack-for-Aimal' / '3_Results_Tables')
