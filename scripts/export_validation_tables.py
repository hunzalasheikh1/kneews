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
    t = data.get('trust', dict(available=False))
    if t['available']:
        export_trust(directory, t)
    else:
        print('skipped: label-trust study not run')


TRUST_ARMS = dict(pooled='Pooled reliability (registered, proposed)', binary='Binary report targets (registered)', forward='Latent-truth loss',
                  forward_style='Latent-truth loss + reporting style', pooled_decompressed='Pooled, line divided out',
                  binary_decompressed='Binary, line divided out', oracle='True labels (upper bound)', gce='Generalized cross-entropy',
                  elr='Early-learning regularization', coteaching='Co-teaching')
SCORES = dict(fused_style_recalibrated='Images (recalibrated) + report + reporting style', fused_style='Images + report + reporting style', fused_class_conditional='Images + report', image_forward_style='Images, latent-truth + style head',
              image_forward='Images, latent-truth head', image_pooled='Images, pooled head', image_binary='Images, binary head',
              trust_style='Report + reporting style (no images)', trust_class_conditional='Report state only (Bayes)', registered_target='Registered reliability target',
              language_model_probability='Language-model probability', language_model_or_registered='Language-model probability, else registered',
              binary_report_label='Report read as yes/no', image_forward_style_recalibrated='Images, latent-truth + style head, recalibrated')
VERDICTS = dict(held_up='Held up', weak='Weak', not_held='Did not hold up', too_few='Too few cases', not_checked='Not checked')
better = lambda i, lower: '' if not i else ('Better' if (i[1] < 0 if lower else i[0] > 0) else 'Worse' if (i[0] > 0 if lower else i[1] < 0) else 'No supported difference')
ms = lambda v, d=3: '' if not v else f"{v['mean']:.{d}f} +/- {v['sd']:.{d}f}"


def export_trust(directory, t):
    """Tables of the label-trust study (AMENDMENT-009)."""
    arms = {a['key']: a for a in t['arms']}
    write(directory, 'final_trust_arms.csv', ['Method', 'Macro AUC', 'Brier', 'Calibration error', 'Calibration slope', 'Slope 95% interval',
                                              'Method - pooled (Brier), 95% interval', 'Verdict (Brier)', 'Method - pooled (AUC), 95% interval', 'Verdict (AUC)'],
          [[TRUST_ARMS[k], f3(a['macro_auc']), f"{a['brier']:.4f}", f3(a['ece']), f"{a['calibration_slope']:.2f}", rng(a.get('calibration_slope_interval'), 2),
            'Reference' if not a['minus_pooled'] else rng(a['minus_pooled']['brier'], 4), '' if not a['minus_pooled'] else better(a['minus_pooled']['brier'], True),
            'Reference' if not a['minus_pooled'] else rng(a['minus_pooled']['macro_auc']), '' if not a['minus_pooled'] else better(a['minus_pooled']['macro_auc'], False)]
           for k, a in ((k, arms[k]) for k in TRUST_ARMS if k in arms)])
    theory = t['theory']; line = theory['compression']; agreement = theory['rank_agreement']
    write(directory, 'final_trust_theory_check.csv', ['Finding', 'Stretch A', 'Shift B', 'Rank agreement binary vs pooled', 'Rank agreement same method, new seed'],
          [[r['finding'], f"{r['slope_A']:.2f}", f"{r['offset_B']:.2f}", f3(r['binary_pooled_rank_correlation']), f3(r['same_arm_rank_correlation'])] for r in theory['findings']]
          + [['Mean over findings', '', '', f3(agreement['binary_versus_pooled_mean']), f3(agreement['same_arm_mean'])],
             ['Expert label per unit of pooled output', f3(line['label_on_pooled_prediction_slope']), rng(line['label_on_pooled_prediction_interval'], 2), '', ''],
             ['After dividing the line out', f3(line['label_on_standardised_prediction_slope']), rng(line['label_on_standardised_prediction_interval'], 2), '', '']])
    if t.get('recalibration'):
        write(directory, 'final_trust_recalibration_followup.csv', ['Method', 'Fitted slope (mean)', 'lowest', 'highest', 'Brier before', 'Brier after', 'Calibration error after',
                                                                    'Macro AUC after', 'Method - pooled (Brier), 95% interval', 'Verdict (Brier)'],
              [[TRUST_ARMS[a['key']], f"{a['fitted_slope']['mean']:.2f}", f"{a['fitted_slope']['low']:.2f}", f"{a['fitted_slope']['high']:.2f}", f"{a['before']['brier']:.4f}",
                f"{a['brier']:.4f}", f3(a['ece']), f3(a['macro_auc']), 'Reference' if not a['minus_pooled'] else rng(a['minus_pooled']['brier'], 4),
                '' if not a['minus_pooled'] else better(a['minus_pooled']['brier'], True)] for a in t['recalibration']['arms']])
    beyond = t['beyond_report']
    def stratum(v):
        return ['', '', ''] if v['concordance'] is None else [f3(v['concordance']), rng(v.get('interval'), 2), v['pairs']]
    followup = t.get('followup')
    if followup:
        corrected = followup['beyond_report_within_fold']
        write(directory, 'final_trust_beyond_report_corrected.csv', ['Score', 'All report states: concordance', '95% interval', 'pairs', 'Report silent: concordance', '95% interval', 'pairs',
                                                                     'Report says present: concordance', '95% interval', 'pairs'],
              [[SCORES[k], *stratum(corrected[k]['all_states']), *stratum(corrected[k]['unmentioned']), *stratum(corrected[k]['present'])] for k in SCORES if k in corrected])
    write(directory, 'final_trust_beyond_report_as_declared.csv', ['Score', 'All report states: concordance', '95% interval', 'pairs', 'Report silent: concordance', '95% interval', 'pairs',
                                                       'Report says present: concordance', '95% interval', 'pairs'],
          [[SCORES[k], *stratum(beyond[k]['all_states']), *stratum(beyond[k]['unmentioned']), *stratum(beyond[k]['present'])] for k in SCORES if k in beyond])
    quality = {**t['target_quality'], **(followup['target_quality'] if followup else {})}
    write(directory, 'final_trust_value_quality.csv', ['Value', 'Macro AUC', 'Value - registered (AUC), 95% interval', 'Verdict (AUC)', 'Brier', 'Log loss',
                                                       'Value - registered (Brier), 95% interval', 'Verdict (Brier)'],
          [[SCORES[k], f3(quality[k]['macro_auc']), 'Reference' if not quality[k]['minus_registered'] else rng(quality[k]['minus_registered']['macro_auc']),
            '' if not quality[k]['minus_registered'] else better(quality[k]['minus_registered']['macro_auc'], False), f"{quality[k]['brier']:.4f}", f3(quality[k]['log_loss']),
            'Reference' if not quality[k]['minus_registered'] else rng(quality[k]['minus_registered']['brier'], 4),
            '' if not quality[k]['minus_registered'] else better(quality[k]['minus_registered']['brier'], True)] for k in SCORES if k in quality])
    if t.get('worklist_check'):
        names = dict(omitted='Missed by the report (unmentioned, truly present)', unconfirmed='Stated, truly absent')
        write(directory, 'final_trust_second_look_by_finding.csv', ['List', 'Finding', 'Cells in report-only studies', 'Expert cells', 'True cases', 'True case ranked above a non-case',
                                                                    'Pairs', 'Verdict'],
              [[names[kind], r['finding'], r['report_only_cells'], r['expert_cells'], r['true_cases'], f3(r['concordance']), r['pairs'], VERDICTS[r['verdict']]]
               for kind in names for r in t['worklist_check'][kind]])
    rows = []
    for name, d in (('Missed by the report (unmentioned, truly present)', t['detection']['omitted']), ('Stated, truly absent', t['detection']['unconfirmed'])):
        for key, label in (('fused_style', 'Images + report + reporting style'), ('image_forward_style', 'Images only'), ('registered_target', 'Registered target')):
            rows.append([name, label, d['cells'], d['positives'], *[f"{d['top_hits'][key][size]:.1f}" for size in ('10', '20', '40') if size in d['top_hits'][key]]])
        rows.append([name, 'Chance', d['cells'], d['positives'], *[f"{size * d['base_rate']:.1f}" for size in (10, 20, 40)]])
    write(directory, 'final_trust_second_look_check.csv', ['List', 'Ranked by', 'Expert cells', 'True cases', 'Expected hits in top 10', 'top 20', 'top 40'], rows)
    atlas = t['atlas']; languages = list(dict.fromkeys(r['language'] for r in atlas['rows']))
    cell = {(r['language'], r['finding']): r for r in atlas['rows']}
    write(directory, 'final_trust_omission_atlas.csv', ['Report language', 'Studies', *FINDINGS],
          [[lang, cell[(lang, 'ACL')]['studies'], *[f3(cell[(lang, f)]['model_omission_rate']) for f in FINDINGS]] for lang in languages]
          + [['Experts: unmentioned share of truly present', t['expert_studies'], *[f3(c['expert_omission_rate']) for c in atlas['expert_check']]],
             ['Model on the same expert studies', t['expert_studies'], *[f3(c['model_rate_expert_studies']) for c in atlas['expert_check']]],
             ['Truly present cases behind the expert value', '', *[c['expert_positives'] for c in atlas['expert_check']]]])
    write(directory, 'final_trust_site_reporting_habit.csv', ['Finding', 'Mentioned in all reports', 'Lowest site', 'Median site', 'Highest site', 'Sites with at least 40 studies'],
          [[r['finding'], pct(r['mention_share']), *([pct(v) for v in r['site_range']] if r['site_range'] else ['', '', '']), r['sites']] for r in t['reporting_habit']])
    if t.get('external'):
        out = t['external']['outcomes']
        write(directory, 'final_trust_external_check.csv', ['Outcome', 'Method', 'Scans', 'AUC', '95% interval', 'Pooled - method (AUC), 95% interval'],
              [[outcome.replace('_', ' '), TRUST_ARMS[arm], row['n'], f3(row['auc']), rng(row.get('auc_interval')),
                'Reference' if arm == 'pooled' else rng(row.get('reference_minus_arm_interval'))] for outcome, by_arm in out.items() for arm, row in by_arm.items() if arm in TRUST_ARMS])
    sim = t.get('simulation')
    if sim:
        write(directory, 'final_trust_simulation.csv', ['Omission level', 'Site difference', 'Expert studies', 'Draws', 'Truly present left out', 'Method', 'Macro AUC (mean +/- sd)',
                                                        'Brier (mean +/- sd)', 'Calibration slope (mean +/- sd)'],
              [[c['omission_shift'], c['site_spread'], c['expert_studies'], c['replicates'], pct(c['omission_rate']), TRUST_ARMS[m], ms(v['macro_auc']), ms(v['brier'], 4),
                ms(v['calibration_slope'], 2)] for c in sim['cells'] for m, v in c['methods'].items()])
        checks = sim['checks']; rows = [['S1', 'Largest AUC gap between report-trained methods, no site differences', ms(checks['S1']['auc_range_between_methods'])],
                                        ['S1', 'True labels - binary targets (AUC), no site differences', ms(checks['S1']['oracle_minus_binary_auc'])]]
        for r in checks['S2']['by_site_spread']:
            rows += [['S2', f"Site difference {r['site_spread']}: style - no style (AUC)", ms(r['forward_style_minus_forward_auc'])],
                     ['S2', f"Site difference {r['site_spread']}: style - pooled (AUC)", ms(r['forward_style_minus_pooled_auc'])],
                     ['S2', f"Site difference {r['site_spread']}: style - binary (AUC)", ms(r['forward_style_minus_binary_auc'])]]
        for r in checks['S3']['by_expert_studies']:
            rows += [['S3', f"{r['expert_studies']} expert studies: latent-truth AUC", ms(r.get('forward_macro_auc'))],
                     ['S3', f"{r['expert_studies']} expert studies: latent-truth Brier", ms(r.get('forward_brier'), 4)],
                     ['S3', f"{r['expert_studies']} expert studies: interval coverage of trust estimates", pct(r['interval_coverage']['mean'])]]
        write(directory, 'final_trust_simulation_predictions.csv', ['Prediction', 'What was measured', 'Value (mean +/- sd over draws)'], rows)
    again = t.get('simulation_recalibrated')
    if again:
        name = lambda m: TRUST_ARMS[m.replace('_recalibrated', '')] + (', recalibrated' if m.endswith('_recalibrated') else '')
        write(directory, 'final_trust_simulation_recalibrated.csv', ['Omission level', 'Site difference', 'Expert studies', 'Draws', 'Method', 'Macro AUC (mean +/- sd)',
                                                                     'Brier (mean +/- sd)', 'Calibration slope (mean +/- sd)'],
              [[c['omission_shift'], c['site_spread'], c['expert_studies'], c['replicates'], name(m), ms(v['macro_auc']), ms(v['brier'], 4), ms(v['calibration_slope'], 2)]
               for c in again['cells'] for m, v in c['methods'].items()])
        check = again['checks'].get('R')
        if check:
            write(directory, 'final_trust_simulation_followup.csv', ['Site difference', 'Style - pooled (AUC), both recalibrated', 'Draws where style ranks better',
                                                                     'Style - pooled (Brier), both recalibrated', 'Change in Brier from recalibration: style', 'pooled'],
                  [[r['site_spread'], ms(r['style_minus_pooled_auc']), pct(r['share_of_draws_style_ranks_better']), ms(r['style_minus_pooled_brier'], 4),
                    ms(r['style_change_in_brier'], 4), ms(r['pooled_change_in_brier'], 4)] for r in check['by_site_spread']])


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    export(sys.argv[1], Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / 'Report-Pack-for-Aimal' / '3_Results_Tables')
