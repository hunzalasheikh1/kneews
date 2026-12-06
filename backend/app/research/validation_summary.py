"""Read model for the Validation screen: saved extension results, trimmed for display.

Nothing is recomputed here. A section that has not been run is reported as unavailable
rather than filled with placeholder numbers.
"""
import json
from pathlib import Path

KEYS = ('macro_auc', 'worst_finding_auc', 'brier', 'ece')


def _load(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def _metrics(entry):
    return {k: entry[k] for k in KEYS}


def _interval(comparison):
    return {metric: value['delta_interval'] for metric, value in comparison.items()}


def baselines(saved):
    if saved is None:
        return dict(available=False)
    rows = []
    for key, entry in saved['baselines'].items():
        rows.append(dict(key=key, name=entry.get('name', 'Binary targets (control rerun)'), reference=entry.get('reference'),
                         params=entry.get('params'), seed_ensemble=_metrics(entry['seed_ensemble']),
                         per_finding_auc=entry['seed_ensemble'].get('per_finding_auc'),
                         per_seed_macro_auc=[s['macro_auc'] for s in entry['per_seed']],
                         pooled_minus_baseline=_interval(entry['pooled_minus_baseline_ensemble'])))
    return dict(available=True, rows=rows, seeds=saved['seeds'], epochs=saved['epochs'], expert_studies=saved['expert_studies'],
                independent_groups=saved['independent_groups'], protocol=saved['protocol'],
                control_max_difference=saved['control']['max_abs_prediction_difference'],
                reference={arm: _metrics(value['seed_ensemble']) for arm, value in saved['reference'].items()},
                reference_per_finding_auc={arm: value['seed_ensemble'].get('per_finding_auc') for arm, value in saved['reference'].items()})


def depth(saved):
    if saved is None:
        return dict(available=False)
    informed = saved['image_informed']
    return dict(available=True, seeds=saved['seeds'],
                reference={arm: _metrics(value['seed_ensemble']) for arm, value in saved['reference'].items()},
                pooling=[dict(pooling=row['pooling'], registered=row['registered'], **_metrics(row['seed_ensemble']))
                         for row in saved['pooling_ablation']['rows']],
                pooling_note=saved['pooling_ablation']['note'],
                efficiency=saved['label_efficiency']['rows'], efficiency_note=saved['label_efficiency']['note'],
                image_informed=dict(seed_ensemble=_metrics(informed['seed_ensemble']),
                                    per_seed=[_metrics(s) for s in informed['per_seed']],
                                    minus_pooled=_interval(informed['image_informed_minus_pooled']),
                                    minus_binary=_interval(informed['image_informed_minus_binary']),
                                    bins=informed['bins'], concentration=informed['concentration'], note=informed['note']))


def external(saved):
    if saved is None:
        return dict(available=False)
    primary = saved['variants']['primary']['outcomes']
    reference = saved['bootstrap']['reference_arm']
    return dict(available=True, dataset=saved['dataset'], finding=saved['finding'], input=saved['input'],
                bootstrap=saved['bootstrap'], outcomes=primary, excluded_arms=saved['excluded_arms'],
                sensitivity=[dict(variant=name, assumed_field_of_view_mm=value['assumed_field_of_view_mm'],
                                  reversed_slices=value['reversed_slices'],
                                  auc={arm: row['auc'] for arm, row in value['outcomes']['any_injury_vs_healthy'].items()
                                       if arm in (reference, 'binary', 'final_pooled')})
                             for name, value in saved['variants'].items()],
                internal_reference=saved['internal_reference'], in_domain_probe=saved['in_domain_probe'],
                literature=saved['literature'], limits=saved['limits'])


def transfer(saved):
    """Operating points and few-label adaptation on the external dataset."""
    if saved is None:
        return dict(available=False)
    return dict(available=True, target=saved['target'], outcome=saved['outcome'], volumes=saved['volumes'], exams=saved['exams'],
                operating_points=saved['operating_points'], adaptation=saved['adaptation'], bootstrap=saved['bootstrap'])


def attribution(saved):
    """Sequence ablation on the expert studies and the slice-evidence check against marked ACL regions."""
    if saved is None:
        return dict(available=False)
    ablation = saved['sequence_ablation']; arms = {}
    for arm, value in ablation['arms'].items():
        slots = []
        for slot in value['slots']:
            row = dict(slot=slot['slot'], name=slot['name'], expert_studies_with_slot=slot['expert_studies_with_slot'],
                       mean_attention_when_present=slot['mean_attention_when_present'])
            if 'only' in slot:
                row.update(only_macro_auc=slot['only']['available_macro_auc'], only_evaluable_findings=slot['only']['evaluable_findings'],
                           only_per_finding_auc=slot['only']['per_finding_auc'],
                           full_same_studies_macro_auc=slot['full_input_same_studies']['available_macro_auc'],
                           hidden_macro_auc=slot['hidden']['macro_auc'], hidden_per_finding_auc=slot['hidden']['per_finding_auc'],
                           studies_changed=slot['hidden']['studies_changed'], full_minus_hidden=slot.get('full_minus_hidden'))
            slots.append(row)
        arms[arm] = dict(full_macro_auc=value['full']['macro_auc'], full_per_finding_auc=value['full']['per_finding_auc'], slots=slots)
    return dict(available=True, expert_studies=ablation['expert_studies'], note=ablation['note'], arms=arms,
                slice_evidence=saved.get('slice_evidence'), bootstrap=saved['bootstrap'])


def encoders(saved):
    if saved is None:
        return dict(available=False)
    return dict(available=True, **{key: saved[key] for key in ('encoders', 'unavailable', 'reference', 'outcomes', 'probe', 'preprocessing',
                                                                'bootstrap', 'limits', 'control_max_difference_from_deployed_embeddings')})


SIMULATION_KEYS = ('truth', 'studies', 'omission_shifts', 'site_spreads', 'expert_sizes', 'replicates', 'methods', 'cells', 'checks', 'note')


def trust(saved, external_check, simulation, recalibration=None, followup=None, simulation_recalibrated=None, worklist_check=None):
    """Latent-truth study of the reliability estimator (AMENDMENT-009): theory check, forward arms, omission detection."""
    if saved is None:
        return dict(available=False)
    arms = []
    for key, entry in saved['arms'].items():
        ensemble = entry['seed_ensemble']
        arms.append(dict(key=key, **_metrics(ensemble), calibration_slope=ensemble['calibration']['slope'],
                         calibration_slope_interval=ensemble.get('calibration_slope_interval'),
                         per_seed_brier=[s['brier'] for s in entry['per_seed']], per_seed_macro_auc=[s['macro_auc'] for s in entry['per_seed']],
                         minus_pooled=_interval(entry['arm_minus_pooled']) if 'arm_minus_pooled' in entry else None,
                         minus_binary=_interval(entry['arm_minus_binary']) if 'arm_minus_binary' in entry else None))
    quality = {name: dict(macro_auc=row['macro_auc'], brier=row['brier'], log_loss=row['log_loss'],
                          minus_registered=_interval(row['score_minus_registered_target']) if 'score_minus_registered_target' in row else None)
               for name, row in saved['target_quality'].items()}
    output = dict(available=True, expert_studies=saved['expert_studies'], independent_groups=saved['independent_groups'], studies=saved['studies'],
                  seeds=saved['seeds'], control=saved['control'], arms=arms, theory=saved['theory'], beyond_report=saved['beyond_report'],
                  target_quality=quality, detection=saved['detection'], atlas=saved['omission_atlas'], estimates=saved['estimates'],
                  site_shortcut=saved['site_shortcut'], reporting_habit=saved['reporting_habit'],
                  external=None, simulation=None, recalibration=None, followup=None, simulation_recalibrated=None, worklist_check=None)
    if external_check is not None:
        output['external'] = dict(outcomes=external_check['outcomes'], operating_points=external_check['operating_points'],
                                  volumes=external_check['volumes'], exams=external_check['exams'], note=external_check['note'])
    if worklist_check is not None:
        from .second_look import verdict
        output['worklist_check'] = {kind: [dict(row, verdict=verdict(row)) for row in worklist_check[kind]] for kind in ('omitted', 'unconfirmed')}
    if followup is not None:
        output['followup'] = dict(note=followup['note'], beyond_report_within_fold=followup['beyond_report_within_fold'], detection=followup['detection'],
                                  target_quality={name: dict(macro_auc=row['macro_auc'], brier=row['brier'], log_loss=row['log_loss'],
                                                             minus_registered=_interval(row['score_minus_registered_target']) if 'score_minus_registered_target' in row else None)
                                                  for name, row in followup['target_quality'].items()})
    if recalibration is not None:
        output['recalibration'] = dict(note=recalibration['note'], arms=[
            dict(key=key, **_metrics(entry['seed_ensemble']), calibration_slope=entry['seed_ensemble']['calibration']['slope'],
                 before=_metrics(entry['before']), fitted_slope=entry['fitted_slope'],
                 minus_pooled=_interval(entry['arm_minus_recalibrated_pooled']) if 'arm_minus_recalibrated_pooled' in entry else None)
            for key, entry in recalibration['arms'].items()])
    if simulation is not None:
        output['simulation'] = {key: simulation[key] for key in SIMULATION_KEYS}
    if simulation_recalibrated is not None:
        output['simulation_recalibrated'] = {key: simulation_recalibrated[key] for key in SIMULATION_KEYS}
    return output


def summarize(artifact_root, experiment_id):
    root = Path(artifact_root)
    return dict(experiment_id=experiment_id,
                baselines=baselines(_load(root / 'sota_baselines' / experiment_id / 'results.json')),
                depth=depth(_load(root / 'depth' / experiment_id / 'results.json')),
                external=external(_load(root / 'external' / 'kneemri' / 'results.json')),
                transfer=transfer(_load(root / 'external' / 'kneemri' / 'transfer.json')),
                attribution=attribution(_load(root / 'attribution' / experiment_id / 'results.json')),
                encoders=encoders(_load(root / 'external' / 'kneemri' / 'encoders.json')),
                trust=trust(_load(root / 'trust_v2' / experiment_id / 'results.json'), _load(root / 'trust_v2' / experiment_id / 'external.json'),
                            _load(root / 'simulation' / experiment_id / 'results.json'), _load(root / 'trust_v2' / experiment_id / 'recalibration.json'),
                            _load(root / 'trust_v2' / experiment_id / 'followup.json'),
                            _load(root / 'simulation' / experiment_id / 'recalibrated' / 'results.json'),
                            _load(root / 'trust_v2' / experiment_id / 'worklist_check.json')),
                status='Post-outcome exploratory extensions (AMENDMENT-007 to AMENDMENT-009). The registered primary comparison is unchanged.')
