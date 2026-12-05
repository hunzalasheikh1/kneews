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
                         per_seed_macro_auc=[s['macro_auc'] for s in entry['per_seed']],
                         pooled_minus_baseline=_interval(entry['pooled_minus_baseline_ensemble'])))
    return dict(available=True, rows=rows, seeds=saved['seeds'], epochs=saved['epochs'], expert_studies=saved['expert_studies'],
                independent_groups=saved['independent_groups'], protocol=saved['protocol'],
                control_max_difference=saved['control']['max_abs_prediction_difference'],
                reference={arm: _metrics(value['seed_ensemble']) for arm, value in saved['reference'].items()})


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


def summarize(artifact_root, experiment_id):
    root = Path(artifact_root)
    return dict(experiment_id=experiment_id,
                baselines=baselines(_load(root / 'sota_baselines' / experiment_id / 'results.json')),
                depth=depth(_load(root / 'depth' / experiment_id / 'results.json')),
                external=external(_load(root / 'external' / 'kneemri' / 'results.json')),
                status='Post-outcome exploratory extensions (AMENDMENT-007). The registered primary comparison is unchanged.')
