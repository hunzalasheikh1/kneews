"""Explanations by occlusion: which sequences and which slices a prediction depends on (AMENDMENT-008).

The head pools six sequence slots with one attention weight per slot, shared by all twelve
findings, so attention alone cannot say which sequence matters for which finding. Occlusion
can: hide one slot and measure how each finding's probability moves. The same idea one level
down scores each sampled slice position by substituting its embedding for the slice average.

Three uses share these functions:
- `explain_study`: the per-study explanation shown in the Clinical screen;
- `sequence_ablation`: the population study on the internal expert studies;
- `slice_evidence`: a check of the slice scores against the radiologist-marked ACL region
  that ships with the external KneeMRI dataset.

Occlusion describes the model, not the anatomy, and single-slice substitution is outside the
distribution the heads were trained on. The results are exploratory explanations.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from .constants import FINDINGS
from .external_validation import (ACL, PRIMARY_FIELD_MM, SAGITTAL_FLUID_SLOT, auc, checkpoint_sets, load_head, load_volume,
                                  read_metadata, sagittal_image)
from .imaging import sample_25d, sample_indices
from .training import predict

PLANES = ('Sagittal', 'Coronal', 'Axial')  # same order as features.PLANES; slot = plane * 2 + fluid-sensitive
SLOT_NAMES = tuple(f'{plane} {kind}' for plane in PLANES for kind in ('non-fluid-sensitive', 'fluid-sensitive'))
ABLATION_ARMS = ('pooled', 'binary')


def ensemble_predictor(models):
    """Mean probability over heads, the aggregation used for a deployed study."""
    def run(x, mask):
        return np.mean([predict(model, np.asarray(x, np.float32), np.asarray(mask, bool)) for model in models], axis=0)
    return run


@torch.inference_mode()
def attention_weights(models, x, mask):
    """Mean attention per slot over heads; one weight per slot, shared by all findings."""
    x = torch.as_tensor(np.asarray(x, np.float32)); mask = torch.as_tensor(np.asarray(mask, bool)); weights = []
    for model in models:
        model.eval(); hidden = model.project(x) + model.slot[None]
        weights.append(torch.softmax(model.attention(hidden).squeeze(-1).masked_fill(~mask, -1e9), dim=1).numpy())
    return np.mean(weights, axis=0)


def sequence_occlusion(run, features, mask):
    """Baseline probabilities and, per available slot, baseline minus the prediction with that slot hidden.

    A positive value means the sequence raises the finding's probability. With a single
    available sequence nothing can be hidden and the list is empty.
    """
    features = np.asarray(features, np.float32); mask = np.asarray(mask, bool)
    if features.ndim != 2 or mask.shape != (6,) or not mask.any():
        raise ValueError('Expected six-slot features with at least one available slot')
    available = np.flatnonzero(mask)
    masks = [mask] + ([np.where(np.arange(6) == slot, False, mask) for slot in available] if len(available) > 1 else [])
    probabilities = run(np.repeat(features[None], len(masks), 0), np.stack(masks))
    return probabilities[0], [dict(slot=int(slot), change=(probabilities[0] - hidden)) for slot, hidden in zip(available, probabilities[1:])]


def slice_scores(run, embeddings, slot):
    """Probabilities when one slot holds a single slice embedding and nothing else is visible: (slices, 12)."""
    embeddings = np.asarray(embeddings, np.float32)
    x = np.zeros((len(embeddings), 6, embeddings.shape[1]), np.float32); x[:, slot] = embeddings
    mask = np.zeros((len(embeddings), 6), bool); mask[:, slot] = True
    return run(x, mask)


def explain_study(models, features, mask, slices=None):
    """Explanation payload for one study: sequence occlusion, attention and per-series slice score profiles."""
    run = ensemble_predictor(models)
    baseline, occluded = sequence_occlusion(run, features, mask)
    attention = attention_weights(models, np.asarray(features)[None], np.asarray(mask)[None])[0]
    sequences = [dict(slot=int(slot), name=SLOT_NAMES[slot], attention=float(attention[slot]),
                      series_id=(slices or {}).get(int(slot), {}).get('series_id')) for slot in np.flatnonzero(mask)]
    for entry in sequences:
        change = next((o['change'] for o in occluded if o['slot'] == entry['slot']), None)
        entry['change_when_hidden'] = None if change is None else {f: float(v) for f, v in zip(FINDINGS, change)}
    profiles = []
    for slot, saved in sorted((slices or {}).items()):
        scores = slice_scores(run, saved['embeddings'], slot)
        profiles.append(dict(slot=int(slot), name=SLOT_NAMES[slot], series_id=saved['series_id'], axis=saved['axis'], positions=saved['indices'],
                             scores={f: [float(v) for v in scores[:, i]] for i, f in enumerate(FINDINGS)},
                             top_position={f: int(saved['indices'][int(scores[:, i].argmax())]) for i, f in enumerate(FINDINGS)}))
    return dict(method='Occlusion on the deployed ensemble', exploratory=True, sequences=sequences, slices=profiles,
                single_sequence=len(sequences) == 1,
                note='Change when hidden is the full-input probability minus the probability with that sequence hidden. '
                     'Slice scores use one slice in place of the slice average. These describe the model, not validated localisation.')


def _finding_auc(gold, predictions):
    values = {finding: auc(gold[:, i], predictions[:, i]) for i, finding in enumerate(FINDINGS)}
    present = [v for v in values.values() if v is not None]
    return dict(per_finding_auc=values, evaluable_findings=len(present), macro_auc=float(np.mean(present)) if len(present) == 12 else None,
                available_macro_auc=float(np.mean(present)) if present else None)


def out_of_fold(heads, features, masks, folds, rows):
    """Seed-ensemble predictions for `rows`, each scored by the heads that did not train on its fold."""
    per_seed = []
    for fold_heads in heads.values():
        p = np.full((len(features), 12), np.nan)
        for fold, path in fold_heads.items():
            held = rows & (folds == fold)
            if held.any():
                p[held] = predict(load_head(path, features.shape[-1]), features[held], masks[held])
        per_seed.append(p[rows])
    return np.mean(per_seed, axis=0)


def sequence_ablation(data, sets, arms=ABLATION_ARMS, iterations=1000):
    """Per-finding AUC on the expert studies with each slot shown alone and with each slot hidden."""
    from .noise_robust import compare
    features, masks, gold, folds, expert = data['features'], data['masks'], data['gold'], data['folds'], data['expert']
    y = gold[expert]; groups = np.asarray(data['groups']); output = {}
    for arm in arms:
        heads = sets[arm]; full = out_of_fold(heads, features, masks, folds, expert)
        models = {fold: [load_head(fold_heads[fold], features.shape[-1]) for fold_heads in heads.values()] for fold in next(iter(heads.values()))}
        attention = np.zeros((int(expert.sum()), 6)); position = np.flatnonzero(expert)
        for fold, fold_models in models.items():
            held = folds[expert] == fold
            if held.any():
                attention[held] = attention_weights(fold_models, features[position[held]], masks[position[held]])
        slots = []
        for slot, name in enumerate(SLOT_NAMES):
            has = expert & masks[:, slot]; entry = dict(slot=slot, name=name, expert_studies_with_slot=int(has.sum()),
                                                        mean_attention_when_present=float(attention[masks[expert][:, slot], slot].mean()) if has.any() else None)
            if has.any():
                alone = np.zeros_like(masks); alone[:, slot] = masks[:, slot]
                keep = masks[expert][:, slot]
                entry['only'] = _finding_auc(gold[has], out_of_fold(heads, features, alone, folds, has))
                entry['full_input_same_studies'] = _finding_auc(y[keep], full[keep])
                hidden = masks.copy(); removable = masks[:, slot] & (masks.sum(1) > 1); hidden[removable, slot] = False
                without = out_of_fold(heads, features, hidden, folds, expert)
                entry['hidden'] = dict(**_finding_auc(y, without), studies_changed=int((removable & expert).sum()))
                if iterations:
                    entry['full_minus_hidden'] = {metric: value['delta_interval'] for metric, value in compare(y, groups, without, full, iterations).items()}
            slots.append(entry)
        output[arm] = dict(full=_finding_auc(y, full), slots=slots)
    return dict(arms=output, expert_studies=int(expert.sum()), slot_names=list(SLOT_NAMES),
                note='Each expert study is scored by heads that did not train on its fold. "Only" uses the expert studies that have the slot; '
                     '"hidden" uses all expert studies and leaves a study unchanged when the slot is absent or is its only sequence.')


def encode_external_slices(rows, volume_dir, encoder, field_of_view_mm=PRIMARY_FIELD_MM, log=print):
    """Per-slice embeddings (volumes, samples, dimension) and the sampled slice indices of every KneeMRI volume."""
    samples = encoder.config['samples']
    embeddings = np.zeros((len(rows), samples, encoder.model.config.hidden_size * 2), np.float32)
    indices = np.zeros((len(rows), samples), int); started = time.time()
    for i, row in enumerate(rows):
        volume = load_volume(Path(volume_dir) / row['volumeFilename'])
        image = sagittal_image(volume, field_of_view_mm)
        embeddings[i] = encoder.encode_slices(sample_25d(image, 'Sagittal', 'unknown', samples=samples, size=encoder.config['size'],
                                                         field_mm=encoder.config['field_mm']))
        indices[i] = sample_indices(volume.shape[0], samples)  # canonical left-right index equals the stored slice index
        if (i + 1) % 100 == 0:
            log(json.dumps(dict(slice_embeddings=i + 1, total=len(rows), elapsed=round(time.time() - started))))
    return embeddings, indices


def cached_external_slices(cache, rows, volume_dir, encoder, log=print):
    cache = Path(cache); ids = [r['volumeFilename'] for r in rows]
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if saved['ids'].tolist() == ids and str(saved['signature']) == encoder.signature:
                return saved["embeddings"], saved["indices"]
    embeddings, indices = encode_external_slices(rows, volume_dir, encoder, log=log)
    temporary = cache.with_suffix('.partial')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, embeddings=embeddings, indices=indices, ids=np.asarray(ids), signature=np.asarray(encoder.signature))
    temporary.replace(cache)
    return embeddings, indices


def _exam_interval(values, clusters, iterations, seed=2026):
    values = np.asarray(values, float); clusters = np.asarray(clusters); unique = np.unique(clusters)
    members = [np.flatnonzero(clusters == c) for c in unique]; rng = np.random.default_rng(seed)
    draws = [values[np.concatenate([members[i] for i in rng.integers(0, len(unique), len(unique))])].mean() for _ in range(iterations)]
    return np.quantile(draws, [.025, .975]).tolist()


def localisation(scores, indices, start, depth, diagnosis, clusters, iterations=1000):
    """Agreement of the top-scoring slice position with the marked slice range [start, start + depth)."""
    scores = np.asarray(scores, float); indices = np.asarray(indices); start = np.asarray(start)[:, None]; end = start + np.asarray(depth)[:, None]
    inside = (indices >= start) & (indices < end)                      # centre slice in the marked range
    overlap = (indices + 1 >= start) & (indices - 1 < end)             # any of the three input slices in it
    top = scores.argmax(1); row = np.arange(len(scores)); centre = (start + end - 1) / 2
    distance = np.abs(indices - centre)
    def summarise(keep):
        result = dict(volumes=int(keep.sum()))
        for name, hits in (('centre_slice', inside), ('any_input_slice', overlap)):
            hit = hits[row, top][keep].astype(float); chance = hits[keep].mean(1)
            result[name] = dict(hit_rate=float(hit.mean()), chance_rate=float(chance.mean()),
                                hit_minus_chance_interval=_exam_interval(hit - chance, clusters[keep], iterations) if iterations else None)
        result['distance_slices'] = dict(top_position=float(distance[row, top][keep].mean()), any_position=float(distance[keep].mean()),
                                         top_minus_any_interval=_exam_interval(distance[row, top][keep] - distance[keep].mean(1), clusters[keep], iterations) if iterations else None)
        return result
    diagnosis = np.asarray(diagnosis); clusters = np.asarray(clusters)
    names = {0: 'healthy', 1: 'partial_injury', 2: 'complete_rupture'}
    return dict(all=summarise(np.ones(len(scores), bool)), by_diagnosis={names[k]: summarise(diagnosis == k) for k in names if (diagnosis == k).any()},
                volumes_without_sampled_position_in_range=int((~inside.any(1)).sum()),
                mean_score_by_position={names[k]: scores[diagnosis == k].mean(0).tolist() for k in names if (diagnosis == k).any()})


def slice_evidence(rows, embeddings, indices, heads, iterations=1000):
    models = [load_head(path, embeddings.shape[-1]) for fold_heads in heads.values() for path in fold_heads.values()]
    run = ensemble_predictor(models)
    scores = np.stack([slice_scores(run, volume, SAGITTAL_FLUID_SLOT)[:, ACL] for volume in embeddings])
    result = localisation(scores, indices, [int(r['roiZ']) for r in rows], [int(r['roiDepth']) for r in rows],
                          [int(r['aclDiagnosis']) for r in rows], [r['examId'] for r in rows], iterations)
    result['note'] = ('The marked region is a wide box around the ACL drawn by the dataset authors. A hit means the highest single-slice ACL score '
                      'falls in the marked slices; chance is the share of sampled positions that do.')
    return result, scores


def run_attribution(source_root, artifact_root, experiment_id, external_root=None, encoder=None, iterations=1000, log=print):
    """Sequence ablation on the internal expert studies and, when an encoder is given, slice evidence on KneeMRI."""
    from .noise_robust import load_comparison
    artifact_root = Path(artifact_root); output = artifact_root / 'attribution' / experiment_id; output.mkdir(parents=True, exist_ok=True)
    sets, _, manifest = checkpoint_sets(artifact_root, experiment_id)
    result = dict(source_experiment=experiment_id, sequence_ablation=sequence_ablation(load_comparison(source_root), sets, iterations=iterations),
                  bootstrap=dict(iterations=iterations, seed=2026), module_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    log(json.dumps(dict(sequence_ablation='done')))
    if encoder is not None:
        if encoder.signature != manifest['feature_signature']:
            raise ValueError('Installed encoder/preprocessing does not match the evaluated experiment')
        external_root = Path(external_root); rows = read_metadata(external_root / 'download' / 'metadata.csv')
        external = artifact_root / 'external' / 'kneemri'
        embeddings, indices = cached_external_slices(external / 'slices-primary.npz', rows, external_root / 'volumes', encoder, log)
        with np.load(external / 'features-primary.npz', allow_pickle=False) as saved:
            control = float(np.abs(embeddings.mean(1) - saved['features']).max())
        evidence, scores = slice_evidence(rows, embeddings, indices, sets['pooled'], iterations)
        evidence['control_max_difference_from_saved_embeddings'] = control
        np.savez_compressed(external / 'slice-scores.npz', scores=scores, indices=indices, ids=np.asarray([r['volumeFilename'] for r in rows]))
        result['slice_evidence'] = evidence
    (output / 'results.json').write_text(json.dumps(result, indent=1))
    return result
