"""External validation of the ACL output on the public KneeMRI dataset (Rijeka, Croatia).

KneeMRI (Stajduhar et al., 2017; doi:10.5281/zenodo.14789903; CC BY-NC-ND 4.0) holds 917
sagittal proton-density fat-suppressed knee volumes from one Siemens 1.5T scanner, each
labelled by radiologists as ACL healthy, partially injured or completely ruptured. No
KneeWS model, label or hyperparameter was derived from it, so every saved head can be
evaluated on it without leakage.

What this can and cannot show: it tests one finding (ACL) from one sequence per exam,
whereas the heads were trained on three to six sequences per study. The single-sequence
internal reference below separates that input restriction from the change of hospital.
The dataset ships without voxel spacing, so the in-plane field of view is an assumption
that is fixed in advance and varied in a sensitivity analysis.
"""
import csv
import hashlib
import json
import pickle
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .constants import FINDINGS
from .imaging import sample_25d
from .metrics import expected_calibration_error
from .training import SlotHead, predict

ACL = FINDINGS.index('ACL')
SAGITTAL_FLUID_SLOT = 1  # plane index 0 (sagittal) * 2 + fluid-sensitive 1, as in features.FrozenEncoder.study
PRIMARY_FIELD_MM = 160.0
SENSITIVITY_FIELDS_MM = (140.0, 180.0)
OUTCOMES = {'any_injury_vs_healthy': ((1, 2), (0,)), 'complete_rupture_vs_healthy': ((2,), (0,)),
            'partial_injury_vs_healthy': ((1,), (0,))}
LITERATURE = [
    dict(source='Bien et al., PLoS Medicine 2018 (MRNet)', setting='Trained on Stanford data, no retraining, 183-exam split of KneeMRI',
         auc=0.824, interval=[0.757, 0.892], comparable='Closest protocol: zero-shot transfer, but a supervised single-task ACL network'),
    dict(source='Bien et al., PLoS Medicine 2018 (MRNet)', setting='Retrained on KneeMRI', auc=0.911, interval=[0.864, 0.958],
         comparable='In-domain supervised; compare with the in-domain probe, not with zero-shot transfer'),
    dict(source='Stajduhar et al., CMPB 2017', setting='HOG + SVM, 10-fold cross-validation on KneeMRI', auc=0.894, interval=None,
         comparable='In-domain supervised with a manually drawn region of interest'),
]
_ALLOWED_GLOBALS = {('numpy.core.multiarray', '_reconstruct'), ('numpy._core.multiarray', '_reconstruct'),
                    ('numpy', 'ndarray'), ('numpy', 'dtype'), ('_codecs', 'encode')}


class _ArrayOnlyUnpickler(pickle.Unpickler):
    """The volumes are distributed as pickles; only allow what a numpy array needs."""
    def find_class(self, module, name):
        if (module, name) not in _ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(f'Refusing to load {module}.{name} from a downloaded volume')
        return super().find_class(module, name)


def load_volume(path):
    with open(path, 'rb') as stream:
        volume = _ArrayOnlyUnpickler(stream, encoding='latin1').load()
    if not isinstance(volume, np.ndarray) or volume.ndim != 3 or volume.dtype.kind not in 'ui':
        raise ValueError('Expected a three-dimensional integer volume')
    if min(volume.shape) < 3 or volume.size > 64_000_000:
        raise ValueError('Volume shape outside the supported range')
    return volume


def sagittal_image(volume, field_of_view_mm=PRIMARY_FIELD_MM, slice_mm=3.0, reverse_slices=False):
    """Wrap a (slice, row, column) sagittal stack as a canonical image.

    Rows run superior to inferior and columns anterior to posterior, the layout confirmed on the
    distributed example volume. The longer in-plane side is assumed to span `field_of_view_mm`.
    Slice spacing and slice direction do not affect the features beyond the order of the three
    adjacent slices in one input, because slice embeddings are averaged.
    """
    if field_of_view_mm <= 0 or slice_mm <= 0:
        raise ValueError('Invalid assumed geometry')
    volume = np.asarray(volume, np.float32)
    if reverse_slices:
        volume = volume[::-1]
    pixel = field_of_view_mm / max(volume.shape[1:])
    affine = np.zeros((4, 4)); affine[3, 3] = 1
    affine[0, 0] = slice_mm      # slice index -> left/right
    affine[2, 1] = -pixel        # row index   -> superior to inferior
    affine[1, 2] = -pixel        # column index-> anterior to posterior
    return nib.as_closest_canonical(nib.Nifti1Image(volume, affine))


def read_metadata(path):
    rows = list(csv.DictReader(open(path, newline='')))
    if not rows or any(r['aclDiagnosis'] not in ('0', '1', '2') for r in rows):
        raise ValueError('Unexpected KneeMRI metadata')
    if len({r['volumeFilename'] for r in rows}) != len(rows):
        raise ValueError('Volume filenames must be unique')
    return rows


def encode_volumes(rows, volume_dir, encoder, field_of_view_mm, reverse_slices=False, log=print):
    features = np.zeros((len(rows), encoder.model.config.hidden_size * 2), np.float32)
    started = time.time()
    for i, row in enumerate(rows):
        image = sagittal_image(load_volume(Path(volume_dir) / row['volumeFilename']), field_of_view_mm, reverse_slices=reverse_slices)
        features[i] = encoder.encode(sample_25d(image, 'Sagittal', 'unknown', samples=encoder.config['samples'],
                                                size=encoder.config['size'], field_mm=encoder.config['field_mm']))
        if (i + 1) % 100 == 0:
            log(json.dumps(dict(encoded=i + 1, total=len(rows), field_of_view_mm=field_of_view_mm, elapsed=round(time.time() - started))))
    if not np.isfinite(features).all():
        raise ValueError('Non-finite external features')
    return features


def cached_features(cache, rows, volume_dir, encoder, field_of_view_mm, reverse_slices=False, log=print):
    cache = Path(cache); ids = [r['volumeFilename'] for r in rows]
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if saved['ids'].tolist() == ids and str(saved['signature']) == encoder.signature:
                return saved['features']
    features = encode_volumes(rows, volume_dir, encoder, field_of_view_mm, reverse_slices, log)
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix('.partial')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, features=features, ids=np.asarray(ids), signature=np.asarray(encoder.signature))
    temporary.replace(cache)
    return features


def single_slot_inputs(features):
    """Place one sagittal fluid-sensitive embedding per exam into the six-slot head input."""
    x = np.zeros((len(features), 6, features.shape[1]), np.float32); x[:, SAGITTAL_FLUID_SLOT] = features
    mask = np.zeros((len(features), 6), bool); mask[:, SAGITTAL_FLUID_SLOT] = True
    return x, mask


def load_head(path, dimension):
    model = SlotHead(dimension)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model


def checkpoint_sets(artifact_root, experiment_id):
    """Saved heads per arm as {arm: {seed: {fold: path}}}; the final model has one head per seed."""
    artifact_root = Path(artifact_root); root = artifact_root / 'experiments' / experiment_id
    manifest = json.loads((root / 'manifest.json').read_text())
    folds = sorted({r['fold'] for r in manifest['folds'] if r['is_gold']})
    sets = {}; excluded = {}
    for arm in manifest['arms']:
        if arm == 'llm_probability':
            excluded[arm] = 'Saved heads were trained on the ambiguous probability field (AMENDMENT-006); the corrected rerun did not save heads'
            continue
        sets[arm] = {seed: {fold: root / f'{arm}-seed{seed}-fold{fold}.pt' for fold in folds} for seed in manifest['seeds']}
    baselines = artifact_root / 'sota_baselines' / experiment_id
    if (baselines / 'results.json').exists():
        saved = json.loads((baselines / 'results.json').read_text())
        for arm in saved['baselines']:
            sets[arm] = {seed: {fold: baselines / f'{arm}-seed{seed}-fold{fold}.pt' for fold in folds} for seed in saved['seeds']}
    final = artifact_root / 'final_models' / experiment_id
    if (final / 'status.json').exists() and json.loads((final / 'status.json').read_text()).get('status') == 'completed':
        seeds = json.loads((final / 'manifest.json').read_text())['seeds']
        sets['final_pooled'] = {seed: {'all': final / f'pooled-seed{seed}.pt'} for seed in seeds}
    missing = [str(p) for arm in sets.values() for heads in arm.values() for p in heads.values() if not p.exists()]
    if missing:
        raise ValueError(f'Missing saved heads: {missing[:3]}')
    return sets, excluded, manifest


def ensemble_probabilities(heads, x, mask):
    """Mean over fold heads within a seed, then over seeds: the same rule as application inference."""
    per_seed = [np.mean([predict(load_head(path, x.shape[-1]), x, mask) for path in folds.values()], axis=0) for folds in heads.values()]
    return np.mean(per_seed, axis=0)


def auc(y, p):
    y = np.asarray(y, bool); positives = int(y.sum()); negatives = len(y) - positives
    if not positives or not negatives:
        return None
    return float((rankdata(p)[y].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def describe(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float); called = p >= 0.5
    return dict(n=len(y), positives=int(y.sum()), auc=auc(y, p), brier=float(np.mean((y - p) ** 2)),
                ece=expected_calibration_error(y, p), mean_probability=float(p.mean()), prevalence=float(y.mean()),
                sensitivity_at_half=float(called[y == 1].mean()) if (y == 1).any() else None,
                specificity_at_half=float((~called[y == 0]).mean()) if (y == 0).any() else None)


def cluster_bootstrap(y, probabilities, clusters, reference, iterations=2000, seed=2026):
    """Percentile intervals for each arm's AUC and Brier score and for reference minus arm, resampling exams."""
    y = np.asarray(y, float); clusters = np.asarray(clusters); unique = np.unique(clusters)
    members = [np.flatnonzero(clusters == c) for c in unique]
    rng = np.random.default_rng(seed); draws = {arm: [] for arm in probabilities}
    for _ in range(iterations):
        index = np.concatenate([members[i] for i in rng.integers(0, len(unique), len(unique))])
        values = {arm: (auc(y[index], p[index]), float(np.mean((y[index] - p[index]) ** 2))) for arm, p in probabilities.items()}
        if any(v[0] is None for v in values.values()):
            continue
        for arm, v in values.items():
            draws[arm].append(v)
    output = {}
    for arm, values in draws.items():
        values = np.asarray(values)
        entry = dict(auc_interval=np.quantile(values[:, 0], [.025, .975]).tolist(),
                     brier_interval=np.quantile(values[:, 1], [.025, .975]).tolist(), valid_replicates=len(values))
        if reference in draws and arm != reference:
            difference = np.asarray(draws[reference]) - values
            entry['reference_minus_arm_interval'] = np.quantile(difference[:, 0], [.025, .975]).tolist()
            entry['reference_minus_arm_brier_interval'] = np.quantile(difference[:, 1], [.025, .975]).tolist()
        output[arm] = entry
    return output


def evaluate_outcomes(diagnosis, probabilities, clusters, reference, iterations):
    diagnosis = np.asarray(diagnosis); output = {}
    for name, (positive, negative) in OUTCOMES.items():
        keep = np.isin(diagnosis, positive + negative); y = np.isin(diagnosis[keep], positive).astype(float)
        arms = {arm: describe(y, p[keep]) for arm, p in probabilities.items()}
        if iterations:
            for arm, interval in cluster_bootstrap(y, {a: p[keep] for a, p in probabilities.items()}, clusters[keep], reference, iterations).items():
                arms[arm].update(interval)
        output[name] = arms
    return output


def in_domain_probe(features, diagnosis, clusters, iterations=2000):
    """Supervised reference: logistic regression on the same frozen embeddings, exam-grouped 5-fold CV on KneeMRI."""
    y = (np.asarray(diagnosis) > 0).astype(int); out = np.zeros(len(y))
    for train, held in GroupKFold(5).split(features, y, clusters):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))
        out[held] = model.fit(features[train], y[train]).predict_proba(features[held])[:, 1]
    result = describe(y.astype(float), out)
    if iterations:
        result.update(cluster_bootstrap(y, {'probe': out}, clusters, 'probe', iterations)['probe'])
    result['note'] = 'Uses KneeMRI labels for training; an in-domain ceiling for these embeddings, not external validation'
    return result


def internal_acl_predictions(experiment_root, sets):
    """Out-of-fold ACL probabilities on the internal expert studies, from one sequence and from all sequences.

    Each expert study is scored by the heads whose training excluded its fold, exactly as in the
    registered comparison. Returns labels, leakage groups and {(arm, input): seed-ensemble probabilities}.
    """
    experiment_root = Path(experiment_root)
    manifest = json.loads((experiment_root / 'manifest.json').read_text())
    with np.load(experiment_root / 'training-inputs.npz', allow_pickle=False) as saved:
        features, masks, gold = saved['features'], saved['masks'], saved['gold']
    folds = np.asarray([r['fold'] for r in manifest['folds']]); groups = np.asarray([r['leakage_group'] for r in manifest['folds']])
    usable = np.isfinite(gold).all(1) & masks[:, SAGITTAL_FLUID_SLOT]
    restricted = np.zeros_like(masks); restricted[:, SAGITTAL_FLUID_SLOT] = True
    both = {}
    for arm, heads in sets.items():
        if any('all' in fold_heads for fold_heads in heads.values()):
            continue  # the final model was trained on the expert studies
        for label, mask in (('single_sequence', restricted), ('all_sequences', masks)):
            per_seed = []
            for fold_heads in heads.values():
                p = np.full(len(gold), np.nan)
                for fold, path in fold_heads.items():
                    held = usable & (folds == fold)
                    if held.any():
                        p[held] = predict(load_head(path, features.shape[-1]), features[held], mask[held])[:, ACL]
                per_seed.append(p[usable])
            both[(arm, label)] = np.mean(per_seed, axis=0)
    return gold[usable, ACL], groups[usable], both


def internal_single_sequence_reference(experiment_root, sets, iterations=2000):
    """ACL AUC on the internal expert studies when each head sees only its sagittal fluid-sensitive slot.

    This isolates the effect of restricting the input to one sequence from the change of hospital.
    """
    y, groups, both = internal_acl_predictions(experiment_root, sets)
    output = {}
    for (arm, label), p in both.items():
        entry = describe(y, p)
        if iterations:
            entry.update(cluster_bootstrap(y, {arm: p}, groups, arm, iterations)[arm])
        output.setdefault(arm, {})[label] = entry
    return dict(expert_studies_with_sequence=len(y), arms=output)


def run(external_root, artifact_root, experiment_id, encoder, iterations=2000, log=print):
    external_root = Path(external_root); artifact_root = Path(artifact_root)
    output = artifact_root / 'external' / 'kneemri'; output.mkdir(parents=True, exist_ok=True)
    rows = read_metadata(external_root / 'download' / 'metadata.csv')
    sets, excluded, manifest = checkpoint_sets(artifact_root, experiment_id)
    if encoder.signature != manifest['feature_signature']:
        raise ValueError('Installed encoder/preprocessing does not match the evaluated experiment')
    diagnosis = np.asarray([int(r['aclDiagnosis']) for r in rows]); clusters = np.asarray([r['examId'] for r in rows])
    volume_dir = external_root / 'volumes'
    reference = 'pooled'
    variants = {}
    settings = [('primary', PRIMARY_FIELD_MM, False)] + [(f'field_{int(f)}mm', f, False) for f in SENSITIVITY_FIELDS_MM] + \
               [('reversed_slices', PRIMARY_FIELD_MM, True)]
    primary_features = None
    for name, field, reverse in settings:
        features = cached_features(output / f'features-{name}.npz', rows, volume_dir, encoder, field, reverse, log)
        x, mask = single_slot_inputs(features)
        probabilities = {arm: ensemble_probabilities(heads, x, mask)[:, ACL] for arm, heads in sets.items()}
        primary = name == 'primary'
        variants[name] = dict(assumed_field_of_view_mm=field, reversed_slices=reverse,
                              outcomes=evaluate_outcomes(diagnosis, probabilities, clusters, reference, iterations if primary else 0))
        if primary:
            primary_features = features
            np.savez_compressed(output / 'predictions-primary.npz', ids=np.asarray([r['volumeFilename'] for r in rows]),
                                diagnosis=diagnosis, **{arm: p for arm, p in probabilities.items()})
        log(json.dumps(dict(variant=name, pooled_auc=variants[name]['outcomes']['any_injury_vs_healthy'][reference]['auc'])))
    result = dict(
        dataset=dict(name='KneeMRI', doi='10.5281/zenodo.14789903', licence='CC BY-NC-ND 4.0', volumes=len(rows),
                     exams=len(set(clusters.tolist())), diagnosis_counts={str(k): int((diagnosis == k).sum()) for k in (0, 1, 2)},
                     sequence='Sagittal proton-density fat-suppressed, Siemens Avanto 1.5T, Clinical Hospital Centre Rijeka',
                     metadata_sha256=hashlib.sha256((external_root / 'download' / 'metadata.csv').read_bytes()).hexdigest()),
        source_experiment=experiment_id, feature_signature=encoder.signature, finding='ACL',
        input='One sagittal fluid-sensitive sequence per exam in slot %d; the other five slots are masked' % SAGITTAL_FLUID_SLOT,
        aggregation='Mean over outer-fold heads within a seed, then mean over seeds',
        bootstrap=dict(iterations=iterations, unit='exam', seed=2026, reference_arm=reference),
        excluded_arms=excluded, variants=variants,
        internal_reference=internal_single_sequence_reference(artifact_root / 'experiments' / experiment_id, sets, iterations),
        in_domain_probe=in_domain_probe(primary_features, diagnosis, clusters, iterations),
        literature=LITERATURE,
        limits=['One finding (ACL) from one sequence; the other eleven findings are not externally validated',
                'Voxel spacing is not distributed with KneeMRI; the field of view is an assumption (see variants)',
                'Brier score and calibration error mix model calibration with the different ACL injury prevalence',
                'Literature figures use different test subsets and are context, not a controlled comparison'],
        module_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (output / 'results.json').write_text(json.dumps(result, indent=1))
    return result
