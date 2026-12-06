"""Frozen-encoder benchmark on the external KneeMRI dataset (AMENDMENT-008).

AMENDMENT-007 found that a supervised probe on the DINOv2-small embeddings reaches only
0.73 AUC for ACL injury on KneeMRI, well below published supervised results, which points
at the frozen encoder rather than the label method. This module tests that reading by
swapping the encoder and keeping everything else fixed: slice sampling, crop, CLS plus
mean-patch pooling, and the same supervised probe.

The probe trains on external labels, so this measures embedding quality. It is not
zero-shot transfer, and no KneeWS head is retrained on a new encoder here.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .external_validation import PRIMARY_FIELD_MM, cluster_bootstrap, describe, load_volume, read_metadata, sagittal_image
from .imaging import sample_25d

REFERENCE = 'dinov2-small'
ENCODERS = {
    'dinov2-small': dict(repository='facebook/dinov2-small', name='DINOv2 ViT-S/14 (deployed)', pretraining='Natural images, self-supervised'),
    'dinov2-base': dict(repository='facebook/dinov2-base', name='DINOv2 ViT-B/14', pretraining='Natural images, self-supervised'),
    'dinov2-large': dict(repository='facebook/dinov2-large', name='DINOv2 ViT-L/14', pretraining='Natural images, self-supervised'),
    'rad-dino': dict(repository='microsoft/rad-dino', name='RAD-DINO ViT-B/14', pretraining='Chest radiographs, self-supervised'),
}
FILES = ('config.json', 'preprocessor_config.json', 'model.safetensors')
SAMPLES, SIZE, FIELD_MM = 16, 224, 130  # identical to the deployed FrozenEncoder
PROBE_C = 0.01


def fetch(key, model_root):
    """Local directory of an encoder, downloading its three files from the Hugging Face Hub when absent."""
    directory = Path(model_root) / key
    if all((directory / name).exists() for name in FILES):
        return directory
    from huggingface_hub import snapshot_download
    snapshot_download(ENCODERS[key]['repository'], local_dir=str(directory), allow_patterns=list(FILES))
    if not all((directory / name).exists() for name in FILES):
        raise FileNotFoundError(f'{key} did not provide {FILES}')
    return directory


class ProbeEncoder:
    """A frozen vision transformer with its own input normalisation and the deployed pooling rule."""
    def __init__(self, directory, device='cpu'):
        from transformers import AutoModel
        directory = Path(directory); processor = json.loads((directory / 'preprocessor_config.json').read_text())
        self.mean = [float(v) for v in processor['image_mean']]; self.std = [float(v) for v in processor['image_std']]
        if len(self.mean) != 3 or len(self.std) != 3:
            raise ValueError('Expected three-channel normalisation')
        self.device = torch.device(device)
        self.model = AutoModel.from_pretrained(directory, local_files_only=True).eval().to(self.device); self.model.requires_grad_(False)
        self.dimension = self.model.config.hidden_size * 2
        self.sha256 = hashlib.file_digest((directory / 'model.safetensors').open('rb'), 'sha256').hexdigest()

    @torch.inference_mode()
    def encode(self, triplets, batch_size=16):
        mean = torch.tensor(self.mean, device=self.device)[None, :, None, None]; std = torch.tensor(self.std, device=self.device)[None, :, None, None]
        embeddings = []
        for start in range(0, len(triplets), batch_size):
            hidden = self.model(pixel_values=(torch.from_numpy(triplets[start:start + batch_size]).to(self.device) - mean) / std).last_hidden_state
            embeddings.append(torch.cat([hidden[:, 0], hidden[:, 1:].mean(1)], dim=1).float().cpu().numpy())
        return np.concatenate(embeddings).mean(0)


def encode_cohort(rows, volume_dir, encoder, log=print, label=''):
    features = np.zeros((len(rows), encoder.dimension), np.float32); started = time.time()
    for i, row in enumerate(rows):
        image = sagittal_image(load_volume(Path(volume_dir) / row['volumeFilename']), PRIMARY_FIELD_MM)
        features[i] = encoder.encode(sample_25d(image, 'Sagittal', 'unknown', samples=SAMPLES, size=SIZE, field_mm=FIELD_MM))
        if (i + 1) % 100 == 0:
            log(json.dumps(dict(encoder=label, encoded=i + 1, total=len(rows), elapsed=round(time.time() - started))))
    if not np.isfinite(features).all():
        raise ValueError('Non-finite embeddings')
    return features


def cached_cohort(cache, rows, volume_dir, make_encoder, log=print, label=''):
    cache = Path(cache); ids = [r['volumeFilename'] for r in rows]
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if saved['ids'].tolist() == ids:
                return saved['features'], str(saved['sha256'])
    encoder = make_encoder(); features = encode_cohort(rows, volume_dir, encoder, log, label)
    temporary = cache.with_suffix('.partial')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, features=features, ids=np.asarray(ids), sha256=np.asarray(encoder.sha256))
    temporary.replace(cache)
    return features, encoder.sha256


def probe_predictions(features, y, clusters):
    """Out-of-fold probabilities of the supervised probe: exam-grouped five-fold cross-validation."""
    out = np.zeros(len(y))
    for train, held in GroupKFold(5).split(features, y, clusters):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=PROBE_C, max_iter=2000))
        out[held] = model.fit(features[train], y[train]).predict_proba(features[held])[:, 1]
    return out


def compare_encoders(embeddings, diagnosis, clusters, iterations=2000, reference=REFERENCE):
    """Probe AUC per encoder for any injury and for complete rupture, with paired intervals against the reference."""
    diagnosis = np.asarray(diagnosis); clusters = np.asarray(clusters); output = {}
    for outcome, keep in (('any_injury_vs_healthy', np.ones(len(diagnosis), bool)), ('complete_rupture_vs_healthy', diagnosis != 1)):
        y = (diagnosis[keep] > 0).astype(int)
        predictions = {key: probe_predictions(features[keep], y, clusters[keep]) for key, features in embeddings.items()}
        rows = {key: describe(y.astype(float), p) for key, p in predictions.items()}
        if iterations:
            for key, interval in cluster_bootstrap(y, predictions, clusters[keep], reference, iterations).items():
                rows[key].update(interval)
        output[outcome] = rows
    return output


def run_benchmark(external_root, artifact_root, model_root, device='cpu', keys=tuple(ENCODERS), iterations=2000, log=print):
    external_root = Path(external_root); output = Path(artifact_root) / 'external' / 'kneemri'; output.mkdir(parents=True, exist_ok=True)
    rows = read_metadata(external_root / 'download' / 'metadata.csv')
    diagnosis = [int(r['aclDiagnosis']) for r in rows]; clusters = [r['examId'] for r in rows]
    embeddings = {}; details = {}; unavailable = {}
    for key in keys:
        try:
            directory = fetch(key, model_root)
            embeddings[key], sha = cached_cohort(output / f'encoder-{key}.npz', rows, external_root / 'volumes',
                                                 lambda: ProbeEncoder(directory, device), log, key)
            details[key] = dict(**ENCODERS[key], embedding_dimension=int(embeddings[key].shape[1]), model_sha256=sha)
        except (OSError, ValueError) as error:
            unavailable[key] = str(error); log(json.dumps(dict(encoder=key, unavailable=str(error))))
    if REFERENCE not in embeddings:
        raise ValueError('The deployed encoder is required as the reference')
    control = None
    if (output / 'features-primary.npz').exists():
        with np.load(output / 'features-primary.npz', allow_pickle=False) as saved:
            control = float(np.abs(saved['features'] - embeddings[REFERENCE]).max())
    result = dict(dataset='KneeMRI', volumes=len(rows), exams=len(set(clusters)), encoders=details, unavailable=unavailable, reference=REFERENCE,
                  outcomes=compare_encoders(embeddings, diagnosis, clusters, iterations),
                  probe=dict(model='Standardised embedding, logistic regression', C=PROBE_C, validation='Exam-grouped five-fold cross-validation'),
                  preprocessing=dict(samples=SAMPLES, size=SIZE, field_mm=FIELD_MM, pooling='CLS and mean patch token, averaged over slices',
                                     normalisation="Each encoder's own published input mean and standard deviation"),
                  bootstrap=dict(iterations=iterations, unit='exam', seed=2026),
                  control_max_difference_from_deployed_embeddings=control,
                  limits=['The probe is trained on KneeMRI labels: this ranks embeddings and is not external validation of KneeWS',
                          'One probe regularisation value is used for every embedding size and is not tuned',
                          'No KneeWS head has been retrained on any of the other encoders'],
                  module_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (output / 'encoders.json').write_text(json.dumps(result, indent=1))
    return result
