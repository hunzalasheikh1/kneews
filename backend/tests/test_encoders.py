import json
import pickle

import numpy as np
import pytest

from app.research import encoders as en


def test_declared_encoders_and_reference():
    assert en.REFERENCE in en.ENCODERS and set(en.ENCODERS) == {'dinov2-small', 'dinov2-base', 'dinov2-large', 'rad-dino'}
    assert (en.SAMPLES, en.SIZE, en.FIELD_MM) == (16, 224, 130)


def test_fetch_uses_a_complete_local_copy_without_downloading(tmp_path):
    directory = tmp_path / 'dinov2-small'; directory.mkdir()
    for name in en.FILES:
        (directory / name).write_text('{}')
    assert en.fetch('dinov2-small', tmp_path) == directory


def cohort(n=120, seed=0):
    rng = np.random.default_rng(seed); diagnosis = rng.integers(0, 3, n); injured = (diagnosis > 0).astype(float)
    strong = rng.normal(size=(n, 6)).astype('float32'); strong[:, 0] += 2.5 * injured
    weak = rng.normal(size=(n, 10)).astype('float32'); weak[:, 0] += 0.3 * injured
    return diagnosis, np.arange(n) // 2, {'dinov2-small': weak, 'better': strong}


def test_probe_predictions_are_out_of_fold_by_exam():
    diagnosis, clusters, embeddings = cohort()
    y = (diagnosis > 0).astype(int); features = embeddings['better'].copy()
    first = en.probe_predictions(features, y, clusters)
    features[clusters == clusters[0]] += 100  # changing an exam changes only the models that trained on it
    second = en.probe_predictions(features, y, clusters)
    assert ((first > 0) & (first < 1)).all() and not np.allclose(first, second)


def test_comparison_ranks_the_stronger_embedding_higher_with_a_paired_interval():
    diagnosis, clusters, embeddings = cohort()
    out = en.compare_encoders(embeddings, diagnosis, clusters, iterations=100)
    rows = out['any_injury_vs_healthy']
    assert rows['better']['auc'] > rows['dinov2-small']['auc'] + 0.1
    assert rows['better']['reference_minus_arm_interval'][1] < 0 and 'reference_minus_arm_interval' not in rows['dinov2-small']
    assert out['complete_rupture_vs_healthy']['better']['n'] == int((diagnosis != 1).sum())


class FakeEncoder:
    dimension = 4; sha256 = 'abc'
    def __init__(self): self.calls = 0
    def encode(self, triplets):
        self.calls += 1
        return np.array([triplets.mean(), triplets.std(), triplets.max(), triplets.min()], np.float32)


def test_cohort_embeddings_are_cached_by_volume_list(tmp_path):
    volumes = tmp_path / 'volumes'; volumes.mkdir(); rng = np.random.default_rng(1); rows = []
    for i in range(3):
        name = f'{i}-1.pck'; rows.append(dict(volumeFilename=name))
        (volumes / name).write_bytes(pickle.dumps(rng.integers(0, 4000, (8, 40, 40)).astype(np.uint16), protocol=2))
    encoder = FakeEncoder(); made = []
    def make():
        made.append(1); return encoder
    features, sha = en.cached_cohort(tmp_path / 'cache.npz', rows, volumes, make, log=lambda _: None)
    assert features.shape == (3, 4) and sha == 'abc' and encoder.calls == 3
    again, _ = en.cached_cohort(tmp_path / 'cache.npz', rows, volumes, make, log=lambda _: None)
    assert np.array_equal(features, again) and len(made) == 1  # the second call never builds the encoder
    en.cached_cohort(tmp_path / 'cache.npz', rows[:2], volumes, make, log=lambda _: None)
    assert len(made) == 2  # a different volume list is re-encoded
