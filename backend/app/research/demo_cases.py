"""Import a fixed, pre-declared sample of external KneeMRI exams as clinical cases (AMENDMENT-008).

The cases go through the same stored-study and inference path as a user upload, so the live
demonstration runs the deployed model on images from a hospital it never saw. The sample is
drawn by a seeded generator from the metadata order before any prediction on these exams is
inspected, and a wrong prediction is not a reason to replace a case.
"""
from pathlib import Path

import nibabel as nib
import numpy as np

from ..models import Series, Study
from .external_validation import PRIMARY_FIELD_MM, load_volume, read_metadata, sagittal_image

DIAGNOSES = {0: 'ACL healthy', 1: 'ACL partially injured', 2: 'ACL completely ruptured'}
PER_CLASS = 2
SEED = 2026


def select_cases(rows, per_class=PER_CLASS, seed=SEED):
    """Row indices of `per_class` volumes per diagnosis, drawn without replacement in metadata order."""
    rng = np.random.default_rng(seed); diagnosis = np.asarray([int(r['aclDiagnosis']) for r in rows]); chosen = []
    for label in DIAGNOSES:
        candidates = np.flatnonzero(diagnosis == label)
        if len(candidates) < per_class:
            raise ValueError('Not enough volumes for a diagnosis class')
        chosen += sorted(rng.choice(candidates, per_class, replace=False).tolist())
    return chosen


def import_cases(db, external_root, data_root, per_class=PER_CLASS, seed=SEED):
    external_root = Path(external_root); data_root = Path(data_root)
    rows = read_metadata(external_root / 'download' / 'metadata.csv'); created = []; existing = []
    for index in select_cases(rows, per_class, seed):
        row = rows[index]; stem = Path(row['volumeFilename']).stem; study_id = 'kneemri-' + stem
        if db.get(Study, study_id):
            existing.append(study_id); continue
        image = sagittal_image(load_volume(external_root / 'volumes' / row['volumeFilename']), PRIMARY_FIELD_MM)
        directory = data_root / 'uploads' / study_id; directory.mkdir(parents=True, exist_ok=True)
        path = directory / 'original.nii.gz'; nib.save(image, str(path))
        label = int(row['aclDiagnosis'])
        db.add(Study(id=study_id, source='upload', split='external', metadata_json=dict(
            original_name=f'KneeMRI exam {stem} (Rijeka, Croatia)', external_dataset='KneeMRI', volume=row['volumeFilename'],
            reference=dict(finding='ACL', diagnosis=DIAGNOSES[label], injured=label > 0, code=label,
                           source='Radiologist label distributed with the KneeMRI dataset (Stajduhar et al., 2017)'),
            selection=f'default_rng({seed}), {per_class} per diagnosis class, drawn before predictions were inspected',
            assumptions=dict(field_of_view_mm=PRIMARY_FIELD_MM, slice_mm=3.0,
                             knee_side='Not documented by the dataset; stored as left so the volume is not mirrored, as in the external validation'))))
        db.flush()
        db.add(Series(id='nifti-' + study_id, study_id=study_id, plane='Sagittal', format='nifti', relative_path=str(path.relative_to(data_root)),
                      metadata_json=dict(shape=list(image.shape), spacing=[float(x) for x in image.header.get_zooms()], fluid_sensitive=True,
                                         laterality='L', laterality_assumed=True, protocol_reviewed=True, reviewer='KneeMRI dataset description')))
        created.append(study_id)
    db.commit()
    return dict(created=created, already_present=existing)
