import pickle

import nibabel as nib
import numpy as np
import pytest

from app.models import Series, Study
from app.research import demo_cases as dc
from app.research.imaging import load_nifti
from app.research.inference import validate_final_target


class FakeSession:
    def __init__(self): self.rows = {}; self.commits = 0
    def get(self, model, key): return self.rows.get((model, key))
    def add(self, row): self.rows[(type(row), row.id)] = row
    def flush(self): pass
    def commit(self): self.commits += 1


def external_fixture(tmp_path, per_class=4):
    root = tmp_path / 'kneemri'; (root / 'download').mkdir(parents=True); (root / 'volumes').mkdir()
    lines = ['examId,seriesNo,aclDiagnosis,kneeLR,roiX,roiY,roiZ,roiHeight,roiWidth,roiDepth,volumeFilename']
    rng = np.random.default_rng(0)
    for i in range(per_class * 3):
        name = f'{100 + i}-1.pck'; lines.append(f'{100 + i},1,{i % 3},0,1,1,1,1,1,1,{name}')
        (root / 'volumes' / name).write_bytes(pickle.dumps(rng.integers(0, 4000, (6, 12, 10)).astype(np.uint16), protocol=2))
    (root / 'download' / 'metadata.csv').write_text('\n'.join(lines) + '\n')
    return root


def test_selection_is_fixed_by_the_seed_and_balanced_by_diagnosis(tmp_path):
    rows = dc.read_metadata(external_fixture(tmp_path) / 'download' / 'metadata.csv')
    chosen = dc.select_cases(rows)
    assert chosen == dc.select_cases(rows) and len(set(chosen)) == 6
    assert sorted(int(rows[i]['aclDiagnosis']) for i in chosen) == [0, 0, 1, 1, 2, 2]
    assert chosen != dc.select_cases(rows, seed=1)
    with pytest.raises(ValueError, match='Not enough'):
        dc.select_cases(rows, per_class=5)


def test_imported_cases_are_ready_for_final_model_inference_and_keep_their_reference(tmp_path):
    root = external_fixture(tmp_path); data = tmp_path / 'data'; db = FakeSession()
    result = dc.import_cases(db, root, data)
    assert len(result['created']) == 6 and not result['already_present'] and db.commits == 1
    study = db.rows[(Study, result['created'][-1])]; series = db.rows[(Series, 'nifti-' + study.id)]
    assert study.split == 'external' and study.metadata_json['reference']['code'] == 2 and study.metadata_json['reference']['injured']
    assert study.metadata_json['reference']['diagnosis'] == 'ACL completely ruptured'
    study.series = [series]; validate_final_target(study)  # the normal product checks accept the case
    image = load_nifti(data / series.relative_path)
    assert image.shape == (6, 10, 12) and nib.aff2axcodes(image.affine) == ('R', 'A', 'S')
    assert series.metadata_json['laterality_assumed'] and series.plane == 'Sagittal'
    again = dc.import_cases(db, root, data)
    assert not again['created'] and len(again['already_present']) == 6  # importing twice does not duplicate
