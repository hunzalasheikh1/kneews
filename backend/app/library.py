"""Scan files kept on the server that can be added as a case without uploading from a computer.

The library is a manifest of the external example exams: for each, where its file lies and the
study and series records to create. Adding an entry goes through the same stored-study and
analysis path as an upload.
"""
import json
from sqlalchemy import select
from .config import settings
from .models import Job,Series,Study


def manifest_path():
    return settings.data_root/'library'/'manifest.json'


def entries():
    path=manifest_path()
    return json.loads(path.read_text()) if path.exists() else []


def build(db):
    """Write the manifest from the external example cases that are stored now."""
    rows=[]
    for study in db.scalars(select(Study).where(Study.split=='external').order_by(Study.id)):
        if not (study.metadata_json or {}).get('external_dataset') or len(study.series)!=1:continue
        series=study.series[0]
        rows.append(dict(key=study.id,file_name=study.id.replace('kneemri-','knee-mri-')+'.nii.gz',source=study.source,study_metadata=study.metadata_json,
                         series=dict(id=series.id,plane=series.plane,format=series.format,relative_path=series.relative_path,metadata=series.metadata_json)))
    path=manifest_path();path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(rows,indent=1))
    return rows


def available(db):
    output=[]
    for entry in entries():
        path=settings.data_root/entry['series']['relative_path']
        if not path.exists():continue
        output.append(dict(key=entry['key'],file_name=entry['file_name'],size_bytes=path.stat().st_size,added=db.get(Study,entry['key']) is not None,
                           shape=entry['series']['metadata'].get('shape'),source=entry['study_metadata'].get('external_dataset')))
    return output


def add(db,key):
    """Create the case of one library file; the file itself stays where it is."""
    entry=next((e for e in entries() if e['key']==key),None)
    if entry is None:raise ValueError('This file is not in the server library')
    if db.get(Study,key):raise ValueError('This file is already in your cases')
    if not (settings.data_root/entry['series']['relative_path']).exists():raise ValueError('The file is missing on the server')
    db.add(Study(id=key,source=entry['source'],split='external',metadata_json=entry['study_metadata']));db.flush()
    series=entry['series']
    db.add(Series(id=series['id'],study_id=key,plane=series['plane'],format=series['format'],relative_path=series['relative_path'],metadata_json=series['metadata']))
    db.commit()
    return {'study_ids':[key],'series':1}


def remove_added(db):
    """Take the library cases out of the case list again, with their analyses; the files stay in the library."""
    keys={e['key'] for e in entries()};removed=0
    for job in db.scalars(select(Job).where(Job.kind=='infer')).all():
        if job.config.get('study_id') in keys and job.status not in ('queued','running'):db.delete(job)
    for key in keys:
        study=db.get(Study,key)
        if study is not None:db.delete(study);removed+=1
    db.commit()
    return removed
