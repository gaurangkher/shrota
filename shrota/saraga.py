"""Import authorized local Saraga Hindustani features and annotations (no audio downloads).

Formats: https://mtg.github.io/saraga/organization.html
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import tempfile
import shutil
import numpy as np
from .corpus import NAMES
from .corpus_manager import UUID,pitch_fingerprint
from .indraga import within

SOURCE='Saraga Hindustani'; DOI='10.5281/zenodo.4301737'; LICENSE='CC BY-NC-SA 4.0'
SUFFIXES={'tonic':'.ctonic.txt','sama':'.sama-manual.txt','phrases':'.mphrases-manual.txt','sections':'.sections-manual-p.txt','tempo':'.tempo-manual.txt'}


def valid_time(value):
    f=float(value)
    if not math.isfinite(f) or f<0:raise ValueError('Invalid annotation time')
    return f


def parse_annotations(kind,path):
    lines=[line.strip() for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    out=[]
    for line in lines:
        if kind=='sama':out.append(valid_time(line));continue
        parts=line.split(maxsplit=3) if kind=='phrases' else next(csv.reader([line],skipinitialspace=True))
        if kind=='phrases':
            start,flag,duration,notes=parts; a=valid_time(start);d=valid_time(duration)
            if int(flag) not in (0,1,2) or d<=0 or not notes.strip():raise ValueError('Invalid phrase')
            out.append(dict(start_s=a,end_s=a+d,source_flag=int(flag),representative_recording=int(flag) in (1,2),representative_raga=int(flag)==2,notes=notes))
        elif kind=='sections':
            start,number,duration,name=parts;a=valid_time(start);d=valid_time(duration)
            if d<=0 or not name.strip():raise ValueError('Invalid section')
            out.append(dict(start_s=a,end_s=a+d,number=int(number),name=name))
        elif kind=='tempo':
            bpm,matra,sama,mats,a,b=map(float,parts);a=valid_time(a);b=valid_time(b)
            if not all(math.isfinite(x) for x in (bpm,matra,sama,mats)) or b<=a:raise ValueError('Invalid tempo interval')
            if any(x<=0 for x in (bpm,matra,sama,mats)) and not all(x==-1 for x in (bpm,matra,sama,mats)):raise ValueError('Invalid rhythmic values')
            if mats!=-1 and not mats.is_integer():raise ValueError('Invalid matra count')
            out.append(dict(start_s=a,end_s=b,matras_per_minute=bpm if bpm>0 else None,matra_interval_s=matra if matra>0 else None,sama_interval_s=sama if sama>0 else None,matras_per_cycle=int(mats) if mats>0 else None))
        else:raise ValueError('Unknown annotation type')
    if kind=='sama' and any(b<a for a,b in zip(out,out[1:])):raise ValueError('Unordered sama timestamps')
    return out


def convert(index,root,out,label_map=None):
    index,root,out=map(Path,(index,root,out)); mappings=dict(NAMES)
    if label_map:mappings.update(json.loads(Path(label_map).read_text()))
    if out.exists():raise ValueError('Output already exists')
    with index.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if not {'mbid','artist','pitch'}.issubset(reader.fieldnames or []):raise ValueError('CSV requires mbid,artist,pitch; optional raga,taal,laya,reference_sa_hz,reference_method')
        entries=list(reader)
    if not entries:raise ValueError('Empty Saraga index')
    rows=[];excluded=[];ids=set(); fingerprints=set();out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/'corpus';stage.mkdir()
        for e in entries:
            mbid=e['mbid'].strip().lower(); artist=e['artist'].strip()
            if not UUID.fullmatch(mbid) or mbid in ids:raise ValueError('Invalid/duplicate Saraga MBID')
            ids.add(mbid)
            if not artist:excluded.append(dict(id=mbid,reason='missing_artist'));continue
            pitch=within(root,e['pitch']);raw=np.loadtxt(pitch,ndmin=2)
            if raw.shape[1]!=2 or len(raw)<100:raise ValueError('Invalid Saraga timestamp/Hz pitch table')
            t,h=raw[:,0],raw[:,1].astype(np.float32);fp=pitch_fingerprint(t,h)
            if fp in fingerprints:raise ValueError('Duplicate Saraga pitch contour')
            fingerprints.add(fp)
            if not pitch.name.endswith('.pitch.txt'):raise ValueError('Expected native .pitch.txt filename')
            base=pitch.name.removesuffix('.pitch.txt');derived=None;ann={};hashes={};annotation_errors={}
            for kind,suffix in SUFFIXES.items():
                f=pitch.with_name(base+suffix)
                if not f.is_file():continue
                f=within(root,str(f.relative_to(root.resolve())))
                hashes[kind]=hashlib.sha256(f.read_bytes()).hexdigest()
                if kind=='tonic':
                    derived=float(f.read_text().strip())
                    if not 50<=derived<=1000:raise ValueError('Invalid Saraga derived Sa')
                else:
                    try:ann[kind]=parse_annotations(kind,f)
                    except ValueError as exc:annotation_errors[kind]=str(exc)
            sa=derived; sa_source='derived_saraga' if derived is not None else 'missing'
            if (e.get('reference_sa_hz') or '').strip():
                sa=float(e['reference_sa_hz']); method=(e.get('reference_method') or '').strip()
                if not 50<=sa<=1000 or not method:raise ValueError('Verified Sa requires documented independent reference method')
                sa_source='supplied_reference'
            else:method=None
            labels=[v.strip() for v in (e.get('raga') or '').split('|') if v.strip()];labels=[mappings.get(v,v) for v in labels]
            file=mbid+'.npz';np.savez_compressed(stage/file,times=t,hz=h)
            rows.append(dict(id='saraga:'+mbid,mbid=mbid,artist=artist,artist_mbid=e.get('artist_mbid') or None,artist_source=e.get('artist_source') or 'curated_index',raga=labels[0] if len(labels)==1 else None,ragas=labels,
                taal=e.get('taal') or None,laya=e.get('laya') or None,split='unassigned',file=file,sa_hz=sa,sa_source=sa_source,derived_sa_hz=derived,reference_method=method,
                feature_sha256=hashlib.sha256(pitch.read_bytes()).hexdigest(),normalized_pitch_sha256=fp,source_file=e['pitch'],annotations=ann,annotation_sha256=hashes,annotation_errors=annotation_errors))
        if not rows:raise ValueError('No usable recordings')
        m=dict(source=SOURCE,doi=DOI,license=LICENSE,complete=True,split_policy='unassigned; use corpus_manager',recordings=rows,excluded=excluded,
            metadata_sha256=hashlib.sha256(index.read_bytes()).hexdigest(),annotation_error_counts=dict(Counter(k for r in rows for k in r['annotation_errors'])),annotation_coverage=dict(Counter(k for r in rows for k in r['annotations'])),
            limitation='Native feature/annotation files only; published ctonic is derived, not independent gold. Multi-raga labels retained for inventory, not flattened.')
        (stage/'manifest.json').write_text(json.dumps(m,indent=2,allow_nan=False));shutil.move(str(stage),str(out))
    return m


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('index');p.add_argument('--features',required=True);p.add_argument('--output',required=True);p.add_argument('--label-map',type=Path);a=p.parse_args()
    try:
        m=convert(a.index,a.features,a.output,a.label_map);print(json.dumps(dict(recordings=len(m['recordings']),annotation_coverage=m['annotation_coverage']),indent=2))
    except (OSError,ValueError,KeyError) as exc:p.error(str(exc))

if __name__=='__main__':main()
