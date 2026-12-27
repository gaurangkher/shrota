"""Audit and assemble local feature corpora without overwriting source manifests."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import unicodedata
import numpy as np

SPLITS = ('train', 'validation', 'test')
# Explicit spelling equivalence, not fuzzy matching of arbitrary artist names.
DEFAULT_ALIASES = {'kumar gandharv': 'kumar gandharva'}
# Saraga/HMD use these alternative transliterations for the same raga on identical MBIDs.
DEFAULT_RAGA_ALIASES = {'Miyām̐ malhār': 'Miyan Malhar'}
UUID = re.compile(r'^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$', re.I)


def normalize_artist(value):
    s=unicodedata.normalize('NFKD',value.casefold())
    return ' '.join(re.sub(r'[^\w ]',' ',''.join(c for c in s if not unicodedata.combining(c)).replace('_',' ')).split())


def identity(value, aliases):
    s=normalize_artist(value); seen=set()
    while s in aliases:
        if s in seen:raise ValueError('Artist alias cycle')
        seen.add(s); s=aliases[s]
    return s


def pitch_fingerprint(times,hz):
    # Same exact normalized arrays, independent of ZIP compression or text formatting.
    t=np.asarray(times,dtype='<f8'); h=np.asarray(hz,dtype='<f4')
    if t.ndim!=1 or h.ndim!=1 or t.shape!=h.shape or len(t)<2 or not np.isfinite(t).all() or not np.isfinite(h).all() or t[0]<0 or t[-1]>14400 or np.any(np.diff(t)<=0) or np.any(h<0):
        raise ValueError('Invalid pitch contour or clock')
    digest=hashlib.sha256();digest.update(t.tobytes());digest.update(h.tobytes());return digest.hexdigest()


def load_registry(manifests, aliases=None, raga_aliases=None):
    aliases=dict(DEFAULT_ALIASES, **{normalize_artist(k):normalize_artist(v) for k,v in (aliases or {}).items()})
    from .corpus import NAMES
    label_map={**NAMES,**DEFAULT_RAGA_ALIASES,**(raga_aliases or {})}
    rows=[]; sources=[]; duplicates=[]; excluded=[]; ids={}; fingerprints={}; mbids={}
    for path in map(lambda x:Path(x).resolve(),manifests):
        data=json.loads(path.read_text())
        if not data.get('complete'):raise ValueError(f'Incomplete manifest: {path}')
        if not data.get('license') or not data.get('source'):raise ValueError('Missing corpus source or license')
        source=dict(source=data['source'],doi=data.get('doi'),license=data['license'],manifest=str(path),manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        sources.append(source)
        for original in data['recordings']:
            r=dict(original); rid=r['id']; artist=identity(r.get('artist',''),aliases)
            r['source_raga']=r.get('raga');r['raga']=label_map.get(r.get('raga'),r.get('raga'))
            if 'ragas' in r:
                r['source_ragas']=r['ragas'];r['ragas']=list(dict.fromkeys(label_map.get(v,v) for v in r['ragas']))
            p=(path.parent/r['file']).resolve()
            # Source files must be in the source directory. A generated unified view is an output, not an input.
            if not p.is_relative_to(path.parent) or not p.is_file():raise ValueError(f'Missing or out-of-root feature: {rid}')
            with np.load(p,allow_pickle=False) as z:fp=pitch_fingerprint(z['times'],z['hz'])
            mbid=r.get('mbid') or (rid if UUID.fullmatch(rid) else None)
            if mbid and not UUID.fullmatch(mbid):raise ValueError(f'Invalid MBID: {rid}')
            mbid=mbid.lower() if mbid else None
            if not artist:
                excluded.append(dict(id=rid,reason='unknown_artist'));continue
            split=r.get('split','unassigned')
            if split not in (*SPLITS,'unassigned'):raise ValueError(f'Invalid split: {rid}')
            if not r.get('feature_sha256'):raise ValueError(f'Missing source feature digest: {rid}')
            match=ids.get(rid) or fingerprints.get(fp) or (mbids.get(mbid) if mbid else None)
            if match:
                # Never silently drop conflicts between explicit folds. Keep the audit trail.
                duplicates.append(dict(id=rid,kept_id=match['id'],source=data['source'],kept_source=match['corpus_source'],
                    split=split,kept_split=match['split'],artist=artist,kept_artist=match['artist'],mbid=mbid,
                    source_raga=r.get('source_raga'),kept_raga=match.get('raga'),label_conflict=bool(r.get('raga') and match.get('raga') and r['raga']!=match['raga']),source_tonic=r.get('sa_hz'),kept_tonic=match.get('sa_hz'),
                    source_manifest=str(path),source_file=r['file'],annotation_types=sorted(r.get('annotations',{})),
                    feature_sha256=r.get('feature_sha256')))
                continue
            r.update(artist=artist,source_artist=r.get('source_artist',r.get('artist')),file=str(p),normalized_pitch_sha256=fp,
                mbid=mbid,split=split,original_split=split,corpus_source=data['source'],corpus_license=data['license'],corpus_doi=data.get('doi'),
                sa_source=r.get('sa_source','supplied_reference'))
            rows.append(r);ids[rid]=r;fingerprints[fp]=r
            if mbid:mbids[mbid]=r
    return rows,sources,duplicates,excluded


def assemble(manifests,output,*,task='audit',aliases=None,raga_aliases=None,reviewed_crosswalk=False,allow_research_only=False,allow_derived_sa=False):
    output=Path(output).resolve()
    if output.exists():raise ValueError('Output already exists')
    rows,sources,duplicates,excluded=load_registry(manifests,aliases,raga_aliases)
    # Protect the most restrictive original partition across normalized groups;
    # new unassigned tracks default to training ONLY for previously unseen artists.
    precedence={'unassigned':-1,'train':0,'validation':1,'test':2};groups=defaultdict(set)
    for r in rows:groups[r['artist']].add(r['split'])
    for d in duplicates:
        groups[d['kept_artist']].add(d['split']);groups[d['artist']].add(d['kept_split'])
    # Conflicting artist identities require a reviewed crosswalk, not an implicit merge.
    conflicts=[d for d in duplicates if d['artist']!=d['kept_artist'] or d['label_conflict']]
    moved=[]
    for r in rows:
        chosen=max(groups[r['artist']],key=precedence.get)
        if chosen=='unassigned':chosen='train'
        if chosen!=r['split']:
            moved.append(dict(id=r['id'],artist=r['artist'],before=r['split'],after=chosen))
            r['split']=chosen
    selected=[]
    for r in rows:
        reason=None
        if task=='tonic' and r['sa_source']!='supplied_reference':reason='not_reference_sa'
        if task in ('tonic','raga') and (not isinstance(r.get('sa_hz'),(float,int)) or not np.isfinite(r['sa_hz']) or not 50<=r['sa_hz']<=1000):reason='missing_or_invalid_sa'
        if task=='raga' and (not r.get('raga') or (r['sa_source']!='supplied_reference' and not allow_derived_sa)):reason='missing_single_raga_or_reference_sa'
        if reason:excluded.append(dict(id=r['id'],reason=reason))
        else:selected.append(r)
    if task!='audit':
        if len(sources)>1 and not reviewed_crosswalk:raise ValueError('Multi-corpus training requires --reviewed-crosswalk after identity/artist audit')
        if conflicts:raise ValueError('Resolve conflicting duplicate artist or raga labels in source crosswalk before export')
        if any('NC' in r['corpus_license'].upper() or 'NONCOMMERCIAL' in r['corpus_license'].upper() for r in selected) and not allow_research_only:
            raise ValueError('Noncommercial corpus requires --allow-research-only')
        if set(r['split'] for r in selected)!=set(SPLITS):raise ValueError('Training view needs train, validation and test')
        if task=='raga':
            train={r['raga'] for r in selected if r['split']=='train'}; test={r['raga'] for r in selected if r['split']=='test'}
            # Existing closed-set model requires identical train/test class coverage.
            if train!=test:raise ValueError('Closed-set raga view requires identical train and test class coverage')
    counts=dict(Counter(r['split'] for r in selected)); annotations=Counter(k for r in rows for k in r.get('annotations',{}))
    for r in selected:r['file']=os.path.relpath(r['file'],output.parent)
    report=dict(version=1,source='Unified feature corpus',license='Per-recording; see sources',sources=sources,complete=task!='audit',task=task,
        split_policy='Preserve highest original fold for each normalized artist; unassigned new artists train; exact MBID/contour duplicate first source wins',
        allow_missing_validation=True,allow_derived_sa_for_raga=bool(task=='raga' and allow_derived_sa),counts=counts,recordings=selected,duplicates=duplicates,identity_conflicts=conflicts,excluded=excluded,
        split_changes=moved,annotation_coverage=dict(annotations),artist_counts=dict(Counter(split for split in SPLITS for _ in {r['artist'] for r in selected if r['split']==split})),
        limitation='Duplicate annotation sources remain linked in the audit rather than automatically merged across clocks. Exact IDs/arrays and explicit aliases only; different feature extraction, name aliases and excerpt-level overlaps require curator review. Existing HMD test is a diagnostic, not a new blind test.')
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as f:json.dump(report,f,indent=2,allow_nan=False)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('manifests',nargs='+');p.add_argument('-o','--output',required=True);p.add_argument('--task',choices=['audit','tonic','raga'],default='audit');p.add_argument('--aliases',type=Path);p.add_argument('--raga-aliases',type=Path);p.add_argument('--reviewed-crosswalk',action='store_true');p.add_argument('--allow-research-only',action='store_true');p.add_argument('--allow-derived-sa',action='store_true',help='Exploratory raga task only; derived/estimated Sa is never tonic ground truth');a=p.parse_args()
    try:
        r=assemble(a.manifests,a.output,task=a.task,aliases=json.loads(a.aliases.read_text()) if a.aliases else None,raga_aliases=json.loads(a.raga_aliases.read_text()) if a.raga_aliases else None,reviewed_crosswalk=a.reviewed_crosswalk,allow_research_only=a.allow_research_only,allow_derived_sa=a.allow_derived_sa)
        print(json.dumps({k:r[k] for k in ('counts','artist_counts','annotation_coverage')},indent=2));print(f"Duplicates: {len(r['duplicates'])}; split changes: {len(r['split_changes'])}; excluded: {len(r['excluded'])}")
    except (OSError,ValueError,KeyError) as exc:p.error(str(exc))

if __name__=='__main__':main()
