"""Convert locally downloaded IndRaga features into Shrota corpus manifests.

The upstream file/key layout must be mapped explicitly; no guessing metadata or Sa.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
import numpy as np
from .corpus import balanced_split, NAMES
from .raga_model import resample
from .tonic_model import load, rank

DOI = '10.5281/zenodo.19978345'
SOURCE = 'IndRaga — Akshay Gaikwad and Rushikesh K. Joshi'


def within(root, name):
    p = (root / name).resolve()
    if not p.is_relative_to(root.resolve()) or not p.is_file():
        raise ValueError(f'Missing or out-of-root feature: {name}')
    return p


def read_pitch(path, key, trust_pickle=False):
    if path.suffix == '.npz':
        with np.load(path, allow_pickle=False) as data:
            raw = data[key]
    elif path.suffix == '.npy':
        raw = np.load(path, allow_pickle=trust_pickle)
        if raw.dtype.kind == 'O':
            if not trust_pickle or raw.shape != () or not isinstance(raw.item(), dict):
                raise ValueError('Object dictionary requires explicit --trust-pickle')
            raw = raw.item()[key]
    else:
        raise ValueError('Expected .npy or .npz feature')
    x = np.asarray(raw, dtype=float).squeeze()
    if x.ndim != 1 or not 100 <= len(x) <= 1440000 or np.isinf(x).any():
        raise ValueError('Invalid 10 ms pitch contour')
    # pYIN can use NaN for unvoiced; RMVPE often uses zero.
    x = np.where(np.isfinite(x) & (x > 0), x, 0).astype(np.float32)
    if (x > 5000).any() or np.count_nonzero(x) < 100:
        raise ValueError('Expected voiced frequencies in Hz, not MIDI or cents')
    return np.arange(len(x), dtype=float)*.01, x


def convert(metadata, root, out, pitch_key, *, trust_pickle=False, tonic_ranker=None, label_map=None, seed=17):
    metadata, root, out = map(Path, (metadata, root, out))
    if out.exists():
        raise ValueError('Output already exists')
    mappings = dict(NAMES)
    if label_map:
        mappings.update(json.loads(Path(label_map).read_text()))
    learned = load(tonic_ranker) if tonic_ranker else None
    with metadata.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if not {'id','raga','artist','feature'}.issubset(reader.fieldnames or []):
            raise ValueError('CSV requires id,raga,artist,feature; optional sa_hz,source_url')
        entries = list(reader)
    if not entries:
        raise ValueError('Empty metadata')
    inventory, excluded, rows = [], [], []
    ids, hashes = set(), set()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / 'corpus'; stage.mkdir()
        for e in entries:
            rid = e['id'].strip(); artist = e['artist'].strip(); source_label = e['raga'].strip()
            if not re.fullmatch(r'[A-Za-z0-9_-]+',rid) or rid in ids or not source_label:
                raise ValueError(f'Invalid or duplicate identity: {rid}')
            ids.add(rid)
            label = mappings.get(source_label,source_label)
            inventory.append(dict(id=rid,raga=label,artist=artist))
            if not artist:
                excluded.append(dict(id=rid,reason='missing_artist')); continue
            path = within(root,e['feature'])
            t,h = read_pitch(path,pitch_key,trust_pickle)
            digest = hashlib.sha256(h.tobytes()).hexdigest()
            if digest in hashes:
                raise ValueError(f'Duplicate pitch contour: {rid}')
            hashes.add(digest)
            sa_text = (e.get('sa_hz') or '').strip()
            source = 'supplied_reference'
            if sa_text:
                sa = float(sa_text)
                if not 50 <= sa <= 1000:
                    raise ValueError(f'Invalid supplied Sa: {rid}')
            elif learned is not None:
                prob = rank(resample(t,h),learned)
                if prob is None:
                    excluded.append(dict(id=rid,reason='insufficient_pitch_for_tonic')); continue
                pc = int(prob.argmax())
                semis = 69+12*np.log2(h[h>0]/440)
                tuning = np.angle(np.mean(np.exp(2j*np.pi*semis)))/(2*np.pi)
                raw = 440*2**((pc-9+tuning)/12)
                sa = float(110*2**(np.log2(raw/110)%1)); source = 'estimated_pitch_ranker'
            else:
                excluded.append(dict(id=rid,reason='missing_reference_sa')); continue
            file = rid+'.npz'
            np.savez_compressed(stage/file,times=t,hz=h)
            rows.append(dict(id='indraga:'+rid,source_id=rid,raga=label,source_label=source_label,
                artist=' '.join(artist.casefold().split()),source_artist=artist,file=file,sa_hz=sa,sa_source=source,
                source_url=e.get('source_url') or None,feature_sha256=digest,pitch_key=pitch_key))
        # Retain rare labels in inventory, not in the closed-set benchmark.
        artists = defaultdict(set)
        for r in rows: artists[r['raga']].add(r['artist'])
        eligible = [r for r in rows if len(artists[r['raga']])>=3]
        for r in rows:
            if r not in eligible: excluded.append(dict(id=r['source_id'],reason='fewer_than_three_artist_groups'))
        selected = balanced_split(eligible,seed) if len({r['raga'] for r in eligible})>=2 else []
        keep = {r['file'] for r in selected}
        for p in stage.glob('*.npz'):
            if p.name not in keep: p.unlink()
        manifest = dict(source=SOURCE,doi=DOI,license='CC BY 4.0',complete=bool(selected),seed=seed,
            split_policy='separate IndRaga artist-disjoint folds; cross-corpus duplication not audited',
            metadata_sha256=hashlib.sha256(metadata.read_bytes()).hexdigest(),pitch_key=pitch_key,
            tonic_ranker_sha256=hashlib.sha256(Path(tonic_ranker).read_bytes()).hexdigest() if tonic_ranker else None,
            inventory=inventory,excluded=excluded,reference_tonic_only=all(r['sa_source']=='supplied_reference' for r in selected),
            counts=dict(input=len(entries),eligible=len(eligible),selected=len(selected),labels=len({r['raga'] for r in selected}),
                        by_sa_source=dict(Counter(r['sa_source'] for r in selected))),recordings=selected)
        (stage/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False))
        shutil.move(str(stage),str(out))
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('metadata',type=Path);p.add_argument('--features',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path);p.add_argument('--pitch-key',required=True)
    p.add_argument('--trust-pickle',action='store_true',help='Only for verified trusted source dictionaries; arbitrary code risk')
    p.add_argument('--tonic-ranker',type=Path);p.add_argument('--label-map',type=Path);p.add_argument('--seed',type=int,default=17)
    a=p.parse_args()
    try:
        m=convert(a.metadata,a.features,a.output,a.pitch_key,trust_pickle=a.trust_pickle,tonic_ranker=a.tonic_ranker,label_map=a.label_map,seed=a.seed)
        print(json.dumps(m['counts'],indent=2)); print(f"Manifest: {a.output/'manifest.json'} (complete={m['complete']})")
    except (OSError,ValueError,KeyError) as e:p.error(str(e))

if __name__=='__main__':main()
