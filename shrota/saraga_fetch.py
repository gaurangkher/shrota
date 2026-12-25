"""Prepare Saraga metadata/pitch only from pinned upstream releases.

No audio member is downloaded. Uses validated HTTP byte ranges on Zenodo.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile
from .corpus import Archive
from .saraga import convert, SUFFIXES

URL='https://zenodo.org/api/records/4301737/files/saraga1.5_hindustani.zip/content'
SIZE=4109172493
METADATA_COMMIT='bd103295689ad11a5ed19038b7469e91b5c3c124'
METADATA_URL=f'https://api.github.com/repos/MTG/saraga/zipball/{METADATA_COMMIT}'


def metadata_inventory(archive,root):
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    suffixes=tuple(SUFFIXES.values())+('.json','.pitch.md5')
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            name=info.filename
            if '/dataset/hindustani/' not in name or not name.endswith(suffixes):continue
            rel=name.split('/dataset/hindustani/',1)[1];p=(root/rel).resolve()
            if not p.is_relative_to(root.resolve()) or info.file_size>2_000_000:raise ValueError('Unsafe metadata member')
            p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(info))
    rows=[];exclusions=[];ids=set();coverage=Counter()
    for p in sorted(root.rglob('*.json')):
        if p.name=='inventory.json':continue
        m=json.loads(p.read_text());mbid=m['mbid'];leaders=[x['artist'] for x in m['artists'] if x.get('lead') is True]
        if mbid in ids:raise ValueError('Duplicate metadata MBID')
        ids.add(mbid)
        base=p.with_suffix('');types=[k for k,s in SUFFIXES.items() if base.with_name(base.name+s).is_file()];coverage.update(types)
        artist_source='lead_flag'
        if not leaders:
            albums=m.get('album_artists',[]);credited={x['artist']['mbid'] for x in m['artists']}
            if len(albums)==1 and albums[0]['mbid'] in credited:leaders=albums;artist_source='single_album_artist_also_credited'
        if len(leaders)!=1:
            exclusions.append(dict(mbid=mbid,reason='missing_or_multiple_lead_artists'));continue
        label=lambda key:'|'.join(x.get('name') or x.get('common_name') for x in m.get(key,[]) if x.get('name') or x.get('common_name'))
        rows.append(dict(mbid=mbid,artist=leaders[0]['name'],artist_mbid=leaders[0]['mbid'],raga=label('raags'),taal=label('taals'),laya=label('layas'),
            pitch=str(base.relative_to(root))+'.pitch.txt',metadata=str(p.relative_to(root)),artist_source=artist_source,
            annotation_types=types))
    return rows,exclusions,len(ids),dict(coverage)


def prepare(metadata_zip,output,*,limit=10,workers=4,archive_path=None,reuse=None):
    output=Path(output)
    if output.exists():raise ValueError('Output already exists; use new directory')
    if limit is not None and limit<1:raise ValueError('Limit must be positive')
    if not 1<=workers<=8:raise ValueError('Workers must be 1–8')
    output.mkdir(parents=True);raw=output/'raw';rows,excluded,total,coverage=metadata_inventory(metadata_zip,raw)
    inventory=dict(metadata_commit=METADATA_COMMIT,metadata_zip_sha256=hashlib.sha256(Path(metadata_zip).read_bytes()).hexdigest(),recordings_in_metadata=total,eligible=len(rows),excluded=excluded,annotation_coverage=coverage,eligible_annotation_coverage=dict(Counter(k for r in rows for k in r['annotation_types'])),recordings=rows)
    (output/'inventory.json').write_text(json.dumps(inventory,indent=2,ensure_ascii=False))
    # Pilot prioritizes annotated distinct artists; full import includes every eligible track.
    ordered=sorted(rows,key=lambda r:(-len(r['annotation_types']),r['mbid']));selected=[];artists=set()
    for r in ordered:
        if r['artist_mbid'] not in artists:selected.append(r);artists.add(r['artist_mbid'])
    selected.extend(r for r in ordered if r not in selected)
    if limit is not None:selected=selected[:limit]
    reuse=Path(reuse) if reuse else None
    def checked_content(r):
        if reuse is None:return None
        p=reuse/r['pitch']; target=raw/r['pitch'];checksum=target.with_name(target.name.removesuffix('.txt')+'.md5')
        if not p.is_file() or not checksum.is_file():return None
        content=p.read_bytes()
        return content if hashlib.md5(content).hexdigest()==checksum.read_text().strip().split()[0].lower() else None
    reused=0;pending=[]
    for r in selected:
        content=checked_content(r)
        if content is None:pending.append(r)
        else:(raw/r['pitch']).write_bytes(content);reused+=1
    print(f'Reused {reused}/{len(selected)} verified pitch features',flush=True)
    with tempfile.TemporaryDirectory(dir=output) as work:
        a=Archive(archive_path,work,workers,url=URL,archive_size=SIZE)
        try:
            names={n for n in a.z.namelist() if n.startswith('saraga1.5_hindustani/') and n.endswith('.pitch.txt')}
            for i in range(0,len(pending),workers):
                batch=pending[i:i+workers];members=[]
                for r in batch:
                    n='saraga1.5_hindustani/'+r['pitch']
                    # GitHub path sanitation substitutes double underscores for colons.
                    if n not in names:n=n.replace('__',':')
                    if n not in names:raise ValueError(f'Pitch archive/metadata path mismatch: {r["mbid"]}')
                    members.append(n)
                a.prefetch(members)
                for r,n in zip(batch,members):
                    content=a.read(n);p=raw/r['pitch'];checksum=p.with_name(p.name.removesuffix('.txt')+'.md5')
                    if not checksum.is_file() or hashlib.md5(content).hexdigest()!=checksum.read_text().strip().split()[0].lower():
                        raise ValueError(f'Pitch checksum mismatch: {r["mbid"]}')
                    p.write_bytes(content)
                print(f'Imported pitch features {reused+min(i+workers,len(pending))}/{len(selected)}',flush=True)
        finally:a.z.close()
    with (output/'index.csv').open('w',encoding='utf-8',newline='') as f:
        fields=['mbid','artist','artist_mbid','artist_source','raga','taal','laya','pitch'];w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(selected)
    result=convert(output/'index.csv',raw,output/'corpus')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('metadata_zip');p.add_argument('--output',required=True);p.add_argument('--limit',type=int,default=10);p.add_argument('--all',action='store_true');p.add_argument('--workers',type=int,default=4);p.add_argument('--archive',type=Path,help='Authorized local archive; only pitch members are read');p.add_argument('--reuse',type=Path,help='Reuse checksum-verified pitch files from an earlier raw directory');a=p.parse_args()
    try:
        r=prepare(a.metadata_zip,a.output,limit=None if a.all else a.limit,workers=a.workers,archive_path=a.archive,reuse=a.reuse);print(json.dumps(dict(recordings=len(r['recordings']),annotation_coverage=r['annotation_coverage']),indent=2))
    except (ValueError,OSError,KeyError,zipfile.BadZipFile) as e:p.error(str(e))

if __name__=='__main__':main()
