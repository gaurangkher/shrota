"""V19.1b: local Saraga rhythm inventory and continuous-onset research corpus."""
import argparse
from collections import Counter
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

from .audio import RATE, decode
from .corpus_manager import UUID
from .percussion_v19 import BANDS, FIRST, CLOCK, onset_envelope
from .provenance import sha256_file
from .saraga import parse_annotations

LICENSE="CC BY-NC-SA 4.0"
DOI="10.5281/zenodo.4301737"
CULTURES=("hindustani","carnatic")
SPLITS=("train","validation","development_test")


def read(path):
    return json.loads(Path(path).read_text())


def local(root,rel):
    p=(root/rel).resolve()
    if not p.is_relative_to(root.resolve()) or not p.is_file():raise ValueError(f"Missing or unsafe asset: {rel}")
    return p


def sibling(meta,suffix):
    return meta.with_name(meta.stem+suffix)


def annotations(meta,culture):
    sam=sibling(meta,".sama-manual.txt");tempo=sibling(meta,".tempo-manual.txt")
    refs=parse_annotations("sama",sam) if sam.is_file() and sam.read_text().strip()!="-1" else []
    if any(b<=a for a,b in zip(refs,refs[1:])):raise ValueError("Duplicate or unordered sam timestamps")
    segments=[];carnatic=None
    if tempo.is_file():
        if culture=="hindustani":
            segments=parse_annotations("tempo",tempo)
            if any(b["start_s"]<a["start_s"] for a,b in zip(segments,segments[1:])):raise ValueError("Unordered tempo intervals")
        else:
            lines=[line for line in tempo.read_text().splitlines() if line.strip()]
            if len(lines)!=1:raise ValueError("Expected one Carnatic tempo row")
            v=[float(x) for x in lines[0].split(",")]
            if len(v)!=5 or not all(math.isfinite(x) for x in v):raise ValueError("Malformed Carnatic tempo row")
            if all(x==-1 for x in v):
                carnatic={"metrical":False}
            elif all(x>0 for x in v) and v[3].is_integer() and v[4].is_integer():
                # Published count and subdivision convention retained; do not
                # silently harmonize with Hindustani matras or infer a named tala.
                carnatic=dict(metrical=True,tempo_apm=v[0],tempo_bpm=v[1],sama_interval_s=v[2],
                              published_beats_per_cycle=int(v[3]),subdivisions=int(v[4]))
            else:raise ValueError("Invalid Carnatic tempo values")
    return refs,segments,carnatic


def performer_ids(meta):
    artists={a.get("artist",{}).get("mbid") for a in meta.get("artists",[])}
    artists|={a.get("mbid") for a in meta.get("album_artists",[])}
    artists={v for v in artists if isinstance(v,str) and UUID.fullmatch(v)}
    sessions={a.get("mbid") for a in meta.get("release",meta.get("concert",[]))}
    sessions={v for v in sessions if isinstance(v,str) and UUID.fullmatch(v)}
    return sorted(artists),sorted(sessions)


def valid_segments(row):
    if row["culture"]=="hindustani":
        return [s for s in row["tempo_segments"] if s.get("matras_per_cycle") and s.get("sama_interval_s")]
    c=row["carnatic_tempo"]
    return [dict(start_s=0.,end_s=None,sama_interval_s=c["sama_interval_s"])] if c and c.get("metrical") else []


def stable_cycles(row,duration=None):
    """Conservative consecutive sam intervals; missing/irregular spans stay unknown."""
    out=[]
    for a,b in zip(row["sam_s"],row["sam_s"][1:]):
        if duration is not None and (a<0 or b>duration):continue
        for seg in valid_segments(row):
            end=seg.get("end_s")
            expected=seg["sama_interval_s"]
            if a>=seg["start_s"] and (end is None or b<=end) and .70<= (b-a)/expected <=1.30:
                # Native overlapping tempo sections are ambiguous: do not label
                # any cycle intersecting another section, even slightly.
                if row["culture"]=="hindustani" and any(other is not seg and a<other["end_s"] and b>other["start_s"] for other in row["tempo_segments"]):continue
                out.append((a,b));break
    return out


def group_splits(rows):
    """Connected components of all known performers and releases; no artist leaks."""
    eligible=[r for r in rows if r["eligible"]];groups=[]
    for r in eligible:
        keys=set("artist:"+a for a in r["performer_mbids"])|set("session:"+a for a in r["session_mbids"])
        hit=[i for i,g in enumerate(groups) if g[0]&keys]
        members=[r]
        for i in reversed(hit):
            old,rs=groups.pop(i);keys|=old;members.extend(rs)
        groups.append((keys,members))
    # Balance each tradition, not just total size. Keep all performers and
    # sessions connected across traditions. Exact search for small corpora;
    # the fallback preserves groups and reports any missing cohorts.
    groups.sort(key=lambda g:(-len(g[1]),sorted(g[0])))
    counts=np.array([[sum(r["culture"]==c for r in members) for c in CULTURES]
                     for _,members in groups],dtype=int).reshape(-1,len(CULTURES))
    totals=counts.sum(axis=0);target=np.array([.70,.15,.15])[:,None]*totals
    if len(groups)<=11:
        best=None
        # Use batch-vectorized enumeration to avoid Python's per-combination cost.
        choices=np.array(list(itertools.product(range(3),repeat=len(groups))),dtype=np.int8)
        for i in range(0,len(choices),20000):
            batch=choices[i:i+20000]
            loads=np.stack([(batch==j).astype(int)@counts for j in range(3)],axis=1)
            loss=np.sum(((loads-target)/np.maximum(totals,1))**2,axis=(1,2))
            loss+=10*np.sum((loads==0)&(totals[None,None,:]>0),axis=(1,2))
            k=int(loss.argmin());candidate=(float(loss[k]),tuple(batch[k]))
            if best is None or candidate<best:best=candidate
        assignment=best[1]
    else:
        local_loads=np.zeros_like(target);assignment=[]
        for count in counts:
            j=min(range(3),key=lambda j:float(np.sum(((local_loads+np.eye(3)[j,:,None]*count-target)/np.maximum(totals,1))**2)))
            assignment.append(j);local_loads[j]+=count
    loads={s:0 for s in SPLITS}
    for (keys,members),j in zip(groups,assignment):
        split=SPLITS[j]
        gid=hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()[:16]
        for row in members:row.update(group=gid,split=split)
        loads[split]+=len(members)
    return loads


def inventory(root,previous=None):
    root=Path(root).resolve();old={}
    if previous:
        old={r["mbid"]:r for r in read(previous)["recordings"]}
    rows=[];seen=set();issues=[]
    for culture in CULTURES:
        directory=root/("saraga1.5_"+culture)
        if not directory.is_dir():continue
        with (directory/"file_paths.csv").open(encoding="utf-8-sig",newline="") as f:
            index=list(csv.DictReader(f))
        expected={r["mbid"] for r in index}
        if len(expected)!=len(index):raise ValueError("Duplicate MBID in Saraga file_paths.csv")
        found=set()
        # Carnatic CSV paths can differ from extracted filenames. Resolve via
        # native JSON MBID and require unique same-stem local companions.
        for meta in sorted(directory.rglob("*.json")):
            if not meta.resolve().is_relative_to(root):raise ValueError("Metadata escapes dataset root")
            m=read(meta);mbid=m.get("mbid")
            if not isinstance(mbid,str) or not UUID.fullmatch(mbid) or mbid not in expected or mbid in seen:
                raise ValueError("Unknown or duplicate native recording MBID")
            found.add(mbid);seen.add(mbid)
            candidates=[p for p in (sibling(meta,".mp3"),sibling(meta,".mp3.mp3")) if p.is_file()]
            percussion=[sibling(meta,".multitrack-mridangam-"+x+".mp3") for x in ("left","right")]
            pair=all(p.is_file() for p in percussion)
            assets={k:p for k,p in (("metadata",meta),("sama",sibling(meta,".sama-manual.txt")),("tempo",sibling(meta,".tempo-manual.txt"))) if p.is_file()}
            paths={k:str(p.relative_to(root)) for k,p in assets.items()}
            for p in candidates+([*percussion] if pair else []):
                if not p.resolve().is_relative_to(root):raise ValueError("Audio escapes dataset root")
            artists,sessions=performer_ids(m)
            labels=m.get("taals",m.get("taala",[]))
            names=list(dict.fromkeys(str(x.get("common_name") or x.get("name")) for x in labels if x.get("common_name") or x.get("name")))
            refs=[];segments=[];ct=None;reason=None
            try:refs,segments,ct=annotations(meta,culture)
            except (ValueError,OSError) as ex:reason=str(ex)
            row=dict(mbid=mbid,culture=culture,metadata_duration_s=m.get("length",0)/1000 if isinstance(m.get("length"),(int,float)) else None,
                     paths=paths,annotation_sha256={k:sha256_file(p) for k,p in assets.items()},audio_file=str(candidates[0].relative_to(root)) if len(candidates)==1 else None,
                     native_percussion=[str(p.relative_to(root)) for p in percussion] if pair else [],
                     performer_mbids=artists,session_mbids=sessions,recording_taal_labels=names,
                     sam_s=refs,tempo_segments=segments,carnatic_tempo=ct,prior_saraga_mbid=mbid in old,
                     prior_pitch_sha256_match=(sha256_file(sibling(meta,".pitch.txt"))==old[mbid]["feature_sha256"]) if mbid in old and sibling(meta,".pitch.txt").is_file() else None,
                     prior_annotation_hash_matches={k:rowhash==old[mbid].get("annotation_sha256",{}).get(k) for k,rowhash in
                                                   ((k,sha256_file(p)) for k,p in assets.items() if k in ("sama","tempo")) if mbid in old},
                     split="excluded",group=None)
            cycles=stable_cycles(row)
            if not reason:
                if len(candidates)!=1:reason="missing_or_ambiguous_audio"
                elif not artists or not sessions:reason="missing_performer_or_session_identity"
                elif not cycles:reason="no_eligible_consecutive_sam_intervals"
            row.update(eligible=reason is None,excluded_reason=reason,stable_cycle_pairs=len(cycles))
            rows.append(row)
        if found!=expected:issues.append(dict(culture=culture,missing_metadata_mbids=sorted(expected-found)))
    if not rows:raise ValueError("No Saraga collection roots found")
    loads=group_splits(rows)
    summary={}
    for culture in CULTURES:
        r=[v for v in rows if v["culture"]==culture]
        summary[culture]=dict(recordings=len(r),audio_present=sum(bool(v["audio_file"]) for v in r),
                              annotated_sam_recordings=sum(bool(v["sam_s"]) for v in r),sam_markers=sum(len(v["sam_s"]) for v in r),
                              native_percussion_recordings=sum(bool(v["native_percussion"]) for v in r),
                              eligible=sum(v["eligible"] for v in r),eligible_native_percussion=sum(v["eligible"] and bool(v["native_percussion"]) for v in r),
                              stable_cycle_pairs=sum(v["stable_cycle_pairs"] for v in r),
                              excluded_reasons=dict(Counter(v["excluded_reason"] for v in r if not v["eligible"])))
    return dict(version=1,source="Saraga 1.5 local archives",doi=DOI,license=LICENSE,research_only=True,
                source_root=str(root),recordings=rows,summary=summary,split_counts=loads,
                groups_by_split={s:len({r["group"] for r in rows if r["split"]==s}) for s in SPLITS},
                culture_split_counts={c:{s:sum(r["culture"]==c and r["split"]==s for r in rows) for s in SPLITS} for c in CULTURES},
                issues=issues,limitation="Native MBID and companion-file linkage, not independently verified sample alignment. All Saraga partitions are development-only due to prior exposure; no blind-test claim. Named taal metadata is recording-level, not derived from cycle count.")


def frame_targets(times,row,duration):
    y=np.full(len(times),-1,dtype=np.int8);cycles=stable_cycles(row,duration)
    events=set()
    # Conservative negative labels only inside stable, explicitly annotated
    # consecutive cycles; guard the endpoints against time quantization/jitter.
    for a,b in cycles:
        i,j=np.searchsorted(times,[a+.07,b-.07])
        y[i:j]=0;events.update((a,b))
    for t in sorted(events):
        i=int(np.searchsorted(times,t));idx=min((max(0,i-1),min(len(times)-1,i)),key=lambda k:abs(times[k]-t))
        if abs(times[idx]-t)<=CLOCK:y[idx]=1
    return y,np.asarray(sorted(events),dtype=float),cycles


def check_split_isolation(rows):
    seen={}
    for r in rows:
        if not r["eligible"]:continue
        if r["split"] not in SPLITS or not r["group"]:raise ValueError("Missing valid development split")
        for key in ["recording:"+r["mbid"],"group:"+r["group"]]+["artist:"+a for a in r["performer_mbids"]]+["session:"+s for s in r["session_mbids"]]:
            if key in seen and seen[key]!=r["split"]:raise ValueError("Performer/session/recording split leakage")
            seen[key]=r["split"]


def prepare(index,output,*,source="auto",limit=None,culture=None,resume=False):
    index=Path(index);data=read(index);root=Path(data["source_root"]).resolve();out=Path(output)
    if data.get("license")!=LICENSE or data.get("research_only") is not True:raise ValueError("Expected local Saraga research manifest")
    if source not in {"auto","native","mix","hpss","demucs"} or culture not in (None,*CULTURES) or (limit is not None and limit<1):raise ValueError("Invalid preparation settings")
    check_split_isolation(data["recordings"])
    rows=[r for r in data["recordings"] if r["eligible"] and (culture is None or r["culture"]==culture) and (source!="native" or r["native_percussion"])]
    rows.sort(key=lambda r:(r["metadata_duration_s"] or float("inf"),r["mbid"]))
    # First sample each culture/split (and distinct group where possible), then
    # fill remaining slots by duration. Pilot is not a randomized evaluation.
    chosen=[];keys=set()
    for r in rows:
        key=(r["culture"],r["split"])
        if key not in keys:chosen.append(r);keys.add(key)
    chosen.extend(r for r in rows if r not in chosen)
    if limit is not None:chosen=chosen[:limit]
    settings=dict(source=source,culture=culture,limit=limit,selected_mbids=[r["mbid"] for r in chosen])
    index_hash=sha256_file(index)
    records=[];excluded=[]
    manifest_path=out/"manifest.json"
    if resume:
        if not manifest_path.is_file():raise ValueError("No preparation checkpoint to resume")
        saved=read(manifest_path)
        if saved.get("inventory_sha256")!=index_hash or saved.get("settings")!=settings:
            raise ValueError("Resume requires identical inventory and preparation settings")
        records=saved["recordings"]
        if len({r["mbid"] for r in records})!=len(records) or any(r["mbid"] not in settings["selected_mbids"] or sha256_file(local(out,r["feature_file"]))!=r["feature_sha256"] for r in records):
            raise ValueError("Existing checkpoint feature hash or identity mismatch")
    else:out.mkdir(parents=True,exist_ok=False)
    def checkpoint(complete):
        result=dict(version=1,doi=DOI,license=LICENSE,research_only=True,inventory_sha256=index_hash,
                    settings=settings,complete=complete,clock=dict(first_s=FIRST,hop_s=CLOCK,bands_hz=BANDS),
                    target_encoding=dict(unknown=-1,negative=0,positive=1),recordings=records,excluded=excluded,
                    counts_by_source=dict(Counter(r["source"] for r in records)),counts_by_split=dict(Counter(r["split"] for r in records)),
                    limitation="Local research features; no independent blind benchmark. Stable adjacent labeled cycles only; gaps remain unknown. Native stem duration checks do not prove sample alignment. Distinct source cohorts must be evaluated separately.")
        tmp=out/".manifest.tmp"
        tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n");tmp.replace(manifest_path)
        return result
    checkpoint(False)
    finished={r["mbid"] for r in records}
    for r in chosen:
        if r["mbid"] in finished:continue
        try:
            for k,digest in r["annotation_sha256"].items():
                if sha256_file(local(root,r["paths"][k]))!=digest:raise ValueError("Native metadata/annotation changed; rebuild inventory")
            meta=local(root,r["paths"]["metadata"])
            refs,segments,ct=annotations(meta,r["culture"])
            if read(meta).get("mbid")!=r["mbid"] or (refs,segments,ct)!=(r["sam_s"],r["tempo_segments"],r["carnatic_tempo"]):
                raise ValueError("Inventory annotations or recording identity differ from native files")
            mix=local(root,r["audio_file"]);mix_hash=sha256_file(mix);audio=decode(mix);duration=len(audio)/RATE
            if r["sam_s"] and r["sam_s"][-1]>duration+.05:raise ValueError("Sam timestamps exceed decoded recording")
            if any(s["end_s"]>duration+.1 for s in r["tempo_segments"]):raise ValueError("Tempo interval exceeds recording")
            method=source
            if method=="auto":method="native" if r["native_percussion"] else "hpss"
            stem_hashes={}
            if method=="native":
                paths=[local(root,p) for p in r["native_percussion"]]
                if len(paths)!=2:raise ValueError("Native mridangam pair required")
                stem_hashes={str(p.relative_to(root)):sha256_file(p) for p in paths}
                parts=[decode(p) for p in paths]
                if any(abs(len(x)-len(audio))>.05*RATE for x in parts):raise ValueError("Native stem length mismatch")
                # Same source clock; combine recorded left/right drum channels.
                drums=sum(np.pad(x[:len(audio)],(0,max(0,len(audio)-len(x)))) for x in parts)/2
                if any(sha256_file(p)!=stem_hashes[str(p.relative_to(root))] for p in paths):raise ValueError("Stem changed during extraction")
                label="saraga_native_mridangam_pair"
            elif method=="mix":drums=audio;label="mix_proxy"
            else:
                from .separation import stems
                _,drums=stems(mix,audio,method,None)
                label="demucs_drums" if method=="demucs" else "hpss_percussive_proxy"
            x=onset_envelope(drums).astype(np.float32);times=FIRST+CLOCK*np.arange(len(x))
            y,events,cycles=frame_targets(times,r,duration)
            if not np.any(y==1) or not np.any(y==0):raise ValueError("No positive and negative usable cycle frames")
            if sha256_file(mix)!=mix_hash:raise ValueError("Audio changed during extraction")
            if any(sha256_file(local(root,r["paths"][k]))!=v for k,v in r["annotation_sha256"].items()):raise ValueError("Annotation changed during extraction")
            path=out/(r["mbid"]+".npz")
            np.savez_compressed(path,onset_flux=x,time_s=times,sam_target=y,sam_reference_s=events)
            records.append(dict(mbid=r["mbid"],culture=r["culture"],split=r["split"],group=r["group"],source=label,
                                recording_sha256=mix_hash,stem_sha256=stem_hashes,annotation_sha256=r["annotation_sha256"],
                                feature_file=path.name,feature_sha256=sha256_file(path),duration_s=duration,frames=len(x),
                                positive=int((y==1).sum()),negative=int((y==0).sum()),unknown=int((y==-1).sum()),
                                reference_sam_count=len(events),stable_cycle_pairs=len(cycles),
                                recording_taal_labels=r["recording_taal_labels"],tempo_segments=r["tempo_segments"],carnatic_tempo=r["carnatic_tempo"]))
            print(f"Prepared {len(records)}/{len(chosen)}: {r['culture']} {label} {r['split']} {len(events)} sam markers",flush=True)
        except (OSError,ValueError,KeyError) as ex:
            excluded.append(dict(mbid=r["mbid"],reason=str(ex)));print(f"Skipped {r['mbid']}: {ex}",flush=True)
        checkpoint(False)
    return checkpoint(True)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="command",required=True)
    inv=sub.add_parser("inventory");inv.add_argument("root",type=Path);inv.add_argument("--previous",type=Path);inv.add_argument("-o","--output",type=Path,required=True)
    prep=sub.add_parser("prepare");prep.add_argument("inventory",type=Path);prep.add_argument("-o","--output",type=Path,required=True)
    prep.add_argument("--source",choices=["auto","native","hpss","mix","demucs"],default="auto");prep.add_argument("--limit",type=int)
    prep.add_argument("--culture",choices=CULTURES);prep.add_argument("--resume",action="store_true")
    prep.add_argument("--allow-research-only",action="store_true")
    a=p.parse_args()
    try:
        if a.output.exists() and not (a.command=="prepare" and a.resume):raise ValueError("Output already exists")
        if a.command=="inventory":
            result=inventory(a.root,a.previous)
            with a.output.open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
            print(json.dumps({k:result[k] for k in ("summary","split_counts","groups_by_split","culture_split_counts","issues")},indent=2))
        else:
            if not a.allow_research_only:p.error("Use --allow-research-only for authorized noncommercial local processing")
            if a.limit is not None and a.limit<1:p.error("--limit must be positive")
            result=prepare(a.inventory,a.output,source=a.source,limit=a.limit,culture=a.culture,resume=a.resume)
            print(json.dumps({k:result[k] for k in ("counts_by_source","counts_by_split","excluded")},indent=2))
    except (ValueError,OSError,KeyError) as ex:p.error(str(ex))

if __name__=="__main__":main()
