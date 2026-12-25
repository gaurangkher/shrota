"""Prepare local isolated-drum transient features, with rights and reviewed-label gates."""
import argparse
import json
from pathlib import Path

import numpy as np

from .annotator import ReviewStore, read, sha
from .benchmark_p0 import EVENTS, inventory, reviewed


def features(report):
    quality=report.get("analysis_quality",{})
    if quality.get("isolated_stems") is not True or quality.get("separation")!="demucs":
        raise ValueError("No verified isolated Demucs percussion evidence")
    rows=report.get("tabla",{}).get("strokes",[])
    if not rows:raise ValueError("No isolated percussion transients available")
    times=np.array([r["time_s"] for r in rows],dtype=np.float64)
    x=np.array([r["features"] for r in rows],dtype=np.float32)
    if x.shape!=(len(times),36) or not np.isfinite(x).all() or not np.isfinite(times).all() or np.any(np.diff(times)<=0) or np.any(times<0) or np.any(times>=report["duration_s"]):
        raise ValueError("Invalid isolated transient feature arrays")
    return times,x


def targets(times,ann):
    """-1 unknown, 0 reviewed negative, 1 reviewed positive; no pseudo-labels."""
    y=np.full((len(times),len(EVENTS)),-1,dtype=np.int8)
    segment_id=np.full(len(times),-1,dtype=np.int32)
    segments=[]
    for i,s in enumerate(ann.get("rhythm_segments",[])):
        inside=(times>=s["start_s"]) & (times<s["end_s"])
        segment_id[inside]=i
        item={k:v for k,v in s.items() if k not in EVENTS}
        item["reference_counts"]={}
        for j,(field,tolerance) in enumerate(EVENTS.items()):
            if field not in s:continue
            ref=np.array(s[field],dtype=float)
            if field in s.get("complete_events",[]):y[inside,j]=0
            # Only mark positives nearest to each annotated event; don't turn every
            # adjacent transient into a positive. Retain missed references as counts.
            candidates=np.flatnonzero(inside); used=set(); hits=0
            for event in ref:
                ranked=sorted(candidates,key=lambda n:abs(times[n]-event))
                nearest=next((n for n in ranked if n not in used and abs(times[n]-event)<=tolerance),None)
                if nearest is not None:y[nearest,j]=1;used.add(nearest);hits+=1
            item["reference_counts"][field]={"total":len(ref),"matched_transients":hits}
        segments.append(item)
    return y,segment_id,segments


def prepare(manifest,audio_dir,out,review_dir,include_diagnostics=False):
    manifest=Path(manifest).resolve();data=inventory(read(manifest));store=ReviewStore(manifest,audio_dir,review_dir)
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    index=[];excluded=[];totals={}
    for e in data["songs"]:
        k=e["id"];split=e["split"]
        try:
            if split=="diagnostic":
                if not include_diagnostics:raise ValueError("Diagnostic features explicitly opt-in")
                ann={}
            else:
                if e.get("training_rights")!="authorized" or not isinstance(e.get("rights_basis"),str) or not e["rights_basis"].strip():
                    raise ValueError("Document training/evaluation permission first")
                if e.get("status")!="reviewed":raise ValueError("Independent reviewed rhythm labels required")
            audio,digest,_=store.recording(k);report_path=manifest.parent/e["report"];report=read(report_path)
            if split!="diagnostic":
                ann=reviewed(e,report)
                if not ann.get("rhythm_segments"):raise ValueError("No reviewed rhythm segments")
                if not any(s.get("kind")=="taal" and s.get("matras_per_cycle") and "sam_s" in s.get("complete_events",[]) and s.get("sam_s") for s in ann["rhythm_segments"]):
                    raise ValueError("Need independently reviewed taal cycle count and exhaustive sam annotations")
            times,x=features(report);y,seg,segments=targets(times,ann)
            if split!="diagnostic" and (not np.any(y[:,0]==1) or not np.any(y[:,0]==0)):
                raise ValueError("No usable positive/negative sam transient examples")
            # Separate namespaces prevent accidental training on diagnostic recordings.
            directory=out/split;directory.mkdir(exist_ok=True)
            path=directory/(k+".npz")
            np.savez_compressed(path,time_s=times,features=x,event_targets=y,segment_id=seg)
            item=dict(id=k,domain=e["domain"],group=e["group"],split=split,recording_sha256=digest,
                      report_sha256=sha(report_path),feature_sha256=sha(path),file=str(path.relative_to(out)),transients=len(times),
                      extraction="demucs_report_stroke_features_36",training_eligible=split=="train",
                      rights=e.get("training_rights","pending"),segments=segments,
                      labels={f:{"positive":int((y[:,j]==1).sum()),"negative":int((y[:,j]==0).sum()),"unknown":int((y[:,j]==-1).sum())} for j,f in enumerate(EVENTS)})
            index.append(item);s=totals.setdefault(split,{"recordings":0,"transients":0,"sam_positive":0,"sam_negative":0});s["recordings"]+=1;s["transients"]+=len(times);s["sam_positive"]+=item["labels"]["sam_s"]["positive"];s["sam_negative"]+=item["labels"]["sam_s"]["negative"]
        except (ValueError,OSError,KeyError,TypeError) as ex:excluded.append({"id":k,"reason":str(ex)})
    groups={s:len({r["group"] for r in index if r["split"]==s}) for s in ("train","validation","blind_test")}
    ready=groups["train"]>=2 and groups["validation"]>=1 and groups["blind_test"]>=1
    result=dict(version=1,event_columns=list(EVENTS),target_encoding={"unknown":-1,"negative":0,"positive":1},
                feature_dim=36,recordings=index,excluded=excluded,by_split=totals,independent_groups=groups,
                minimum_split_gate_met=ready,limitation="Transient candidates only, not continuous drum audio or tabla bol labels. Missed sam events remain in reference counts. No diagnostic samples qualify for training. Split gate is a minimal engineering check, not scientific sample sufficiency.")
    (out/"index.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("manifest",type=Path)
    for flag in ("audio-dir","reviews","output"):p.add_argument("--"+flag,type=Path,required=True)
    p.add_argument("--include-diagnostics",action="store_true");a=p.parse_args()
    try:
        result=prepare(a.manifest,a.audio_dir,a.output,a.reviews,a.include_diagnostics)
        print(json.dumps({k:v for k,v in result.items() if k!="recordings"},indent=2))
    except (ValueError,OSError,KeyError) as ex:p.error(str(ex))

if __name__=="__main__":main()
