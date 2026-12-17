"""Evaluate automatic pitch-class Sa on the held-out HMD recordings.

Only predominant pitch is available in this corpus, not separate stems.
No tuning, learned training, or threshold calibration takes place here.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from .tonic import joint_tonic, cents_distance
from .melody import tonic_candidates
from .raga_model import load_model, recording_features, rank_features

def benchmark(manifest, model_path, tonic_ranker=None):
    path=Path(manifest)
    data=json.loads(path.read_text())
    if not data.get("complete"):raise ValueError("Incomplete corpus")
    loaded=load_model(model_path)
    model=loaded[0]
    excluded=set(model.get("training_ids",[]))|set(model.get("validation_ids",[]))
    if tonic_ranker:
        from .tonic_model import load
        tm=load(tonic_ranker)[0]
        excluded|=set(tm["splits"]["train"])|set(tm["splits"]["validation"])
    rows=[]
    for rec in data["recordings"]:
        if rec["split"]!="test":continue
        if rec.get("sa_source", "supplied_reference") != "supplied_reference":raise ValueError("Estimated Sa cannot be evaluated as tonic ground truth")
        if rec["id"] in excluded or rec["feature_sha256"] in set(model.get("training_feature_sha256",[])):
            raise ValueError("Test recording was used for training or validation")
        with np.load(path.parent/rec["file"],allow_pickle=False) as z:
            times,hz=z["times"],z["hz"]
        grid=np.arange(.04,times[-1],.01)
        hi=np.searchsorted(times,grid).clip(0,len(times)-1)
        lo=np.maximum(hi-1,0)
        idx=np.where(abs(times[lo]-grid)<=abs(times[hi]-grid),lo,hi)
        h=np.where(abs(times[idx]-grid)<=.02,hz[idx],0.)
        h=np.where((h>0)&(h<=1600),h,0.)
        legacy=tonic_candidates(h[h>0]) if np.any(h>0) else []
        joint=joint_tonic(h,loaded_model=loaded,tonic_ranker=tonic_ranker)
        gt=rec["sa_hz"]
        def distance(f):return round(cents_distance(f,gt),2) if f else None
        def correct(f):return f is not None and distance(f)<=50
        row=dict(id=rec["id"],raga=rec["raga"],actual_sa=gt,
            legacy_sa=legacy[0]["hz"] if legacy else None,joint_sa=joint["selected_sa_hz"],status=joint["status"])
        row.update(legacy_correct=correct(row["legacy_sa"]),joint_correct=correct(row["joint_sa"]),
                   joint_top3=any(correct(c["sa_hz"]) for c in joint["candidates"][:3]),
                   legacy_top3=any(correct(c["hz"]) for c in legacy[:3]))
        for key in ("legacy","joint"):
            sa=row[key+"_sa"];f,_=recording_features(grid,h,sa) if sa else (None,[])
            row[key+"_raga"]=rank_features(f,loaded)[0]["raga"] if f is not None else None
        f,_=recording_features(grid,h,gt)
        row["supplied_sa_raga"]=rank_features(f,loaded)[0]["raga"] if f is not None else None
        rows.append(row)
        print(f"{len(rows)}: {rec['raga']}: legacy={row['legacy_correct']}, joint={row['joint_correct']}",flush=True)
    if not rows:raise ValueError("No held-out tracks")
    selected=[r for r in rows if r["status"]=="estimated"]
    counts={key:sum(r[key] for r in rows) for key in ("legacy_correct","joint_correct","legacy_top3","joint_top3")}
    counts.update({key+"_raga_correct":sum(r[key+"_raga"]==r["raga"] for r in rows) for key in ("legacy","joint","supplied_sa")})
    return dict(recordings=len(rows),counts=counts,tonic_ranker_used=bool(tonic_ranker),estimated_count=len(selected),
                correct_when_estimated=sum(r["joint_correct"] for r in selected),
                limitation="Held-out classical predominant pitch only; not a benchmark of accompaniment or bass fusion; heuristic thresholds, not calibrated confidence.",details=rows)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("manifest",type=Path);p.add_argument("--model",required=True,type=Path);p.add_argument("--tonic-ranker",type=Path);p.add_argument("-o","--output",required=True,type=Path)
    a=p.parse_args()
    if a.output.exists():p.error("Output already exists")
    result=benchmark(a.manifest,a.model,a.tonic_ranker)
    with a.output.open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(result["counts"])
