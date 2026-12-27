"""V17.6: train-only prototypes and validation-calibrated selective recognition.

Simulated unknowns mask the true class from the training prototype bank. This
tests rejection of absent classes, not arbitrary real-world out-of-domain audio.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from .raga_model import recording_features, DIM
from .corpus_manager import pitch_fingerprint

VERSION=1
LIMITATION="HMD supplied-Sa prototype diagnostic with class-masked pseudo-unknowns; not independently validated on genuinely unseen ragas or film/fusion music. Distances are not probabilities."


def rank(x,model,exclude=None):
    centers=np.asarray(model["centroids"])
    d=np.sum((centers-x)**2,axis=1)
    indices=[int(i) for i in np.argsort(d,kind="stable") if model["labels"][i]!=exclude]
    if len(indices)<2:return []
    return [dict(raga=model["labels"][i],distance=float(d[i])) for i in indices]


def observation(x,label,model,unknown=False):
    rows=rank(x,model,label if unknown else None)
    return dict(distance=rows[0]["distance"],margin=rows[1]["distance"]-rows[0]["distance"],
                correct=not unknown and rows[0]["raga"]==label)


def gate(rows,threshold):
    return [r for r in rows if threshold and r["distance"]<=threshold["max_distance"] and r["margin"]>=threshold["min_margin"]]


def calibrate(known,unknown):
    candidates=[]
    for d in sorted(set(r["distance"] for r in known)):
        for margin in sorted(set(r["margin"] for r in known)):
            t=dict(max_distance=d,min_margin=margin)
            k=gate(known,t);u=gate(unknown,t)
            if len(k)>=15 and sum(x["correct"] for x in k)/len(k)>=.85 and len(u)/max(1,len(unknown))<=.10:
                candidates.append((len(k),sum(x["correct"] for x in k),-len(u),-d,margin,t))
    return max(candidates,key=lambda x:x[:-1])[-1] if candidates else None


def metrics(known,unknown,t):
    k=gate(known,t);u=gate(unknown,t)
    return dict(known=len(known),known_top1=sum(r["correct"] for r in known),
                accepted_known=len(k),correct_accepted=sum(r["correct"] for r in k),
                masked_unknown=len(unknown),accepted_masked_unknown=len(u))


def train(manifest,model_path,benchmark_path):
    p=Path(manifest);mp,bp=Path(model_path),Path(benchmark_path)
    if mp.resolve()==bp.resolve() or mp.exists() or bp.exists():raise ValueError("Use distinct new paths")
    d=json.loads(p.read_text())
    if not d.get("complete") or d.get("task")!="raga":raise ValueError("Expected complete HMD raga training view")
    folds=defaultdict(list);artist_split={};ids=set();fps=set()
    for r in d["recordings"]:
        if r.get("corpus_source")!="CompMusic HMD" or r.get("sa_source")!="supplied_reference":raise ValueError("Only documented HMD supplied Sa")
        a,s=r["artist"],r["split"]
        if not a or s not in ("train","validation","test") or artist_split.setdefault(a,s)!=s:raise ValueError("Invalid artist split")
        if r["id"] in ids or r["normalized_pitch_sha256"] in fps:raise ValueError("Duplicate recording")
        ids.add(r["id"]);fps.add(r["normalized_pitch_sha256"])
        with np.load(p.parent/r["file"],allow_pickle=False) as z:t,h=z["times"],z["hz"]
        if pitch_fingerprint(t,h)!=r["normalized_pitch_sha256"]:raise ValueError("Invalid feature hash")
        x,_=recording_features(t,h,r["sa_hz"])
        if x is not None:folds[s].append((r["raga"],a,x))
    groups=defaultdict(lambda:defaultdict(list))
    for label,a,x in folds["train"]:groups[label][a].append(x)
    labels=sorted(groups);centers=[np.mean([np.mean(xs,axis=0) for xs in groups[l].values()],axis=0) for l in labels]
    model=dict(version=VERSION,source="CompMusic HMD",license="CC BY 4.0",labels=labels,centroids=np.asarray(centers).tolist(),
               manifest_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),limitation=LIMITATION)
    def obs(s):
        known=[observation(x,l,model) for l,_,x in folds[s] if l in groups]
        unknown=[observation(x,l,model,True) for l,_,x in folds[s] if l in groups]
        return known,unknown
    vk,vu=obs("validation");tk,tu=obs("test")
    threshold=calibrate(vk,vu);model["threshold"]=threshold
    report=dict(validation=metrics(vk,vu,threshold),test=metrics(tk,tu,threshold),threshold=threshold,
                counts={k:len(v) for k,v in folds.items()},classes=len(labels),limitation=LIMITATION)
    for path,obj in ((mp,model),(bp,report)):
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("x") as f:json.dump(obj,f,indent=2,allow_nan=False)
    return report


def load(path):
    m=json.loads(Path(path).read_text());x=np.asarray(m["centroids"])
    if m.get("version")!=VERSION or m.get("source")!="CompMusic HMD" or x.shape!=(len(m["labels"]),DIM) or not np.isfinite(x).all() or len(x)<3 or len(set(m["labels"]))!=len(x):
        raise ValueError("Invalid open-raga model")
    t=m.get("threshold")
    if t is not None and (not all(np.isfinite(t[k]) and t[k]>=0 for k in ("max_distance","min_margin"))):raise ValueError("Invalid gate")
    return m


def apply(report,route,tonal,path=None):
    m=report["melody"];reasons=[];ranking=[];t=None
    if route["route"] in ("harmonic","unresolved"):reasons.append("framework_does_not_establish_raga")
    if tonal["center_disagreement"]:reasons.append("competing_tonal_centers")
    if report.get("analysis_quality",{}).get("stable_fraction",0)<.2:reasons.append("sparse_stable_melody")
    if not path:reasons.append("no_open_set_model")
    else:
        model=load(path);t=model.get("threshold")
        c=m.get("contour");sa=m.get("sa_hz")
        if c and sa:
            h=np.array([v or 0. for v in c["hz"]]);times=c["first_s"]+np.arange(len(h))*c["hop_s"]
            x,_=recording_features(times,h,sa)
            if x is not None:
                ranking=rank(x,model)[:3]
        if not ranking:reasons.append("insufficient_features")
        elif not t or not gate([dict(distance=ranking[0]["distance"],margin=ranking[1]["distance"]-ranking[0]["distance"])],t):
            reasons.append("validation_gate_not_met")
        else:
            learned=m.get("learned_raga",{}).get("ranking",[])
            if not learned or learned[0]["raga"]!=ranking[0]["raga"]:reasons.append("model_disagreement")
        if ranking:
            # Require actual phrase specificity in the existing grammar evidence, not scale alone.
            grammar=next((x for x in m.get("raga_hypotheses",[]) if x["name"]==ranking[0]["raga"]),{})
            if not grammar.get("phrase_evidence",{}).get("distinctive_in_catalog"):reasons.append("no_distinctive_phrase_evidence")
    return dict(status="abstain" if reasons else "selective_hypothesis",selected=None if reasons else ranking[0]["raga"],
                ranked_candidates=ranking,blockers=reasons,threshold=t,confirmed=False,
                model=Path(path).name if path else None,model_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None,
                limitation=LIMITATION)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("manifest");p.add_argument("--model",required=True);p.add_argument("--benchmark",required=True);a=p.parse_args()
    try:print(json.dumps(train(a.manifest,a.model,a.benchmark),indent=2))
    except (OSError,ValueError,KeyError) as exc:p.error(str(exc))

if __name__=="__main__":main()
