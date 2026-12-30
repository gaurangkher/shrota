"""V19.4: validation-gated joint sam, cycle count, pulse rate and weak taal hypotheses."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import sam_model as sam, sam_cycle as cycle, cycle_embedding as emb, taal_model as taal
from .provenance import sha256_file

CONFIGS=[(.3,0.),(.5,0.),(.7,0.),(.3,.5),(.5,.5),(.7,.5),(.3,1.),(.5,1.),(.7,1.)]
LIMITATION=("Joint acoustic hypotheses only; no confirmed sam, taal, matra or tempo. "
            "Named taal labels are weak recording-level evidence, not segment-level annotation. "
            "Count/tempo evaluated using predicted cycle boundaries, not oracle boundaries. "
            "Previously inspected Saraga development split; no blind generalization claim.")


def count_values(label):
    if "/" in label:
        count,sub=map(int,label.split("/"))
        return count,sub
    return int(label),1


def rates(label,period,culture):
    count,sub=count_values(label)
    if culture=="hindustani":
        return {"matras_per_minute":60*count/period}
    return {"published_units_per_minute":60*count/period,"beats_per_minute":60*count/sub/period}


def pulse_support(ac,lag,label):
    count,sub=count_values(label)
    # Test the expected beat/matra spacing, and native subdivision as
    # alternative pulse evidence; no equating Carnatic count with matras.
    steps=[lag/count,lag*sub/count]
    return max((max(0,float(ac[int(round(s))])) for s in steps if 5<=s<len(ac)-1),default=0.)


def acoustic_ac(z):
    a=z.mean(axis=1);a=a-a.mean()
    f=np.fft.rfft(a,1<<(2*len(a)-1).bit_length())
    ac=np.fft.irfft(abs(f)**2)[:min(len(a),2501)]
    return ac/max(1e-8,float(ac[0]))


def candidates(z,scores,model,name_candidates,threshold):
    evidence=cycle.window_evidence(scores)
    if evidence is None:
        return []
    p,lags,ac=evidence
    acoustic=acoustic_ac(z)
    # Sample the strongest acoustic score recurrences, retaining competing
    # period hypotheses instead of committing to the strongest accent.
    lags=lags[np.argsort(-ac[lags],kind="stable")][:6]
    result=[]
    for lag in lags:
        points=cycle.window_decode(scores,(p,np.array([lag]),ac),np.ones(len(cycle.LAGS)),threshold,0.,.08)
        pairs=[(a,b) for a,b in zip(points,points[1:]) if abs((b-a)-lag)<=min(70,.18*lag)]
        if len(pairs)<2:
            continue
        vectors=np.stack([emb.features(z[a:b],model["stroke"]) for a,b in pairs])
        count_score=emb.count_scores(vectors,model).mean(axis=0)
        for c,q in zip(model["classes"],count_score):
            compatibility=pulse_support(acoustic,lag,c)
            # Weak recording-level name association (training only). Not a
            # deterministic count->taal mapping or a label at this timestamp.
            assoc=model["weak_name_association"].get(c,{})
            name_support=max((v["score"]*assoc.get(v["label"],0)/max(1,max(assoc.values(),default=1))
                              for v in name_candidates),default=0.)
            result.append(dict(points=points,pairs=pairs,label=c,lag=int(lag),
                               acoustic=float(ac[lag])+.25*float(np.mean(scores[points])),
                               structure=float(q)+.5*compatibility+.15*name_support))
    return result


def prepare(x,scores,model,names,threshold):
    windows=[]
    z=sam.normalize(x)
    for start in range(0,len(scores),cycle.HOP):
        s=scores[start:start+cycle.WINDOW]
        if len(s)<800:break
        windows.append((start,len(s),candidates(z[start:start+len(s)],s,model,names,threshold)))
        if start+cycle.WINDOW>=len(scores):break
    return windows


def decode(scores,windows,weight):
    peaks=[];intervals=[]
    for i,(start,n,candidates_) in enumerate(windows):
        if not candidates_:continue
        best=max(candidates_,key=lambda c:(c["acoustic"]+weight*c["structure"],c["structure"]))
        lo=0 if i==0 else cycle.HOP//2
        hi=n if i==len(windows)-1 else cycle.HOP+cycle.HOP//2
        peaks.extend(start+j for j in best["points"] if lo<=j<hi)
        for a,b in best["pairs"]:
            # Own each cycle by its start. The end may cross the ownership
            # boundary, but must survive final peak reconciliation.
            if lo<=a<hi:intervals.append((start+a,start+b,best["label"]))
    peaks=np.asarray(sorted(set(peaks)),dtype=int)
    blocked=np.zeros(len(scores),dtype=bool);keep=[]
    for i in peaks[np.argsort(-scores[peaks],kind="stable")]:
        if not blocked[i]:
            keep.append(int(i));blocked[max(0,i-sam.MIN_GAP+1):i+sam.MIN_GAP]=True
    keep=sorted(keep);adjacent=set(zip(keep,keep[1:]))
    return np.asarray(keep,dtype=int),[(a,b,c) for a,b,c in intervals if (a,b) in adjacent]


def interval_metrics(pred,refs,t,culture):
    # One-to-one chronological matches require both boundaries within 250 ms.
    i=j=matched=correct=0
    period_errors=[];rate_errors={}
    pred=sorted(pred)
    while i<len(pred) and j<len(refs):
        a,b,c=pred[i];a,b=float(t[a]),float(t[b])
        x,y,k=refs[j]
        if a<x-.25:i+=1
        elif a>x+.25:j+=1
        elif b<y-.25:i+=1
        elif b>y+.25:j+=1
        else:
            matched+=1;correct+=int(c==k)
            period_errors.append(abs((b-a)/(y-x)-1))
            pr=rates(c,b-a,culture);rr=rates(k,y-x,culture)
            for key in rr:
                rate_errors.setdefault(key,[]).append(abs(pr[key]/rr[key]-1))
            i+=1;j+=1
    return dict(predicted=len(pred),reference=len(refs),matched=matched,count_correct=correct,
                period_errors=period_errors,rate_errors=rate_errors)


def aggregate_intervals(rows):
    n=sum(r["reference"] for r in rows);matched=sum(r["matched"] for r in rows)
    correct=sum(r["count_correct"] for r in rows)
    p=[x for r in rows for x in r["period_errors"]]
    rates_by_unit={}
    for r in rows:
        for key,values in r["rate_errors"].items():rates_by_unit.setdefault(key,[]).extend(values)
    return dict(reference_cycles=n,predicted_cycles=sum(r["predicted"] for r in rows),
                matched_cycles=matched,boundary_pair_recall=matched/max(1,n),
                matched_count_accuracy=correct/max(1,matched),end_to_end_count_recall=correct/max(1,n),
                median_matched_period_relative_error=float(np.median(p)) if p else None,
                median_matched_native_rate_relative_error={k:float(np.median(v)) for k,v in rates_by_unit.items()})


def names_from_intervals(names,intervals,model):
    if not intervals:return set()
    # Keep recording hypotheses only with training association to at least one
    # inferred count. Never manufacture a label from the cycle count alone.
    counts={c for _,_,c in intervals}
    return {v["label"] for v in names if any(model["weak_name_association"].get(c,{}).get(v["label"],0)>0 for c in counts)}


def run(paths,parent,hard_path,embedding_path,taal_path,output,threads=4):
    output=Path(output)
    if output.exists():raise ValueError("Output already exists")
    hard=sam.read(Path(hard_path)/"model.json")
    if hard["parent_model_manifest_sha256"]!=sha256_file(Path(parent)/"model.json"):
        raise ValueError("Hard-negative model has wrong parent")
    selected=hard_path if hard["validation_comparison"]["selected"]=="hard" else parent
    net,m,rows,hashes=cycle.load(paths,selected,threads)
    # Audit rejected candidate as well as selected weights.
    if hard["manifest_sha256"]!=hashes or hard["culture"]!=m["culture"] or hard["source"]!=m["source"] or sha256_file(Path(hard_path)/"weights.pt")!=hard["weights_sha256"]:
        raise ValueError("Hard-negative model fingerprint mismatch")
    cm,_,chashes=emb.load(paths,embedding_path)
    tm=sam.read(taal_path)
    if cm["culture"]!=m["culture"] or chashes!=hashes or tm["manifest_sha256"]!=hashes or tm["culture"]!=m["culture"] or tm["source"]!=m["source"]:
        raise ValueError("Joint model corpus/cohort mismatch")
    threshold=m["validation"]["learned"]["threshold"]
    val={c:[] for c in CONFIGS};val_base=[]
    for row in rows:
        if row["split"]!="validation":continue
        x,y,t,ref=sam.arrays(row);scores=sam.predict(net,sam.normalize(x))
        named=taal.infer_recording(x,tm,culture=m["culture"],source=m["source"])["candidates"]
        val_base.append(sam.evaluate_indices(sam.peaks(scores,threshold),y,t,ref))
        for th in sorted({c[0] for c in CONFIGS}):
            windows=prepare(x,scores,cm,named,th)
            for config in [c for c in CONFIGS if c[0]==th]:
                p,_=decode(scores,windows,config[1])
                val[config].append(sam.evaluate_indices(p,y,t,ref))
    vb=sam.aggregate(val_base)
    grid=[dict(config=list(c),metrics=sam.aggregate(val[c])) for c in CONFIGS]
    best=max(grid,key=lambda r:r["metrics"]["by_tolerance_ms"]["70"]["micro"]["f1"])
    selected_method="joint" if best["metrics"]["by_tolerance_ms"]["70"]["micro"]["f1"]>vb["by_tolerance_ms"]["70"]["micro"]["f1"] else "sam_only"
    test={"joint":[],"sam_only":[]};intervals=[];truth=[];joint_names=[];base_names=[]
    for row in rows:
        if row["split"]!="development_test":continue
        x,y,t,ref=sam.arrays(row);scores=sam.predict(net,sam.normalize(x))
        named=taal.infer_recording(x,tm,culture=m["culture"],source=m["source"])["candidates"]
        p,cycles=decode(scores,prepare(x,scores,cm,named,best["config"][0]),best["config"][1])
        test["joint"].append(sam.evaluate_indices(p,y,t,ref))
        test["sam_only"].append(sam.evaluate_indices(sam.peaks(scores,threshold),y,t,ref))
        intervals.append(interval_metrics(cycles,emb.references(row,ref),t,m["culture"]))
        if taal.labels(row):
            truth.append(taal.labels(row));base_names.append({v["label"] for v in named})
            joint_names.append(names_from_intervals(named,cycles,cm))
    supported=set(tm["calibrated_labels"])
    report=dict(version="19.4",culture=m["culture"],source=m["source"],research_only=True,license=sam.LICENSE,
                manifest_sha256=hashes,selected_sam_model="hard" if selected==hard_path else "parent",
                model_sha256={k:sha256_file(p) for k,p in {"sam":Path(selected)/"model.json","hard":Path(hard_path)/"model.json","embedding":embedding_path,"taal":taal_path}.items()},
                validation_grid=grid,validation_sam_only=vb,validation_selected_method=selected_method,selected_config=best["config"],
                methods={k:sam.aggregate(v) for k,v in test.items()},joint_cycle_metrics=aggregate_intervals(intervals),
                weak_taal_metrics={"recording_head":taal.score_sets(base_names,truth,supported),"joint_filter":taal.score_sets(joint_names,truth,supported)} if truth else None,
                limitation=LIMITATION)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x") as f:json.dump(report,f,indent=2,allow_nan=False)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus",nargs="+",type=Path)
    for flag in ("parent","hard","embedding","taal"):p.add_argument("--"+flag,required=True,type=Path)
    p.add_argument("-o","--output",required=True,type=Path);p.add_argument("--threads",type=int,default=4)
    p.add_argument("--allow-research-only",action="store_true")
    a=p.parse_args()
    if not a.allow_research_only:p.error("Explicit local research authorization required")
    try:
        r=run(a.corpus,a.parent,a.hard,a.embedding,a.taal,a.output,a.threads)
        print(json.dumps({k:r[k] for k in ("culture","selected_sam_model","validation_selected_method","methods","joint_cycle_metrics")},indent=2))
    except (ValueError,OSError,KeyError,ImportError) as e:p.error(str(e))


if __name__=="__main__":main()
