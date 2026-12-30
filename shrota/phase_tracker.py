"""V19.4a-c: sparse state-space phase tracking and native count decoding."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import sam_model as sam, sam_cycle, cycle_embedding as emb, taal_model as taal, joint_learned as joint
from .provenance import sha256_file

PERIODS=np.geomspace(70,4500,48)  # frame units; 0.7–45 s
CONFIGS=[(offset,drift,name) for offset in (-.1,0.,.1) for drift,name in ((0,0.),(2,0.),(2,.25))]
LIMITATION=("Research-only acoustic phase hypotheses. Observed candidate peaks only; skipped "
            "cycle boundaries and gaps are unknown. Native count/tempo and named taal "
            "hypotheses are unconfirmed; previously inspected Saraga development split.")


def prior(rows):
    gaps=[]
    for row in rows:
        if row["split"]!="train":continue
        _,_,_,ref=sam.arrays(row)
        gaps.extend((b-a)/sam.CLOCK for a,b,_ in emb.references(row,ref) if 70<=(b-a)/sam.CLOCK<=4500)
    if not gaps:raise ValueError("No eligible training cycle intervals")
    logs=np.log(PERIODS)
    # Smooth log-period prior; no evaluation annotations.
    h=np.sum(np.exp(-.5*((logs[:,None]-np.log(gaps)[None,:])/.18)**2),axis=1)+1
    return h/h.max(),len(gaps)


def name_weights(names,model):
    return np.asarray([max((v["score"]*model["weak_name_association"].get(c,{}).get(v["label"],0)/
                             max(1,max(model["weak_name_association"].get(c,{}).values(),default=1))
                             for v in names),default=0.) for c in model["classes"]])


def supports(z,scores,points,model,names):
    """Local acoustic recurrence sampled on period states; no phase labels."""
    if not len(points):return np.empty((0,len(PERIODS))),np.empty((0,len(PERIODS)))
    rows=[];conditioned=[];centers=[]
    weights=name_weights(names,model)
    for center in range(0,len(z),2000):
        a=max(0,center-4500);b=min(len(z),center+4500)
        x=z[a:b]
        impulse=np.zeros(len(x))
        p=points[(points>=a)&(points<b)]
        impulse[p-a]=scores[p]
        impulse=np.convolve(impulse,np.ones(9)/9,mode="same")
        def ac(v):
            v=v-v.mean();f=np.fft.rfft(v,1<<(2*len(v)-1).bit_length())
            k=np.fft.irfft(abs(f)**2)[:len(v)]
            return np.maximum(0,k/max(1e-9,float(k[0])))
        onset=ac(x.mean(axis=1));peak=ac(impulse)
        # Recurrence has less support when fewer than two full cycles fit.
        r=np.maximum(0,1-PERIODS/len(x))
        rec=(.65*np.interp(PERIODS,np.arange(len(peak)),peak,right=0)+
             .35*np.interp(PERIODS,np.arange(len(onset)),onset,right=0))*r
        c=np.zeros(len(PERIODS))
        for label,w in zip(model["classes"],weights):
            count,sub=joint.count_values(label)
            p1=np.interp(PERIODS/count,np.arange(len(onset)),onset,right=0)
            p2=np.interp(PERIODS*sub/count,np.arange(len(onset)),onset,right=0)
            c=np.maximum(c,w*np.maximum(p1,p2))
        rows.append(rec);conditioned.append(c);centers.append(center)
    nearest=np.minimum(len(rows)-1,np.rint(points/2000).astype(int))
    return np.asarray(rows)[nearest],np.asarray(conditioned)[nearest]


def lattice(scores,points,recurrence,condition,period_prior,threshold,drift,name_weight):
    """Viterbi over observed peaks, log-period state and minimum chain maturity.

    Background/restart state makes disjoint sections possible. Phase advances
    either one or two cycles between observed peaks; skipped cycles are not
    emitted. Adjacent period states model slowly changing cycle duration.
    """
    n=len(points);P=len(PERIODS)
    if n<3:return []
    values=np.full((n,P,3),-np.inf,dtype=np.float32)
    back=np.full((n,P,3),-1,dtype=np.int32)
    bg_value=0.;bg_id=-1
    qoffs=np.arange(-drift,drift+1)
    q=np.clip(np.arange(P)[:,None]+qoffs,0,P-1)
    transition=.18*np.abs(q-np.arange(P)[:,None])
    # Candidate predecessor positions for one or two elapsed periods.
    offsets=np.arange(-2,3)
    elapsed=np.array([1,2])
    pp=np.arange(P)
    for i in range(n):
        # Positive reward requires strong acoustic evidence relative to the
        # validation threshold. Recurrence support cannot create a peak.
        emission=2.5*(scores[points[i]]-threshold)+.6*recurrence[i]+.18*period_prior+name_weight*condition[i]-.12
        values[i,:,0]=bg_value-1.8+emission
        back[i,:,0]=bg_id
        if i:
            target=points[i]-PERIODS[:,None]*elapsed
            loc=np.searchsorted(points[:i],target)
            j=loc[:,:,None]+offsets
            valid=(j>=0)&(j<i)
            j=np.clip(j,0,i-1)
            gap=points[i]-points[j]
            residual=np.abs(gap/elapsed[None,:,None]-PERIODS[:,None,None])/PERIODS[:,None,None]
            valid &= residual<=.14
            penalty=2.5*residual+.8*(elapsed[None,:,None]-1)
            # P x skip x nearest x previous-period x maturity
            old=values[j[:,:,:,None],q[:,None,None,:],:]
            reward=old-penalty[:,:,:,None,None]-transition[:,None,None,:,None]
            reward=np.where(valid[:,:,:,None,None],reward,-np.inf)
            for stage,prev_stages in ((1,[0]),(2,[1,2])):
                r=reward[...,prev_stages].reshape(P,-1)
                ix=r.argmax(axis=1);winner=r[pp,ix]
                values[i,:,stage]=winner+emission
                e,k,h,s=np.unravel_index(ix,(2,len(offsets),len(qoffs),len(prev_stages)))
                prev_id=(j[pp,e,k]*P+q[pp,h])*3+np.asarray(prev_stages)[s]
                back[i,:,stage]=np.where(np.isfinite(winner),prev_id,-1)
        best=int(values[i,:,2].argmax())
        if values[i,best,2]>bg_value:
            bg_value=float(values[i,best,2]);bg_id=(i*P+best)*3+2
    chains=[];chain=[]
    while bg_id>=0:
        i,rem=divmod(bg_id,P*3);p,stage=divmod(rem,3)
        chain.append((int(points[i]),float(PERIODS[p])*sam.CLOCK))
        bg_id=int(back[i,p,stage])
        if stage==0:
            if len(chain)>=3:chains.append(list(reversed(chain)))
            chain=[]
    return list(reversed(chains))


def infer_counts(z,chains,model,names,culture):
    """Smooth count state within observed contiguous cycles, not across gaps."""
    result=[];weights=name_weights(names,model)
    classes=model["classes"];K=len(classes)
    for chain_id,chain in enumerate(chains):
        # Only observed adjacent boundaries for a one-cycle transition.
        runs=[];run=[]
        for (a,_),(b,p) in zip(chain,chain[1:]):
            if abs((b-a)*sam.CLOCK/p-1)>.16:
                if run:runs.append(run);run=[]
                continue
            run.append((a,b))
        if run:runs.append(run)
        for pairs in runs:
            x=np.stack([emb.features(z[a:b],model["stroke"]) for a,b in pairs])
            scores=emb.count_scores(x,model)
            emission=np.log(np.maximum(scores,1e-8))+.2*weights
            path=emission[0].copy();backs=[]
            change=.45*(1-np.eye(K))
            for e in emission[1:]:
                mat=path[:,None]-change
                backs.append(mat.argmax(axis=0));path=mat.max(axis=0)+e
            state=int(path.argmax());states=[state]
            for b in reversed(backs):state=int(b[state]);states.append(state)
            for (a,b),k in zip(pairs,reversed(states)):
                result.append(dict(start=a,end=b,count=classes[k],chain=chain_id,
                                   period_s=(b-a)*sam.CLOCK,native_rate=joint.rates(classes[k],(b-a)*sam.CLOCK,culture)))
    return result


def track(x,scores,model,names,period_prior,base_threshold,config,prepared=None):
    offset,drift,name=config
    if prepared is None:
        z=sam.normalize(x);points=sam.peaks(scores,.1)
        rec,condition=supports(z,scores,points,model,names)
    else:z,points,rec,condition=prepared
    chains=lattice(scores,points,rec,condition,period_prior,np.clip(base_threshold+offset,.15,.95),drift,name)
    return chains


def prepare(x,scores,model,names):
    z=sam.normalize(x);points=sam.peaks(scores,.1)
    return (z,points,*supports(z,scores,points,model,names))


def peak_indices(chains):
    return np.asarray(sorted({i for chain in chains for i,_ in chain}),dtype=int)


def validated_inputs(paths,parent,hard_path,embedding_path,taal_path,threads):
    hard=sam.read(Path(hard_path)/"model.json")
    if hard["parent_model_manifest_sha256"]!=sha256_file(Path(parent)/"model.json"):
        raise ValueError("Wrong hard-negative parent")
    selected=hard_path if hard["validation_comparison"]["selected"]=="hard" else parent
    model,m,rows,hashes=sam_cycle.load(paths,selected,threads)
    if hard["manifest_sha256"]!=hashes or sha256_file(Path(hard_path)/"weights.pt")!=hard["weights_sha256"]:
        raise ValueError("Hard-negative model mismatch")
    cm,_,ch=emb.load(paths,embedding_path);tm=sam.read(taal_path)
    if ch!=hashes or cm["culture"]!=m["culture"] or tm["manifest_sha256"]!=hashes or tm["culture"]!=m["culture"] or tm["source"]!=m["source"]:
        raise ValueError("Cohort mismatch")
    return model,m,cm,tm,rows,hashes,Path(selected)


def run(paths,parent,hard_path,embedding_path,taal_path,bundle_path,output,threads=4):
    bundle_path,output=Path(bundle_path),Path(output)
    if bundle_path.exists() or output.exists():raise ValueError("Use new output paths")
    model,m,cm,tm,rows,hashes,selected=validated_inputs(paths,parent,hard_path,embedding_path,taal_path,threads)
    p,n=prior(rows);threshold=m["validation"]["learned"]["threshold"]
    val={c:[] for c in CONFIGS};base=[]
    for row in rows:
        if row["split"]!="validation":continue
        x,y,t,ref=sam.arrays(row);scores=sam.predict(model,sam.normalize(x))
        names=taal.infer_recording(x,tm,culture=m["culture"],source=m["source"])["candidates"]
        q=prepare(x,scores,cm,names)
        base.append(sam.evaluate_indices(sam.peaks(scores,threshold),y,t,ref))
        for c in CONFIGS:
            chains=track(x,scores,cm,names,p,threshold,c,q)
            val[c].append(sam.evaluate_indices(peak_indices(chains),y,t,ref))
        print("validated phase recording",flush=True)
    grid=[dict(config=list(c),metrics=sam.aggregate(val[c])) for c in CONFIGS]
    objective=lambda v:v["metrics"]["by_tolerance_ms"]["70"]["micro"]["f1"]
    stages={"fixed_phase":max((v for v in grid if v["config"][1:]==[0,0.]),key=objective),
            "adaptive_phase":max((v for v in grid if v["config"][1:]==[2,0.]),key=objective),
            "taal_conditioned":max((v for v in grid if v["config"][1:]==[2,.25]),key=objective)}
    best=max(stages.values(),key=objective)
    baseline=sam.aggregate(base)
    method="phase" if best["metrics"]["by_tolerance_ms"]["70"]["micro"]["f1"]>baseline["by_tolerance_ms"]["70"]["micro"]["f1"] else "sam_only"
    # Save frozen validation-selected bundle before examining test references.
    files={"sam_manifest":selected/"model.json","sam_weights":selected/"weights.pt","embedding":Path(embedding_path),"taal":Path(taal_path)}
    root=bundle_path.parent.resolve()
    sources={}
    for key,path in files.items():
        resolved=path.resolve()
        if not resolved.is_relative_to(root):raise ValueError("All model files must be beneath bundle directory")
        sources[key]=dict(file=str(resolved.relative_to(root)),sha256=sha256_file(resolved))
    bundle=dict(version="19.5",research_only=True,license=sam.LICENSE,culture=m["culture"],source=m["source"],
                manifest_sha256=hashes,models=sources,sam_threshold=threshold,period_grid=PERIODS.tolist(),
                period_prior=p.tolist(),prior_intervals=n,config=best["config"],validation_selected_method=method,
                validation=grid,validation_stage_choices=stages,validation_sam_only=baseline,limitation=LIMITATION)
    bundle_path.parent.mkdir(parents=True,exist_ok=True)
    with bundle_path.open("x") as f:json.dump(bundle,f,indent=2,allow_nan=False)
    test={"phase":[],"sam_only":[],**{k:[] for k in stages}};intervals=[];truth=[];named_base=[];named_joint=[]
    for row in rows:
        if row["split"]!="development_test":continue
        x,y,t,ref=sam.arrays(row);scores=sam.predict(model,sam.normalize(x))
        names=taal.infer_recording(x,tm,culture=m["culture"],source=m["source"])["candidates"]
        q=prepare(x,scores,cm,names)
        stage_chains={k:track(x,scores,cm,names,p,threshold,v["config"],q) for k,v in stages.items()}
        for k,cs in stage_chains.items():test[k].append(sam.evaluate_indices(peak_indices(cs),y,t,ref))
        chains=next(stage_chains[k] for k,v in stages.items() if v["config"]==best["config"])
        cycles=infer_counts(q[0],chains,cm,names,m["culture"])
        pairs=[(v["start"],v["end"],v["count"]) for v in cycles]
        test["phase"].append(sam.evaluate_indices(peak_indices(chains),y,t,ref))
        test["sam_only"].append(sam.evaluate_indices(sam.peaks(scores,threshold),y,t,ref))
        intervals.append(joint.interval_metrics(pairs,emb.references(row,ref),t,m["culture"]))
        if taal.labels(row):
            truth.append(taal.labels(row));named_base.append({v["label"] for v in names})
            named_joint.append(joint.names_from_intervals(names,pairs,cm))
        print("evaluated phase recording",flush=True)
    report=dict(version="19.4a-c",research_only=True,license=sam.LICENSE,culture=m["culture"],source=m["source"],
                bundle_sha256=sha256_file(bundle_path),validation_selected_method=method,selected_config=best["config"],
                validation_stage_choices={k:v["config"] for k,v in stages.items()},
                methods={k:sam.aggregate(v) for k,v in test.items()},phase_cycle_metrics=joint.aggregate_intervals(intervals),
                weak_taal_metrics={"recording_head":taal.score_sets(named_base,truth,set(tm["calibrated_labels"])),
                                   "phase_filter":taal.score_sets(named_joint,truth,set(tm["calibrated_labels"]))} if truth else None,
                limitation=LIMITATION)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x") as f:json.dump(report,f,indent=2,allow_nan=False)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus",nargs="+",type=Path)
    for flag in ("parent","hard","embedding","taal","bundle"):p.add_argument("--"+flag,required=True,type=Path)
    p.add_argument("-o","--output",required=True,type=Path)
    p.add_argument("--threads",type=int,default=4);p.add_argument("--allow-research-only",action="store_true")
    a=p.parse_args()
    if not a.allow_research_only:p.error("Explicit local research authorization required")
    try:
        r=run(a.corpus,a.parent,a.hard,a.embedding,a.taal,a.bundle,a.output,a.threads)
        print(json.dumps({k:r[k] for k in ("culture","validation_selected_method","selected_config","methods","phase_cycle_metrics")},indent=2))
    except (ValueError,OSError,KeyError,ImportError) as e:p.error(str(e))


if __name__=="__main__":main()
