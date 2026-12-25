"""Supervised, transposition-equivariant Sa ranker from annotated pitch tracks."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .melody import tonic_candidates
from .raga_model import resample, softmax

VERSION=1
DIM=12*7+1
DIM_V2=DIM+12*5


def features(hz,hop=.02):
    """One 12-candidate feature matrix. No ground-truth Sa at inference."""
    h=np.asarray(hz,float)
    if h.ndim!=1 or not np.isfinite(h).all() or np.any(h<0) or not np.isfinite(hop) or hop<=0:raise ValueError("Invalid pitch contour")
    good=h>0
    if good.sum()<max(50,.08*len(h)):return None
    midi=np.zeros(len(h));midi[good]=69+12*np.log2(h[good]/440)
    tuning=np.angle(np.mean(np.exp(2j*np.pi*midi[good])))/(2*np.pi)
    rounded=np.rint(midi-tuning).astype(int)
    stable=good&(abs(midi-tuning-rounded)<=.35)
    steps=np.where(stable,rounded,-999)
    edges=np.r_[0,np.flatnonzero(np.diff(steps))+1,len(h)]
    duration=np.bincount(rounded[stable]%12,minlength=12).astype(float)
    long=np.zeros(12); events=np.zeros(12);ends=np.zeros(12);starts=np.zeros(12);low=np.zeros(12);presence=np.zeros(12)
    notes=[(steps[a],a,b) for a,b in zip(edges[:-1],edges[1:]) if steps[a]!=-999 and (b-a)*hop>=.06]
    if not notes:return None
    for i,(s,a,b) in enumerate(notes):
        pc=s%12;events[pc]+=1
        if (b-a)*hop>=.35:long[pc]+=b-a
        if i==0 or (a-notes[i-1][2])*hop>=.25:starts[pc]+=1
        if i==len(notes)-1 or (notes[i+1][1]-b)*hop>=.25:ends[pc]+=1
    lower=np.quantile(rounded[stable],.25)
    mask=stable&(rounded<=lower)
    low=np.bincount(rounded[mask]%12,minlength=12).astype(float)
    size=max(1,round(15/hop))
    for a in range(0,len(h),size):
        pcs=rounded[a:a+size][stable[a:a+size]]%12
        if len(pcs):presence+=np.bincount(pcs,minlength=12)>=.02*len(pcs)
    blocks=[np.sqrt(x/max(x.sum(),1)) for x in (duration,long,events,ends,starts,low,presence)]
    prior=np.zeros(12)
    for c in tonic_candidates(h[good]):
        pc=round(69+12*np.log2(c["hz"]/440))%12
        prior[pc]=c["relative_support"]
    return np.array([np.r_[np.concatenate([np.roll(x,-pc) for x in blocks]),prior[pc]] for pc in range(12)])

def features_v2(hz,hop=.02):
    """Add section consistency and cadence evidence; all rotations remain equivariant.

    Measurements are predominant-pitch proxies, not drone/stem measurements.
    """
    h=np.asarray(hz,float);base=features(h,hop)
    if base is None:return None
    good=h>0;midi=np.zeros(len(h));midi[good]=69+12*np.log2(h[good]/440)
    tuning=np.angle(np.mean(np.exp(2j*np.pi*midi[good])))/(2*np.pi)
    rounded=np.rint(midi-tuning).astype(int); stable=good&(abs(midi-tuning-rounded)<=.35)
    size=max(1,round(15/hop)); hist=[]; tops=[]
    for a in range(0,len(h),size):
        mask=stable[a:a+size];pc=rounded[a:a+size][mask]%12
        if len(pc)<max(30,.15*len(mask)):continue
        local=np.bincount(pc,minlength=12).astype(float);local/=local.sum();hist.append(local)
        # Fractional ties avoid choosing an absolute pitch class by order.
        top=local>=local.max()-1e-12;tops.append(top/top.sum())
    mean=np.mean(hist,axis=0) if hist else np.zeros(12)
    consensus=np.mean(tops,axis=0) if tops else np.zeros(12)
    # Persistent support weights notes that recur throughout a performance.
    consistency=np.mean(np.asarray(hist)>=.06,axis=0) if hist else np.zeros(12)
    steps=np.where(stable,rounded,-999);edges=np.r_[0,np.flatnonzero(np.diff(steps))+1,len(steps)]
    notes=[(steps[a],a,b) for a,b in zip(edges[:-1],edges[1:]) if steps[a]!=-999 and (b-a)*hop>=.06]
    cadence=np.zeros(12);returns=np.zeros(12)
    for i,(note,a,b) in enumerate(notes):
        if i+1==len(notes) or (notes[i+1][1]-b)*hop>=.25:
            cadence[note%12]+=min(2.,(b-a)*hop)
        if i and (a-notes[i-1][2])*hop<=.25 and abs(note-notes[i-1][0]) in (1,2,5,7):
            returns[note%12]+=min(1.,(b-a)*hop)
    blocks=[np.sqrt(x/max(x.sum(),1e-12)) for x in (mean,consensus,consistency,cadence,returns)]
    return np.array([np.r_[base[pc],np.concatenate([np.roll(x,-pc) for x in blocks])] for pc in range(12)])

def load(path):
    m=json.loads(Path(path).read_text())
    w=np.asarray(m["weights"],float)
    if m.get("version") not in (1,2) or w.shape!=((DIM_V2 if m.get("version")==2 else DIM),) or not np.isfinite(w).all() or not 0<=m["fusion_weight"]<=1:
        raise ValueError("Invalid tonic ranker")
    return m,w

def rank(hz,loaded,hop=.02):
    x=(features_v2 if loaded[0].get("version")==2 else features)(hz,hop)
    if x is None:return None
    return softmax(np.einsum("ij,j->i",x,loaded[1]))

def train(manifest,output,benchmark,feature_version=1):
    if feature_version not in (1,2):raise ValueError("Unknown feature version")
    extract=features_v2 if feature_version==2 else features
    dim=DIM_V2 if feature_version==2 else DIM
    path=Path(manifest);out=Path(output);bench_path=Path(benchmark)
    if out.exists() or bench_path.exists():raise ValueError("Output already exists")
    data=json.loads(path.read_text())
    if not data.get("complete"):raise ValueError("Incomplete corpus")
    folds={s:[] for s in ("train","validation","test")};artists={};ids=set();hashes=set()
    for r in data["recordings"]:
        if r.get("sa_source", "supplied_reference") != "supplied_reference":raise ValueError("Estimated Sa cannot be used as supervised tonic ground truth")
        if r["id"] in ids or r["feature_sha256"] in hashes:raise ValueError("Duplicate recording")
        ids.add(r["id"]);hashes.add(r["feature_sha256"])
        if artists.setdefault(r["artist"],r["split"])!=r["split"]:raise ValueError("Artist leakage")
        with np.load(path.parent/r["file"],allow_pickle=False) as z:h=resample(z["times"],z["hz"])
        x=extract(h)
        if x is None:continue
        target=round(69+12*np.log2(r["sa_hz"]/440))%12
        folds[r["split"]].append((r,x,target))
    def arrays(s):
        if not folds[s]:raise ValueError("Empty fold")
        return np.stack([r[1] for r in folds[s]]),np.array([r[2] for r in folds[s]])
    x,y=arrays("train");v,vy=arrays("validation");t,ty=arrays("test")
    w=np.zeros(dim);target=np.eye(12)[y]
    # Recording-level listwise loss: all rotations compete within the same track.
    for _ in range(1500):
        p=softmax(np.einsum("nkd,d->nk",x,w))
        grad=np.einsum("nk,nkd->d",p-target,x)/len(x)+.015*w
        w-=.4*grad
    def predictions(x):return softmax(np.einsum("nkd,d->nk",x,w))
    def fused(x,p,weight):return (1-weight)*x[:,:,DIM-1]+weight*p/p.max(axis=1,keepdims=True)
    vp=predictions(v)
    # Select integration weight only against validation, before inspecting test.
    weights=(.25,.5,.75,1.)
    weight=max(weights,key=lambda a:np.mean(fused(v,vp,a).argmax(axis=1)==vy))
    def metrics(p,y):return dict(top1=int(np.sum(p.argmax(axis=1)==y)),top3=int(np.sum(np.any(np.argsort(-p,axis=1)[:,:3]==y[:,None],axis=1))),recordings=len(y))
    tp=predictions(t)
    # Calibrate only a selective ranker decision, never the joint or fusion-domain gate.
    margins=np.sort(vp,axis=1)[:,-1]-np.sort(vp,axis=1)[:,-2];cutoff=None
    for cut in (0.,.025,.05,.075,.10,.15,.20,.30,.40):
        mask=margins>=cut
        if mask.sum()>=max(10,len(vy)//3) and (vp.argmax(axis=1)[mask]==vy[mask]).mean()>=.9:
            cutoff=cut;break
    test_margins=np.sort(tp,axis=1)[:,-1]-np.sort(tp,axis=1)[:,-2]
    selected=test_margins>=cutoff if cutoff is not None else np.zeros(len(ty),bool)
    selective=dict(validation_margin_threshold=cutoff,test_accepted=int(selected.sum()),test_correct=int((tp.argmax(axis=1)[selected]==ty[selected]).sum()),test_total=len(ty),limitation="Validation-selected diagnostic coverage; not a calibrated probability or joint estimator threshold.")
    report=dict(feature_version=feature_version,selective_ranker=selective,counts={s:len(r) for s,r in folds.items()},validation=dict(legacy=metrics(v[:,:,DIM-1],vy),ranker=metrics(vp,vy),fused=metrics(fused(v,vp,weight),vy)),
        test=dict(legacy=metrics(t[:,:,DIM-1],ty),ranker=metrics(tp,ty),fused=metrics(fused(t,tp,weight),ty)),fusion_weight=weight,
        predictions=[dict(id=r["id"],actual=int(y),legacy=int(a),ranker=int(b),fused=int(c)) for (r,_,_),y,a,b,c in zip(folds["test"],ty,t[:,:,DIM-1].argmax(axis=1),tp.argmax(axis=1),fused(t,tp,weight).argmax(axis=1))],
        limitation="Artist-disjoint predominant pitch only; pitch-class labels, not cent-accuracy or multitrack validation.")
    model=dict(version=feature_version,selective_ranker=dict(validation_margin_threshold=cutoff),weights=w.tolist(),fusion_weight=weight,manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source=data.get("source"),
        splits={s:[r[0]["id"] for r in rows] for s,rows in folds.items()},limitation=report["limitation"])
    with out.open("x") as f:json.dump(model,f,allow_nan=False)
    with bench_path.open("x") as f:json.dump(report,f,indent=2,allow_nan=False)
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("manifest");p.add_argument("--model",required=True);p.add_argument("--benchmark",required=True)
    p.add_argument("--feature-version",type=int,choices=[1,2],default=1)
    a=p.parse_args()
    try: print(json.dumps(train(a.manifest,a.model,a.benchmark,a.feature_version),indent=2))
    except (ValueError,OSError,KeyError) as exc:p.error(str(exc))
