"""Recording-level learned melodic sequence baseline. Safe NumPy/JSON model format."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np

VERSION=1
WINDOW=15.
HOP=.02
BLOCKS=(120,12,12*25,12**3)
DIM=sum(BLOCKS)

def resample(times,hz):
    times=np.asarray(times,dtype=float); hz=np.asarray(hz,dtype=float)
    if len(times)!=len(hz) or len(times)<2 or not np.isfinite(times).all() or np.any(np.diff(times)<=0) or not np.isfinite(hz).all() or times[0]<0:
        raise ValueError("Invalid pitch clock or frequencies")
    if times[-1]>14400:raise ValueError("Recording exceeds four-hour limit")
    grid=np.arange(0,times[-1]+1e-7,HOP)
    hi=np.searchsorted(times,grid).clip(0,len(times)-1);lo=np.maximum(hi-1,0)
    idx=np.where(abs(times[lo]-grid)<=abs(times[hi]-grid),lo,hi)
    return np.where((abs(times[idx]-grid)<=.03)&(hz[idx]>0)&(hz[idx]<=1600),hz[idx],0.)

def feature_window(hz,sa):
    hz=np.asarray(hz,dtype=float)
    if not 50<=sa<=1000:raise ValueError("Invalid Sa")
    voiced=(hz>0)&np.isfinite(hz)
    if len(hz)<100 or voiced.mean()<.25:return None
    pitch=np.zeros(len(hz));pitch[voiced]=12*np.log2(hz[voiced]/sa)
    rounded=np.rint(pitch).astype(int)
    bins=np.rint(pitch[voiced]*10).astype(int)%120
    hist=np.bincount(bins,minlength=120).astype(float)
    stable=voiced & (abs(pitch-rounded)<=.4)
    steps=np.where(stable,rounded,-999)
    edges=np.r_[0,np.flatnonzero(np.diff(steps))+1,len(steps)]
    notes=[]
    for a,b in zip(edges[:-1],edges[1:]):
        s=steps[a]
        if s==-999 or b-a<3:continue
        if notes and s==notes[-1][0] and a-notes[-1][2]<=7:
            notes[-1]=(s,notes[-1][1],b)
        else:notes.append((s,a,b))
    if len(notes)<3:return None
    uni=np.zeros(12);bi=np.zeros((12,25));tri=np.zeros((12,12,12))
    prev=None; prevprev=None
    for n in notes:
        s,a,b=n; uni[s%12]+=1
        if prev and a-prev[2]<=12 and abs(s-prev[0])<=12:
            bi[prev[0]%12,s-prev[0]+12]+=1
            if prevprev:tri[prevprev[0]%12,prev[0]%12,s%12]+=1
            prevprev=prev
        else:prevprev=None
        prev=n
    # Equal block scaling; note-event sequences preserve direction and avoid
    # bridging untracked gaps. Pitch-only feature is the first block.
    return np.concatenate([np.sqrt(x.ravel()/max(1,x.sum())) for x in (hist,uni,bi,tri)])

def recording_features(times,hz,sa,max_windows=64):
    h=resample(times,hz);size=round(WINDOW/HOP)
    starts=list(range(0,len(h),size))
    if len(starts)>max_windows:starts=[starts[i] for i in np.linspace(0,len(starts)-1,max_windows,dtype=int)]
    windows=[]
    for a in starts:
        f=feature_window(h[a:a+size],sa)
        if f is not None:windows.append((a*HOP,min(len(h),a+size)*HOP,f))
    if not windows:return None,windows
    return np.mean([x[2] for x in windows],axis=0),windows

def softmax(scores):
    z=scores-np.max(scores,axis=-1,keepdims=True);p=np.exp(z);return p/p.sum(axis=-1,keepdims=True)

def logits(x,w,b):
    # Explicit contraction avoids platform BLAS floating-point status artifacts.
    return np.einsum("...i,ij->...j",x,w,optimize=False)+b

def fit(x,y,nclasses,iterations=650):
    """Class-balanced multinomial ridge logistic regression, deterministic."""
    if not np.isfinite(x).all():raise ValueError("Nonfinite training features")
    w=np.zeros((x.shape[1],nclasses)); b=np.zeros(nclasses)
    target=np.eye(nclasses)[y]
    weights=1/np.bincount(y,minlength=nclasses)[y];weights/=weights.sum()
    for _ in range(iterations):
        diff=(softmax(logits(x,w,b))-target)*weights[:,None]
        w-=.5*(np.einsum("ni,nj->ij",x,diff,optimize=False)+.01*w);b-=.5*diff.sum(axis=0)
    if not np.isfinite(w).all() or not np.isfinite(b).all():raise ValueError("Nonfinite learned parameters")
    return w,b

def metrics(p,y,labels):
    pred=p.argmax(axis=1);k=min(3,len(labels))
    top=np.argsort(-p,axis=1,kind="stable")[:,:k]
    recalls={l:float(np.mean(pred[y==i]==i)) if np.any(y==i) else None for i,l in enumerate(labels)}
    f1=[]
    for i in range(len(labels)):
        tp=int(np.sum((pred==i)&(y==i)));fp=int(np.sum((pred==i)&(y!=i)));fn=int(np.sum((pred!=i)&(y==i)))
        if np.any(y==i):f1.append(2*tp/max(1,2*tp+fp+fn))
    return dict(recordings=len(y),top1=float(np.mean(pred==y)),top3=float(np.mean(np.any(top==y[:,None],axis=1))),
                macro_f1=float(np.mean(f1)),macro_f1_classes=len(f1),per_raga_recall=recalls)

def train_model(manifest,output,benchmark):
    manifest=Path(manifest);output=Path(output);benchmark=Path(benchmark)
    if output.exists() or benchmark.exists():raise ValueError("Model or benchmark output already exists")
    data=json.loads(manifest.read_text());rows=data["recordings"]
    if data.get("complete") is False:raise ValueError("Corpus import incomplete")
    labels=sorted({r["raga"] for r in rows}); ids=set(); hashes=set(); artist_split={}; usable=[]; rejected=[]
    for r in rows:
        if r["id"] in ids or r["feature_sha256"] in hashes:raise ValueError("Duplicate recording/feature fingerprint")
        ids.add(r["id"]);hashes.add(r["feature_sha256"])
        split=r["split"];artist=r["artist"]
        if split not in ("train","validation","test") or not artist:raise ValueError("Invalid split/artist")
        if artist in artist_split and artist_split[artist]!=split:raise ValueError("Artist leakage across folds")
        artist_split[artist]=split
        with np.load(manifest.parent/r["file"],allow_pickle=False) as z:
            f,windows=recording_features(z["times"],z["hz"],r["sa_hz"])
        if f is None:rejected.append(r["id"]);continue
        usable.append((r,f,len(windows)))
    folds={}
    for s in ("train","validation","test"):
        selected=[v for v in usable if v[0]["split"]==s]
        if not selected:raise ValueError(f"Empty fold: {s}")
        if set(v[0]["raga"] for v in selected)!=set(labels) and not (s=="validation" and data.get("allow_missing_validation")):raise ValueError(f"Missing usable classes in {s}")
        folds[s]=(np.array([v[1] for v in selected]),np.array([labels.index(v[0]["raga"]) for v in selected]),selected)
    x,y,_=folds["train"]; vx,vy,_=folds["validation"];tx,ty,test=folds["test"]
    w,b=fit(x,y,len(labels));pw,pb=fit(x[:,:120],y,len(labels))
    # Calibration is not credible on a handful of validation recordings.
    # A larger validation set may fit temperature and a selective threshold.
    temperature=1.;threshold=None;validation=softmax(logits(vx,w,b))
    if len(vy)>=30 and len(vy)>=3*len(labels) and len(set(vy))==len(labels):
        temps=(.5,.75,1.,1.5,2.,3.,5.)
        temperature=min(temps,key=lambda t:-np.log(np.maximum(softmax(logits(vx,w,b)/t)[np.arange(len(vy)),vy],1e-12)).mean())
        validation=softmax(logits(vx,w,b)/temperature)
        conf=validation.max(axis=1);correct=validation.argmax(axis=1)==vy
        for cut in (.5,.6,.7,.8,.9,.95):
            mask=conf>=cut
            if mask.sum()>=max(15,len(vy)*.3) and correct[mask].mean()>=.85:
                threshold=cut;break
    testp=softmax(logits(tx,w,b)/temperature)
    histp=softmax(logits(tx[:,:120],pw,pb))
    chosen=testp.max(axis=1)>=threshold if threshold is not None else np.zeros(len(ty),dtype=bool)
    bench=dict(source=data.get("source"),doi=data.get("doi"),split_policy=data.get("split_policy"),
            labels=labels,counts={s:len(z[1]) for s,z in folds.items()},rejected=rejected,
            artist_counts={s:len({v[0]["artist"] for v in z[2]}) for s,z in folds.items()},
            window_counts={s:sum(v[2] for v in z[2]) for s,z in folds.items()},
            validation_missing_classes=[l for i,l in enumerate(labels) if i not in set(vy)],
            validation=metrics(validation,vy,labels),sequence_test=metrics(testp,ty,labels),
            pitch_histogram_test=metrics(histp,ty,labels),temperature=temperature,selective_threshold=threshold,
            selective_test=dict(coverage=float(chosen.mean()),accuracy=float(np.mean(testp.argmax(axis=1)[chosen]==ty[chosen])) if chosen.any() else None),
            predictions=[dict(id=v[0]["id"],artist=v[0]["artist"],actual=v[0]["raga"],
                              predicted=labels[int(p.argmax())],score=float(max(p))) for v,p in zip(test,testp)],
            sa_sources=dict(Counter(r.get("sa_source", "supplied_reference") for r in rows)),
            limitation="Classical corpus, supplied or explicitly estimated tonic as recorded in sa_sources, closed-set held-out recordings; not fusion accuracy. Small test sets are not robust estimates.")
    model=dict(version=VERSION,labels=labels,weights=w.tolist(),bias=b.tolist(),temperature=temperature,
               selective_threshold=threshold,source=data.get("source"),manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
               training_ids=[v[0]["id"] for v in folds["train"][2]],validation_ids=[v[0]["id"] for v in folds["validation"][2]],
               test_ids=[v[0]["id"] for v in test],training_feature_sha256=[v[0]["feature_sha256"] for v in folds["train"][2]],
               limitation="Classical predominant pitch with supplied or explicitly estimated tonic; scores are closed-set, not unknown-raga probabilities.")
    with output.open("x") as f:json.dump(model,f,allow_nan=False,separators=(",",":"))
    with benchmark.open("x") as f:json.dump(bench,f,indent=2,allow_nan=False)
    return bench

def load_model(path):
    model=json.loads(Path(path).read_text())
    if model["version"]!=VERSION:raise ValueError("Unknown model feature version")
    weights=np.array(model["weights"]);bias=np.array(model["bias"]);temp=model["temperature"]
    if weights.shape!=(DIM,len(model["labels"])) or bias.shape!=(len(model["labels"]),) or not np.isfinite(weights).all() or not np.isfinite(bias).all() or not np.isfinite(temp) or temp<=0:
        raise ValueError("Invalid model parameters")
    return model,weights,bias,temp

def rank_features(f, loaded):
    model,weights,bias,temp=loaded
    p=softmax(logits(f,weights,bias)/temp)
    return [dict(raga=model["labels"][i],score=round(float(p[i]),6)) for i in np.argsort(-p,kind="stable")]

def apply_model(report,path):
    loaded=load_model(path)
    model=loaded[0]
    m=report["melody"];sa=m.get("sa_hz");c=m.get("contour")
    result=dict(status="insufficient_pitch",confirmed=False,model=Path(path).name,model_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                labels=model["labels"],limitation=model["limitation"])
    from .melody import SCALES
    result["catalogue_coverage"]=dict(trained_classes=len(model["labels"]),catalogue_profiles=len(SCALES),
        untrained_profiles=sorted(set(SCALES)-set(model["labels"])),exhaustive=False)
    m["learned_raga"]=result
    if not sa or not c:return report
    h=np.array([v or 0 for v in c["hz"]]);times=c["first_s"]+np.arange(len(h))*c["hop_s"]
    f,windows=recording_features(times,h,sa)
    if f is None:return report
    def ranked(f):return rank_features(f,loaded)
    ranks=ranked(f)
    heuristics={r["name"]:r for r in m.get("raga_hypotheses",[])}
    top=ranks[0]["raga"]
    compatible=top in heuristics and not heuristics[top].get("quality_blockers")
    pairwise=[p for p in m.get("raga_grammar",{}).get("comparisons",[]) if top in p["ragas"]]
    contradictory=any(p.get("preferred") and p["preferred"]!=top for p in pairwise)
    corroboration=any(p.get("preferred")==top for p in pairwise)
    if any(r.get("raga")==top and r["status"]=="multi_recording_hypothesis" for r in m.get("raga_grammar",{}).get("reference_evidence",{}).get("ragas",[])):corroboration=True
    untrained_competitors=[r["name"] for r in heuristics.values() if r["name"] not in model["labels"] and
        r.get("evidence_status")=="phrase_supported_hypothesis" and
        r["heuristic_rank_score"]>=heuristics.get(top,{}).get("heuristic_rank_score",1)-.025]
    threshold=model["selective_threshold"]
    result.update(status="closed_set_hypotheses",ranking=ranks,windows=[dict(start_s=a,end_s=b,ranking=ranked(v)[:3]) for a,b,v in windows],
                  preferred=None,hybrid_evidence=dict(scale_compatible=compatible,positive_grammar_or_reference=corroboration,
                    contradictory_grammar=contradictory,untrained_phrase_competitors=untrained_competitors,validation_threshold=threshold),
                  note="Window rankings are exploratory and are not calibrated section labels. Unknown ragas may not be in the model.")
    # Do not certify recordings outside the classical training domain. Even
    # convergence is evidence, not a global raga confirmation.
    if threshold is not None and ranks[0]["score"]>=threshold and compatible and corroboration and not contradictory and not untrained_competitors:
        result.update(status="convergent_hypothesis",preferred=top)
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("manifest",type=Path)
    p.add_argument("--model",required=True,type=Path);p.add_argument("--benchmark",required=True,type=Path)
    a=p.parse_args()
    try:
        b=train_model(a.manifest,a.model,a.benchmark)
        print(json.dumps(b,indent=2))
    except (ValueError,OSError,KeyError) as exc:p.error(str(exc))
