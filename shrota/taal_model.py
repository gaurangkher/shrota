"""V19.3: weakly supervised recording-level named taal label classification."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import sam_model as sam
from .provenance import sha256_file

LIMITATION = ("Saraga recording-level metadata labels, not verified segment-level events. "
              "Unlisted labels are treated as absent only under this metadata benchmark; "
              "empty metadata is excluded. No named taal transitions, blind-test or "
              "out-of-domain accuracy claim. Few independent performer groups.")


def labels(row):
    # Keep traditions separate; normalize whitespace/case, not musical synonyms.
    return set(" ".join(s.casefold().split()) for s in row["recording_taal_labels"] if s.strip())


def descriptors(x):
    """Acoustic-only recording representation, no annotation or metadata input."""
    z=sam.normalize(x)
    # Downsample the 100 Hz envelope to 50 Hz with mean pooling.
    if len(z)%2:
        z=z[:-1]
    z=z.reshape(-1,2,6).mean(axis=1)
    if len(z)<200:
        raise ValueError("Insufficient acoustic frames")
    lags=np.unique(np.rint(np.geomspace(5,1000,36)).astype(int))
    rows=[]
    for start in range(0,len(z),1000):
        q=z[start:start+2000]
        if len(q)<1000:
            break
        a=q.mean(axis=1)
        a=a-a.mean()
        freq=np.fft.rfft(a,1<<(2*len(a)-1).bit_length())
        ac=np.fft.irfft(abs(freq)**2)
        ac=ac[:1001]/max(float(ac[0]),1e-9)
        ac_profile=[float(np.max(ac[max(1,int(l*.9)):min(len(ac),int(l*1.1)+1)])) for l in lags]
        pulse=ac[10:76]
        cycle=ac[40:1001]
        pl=int(pulse.argmax()+10)
        cl=int(cycle.argmax()+40)
        rows.append(np.r_[q.mean(axis=0),q.std(axis=0),np.percentile(q,90,axis=0),
                          ac_profile, np.log(pl),np.log(cl),np.log(cl/pl),pulse.max(),cycle.max()])
        if start+2000>=len(z):
            break
    # Tail-only short clips are supported without fabricated rhythm features.
    if not rows:
        raise ValueError("Need at least 20 seconds for rhythm descriptors")
    r=np.asarray(rows)
    return np.r_[np.median(r,axis=0),np.percentile(r,75,axis=0)-np.percentile(r,25,axis=0)]


def examples(rows,split):
    out=[]
    for row in rows:
        if row["split"]!=split or not labels(row):
            continue
        x,*_=sam.arrays(row)
        out.append((descriptors(x),labels(row)))
    if not out:
        raise ValueError("No named-label recordings for "+split)
    return np.stack([v[0] for v in out]),[v[1] for v in out]


def targets(sets,classes):
    return np.array([[float(c in s) for c in classes] for s in sets])


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-40,40)))


def linear(x,w,b):
    # Explicit contraction avoids platform-specific BLAS floating point warnings.
    z=np.einsum("ij,jk->ik",x,w,optimize=False)+b
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite classifier scores")
    return z


def fit(x,y):
    """Regularized class-balanced binary logistic heads; little-data baseline."""
    w=np.zeros((x.shape[1],y.shape[1]))
    b=np.zeros(y.shape[1])
    n=len(x)
    p=y.sum(axis=0)
    weights=np.where(y==1,n/(2*np.maximum(p,1)),n/(2*np.maximum(n-p,1)))
    for _ in range(500):
        grad=(sigmoid(linear(x,w,b))-y)*weights/n
        w-=.05*(np.einsum("ij,ik->jk",x,grad,optimize=False)+.1*w)
        b-=.05*grad.sum(axis=0)
    return w,b


def decision_thresholds(scores,y):
    """Calibrate only classes with both validation positives and negatives."""
    result=[]
    for j in range(y.shape[1]):
        if y[:,j].sum()==0 or y[:,j].sum()==len(y):
            result.append(None)
            continue
        best=None
        for threshold in sorted(set(scores[:,j].tolist())|{1.000001}):
            p=scores[:,j]>=threshold
            f1=sam.metrics([np.sum(p & (y[:,j]==1)),np.sum(p & (y[:,j]==0)),np.sum(~p & (y[:,j]==1))])["f1"]
            choice=(f1,threshold)
            if best is None or choice>best:
                best=choice
        result.append(best[1])
    return result


def predict_sets(scores,classes,thresholds):
    return [{c for c,s,t in zip(classes,row,thresholds) if t is not None and s>=t}
            for row in scores]


def score_sets(pred,truth,supported):
    def counts(p,t):
        return [len(p&t),len(p-t),len(t-p)]
    total=np.sum([counts(p,t) for p,t in zip(pred,truth)],axis=0)
    restricted=np.sum([counts(p,t&supported) for p,t in zip(pred,truth)],axis=0)
    per_label={}
    for c in sorted(set.union(*truth,*pred)):
        per_label[c]=sam.metrics(np.sum([counts(p&{c},t&{c}) for p,t in zip(pred,truth)],axis=0))
    return dict(all_labels=sam.metrics(total),calibrated_labels_only=sam.metrics(restricted),
                exact_set_accuracy=float(np.mean([p==t for p,t in zip(pred,truth)])),
                prediction_coverage=float(np.mean([bool(p) for p in pred])),
                reference_labels_without_calibrated_head=sum(len(t-supported) for t in truth),
                recordings_without_calibrated_reference=sum(not(t&supported) for t in truth),
                per_label=per_label)


def prevalence_choice(classes,prior,calibrated,truth):
    ranked=sorted(calibrated,key=lambda c:(-prior[classes.index(c)],c))
    # Select the number of most frequent training labels on validation only.
    return max((set(ranked[:k]) for k in range(len(ranked)+1)),
               key=lambda p:(score_sets([p]*len(truth),truth,calibrated)["all_labels"]["f1"],-len(p)))


def train(paths,culture,output,min_support=3):
    output=Path(output)
    if output.exists() or min_support<2:
        raise ValueError("Use a new model path and minimum support >=2")
    rows,fingerprints=sam.corpus(paths,culture)
    tx,tl=examples(rows,"train")
    vx,vl=examples(rows,"validation")
    support=Counter(c for s in tl for c in s)
    classes=sorted(c for c,n in support.items() if min_support<=n<len(tl))
    if not classes:
        raise ValueError("No classes with adequate training support")
    mu=tx.mean(axis=0)
    scale=np.maximum(tx.std(axis=0),1e-4)
    tx=np.clip((tx-mu)/scale,-8,8)
    vx=np.clip((vx-mu)/scale,-8,8)
    ty,vy=targets(tl,classes),targets(vl,classes)
    w,b=fit(tx,ty)
    scores=sigmoid(linear(vx,w,b))
    thresholds=decision_thresholds(scores,vy)
    calibrated={c for c,t in zip(classes,thresholds) if t is not None}
    prior=ty.mean(axis=0)
    baseline=np.broadcast_to(prior,scores.shape)
    prior_threshold=decision_thresholds(baseline,vy)
    top=prevalence_choice(classes,prior,calibrated,vl)
    report=dict(version="19.3",culture=culture,source=rows[0]["source"],research_only=True,
                license=sam.LICENSE,manifest_sha256=fingerprints,min_training_support=min_support,
                classes=classes,train_label_support=dict(support),validation_label_support=dict(Counter(c for s in vl for c in s)),
                thresholds=thresholds,prior_thresholds=prior_threshold,prior=prior.tolist(),
                prior_top_labels=sorted(top),calibrated_labels=sorted(calibrated),unsupported_training_labels=sorted(set(support)-calibrated),
                feature_mean=mu.tolist(),feature_scale=scale.tolist(),weights=w.tolist(),bias=b.tolist(),
                training_recordings=len(tl),validation_recordings=len(vl),
                missing_metadata_by_split={s:sum(r["split"]==s and not labels(r) for r in rows) for s in sam.SPLITS},
                groups_by_split={s:len({r["group"] for r in rows if r["split"]==s and labels(r)}) for s in sam.SPLITS},
                validation={"learned":score_sets(predict_sets(scores,classes,thresholds),vl,calibrated),
                            "prior":score_sets(predict_sets(baseline,classes,prior_threshold),vl,calibrated),
                            "prior_top_k":score_sets([top]*len(vl),vl,calibrated)},
                limitation=LIMITATION)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    return report


def infer_recording(onset_flux, model, *, culture, source):
    """Return research-only recording-level candidates for a matching source."""
    if (model.get("version")!="19.3" or model.get("research_only") is not True or
            model.get("license")!=sam.LICENSE or culture!=model["culture"] or source!=model["source"]):
        raise ValueError("Culture/source mismatch or invalid research model")
    x=np.asarray(onset_flux)
    if x.ndim!=2 or x.shape[1]!=6 or not np.isfinite(x).all() or np.any(x<0):
        raise ValueError("Expected finite nonnegative six-band onsets")
    if not len(x) or not np.any(x):
        return dict(status="insufficient_acoustic_evidence",candidates=[],research_only=True,taal_confirmed=False)
    v=descriptors(x)[None,:]
    v=np.clip((v-np.asarray(model["feature_mean"]))/np.asarray(model["feature_scale"]),-8,8)
    scores=sigmoid(linear(v,np.asarray(model["weights"]),np.asarray(model["bias"])))[0]
    candidates=[dict(label=c,score=float(s),threshold=t) for c,s,t in zip(model["classes"],scores,model["thresholds"]) if t is not None and s>=t]
    return dict(status="recording_label_hypotheses" if candidates else "abstained",
                candidates=sorted(candidates,key=lambda r:-r["score"]),research_only=True,taal_confirmed=False,
                limitation=LIMITATION+" Scores are not calibrated probabilities.")


def evaluate(paths,model,output):
    output=Path(output)
    if output.exists():
        raise ValueError("Output already exists")
    m=sam.read(model)
    if m.get("version")!="19.3" or m.get("research_only") is not True or m.get("license")!=sam.LICENSE:
        raise ValueError("Expected frozen V19.3 research model")
    rows,fingerprints=sam.corpus(paths,m["culture"])
    if fingerprints!=m["manifest_sha256"] or rows[0]["source"]!=m["source"]:
        raise ValueError("Frozen corpus mismatch")
    x,truth=examples(rows,"development_test")
    x=np.clip((x-np.asarray(m["feature_mean"]))/np.asarray(m["feature_scale"]),-8,8)
    scores=sigmoid(linear(x,np.asarray(m["weights"]),np.asarray(m["bias"])))
    classes=m["classes"]
    supported=set(m["calibrated_labels"])
    prior=np.broadcast_to(m["prior"],scores.shape)
    report=dict(version="19.3",split="development_test",culture=m["culture"],source=m["source"],
                research_only=True,license=sam.LICENSE,manifest_sha256=fingerprints,model_sha256=sha256_file(model),
                recordings=len(truth),missing_metadata=sum(r["split"]=="development_test" and not labels(r) for r in rows),
                calibrated_labels=sorted(supported),reference_label_support=dict(Counter(c for s in truth for c in s)),
                methods={"learned":score_sets(predict_sets(scores,classes,m["thresholds"]),truth,supported),
                         "prior":score_sets(predict_sets(prior,classes,m["prior_thresholds"]),truth,supported),
                         "prior_top_k":score_sets([set(m["prior_top_labels"])]*len(truth),truth,supported)},
                limitation=LIMITATION)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    for cmd in ("train","evaluate"):
        q=sub.add_parser(cmd)
        q.add_argument("corpus",nargs="+",type=Path)
        q.add_argument("-o","--output",required=True,type=Path)
        q.add_argument("--allow-research-only",action="store_true")
        if cmd=="train":
            q.add_argument("--culture",choices=["hindustani","carnatic"],required=True)
            q.add_argument("--min-support",type=int,default=3)
        else:
            q.add_argument("--model",required=True,type=Path)
    a=p.parse_args()
    if not a.allow_research_only:
        p.error("Explicit local research authorization required")
    try:
        if a.command=="train":
            r=train(a.corpus,a.culture,a.output,a.min_support)
            print(json.dumps({k:r[k] for k in ("culture","classes","calibrated_labels","unsupported_training_labels","validation")},indent=2))
        else:
            r=evaluate(a.corpus,a.model,a.output)
            print(json.dumps(r,indent=2))
    except (ValueError,OSError,KeyError,ImportError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
