"""V19.3a: training-only hard-negative mining and frozen sam fine-tuning."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import sam_model as sam, sam_cycle
from .provenance import sha256_file


def hard_peaks(scores,y,collar=25):
    # Mine high-score false alarms only from explicitly known negatives.
    # Exclude all frames within 250 ms of a reference positive.
    eligible=y==0
    for i in np.flatnonzero(y==1):
        eligible[max(0,i-collar):i+collar+1]=False
    p=sam.peaks(scores,.1)
    p=p[eligible[p]]
    return p[np.argsort(-scores[p],kind="stable")][:max(20,4*int((y==1).sum()))]


def train(paths,parent,output,epochs=3,steps=100,threads=4,seed=193):
    output=Path(output)
    if output.exists() or min(epochs,steps,threads)<1:
        raise ValueError("New output directory and positive training parameters required")
    model,m,rows,fingerprints=sam_cycle.load(paths,parent,threads)
    torch=sam.setup(seed,threads)
    rng=np.random.default_rng(seed)
    data=[]
    for r in rows:
        if r["split"]!="train":
            continue
        x,y,_,_=sam.arrays(r)
        x=sam.normalize(x)
        hard=hard_peaks(sam.predict(model,x),y)
        data.append((x,y,np.flatnonzero(y==1),np.flatnonzero(y==0),hard))
    if not data or not any(len(d[4]) for d in data):
        raise ValueError("No training hard negatives")
    hard_data=[d for d in data if len(d[4])]
    opt=torch.optim.AdamW(model.parameters(),lr=.0005)
    history=[]
    core=256
    for epoch in range(epochs):
        model.train()
        losses=[]
        for _ in range(steps):
            xs,ys,anchors=[],[],[]
            for mode in ("pos","pos","hard","negative"):
                pool=hard_data if mode=="hard" else data
                x,y,p,n,h=pool[rng.integers(len(pool))]
                candidates={"pos":p,"negative":n,"hard":h}[mode]
                if not len(candidates):
                    raise ValueError("Missing training targets")
                center=int(rng.choice(candidates))
                start=max(0,min(len(x)-core,center-int(rng.integers(core))))
                xs.append(sam.patch(x,start,core).T)
                target=y[start:start+core]
                ys.append(np.pad(target,(0,core-len(target)),constant_values=-1))
                anchors.append(center-start)
            logits=model(torch.from_numpy(np.stack(xs)))[:,sam.RADIUS:sam.RADIUS+core]
            target=torch.from_numpy(np.stack(ys))
            pos,neg=logits[target==1],logits[target==0]
            loss=torch.nn.functional.softplus(-pos).mean()+torch.nn.functional.softplus(neg).mean()
            # Explicit anchor supervision of the mined false alarm with
            # positive-anchor counterweight; all anchor labels are known.
            loss+=.5*(torch.nn.functional.softplus(logits[2,anchors[2]])+
                       torch.nn.functional.softplus(-logits[0,anchors[0]]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            opt.step()
            losses.append(float(loss.detach()))
        history.append(float(np.mean(losses)))
        print(f"hard-negative epoch {epoch+1}/{epochs}: {history[-1]:.5f}",flush=True)
    validation=sam.calibrate(model,[r for r in rows if r["split"]=="validation"],"cpu")
    old=m["validation"]["learned"]["metrics"]["by_tolerance_ms"]["70"]["micro"]["f1"]
    new=validation["learned"]["metrics"]["by_tolerance_ms"]["70"]["micro"]["f1"]
    output.mkdir(parents=True,exist_ok=False)
    weights=output/"weights.pt"
    torch.save(model.state_dict(),weights)
    report=dict(version=1,culture=m["culture"],source=m["source"],license=sam.LICENSE,research_only=True,
                manifest_sha256=fingerprints,weights_sha256=sha256_file(weights),architecture=m["architecture"],
                parent_model_manifest_sha256=sha256_file(Path(parent)/"model.json"),
                training=dict(method="frozen_parent_hard_negative_mining",epochs=epochs,steps=steps,seed=seed,
                              threads=threads,loss=history,mined_peaks=sum(len(d[4]) for d in data),
                              recordings_with_hard_negatives=len(hard_data),reference_collar_ms=250),
                split_counts=m["split_counts"],groups_by_split=m["groups_by_split"],validation=validation,
                validation_comparison=dict(parent_f1=old,candidate_f1=new,selected="hard" if new>old else "parent"),
                limitation=sam.LIMITATION+" Previously inspected development test; no blind claim.")
    (output/"model.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus",nargs="+",type=Path)
    p.add_argument("--parent",required=True,type=Path)
    p.add_argument("-o","--output",required=True,type=Path)
    p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--steps",type=int,default=100)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--allow-research-only",action="store_true")
    a=p.parse_args()
    if not a.allow_research_only:
        p.error("Explicit research authorization required")
    try:
        r=train(a.corpus,a.parent,a.output,a.epochs,a.steps,a.threads)
        print(json.dumps({k:r[k] for k in ("training","validation_comparison")},indent=2))
    except (ValueError,OSError,KeyError,ImportError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
