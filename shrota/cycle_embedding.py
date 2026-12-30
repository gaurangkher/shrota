"""V19.3b: learned acoustic attack embeddings and annotated cycle count heads."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import sam_model as sam, taal_model as taal
from .provenance import sha256_file
from .rhythm_corpus import stable_cycles

BINS=128
PATCH=5
DIM=8
LIMITATION=("Acoustic attack embeddings, not verified stroke/bol identities. "
            "Oracle cycle-count evaluation uses reference sam boundaries only for diagnosis. "
            "Carnatic published count/subdivision convention is distinct from Hindustani matras. "
            "Saraga development-only and sparse performer groups.")


def native_label(row,a,b):
    if row["culture"]=="hindustani":
        segs=[s for s in row["tempo_segments"] if a>=s["start_s"] and b<=s["end_s"] and s.get("matras_per_cycle")]
        if len(segs)!=1:
            return None
        return str(int(segs[0]["matras_per_cycle"]))
    c=row["carnatic_tempo"]
    return f'{int(c["published_beats_per_cycle"])}/{int(c["subdivisions"])}' if c and c.get("metrical") else None


def references(row,ref):
    # Reuse original V19.1b interval eligibility; never infer a named taal
    # from a count. Filtering excludes ambiguous overlapping tempo sections.
    enriched=dict(row,sam_s=ref.tolist())
    return [(a,b,label) for a,b in stable_cycles(enriched,row["duration_s"])
            if (label:=native_label(row,a,b)) is not None]


def attacks(z):
    strength=z.mean(axis=1)
    if len(strength)<3 or not np.any(strength):
        return np.empty(0,dtype=int)
    threshold=max(.02,float(np.percentile(strength,80)))
    p=np.flatnonzero((strength[1:-1]>strength[:-2]) & (strength[1:-1]>=strength[2:]) &
                     (strength[1:-1]>=threshold))+1
    return p


def snippets(z,p):
    pad=np.pad(z,((PATCH,PATCH),(0,0)))
    return pad[p[:,None]+np.arange(2*PATCH+1)].reshape(len(p),(2*PATCH+1)*6)


def fit_strokes(rows):
    snippets_list=[]
    for row in rows:
        if row["split"]!="train":
            continue
        x,*_=sam.arrays(row)
        z=sam.normalize(x)
        p=attacks(z)
        if len(p):
            # Recording-balanced, deterministic uniformly spaced attack sample.
            p=p[np.linspace(0,len(p)-1,min(160,len(p)),dtype=int)]
            snippets_list.append(snippets(z,p))
    if not snippets_list:
        raise ValueError("No training attacks")
    X=np.concatenate(snippets_list).astype(float)
    mean=X.mean(axis=0)
    _,singular,vt=np.linalg.svd(X-mean,full_matrices=False)
    return dict(mean=mean.tolist(),basis=vt[:DIM].tolist(),training_attacks=len(X),
                variance_fraction=float(np.sum(singular[:DIM]**2)/max(1e-12,np.sum(singular**2))))


def features(z,stroke):
    if len(z)<2:
        raise ValueError("Cycle must span at least two frames")
    p=attacks(z)
    phase=np.minimum(BINS-1,np.arange(len(z))*BINS//len(z))
    pool=np.zeros((BINS,6))
    np.maximum.at(pool,phase,z)
    # Fourier magnitudes preserve periodic structure across rotations; do not
    # expose absolute duration or annotated count to the classifier.
    spec=np.abs(np.fft.rfft(pool,axis=0))[1:]
    spec=spec/np.maximum(spec.sum(axis=0),1e-8)
    # Six-band spectra averaged over active bands plus band-specific energy.
    acoustic=np.r_[spec.mean(axis=1),pool.mean(axis=0),pool.std(axis=0)]
    if len(p):
        e=np.einsum("ij,kj->ik",snippets(z,p)-np.asarray(stroke["mean"]),np.asarray(stroke["basis"]),optimize=False)
        embedding=np.r_[e.mean(axis=0),e.std(axis=0)]
    else:
        embedding=np.zeros(2*DIM)
    return np.r_[acoustic,embedding]


def cycle_examples(rows,split,stroke,cap=None):
    out=[]
    for row in rows:
        if row["split"]!=split:
            continue
        x,y,t,ref=sam.arrays(row)
        z=sam.normalize(x)
        refs=references(row,ref)
        if cap and len(refs)>cap:
            refs=[refs[i] for i in np.linspace(0,len(refs)-1,cap,dtype=int)]
        for a,b,c in refs:
            i,j=np.searchsorted(t,[a,b])
            if j-i>=2:
                out.append((features(z[i:j],stroke),c,row["mbid"]))
    if not out:
        raise ValueError("No eligible "+split+" cycles")
    return out


def count_scores(x,model):
    x=np.asarray(x)
    x=np.clip((x-np.asarray(model["mean"]))/np.asarray(model["scale"]),-8,8)
    logits=taal.linear(np.atleast_2d(x),np.asarray(model["weights"]),np.asarray(model["bias"]))
    logits-=logits.max(axis=1,keepdims=True)
    e=np.exp(logits)
    return e/e.sum(axis=1,keepdims=True)


def count_metrics(pred,examples,classes):
    truth=[r[1] for r in examples]
    n=len(truth)
    hits=sum(p==t for p,t in zip(pred,truth))
    supported=sum(t in classes for t in truth)
    by_record={}
    for p,t,r in zip(pred,truth,[q[2] for q in examples]):
        by_record.setdefault(r,[]).append(p==t)
    return dict(cycles=n,recordings=len(by_record),accuracy=hits/n,
                supported_accuracy=hits/max(1,supported),unsupported_cycles=n-supported,
                macro_recording_accuracy=float(np.mean([np.mean(v) for v in by_record.values()])),
                reference_counts=dict(Counter(truth)),predicted_counts=dict(Counter(pred)))


def train(paths,culture,output):
    output=Path(output)
    if output.exists():
        raise ValueError("Output already exists")
    rows,fingerprints=sam.corpus(paths,culture)
    stroke=fit_strokes(rows)
    train=cycle_examples(rows,"train",stroke,cap=160)
    val=cycle_examples(rows,"validation",stroke)
    counts=Counter(r[1] for r in train)
    classes=sorted(c for c,n in counts.items() if n>=20 and len({r[2] for r in train if r[1]==c})>=3)
    if not classes:
        raise ValueError("Insufficient cycle-count support")
    selected=[r for r in train if r[1] in classes]
    x=np.stack([r[0] for r in selected])
    mu=x.mean(axis=0);scale=np.maximum(x.std(axis=0),1e-4)
    x=np.clip((x-mu)/scale,-8,8)
    x=np.column_stack([x,np.ones(len(x))])
    y=np.eye(len(classes))[[classes.index(r[1]) for r in selected]]
    # Class- and recording-balanced ridge regression on phase descriptors.
    per_record=Counter((r[1],r[2]) for r in selected)
    per_class=Counter(c for c,r in per_record)
    weight=np.asarray([1/(per_record[(r[1],r[2])]*per_class[r[1]]) for r in selected])
    weight*=len(weight)/weight.sum()
    A=np.einsum("ni,nj,n->ij",x,x,weight,optimize=False)+np.eye(x.shape[1])*10.
    B=np.einsum("ni,nj,n->ij",x,y,weight,optimize=False)
    w=np.linalg.solve(A,B)
    # Weak training-only co-occurrence association: recording label sets and
    # annotated counts, not time-aligned named labels. Store counts by recording.
    row_by_id={r["mbid"]:r for r in rows if r["split"]=="train"}
    association={c:dict(Counter(label for rid in {r[2] for r in selected if r[1]==c}
                                for label in taal.labels(row_by_id[rid]))) for c in classes}
    majority=max(classes,key=lambda c:counts[c])
    model=dict(version="19.3b",culture=culture,source=rows[0]["source"],research_only=True,license=sam.LICENSE,
               manifest_sha256=fingerprints,stroke=stroke,classes=classes,mean=mu.tolist(),scale=scale.tolist(),
               weights=w[:-1].tolist(),bias=w[-1].tolist(),training_count_support=dict(counts),
               training_recording_support={c:len({r[2] for r in train if r[1]==c}) for c in counts},
               weak_name_association=association,majority=majority,limitation=LIMITATION)
    pred=[classes[i] for i in count_scores(np.stack([r[0] for r in val]),model).argmax(axis=1)]
    model["validation"]={"learned":count_metrics(pred,val,classes),"majority":count_metrics([majority]*len(val),val,classes)}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x") as f:json.dump(model,f,indent=2,allow_nan=False)
    return model


def load(paths,model_path):
    m=sam.read(model_path)
    if m.get("version")!="19.3b" or m.get("research_only") is not True or m.get("license")!=sam.LICENSE:
        raise ValueError("Expected research cycle embedding model")
    rows,hashes=sam.corpus(paths,m["culture"])
    if hashes!=m["manifest_sha256"] or rows[0]["source"]!=m["source"]:
        raise ValueError("Frozen corpus mismatch")
    return m,rows,hashes


def evaluate(paths,model_path,output):
    m,rows,hashes=load(paths,model_path)
    test=cycle_examples(rows,"development_test",m["stroke"])
    pred=[m["classes"][i] for i in count_scores(np.stack([r[0] for r in test]),m).argmax(axis=1)]
    r=dict(version="19.3b",culture=m["culture"],source=m["source"],research_only=True,license=sam.LICENSE,
           manifest_sha256=hashes,model_sha256=sha256_file(model_path),split="development_test",oracle_boundaries=True,
           methods={"learned":count_metrics(pred,test,m["classes"]),"majority":count_metrics([m["majority"]]*len(test),test,m["classes"])},
           limitation=LIMITATION)
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x") as f:json.dump(r,f,indent=2,allow_nan=False)
    return r


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    for cmd in ("train","evaluate"):
        q=sub.add_parser(cmd);q.add_argument("corpus",nargs="+",type=Path)
        q.add_argument("-o","--output",required=True,type=Path);q.add_argument("--allow-research-only",action="store_true")
        if cmd=="train":q.add_argument("--culture",required=True,choices=["hindustani","carnatic"])
        else:q.add_argument("--model",required=True,type=Path)
    a=p.parse_args()
    if not a.allow_research_only:p.error("Explicit local research authorization required")
    try:
        if a.command=="train":
            r=train(a.corpus,a.culture,a.output);print(json.dumps({k:r[k] for k in ("classes","training_count_support","validation")},indent=2))
        else:print(json.dumps(evaluate(a.corpus,a.model,a.output),indent=2))
    except (ValueError,OSError,KeyError,ImportError) as e:p.error(str(e))


if __name__=="__main__":
    main()
