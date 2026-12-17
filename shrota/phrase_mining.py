"""Mine recurring melodic phrase candidates from TRAIN recordings only.

These are weak recording-level labels, not expert-confirmed pakad annotations.
Output is a review queue, deliberately not a usable --references bank.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from .raga_model import resample,HOP
from .melody import NOTES

def motifs(times,hz,sa):
    h=resample(times,hz);v=h>0;p=np.zeros(len(h));p[v]=12*np.log2(h[v]/sa)
    n=np.rint(p).astype(int);step=np.where(v&(abs(p-n)<=.4),n,-999)
    edges=np.r_[0,np.flatnonzero(np.diff(step))+1,len(step)]
    notes=[]
    for a,b in zip(edges[:-1],edges[1:]):
        s=step[a]
        if s==-999 or b-a<4:continue
        if notes and s==notes[-1][0] and a-notes[-1][2]<=7:notes[-1]=(s,notes[-1][1],b)
        else:notes.append((s,a,b))
    results={}
    for i in range(len(notes)-3):
        g=notes[i:i+4];origin=g[0][0]//12*12
        key=tuple(int(x[0]-origin) for x in g)
        if len(set(key))<3 or any(b[1]-a[2]>10 or abs(b[0]-a[0])>12 for a,b in zip(g,g[1:])):continue
        start=g[0][1]*HOP;end=g[-1][2]*HOP
        if not .3<=end-start<=6:continue
        results.setdefault(key,dict(start_s=round(start,3),end_s=round(end,3)))
    return results

def mine(manifest,per_raga=15):
    path=Path(manifest);data=json.loads(path.read_text())
    if data.get("complete") is False:raise ValueError("Corpus import incomplete")
    docs=defaultdict(lambda:defaultdict(list)); class_counts=defaultdict(int)
    for r in data["recordings"]:
        if r["split"]!="train":continue
        class_counts[r["raga"]]+=1
        with np.load(path.parent/r["file"],allow_pickle=False) as z:
            for motif,e in motifs(z["times"],z["hz"],r["sa_hz"]).items():
                docs[motif][r["raga"]].append(dict(e,id=r["id"],artist=r["artist"],sa_hz=r["sa_hz"]))
    result=[]
    for label,n in sorted(class_counts.items()):
        other_n=sum(class_counts.values())-n
        candidates=[]
        for key,groups in docs.items():
            examples=groups.get(label,[]); artist_count=len({e["artist"] for e in examples})
            if len(examples)<2 or artist_count<2:continue
            other=sum(len(v) for k,v in groups.items() if k!=label)
            coverage=len(examples)/n; outside=other/max(1,other_n)
            if coverage-outside<.3:continue
            candidates.append(dict(raga=label,pattern=" ".join(NOTES[s%12] for s in key),semitone_steps=key,
                                   train_recordings=len(examples),distinct_artists=artist_count,within_class_coverage=round(coverage,4),
                                   other_class_coverage=round(outside,4),contrast=round(coverage-outside,4),
                                   examples=examples,status="needs_expert_review"))
        candidates.sort(key=lambda c:(-c["contrast"],-c["distinct_artists"],c["semitone_steps"]))
        result.extend(candidates[:per_raga])
    return dict(source=data.get("source"),candidates=result,training_class_counts=dict(class_counts),
                limitation="Weak recording-level labels only; not characteristic phrase truth. No validation/test recordings used. Review before creating an expert reference bank.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("manifest",type=Path);p.add_argument("-o","--output",type=Path,required=True)
    a=p.parse_args()
    try:
        result=mine(a.manifest)
        with a.output.open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
        print(f"{len(result['candidates'])} phrase candidates")
    except (ValueError,OSError,KeyError) as exc:p.error(str(exc))
