"""Held-out positive phrase coverage vs other ragas, using annotated Sa.

This measures exact note-event anchors only. It does not certify source
grammar or prove a profile incorrect if the corpus excerpt lacks a motif.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from .grammar_profiles import PROFILES,offsets
from .raga_grammar import pattern_hits
from .melody import melody

def benchmark(manifest):
    path=Path(manifest);data=json.loads(path.read_text())
    if not data.get("complete"):raise ValueError("Incomplete corpus")
    result={name:dict(in_class=0,in_class_hits=0,other_class=0,other_class_hits=0,motifs={p:dict(in_class_hits=0,other_class_hits=0) for p in profile["pakad"]}) for name,profile in PROFILES.items()}
    for r in data["recordings"]:
        if r["split"]!="test":continue
        with np.load(path.parent/r["file"],allow_pickle=False) as z:
            times,hz=z["times"],z["hz"]
        grid=np.arange(.04,times[-1],.01)
        hi=np.searchsorted(times,grid).clip(0,len(times)-1);lo=np.maximum(hi-1,0)
        idx=np.where(abs(times[lo]-grid)<=abs(times[hi]-grid),lo,hi)
        h=np.where(abs(times[idx]-grid)<=.02,hz[idx],0.)
        notes=melody(h,r["sa_hz"],match_ragas=False)["notes"]
        for name,profile in PROFILES.items():
            dest=result[name];which="in_class" if name==r["raga"] else "other_class"
            dest[which]+=1;matched=False
            for motif in profile["pakad"]:
                if pattern_hits(notes,offsets(motif)):
                    dest["motifs"][motif][which+"_hits"]+=1;matched=True
            dest[which+"_hits"]+=int(matched)
    return dict(profiles=result,limitation="Held-out exact-anchor occurrence test with supplied Sa. No expert-confirmed phrase timestamps; shared motifs and absent classes do not validate raga identity.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("manifest");p.add_argument("-o","--output",type=Path,required=True)
    a=p.parse_args()
    with a.output.open("x") as f:json.dump(benchmark(a.manifest),f,indent=2,allow_nan=False)
