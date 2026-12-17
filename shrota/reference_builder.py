"""Compile expert-annotated phrase intervals into a portable pitch reference bank."""
import argparse
import json
from pathlib import Path
import math
import numpy as np


def build_phrases(path):
    path=Path(path)
    rows=json.loads(path.read_text())
    if not isinstance(rows,list) or not rows:
        raise ValueError("Expected nonempty list of independently annotated phrases")
    reports={}; seen_ids=set(); seen_intervals=set(); bank=[]
    for e in rows:
        if not isinstance(e,dict):raise ValueError("Each annotation must be an object")
        try:
            ident=e["id"].strip(); raga=e["raga"].strip()
            source=path.parent/e["report"]; start=float(e["start_s"]); end=float(e["end_s"])
            annotator=e["annotation_source"].strip()
            sa=float(e["sa_hz"])
        except (KeyError,TypeError,AttributeError) as exc:
            raise ValueError("Each phrase requires id, raga, report, start_s, end_s, verified sa_hz, annotation_source") from exc
        if not ident or ident in seen_ids or not raga or not annotator:
            raise ValueError("Expected unique phrase id, raga and independent annotation source")
        if not all(map(math.isfinite,(start,end,sa))) or not 50<=sa<=1000 or not .2-1e-6<=end-start<=6+1e-6:
            raise ValueError("Phrase must span 0.2–6s with verified Sa of 50–1000 Hz")
        if source not in reports:reports[source]=json.loads(source.read_text())
        report=reports[source]
        fingerprint=report.get("source_sha256","")
        if len(fingerprint)!=64 or any(c not in "0123456789abcdef" for c in fingerprint.lower()):
            raise ValueError(f"{source.name} lacks a valid source fingerprint; run fresh extraction")
        fingerprint=fingerprint.lower()
        contour=report["melody"]["contour"]
        if contour["first_s"]!=.04 or contour["hop_s"]!=.01:raise ValueError("Expected standard 10ms contour clock")
        a=round((start-.04)*100); b=round((end-.04)*100)
        if not 0<=a<b<=len(contour["hz"]):raise ValueError("Reference interval outside contour")
        h=np.asarray(contour["hz"][a:b],dtype=float)
        if len(h)<20 or len(h)>600 or not np.isfinite(h).all() or (h<=0).any():
            raise ValueError("Reference phrase must be continuously voiced; select a shorter interval")
        c=1200*np.log2(h/sa)
        if np.ptp(c)<150 or np.max(np.abs(np.diff(c)),initial=0)>180:
            raise ValueError("Reference must have melodic movement and no abrupt tracker jumps")
        key=(fingerprint,a,b)
        if key in seen_intervals:raise ValueError("Duplicate recording interval")
        seen_ids.add(ident);seen_intervals.add(key)
        bank.append(dict(id=ident,raga=raga,recording_sha256=fingerprint,sa_hz=sa,
                         hz=h.tolist(),start_s=start,end_s=end,annotation_source=annotator))
    return dict(phrases=bank)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("annotations",type=Path)
    p.add_argument("-o","--output",required=True,type=Path)
    a=p.parse_args()
    try:
        data=build_phrases(a.annotations)
        with a.output.open("x") as f:json.dump(data,f,indent=2,allow_nan=False)
    except (OSError,ValueError,KeyError,TypeError) as exc:p.error(str(exc))
