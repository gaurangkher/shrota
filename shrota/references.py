"""Generic independently labeled reference bank, separate from recording cache."""
import json
from pathlib import Path
import numpy as np
from .audio import decode,RATE
from .acoustic import vector,vocalist_report
from .tabla import tabla_report
from .contour_dtw import search_reference
from .provenance import sha256_file
from .raga_grammar import summarize_references

def apply_references(report,path):
    path=Path(path); bank=json.loads(path.read_text())
    if not isinstance(bank,dict):raise ValueError("Reference manifest must be an object")
    target=report.get("source_sha256")
    if not target:raise ValueError("Reference matching requires a report with a verified source fingerprint; run fresh extraction")
    skipped=0
    def eligible(fingerprint):
        nonlocal skipped
        if not isinstance(fingerprint,str) or len(fingerprint)!=64 or any(c not in "0123456789abcdef" for c in fingerprint.lower()):
            raise ValueError("Each reference must specify its original recording SHA-256")
        if fingerprint.lower()==target.lower():
            skipped+=1
            return False
        return True
    def acoustic_entries(key):
        out=[]
        for e in bank.get(key,[]):
            if not eligible(e.get("recording_sha256")):continue
            p=path.parent/e["audio"]
            if sha256_file(p)==target:skipped_same_audio(p)
            audio=decode(p)
            start=float(e.get("start_s",0)); end=float(e.get("end_s",len(audio)/RATE))
            if not 0<=start<end<=len(audio)/RATE+.001:raise ValueError("Invalid reference audio interval")
            v=vector(audio[round(start*RATE):round(end*RATE)])
            label=e["label"].strip()
            if key=="bols":label=label.lower()
            if v is None or not label:raise ValueError("Empty or silent acoustic reference")
            out.append(dict(label=label,features=v))
        return out
    def skipped_same_audio(p):
        raise ValueError(f"Reference audio is the query recording: {p.name}")
    m=report["melody"]; matches=[]
    for e in bank.get("phrases",[]):
        if "report" in e:
            ref=json.loads((path.parent/e["report"]).read_text())
            fingerprint=ref.get("source_sha256")
            if not eligible(fingerprint):continue
            rc=ref["melody"]["contour"]
            if rc["hop_s"]!=.01 or rc["first_s"]!=.04:raise ValueError("Unsupported reference contour clock")
            a=round((float(e["start_s"])-.04)*100); b=round((float(e["end_s"])-.04)*100)
            if not 0<=a<b<=len(rc["hz"]):raise ValueError("Invalid reference phrase interval")
            h=rc["hz"][a:b]; sa=float(e.get("sa_hz",ref["melody"]["sa_hz"]))
        else:
            fingerprint=e.get("recording_sha256")
            if not eligible(fingerprint):continue
            h=e["hz"]; sa=float(e["sa_hz"])
        if m.get("sa_hz") and "contour" in m:
            query=np.array([v or 0 for v in m["contour"]["hz"]])
            result=search_reference(query,m["sa_hz"],h,sa,reference_id=e["id"],raga=e["raga"])
            result["recording_sha256"]=fingerprint.lower()
            matches.append(result)
    m["contour_dtw"].update(status="reference_hypotheses" if matches else "no_eligible_phrase_references",
                            matches=matches)
    m.setdefault("raga_grammar",{})["reference_evidence"]=summarize_references(m,matches)
    for section in report.get("sections",[]):
        local=section["melody"]
        local.setdefault("raga_grammar",{})["reference_evidence"]=summarize_references(local,matches,section["start_s"],section["end_s"])
    singers=acoustic_entries("singers"); bols=acoustic_entries("bols")
    if "windows" in report["vocalists"]:
        report["vocalists"]=vocalist_report(report["vocalists"]["windows"],singers)
    if "strokes" in report["tabla"]:
        report["tabla"]=tabla_report(report["tabla"]["strokes"],(report.get("percussion") or {}).get("profiles",[]),bols)
    report["reference_bank"]=dict(file=path.name,sha256=sha256_file(path),same_recording_references_skipped=skipped,
        singer_examples=len(singers),bol_examples=len(bols),phrase_references_searched=len(matches),
        limitation="Original recording hashes are supplied by the annotator. Alternate encodings of the same performance must also be excluded manually; scores are not calibrated.")
    return report
