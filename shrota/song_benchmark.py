"""Independent, recording-specific song annotations; never score review leads."""
import argparse
import json
from pathlib import Path
import math

def evaluate(path):
    path=Path(path);data=json.loads(path.read_text())
    if data.get("version")!=1:raise ValueError("Unknown benchmark schema")
    rows=[];pending=[];seen=set();domains={}
    for e in data["songs"]:
        if e["id"] in seen:raise ValueError("Duplicate song id")
        seen.add(e["id"])
        if e.get("status")!="reviewed":
            pending.append(dict(id=e["id"],domain=e["domain"],status=e.get("status","pending")));continue
        # A documentary raga claim alone does not prove exact audio rendition, Sa, or segment labels.
        if not e.get("reviewer") or not e.get("review_method") or not e.get("recording_sha256") or not e.get("report"):
            raise ValueError(f"Missing independent recording-specific review: {e['id']}")
        report=json.loads((path.parent/e["report"]).read_text())
        if report.get("source_sha256")!=e["recording_sha256"]:raise ValueError(f"Recording hash mismatch: {e['id']}")
        m=report["melody"];row=dict(id=e["id"],domain=e["domain"])
        ann=e.get("annotation",{});labels=ann.get("ragas",[])
        if not labels and "sa_hz" not in ann and not ann.get("segments"):raise ValueError("Empty reviewed annotation")
        agg=domains.setdefault(e["domain"],{})
        def mark(k,correct):
            row[k]=bool(correct);a=agg.setdefault(k,[0,0]);a[0]+=int(correct);a[1]+=1
        if "sa_hz" in ann:
            value=ann["sa_hz"];sa=m.get("sa_hz")
            if not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:raise ValueError("Invalid reference Sa")
            error=abs((1200*math.log2(sa/value)+600)%1200-600) if sa else None
            row["tonic_error_cents"]=error;mark("sa_within_50_cents",error is not None and error<=50)
        if labels:
            if not isinstance(labels,list) or not all(isinstance(l,str) and l for l in labels):raise ValueError("Invalid raga labels")
            learned=[x["raga"] for x in m.get("learned_raga",{}).get("ranking",[])]
            rules=[x for x in m.get("raga_hypotheses",[]) if not x.get("quality_blockers")]
            for k in (1,3):
                cutoff=rules[min(k,len(rules))-1]["heuristic_rank_score"] if rules else None
                returned=[r["name"] for r in rules if cutoff is not None and r["heuristic_rank_score"]>=cutoff]
                mark(f"grammar_top{k}",bool(set(labels)&set(returned)))
                if "learned_raga" in m:mark(f"learned_top{k}",bool(set(labels)&set(learned[:k])))
        segments=ann.get("segments",[])
        if segments:
            last=0
            for s in segments:
                if not last<=s["start_s"]<s["end_s"]<=report["duration_s"] or not s.get("ragas"):
                    raise ValueError("Invalid annotated segment")
                last=s["end_s"]
            wins=report.get("temporal_raga",{}).get("windows",[])
            for w in wins:
                seg=next((s for s in segments if s["start_s"]<=w["center_s"]<s["end_s"]),None)
                if seg:
                    a=agg.setdefault("temporal_window_correct",[0,0]);a[0]+=int(w.get("preferred") in seg["ragas"]);a[1]+=1
                    a=agg.setdefault("temporal_window_decided",[0,0]);a[0]+=int(bool(w.get("preferred")));a[1]+=1
            # Missing windows must not turn into a perfect score.
            row["temporal_windows_present"]=len(wins)
            truth=[b["start_s"] for a,b in zip(segments,segments[1:]) if a["end_s"]==b["start_s"] and not set(a["ragas"])&set(b["ragas"])]
            predicted=report.get("temporal_raga",{}).get("transition_hypotheses",[])
            used=set();hits=0
            for boundary in truth:
                j=next((i for i,t in enumerate(predicted) if i not in used and t["boundary_interval_s"][0]<=boundary<=t["boundary_interval_s"][1]),None)
                if j is not None:used.add(j);hits+=1
            for k,n in (("transition_recall",len(truth)),("transition_precision",len(predicted))):
                a=agg.setdefault(k,[0,0]);a[0]+=hits;a[1]+=n
        rows.append(row)
    return dict(reviewed=len(rows),pending=len(pending),pending_items=pending,
                by_domain={d:{k:dict(correct=c,annotated=n,fraction=c/n if n else None) for k,(c,n) in m.items()} for d,m in domains.items()},
                recordings=rows,limitation="Only independently reviewed exact renditions counted. Documentary leads and disputed labels excluded; no self-labels.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("manifest");p.add_argument("-o","--output",type=Path)
    a=p.parse_args()
    try:
        r=evaluate(a.manifest)
        if a.output:
            with a.output.open("x") as f:json.dump(r,f,indent=2,allow_nan=False)
        else:print(json.dumps(r,indent=2,allow_nan=False))
    except (ValueError,OSError,KeyError) as exc:p.error(str(exc))
