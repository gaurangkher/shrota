"""Evaluate reports against independently supplied annotations, not self-labels."""
import argparse
import json
import math
from pathlib import Path
from .evaluate_p1 import score_p1, aggregate


def evaluate(manifest_path):
    path=Path(manifest_path)
    manifest=json.loads(path.read_text())
    if not isinstance(manifest,list) or not manifest:
        raise ValueError("Manifest must be a nonempty list of annotated recordings")
    totals={k:[0,0] for k in ("tonic_within_50_cents","raga_top1","raga_top3",
                             "preferred_bpm_within_5_percent","taal_confirmed_correct")}
    rows=[]
    p1_totals={}
    grammar_totals={}
    learned_totals={}
    def mark(row,key,value):
        row[key]=bool(value)
        totals[key][0]+=int(value)
        totals[key][1]+=1
    for entry in manifest:
        report=json.loads((path.parent/entry["report"]).read_text())
        m=report["melody"]; r=report["rhythm"]
        row={"report":entry["report"]}
        if "tonic_hz" in entry:
            gt=float(entry["tonic_hz"])
            if not math.isfinite(gt) or gt<=0: raise ValueError("Expected positive tonic_hz")
            hz=m.get("sa_hz")
            error=abs((1200*math.log2(hz/gt)+600)%1200-600) if hz else None
            row["tonic_error_cents"]=round(error,2) if error is not None else None
            mark(row,"tonic_within_50_cents",error is not None and error<=50)
        if "raga" in entry:
            ranked=[c for c in m.get("raga_hypotheses",[]) if not c.get("quality_blockers")]
            actual=entry["raga"]
            learned=m.get("learned_raga")
            if learned:
                group=entry.get("domain","unspecified")
                t=learned_totals.setdefault(group,dict(annotated=0,in_catalog=0,top1=0,top3=0,decided=0,correct_decisions=0))
                labels=learned.get("labels",[])
                predictions=[c["raga"] for c in learned.get("ranking",[])]
                preferred=learned.get("preferred")
                t["annotated"]+=1;t["in_catalog"]+=int(actual in labels)
                t["top1"]+=int(bool(predictions) and predictions[0]==actual);t["top3"]+=int(actual in predictions[:3])
                t["decided"]+=int(preferred is not None);t["correct_decisions"]+=int(preferred==actual)
                row["learned_raga"]=dict(actual=actual,in_catalog=actual in labels,top3=predictions[:3],preferred=preferred,domain=group)
            for c in m.get("raga_grammar",{}).get("comparisons",[]):
                if actual not in c["ragas"]:continue
                t=grammar_totals.setdefault(c["id"],[0,0,0])
                t[0]+=1; t[1]+=int(c.get("preferred") is not None); t[2]+=int(c.get("preferred")==actual)
                row.setdefault("grammar_comparisons",{})[c["id"]]=c.get("preferred")
            # Credit ties at the cutoff, but disclose tie size; do not pretend
            # alphabetical order breaks indistinguishable musical hypotheses.
            for k in (1,3):
                cutoff=ranked[min(k,len(ranked))-1]["heuristic_rank_score"] if ranked else None
                accepted=[c["name"] for c in ranked if cutoff is not None and c["heuristic_rank_score"]>=cutoff]
                row[f"raga_top{k}_returned"]=accepted
                mark(row,f"raga_top{k}",actual in accepted)
        if "bpm" in entry:
            gt=float(entry["bpm"])
            if not math.isfinite(gt) or gt<=0: raise ValueError("Expected positive bpm")
            pred=r.get("pulse_interpretation",{}).get("preferred_bpm",r.get("bpm"))
            mark(row,"preferred_bpm_within_5_percent",pred is not None and abs(pred/gt-1)<=.05)
        if "taal" in entry:
            # Explicit abstention counts as not identified, never as a correct label.
            mark(row,"taal_confirmed_correct",report.get("analysis_quality",{}).get("taal_confirmed",False)
                 and r.get("confirmed_taal")==entry["taal"])
        score_p1(report,entry,row,p1_totals)
        rows.append(row)
    for t in learned_totals.values():
        t["top1_fraction"]=t["top1"]/t["annotated"]
        t["top3_fraction"]=t["top3"]/t["annotated"]
        t["coverage"]=t["decided"]/t["annotated"]
        t["accuracy_when_decided"]=t["correct_decisions"]/t["decided"] if t["decided"] else None
    return dict(recordings=rows,learned_metrics_by_domain=learned_totals,grammar_metrics={k:dict(annotated=n,decided=d,correct=c,coverage=d/n,accuracy_with_abstentions=c/n,accuracy_when_decided=c/d if d else None) for k,(n,d,c) in grammar_totals.items()},p1_metrics=aggregate(p1_totals),metrics={k:dict(correct=v[0],annotated=v[1],
                fraction=round(v[0]/v[1],4) if v[1] else None) for k,v in totals.items()},
                note="Labels must be independently annotated; ties are credited with returned set shown. Unknown/abstained cases count as misses for provided labels.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    args=parser.parse_args()
    print(json.dumps(evaluate(args.manifest),indent=2,allow_nan=False))
