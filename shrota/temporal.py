"""Overlapping local raga hypotheses and persistence-based change proposals."""
import numpy as np
from .melody import melody
from .musical import hypotheses
from .raga_model import load_model, feature_window, rank_features

# Closely related labels, not equivalent ragas or exhaustive families.
FAMILIES={"Yaman family":{"Yaman","Yaman Kalyan"},"Darbari–Adana":{"Darbari Kanada","Adana"},"Bhoopali–Deshkar":{"Bhoopali","Deshkar"}}

def persistent_changes(windows, min_windows=2):
    """Unknown windows do not become labels; no forced path through uncertainty."""
    runs=[]
    for w in windows:
        label=w.get("preferred")
        if runs and runs[-1]["raga"]==label:
            runs[-1].update(end_s=w["end_s"],last_center_s=w["center_s"])
            runs[-1]["windows"]+=1
        else:runs.append(dict(raga=label,start_s=w["start_s"],end_s=w["end_s"],first_center_s=w["center_s"],
                              last_center_s=w["center_s"],windows=1))
    stable=[r for r in runs if r["raga"] and r["windows"]>=min_windows]
    changes=[]
    for a,b in zip(stable,stable[1:]):
        if a["raga"]!=b["raga"]:
            changes.append(dict(from_raga=a["raga"],to_raga=b["raga"],
                boundary_interval_s=[a["last_center_s"],b["first_center_s"]],
                before_windows=a["windows"],after_windows=b["windows"],confirmed=False))
    return dict(runs=runs,persistent_runs=stable,transition_hypotheses=changes,
                multiple_raga_hypothesis=len({r["raga"] for r in stable})>1,confirmed=False)

def attach_temporal(report, model_path=None, window_s=20, hop_s=10):
    if not 10<=window_s<=60 or not 2<=hop_s<=window_s:raise ValueError("Temporal window 10-60s, hop 2s to window")
    m=report["melody"];c=m.get("contour");sa=m.get("sa_hz")
    result=dict(method="overlapping_contour_hypotheses_v1",window_s=window_s,hop_s=hop_s,windows=[],
                confirmed=False,limitation="Uncalibrated local grammar and recording-trained sequence model; windows overlap, change intervals are not verified boundaries. Shared tonic assumed.")
    report["temporal_raga"]=result
    if not c or not sa or m.get("tonic_estimation",{}).get("status") in ("ambiguous","insufficient_pitch") or "Ambiguous tonic" in report.get("analysis_quality",{}).get("warnings",[]):
        result.update(status="insufficient_tonic_or_contour",**persistent_changes([]));return report
    h=np.array([v or 0 for v in c["hz"]])
    if c["hop_s"]!=.01:raise ValueError("Expected 10ms contour")
    model=load_model(model_path) if model_path else None
    size=round(window_s*100);hop=round(hop_s*100)
    for a in range(0,len(h),hop):
        x=h[a:a+size]
        if len(x)<size*.65:break
        local=melody(x,sa,origin=a/100,match_ragas=False)
        stable=sum(n["end_s"]-n["start_s"] for n in local["notes"])
        ranked=hypotheses(local,fast=True)
        learned=[];preferred=None;family=None
        if model:
            f=feature_window(x[::2],sa)
            if f is not None:learned=rank_features(f,model)
        if len(ranked)>=2 and local["pitched_fraction"]>=.35 and stable>=len(x)*.002 and len(local["swara_fraction"])>=5:
            top=ranked[0];p=top["phrase_evidence"]
            # Only positive and relatively distinctive grammar; corroborate with model if supplied.
            if top["scale"]["duration_fit"]>=.85 and top["scale"]["degree_support"]>=.7 and p["distinctive_in_catalog"] and top["heuristic_rank_score"]-ranked[1]["heuristic_rank_score"]>=.02:
                if not model or learned and learned[0]["raga"]==top["name"]:preferred=top["name"]
            # Family-level agreement is weaker than an exact raga decision.
            for fname, members in FAMILIES.items():
                if top["name"] in members and p["exact_count"] and top["scale"]["duration_fit"]>=.85 and top["scale"]["degree_support"]>=.7 and (not model or learned and learned[0]["raga"] in members):
                    family=fname
                    break
        offset=c["first_s"]
        result["windows"].append(dict(start_s=round(offset+a/100,2),end_s=round(min(report["duration_s"],offset+(a+len(x))/100),2),
            center_s=round(offset+(a+len(x)/2)/100,2),preferred=preferred,family_hypothesis=family,status="local_hypothesis" if preferred else "family_hypothesis" if family else "ambiguous",
            voiced_fraction=local["pitched_fraction"],stable_fraction=round(stable/(len(x)/100),4),
            grammar=[dict(raga=r["name"],score=r["heuristic_rank_score"],phrase_count=r["phrase_evidence"]["exact_count"],
                          distinctive_patterns=r["phrase_evidence"]["distinctive_in_catalog"]) for r in ranked[:5]],learned=learned[:5]))
    result.update(status="hypotheses_only",**persistent_changes(result["windows"],min_windows=max(2,int(np.ceil(window_s/hop_s)))))
    result["family_timeline"]=persistent_changes([dict(w,preferred=w["family_hypothesis"]) for w in result["windows"]],min_windows=max(2,int(np.ceil(window_s/hop_s))))
    return report
