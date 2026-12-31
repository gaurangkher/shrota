"""P0 independent, exact-rendition benchmark; diagnostic recordings never count as held-out."""
import argparse
import json
import math
import os
from pathlib import Path

from .annotator import ID, ReviewStore, number, read, sha, validate_annotation

FRAMEWORKS = {"indian_classical", "harmonic", "fusion", "unresolved"}
SPLITS = {"diagnostic", "train", "validation", "blind_test"}
DOMAINS = {"hindustani", "carnatic", "ghazal", "folk", "film_series", "bollywood", "fusion", "western", "other"}
EVENTS = {"sam_s": .25, "downbeats_s": .25, "beats_s": .07}
# V19.6 review-only events; preserve the existing percussion training tensor schema.
REVIEW_EVENTS = {**EVENTS, "tali_s": .25, "khali_s": .25}
NOTES = {"C":0,"C#":1,"Db":1,"D":2,"D#":3,"Eb":3,"E":4,"F":5,"F#":6,"Gb":6,"G":7,"G#":8,"Ab":8,"A":9,"A#":10,"Bb":10,"B":11}


def validate_extended(ann, duration):
    """Additional optional labels; missing means unannotated, not negative."""
    clean = {}
    for field, values in (("framework", FRAMEWORKS), ("raga_applicability", {"applicable","not_applicable","uncertain"})):
        if field in ann:
            if ann[field] not in values:
                raise ValueError(f"Invalid {field}")
            clean[field] = ann[field]
    if clean.get("raga_applicability") == "not_applicable" and (ann.get("ragas") or ann.get("segments")):
        raise ValueError("Non-raga annotation cannot also assert raga labels")
    if ann.get("key") is not None:
        k = ann["key"]
        if not isinstance(k, dict) or k.get("tonic") not in NOTES or k.get("mode") not in {"major","minor","natural_minor","harmonic_minor","melodic_minor"}:
            raise ValueError("Key requires a recognized tonic and major/minor mode")
        clean["key"] = {"tonic": k["tonic"], "mode": k["mode"]}
    raw = ann.get("rhythm_segments", [])
    if not isinstance(raw, list):
        raise ValueError("rhythm_segments must be a list")
    result = []
    last = 0
    for s in raw:
        if not isinstance(s, dict):
            raise ValueError("Rhythm segment must be an object")
        a,b,kind = s.get("start_s"),s.get("end_s"),s.get("kind")
        if not number(a) or not number(b) or not last <= a < b <= duration or kind not in {"taal","meter","unmetered","uncertain"}:
            raise ValueError("Rhythm segments must be ordered, nonoverlapping and within duration")
        r = dict(start_s=a,end_s=b,kind=kind)
        for field in ("taal", "theka", "laya", "matras_per_cycle", "published_beats_per_cycle", "subdivisions", "meter", "bpm", "pulse_unit", *REVIEW_EVENTS):
            if field in s: r[field] = s[field]
        if "taal" in r and (kind != "taal" or not isinstance(r["taal"],str) or not r["taal"].strip()):
            raise ValueError("Taal label needs a taal segment")
        if "matras_per_cycle" in r and (kind != "taal" or type(r["matras_per_cycle"]) is not int or not 1 <= r["matras_per_cycle"] <= 64):
            raise ValueError("Invalid matra count")
        for field in ("theka","laya"):
            if field in r and (kind!="taal" or not isinstance(r[field],str) or not r[field].strip() or len(r[field])>100):
                raise ValueError("Invalid contextual rhythm label: "+field)
        if ("published_beats_per_cycle" in r)!=("subdivisions" in r):
            raise ValueError("Native count requires explicit subdivisions")
        if "published_beats_per_cycle" in r:
            n,d=r["published_beats_per_cycle"],r["subdivisions"]
            if kind!="taal" or "matras_per_cycle" in r or type(n) is not int or type(d) is not int or not 1<=d<=16 or not d<=n<=256 or n%d:
                raise ValueError("Invalid native count/subdivision convention")
        if "meter" in r:
            m=r["meter"]
            if kind!="meter" or not isinstance(m,list) or len(m)!=2 or type(m[0]) is not int or not 1<=m[0]<=32 or m[1] not in (1,2,4,8,16,32):
                raise ValueError("Meter must be [numerator, denominator]")
        if ("bpm" in r) != ("pulse_unit" in r):
            raise ValueError("BPM requires explicit beat or matra unit")
        units={"beat","published_unit"} if "published_beats_per_cycle" in r else {"matra"} if kind=="taal" else {"beat"} if kind=="meter" else set()
        if "bpm" in r and (not number(r["bpm"]) or not 15<=r["bpm"]<=600 or r["pulse_unit"] not in units):
            raise ValueError("Invalid BPM or pulse unit")
        for field in REVIEW_EVENTS:
            if field not in r: continue
            v=r[field]
            if kind not in {"taal","meter"} or (field in {"sam_s","tali_s","khali_s"} and kind!="taal") or (field=="downbeats_s" and kind!="meter"):
                raise ValueError("Event type inconsistent with rhythm framework")
            if not isinstance(v,list) or not all(number(x) and a<=x<b for x in v) or any(x>=y for x,y in zip(v,v[1:])):
                raise ValueError("Events must be unique, sorted and inside the half-open interval")
        coverage=s.get("complete_events",[])
        if not isinstance(coverage,list) or len(set(coverage))!=len(coverage) or any(x not in REVIEW_EVENTS or x not in r for x in coverage):
            raise ValueError("complete_events must name explicitly annotated event arrays")
        if coverage:r["complete_events"]=coverage
        result.append(r);last=b
    if result:clean["rhythm_segments"]=result
    return clean


def inventory(data):
    if data.get("version")!=1 or data.get("benchmark_protocol")!="p0":
        raise ValueError("Expected P0 benchmark manifest")
    groups={}; hashes=set(); ids=set()
    for e in data["songs"]:
        k=e["id"]; split=e.get("split"); group=e.get("group")
        if not ID.fullmatch(k) or k in ids or split not in SPLITS or not group or e["domain"] not in DOMAINS:
            raise ValueError("Invalid id, group, split or domain")
        ids.add(k)
        # Recording and artist/session groups cannot cross splits.
        if group in groups and groups[group]!=split:raise ValueError("Group leakage across splits: "+group)
        groups[group]=split
        digest=e.get("recording_sha256")
        if digest:
            if digest in hashes:raise ValueError("Duplicate recording fingerprint")
            hashes.add(digest)
        if split=="blind_test" and e.get("development_exposed") is not False:
            raise ValueError("Blind test must explicitly attest no development exposure")
    return data


def export_consensus(store, selection, out):
    data=inventory(read(store.manifest));out=Path(out).resolve()
    if not selection or set(selection)-store.songs.keys():raise ValueError("Select known reviews")
    for e in data["songs"]:
        k=e["id"]
        if k in selection:
            if e.get("status")=="reviewed":raise ValueError("Cannot overwrite gold")
            c=selection[k]; reviewers=c.get("reviewers",[]); curator=c.get("curator",""); rationale=c.get("rationale","")
            if not isinstance(reviewers,list) or len(reviewers)!=2 or len(set(reviewers))!=2 or not all(ID.fullmatch(r) for r in reviewers) or not ID.fullmatch(curator) or curator in reviewers or not rationale.strip():
                raise ValueError("Two distinct independent reviewers, a separate curator and rationale required")
            _,digest,duration=store.recording(k)
            evidence=[]; anns=[]
            for r in reviewers:
                path=store.reviews/(k+"--"+r+".json"); item=read(path)
                if item.get("id")!=k or item.get("reviewer")!=r or item.get("blind") is not True or item.get("recording_sha256")!=digest or not item.get("review_method"):
                    raise ValueError("Invalid or stale review")
                ann=validate_annotation(item["annotation"],duration)
                if not ann:raise ValueError("Abstention cannot support gold")
                anns.append(ann);evidence.append(dict(reviewer=r,review_sha256=sha(path),annotation=ann,review_method=item["review_method"]))
            final=validate_annotation(c.get("annotation"),duration)
            if not final or set(final)- (anns[0].keys() & anns[1].keys()):
                raise ValueError("Gold fields must be independently assessed by both reviewers")
            disputes=[f for f in final if anns[0][f]!=anns[1][f] or final[f]!=anns[0][f]]
            reasons=c.get("adjudication",{})
            if any(not isinstance(reasons.get(f),str) or not reasons[f].strip() for f in disputes):
                raise ValueError("Per-field adjudication required for disagreements or changed labels")
            e.update(status="reviewed",recording_sha256=digest,annotation=final,
                     consensus=dict(reviewers=evidence,curator=curator,rationale=rationale,adjudication=reasons))
        if e.get("report"):e["report"]=os.path.relpath((store.manifest.parent/e["report"]).resolve(),out.parent)
    inventory(data)
    with out.open("x") as f:json.dump(data,f,indent=2,allow_nan=False)
    return out


def reviewed(e, report):
    c=e.get("consensus",{}); reviewers=c.get("reviewers",[])
    if len(reviewers)!=2 or len({r.get("reviewer") for r in reviewers})!=2 or not all(r.get("reviewer") and r.get("review_sha256") and r.get("review_method") for r in reviewers) or not c.get("curator") or c["curator"] in {r["reviewer"] for r in reviewers} or not c.get("rationale"):
        raise ValueError("Missing two-reviewer consensus: "+e["id"])
    if not e.get("recording_sha256") or report.get("source_sha256")!=e["recording_sha256"]:
        raise ValueError("Recording mismatch: "+e["id"])
    ann=validate_annotation(e["annotation"],report["duration_s"])
    refs=[validate_annotation(r["annotation"],report["duration_s"]) for r in reviewers]
    if not ann or set(ann)-(refs[0].keys() & refs[1].keys()):
        raise ValueError("Missing independent reference fields")
    for field in ann:
        if (ann[field]!=refs[0][field] or ann[field]!=refs[1][field]) and not c.get("adjudication",{}).get(field):
            raise ValueError("Missing adjudication for "+field)
    return ann


def event_counts(truth,pred,tolerance):
    """Maximum cardinality one-to-one matches in sorted 1-D time."""
    truth=sorted(truth);pred=sorted(set(pred)); i=j=hits=0
    while i<len(truth) and j<len(pred):
        if pred[j]<truth[i]-tolerance:j+=1
        elif pred[j]>truth[i]+tolerance:i+=1
        else:hits+=1;i+=1;j+=1
    return hits,len(truth),len(pred)


def evaluate(path,split="blind_test"):
    path=Path(path);data=inventory(read(path));counts={};pending=[];rows=[]
    for e in data["songs"]:
        if e["split"]!=split:continue
        if e.get("status")!="reviewed":pending.append(e["id"]);continue
        report=read(path.parent/e["report"]);ann=reviewed(e,report)
        adv=report.get("advanced_analysis",{}); row={"id":e["id"],"domain":e["domain"],"metrics":{}}
        def mark(k,n,d=1):
            row["metrics"].setdefault(k,[0,0]);row["metrics"][k][0]+=n;row["metrics"][k][1]+=d
            for domain in ("all",e["domain"]):
                a=counts.setdefault(domain,{}).setdefault(k,[0,0]);a[0]+=n;a[1]+=d
        if ann.get("framework") not in (None,"unresolved"):
            route=adv.get("framework",{}).get("automatic_route")
            mark("framework_accuracy",int(route==ann["framework"]));mark("framework_coverage",int(route not in (None,"unresolved")))
        if "sa_hz" in ann:
            sa=report.get("melody",{}).get("sa_hz")
            err=abs((1200*math.log2(sa/ann["sa_hz"])+600)%1200-600) if number(sa) and sa>0 else None
            row["sa_error_cents"]=err;mark("sa_within_50c",int(err is not None and err<=50))
        if "key" in ann:
            k=adv.get("tonal_centers",{}).get("harmonic_key") or {}
            mode=lambda x: "minor" if x in ("minor","natural_minor") else x
            mark("key_accuracy",int(NOTES.get(k.get("tonic"),-1)==NOTES[ann["key"]["tonic"]] and mode(k.get("mode"))==mode(ann["key"]["mode"])))
        raga=adv.get("open_raga",{}); selected=raga.get("selected")
        if ann.get("raga_applicability")=="not_applicable":
            mark("non_raga_false_acceptance",int(bool(selected)))
        if ann.get("ragas"):
            norm=lambda x: x.strip().casefold()
            gold={norm(x) for x in ann["ragas"]}
            mark("raga_coverage",int(bool(selected)))
            mark("raga_correct_all",int(isinstance(selected,str) and norm(selected) in gold))
            if selected:mark("raga_selective_accuracy",int(isinstance(selected,str) and norm(selected) in gold))
        for s in ann.get("rhythm_segments",[]):
            a,b=s["start_s"],s["end_s"];kind=s["kind"]; learner=adv.get("learned_rhythm",{}); meter=adv.get("western_meter",{})
            windows=learner.get("windows",[]) if kind=="taal" else meter.get("windows",[]) if kind=="meter" else []
            wins=[w for w in windows if a<=(w["start_s"]+w["end_s"])/2<b]
            if "bpm" in s and s.get("pulse_unit")==({"taal":"matra","meter":"beat"}.get(kind)):
                vals=[]
                for w in wins:
                    c=(w.get("candidates") or [{}])[0] if kind=="taal" else (w.get("pulse_hypotheses") or [{}])[0]
                    v=c.get("matras_per_minute") if kind=="taal" else c.get("bpm")
                    if number(v) and v>0:vals.append(v)
                # Top hypothesis accuracy is not a confirmed tempo.
                if vals:
                    vals.sort();v=vals[len(vals)//2];rel=v/s["bpm"]
                    mark("pulse_hypothesis_within_4pct",int(abs(rel-1)<=.04))
                    mark("pulse_hypothesis_octave_error",int(abs(rel-.5)<=.02 or abs(rel-2)<=.08))
                else:mark("pulse_hypothesis_within_4pct",0)
                mark("pulse_hypothesis_coverage",int(bool(vals)))
            if "matras_per_cycle" in s:
                c=[w["candidates"][0].get("matras_per_cycle") for w in wins if w.get("candidates")]
                mark("cycle_count_hypothesis_accuracy",int(bool(c) and max(set(c),key=lambda x:(c.count(x),str(x)))==s["matras_per_cycle"]))
            if "sam_s" in s.get("complete_events",[]):
                v19=report.get("percussion_v19",{})
                source_class="isolated" if v19.get("source_isolated") else "proxy"
                for w in v19.get("windows",[]):
                    if not a<=(w["start_s"]+w["end_s"])/2<b:continue
                    ref=[t for t in s["sam_s"] if w["start_s"]<=t<w["end_s"]]
                    periods=sorted(y-x for x,y in zip(ref,ref[1:]))
                    if not periods:continue
                    target=periods[len(periods)//2]
                    if any(abs(v/target-1)>.10 for v in periods):continue
                    hypotheses=w.get("cycle_hypotheses",[])
                    mark(f"v191_{source_class}_cycle_coverage",int(bool(hypotheses)))
                    mark(f"v191_{source_class}_cycle_top1_within_5pct",
                         int(bool(hypotheses) and abs(hypotheses[0]["period_s"]/target-1)<=.05))
                    joint=report.get("rhythmic_structure",{})
                    if joint.get("version")=="19.1a":
                        jw=next((j for j in joint.get("joint_windows",[]) if j["start_s"]==w["start_s"] and j["end_s"]==w["end_s"]),None)
                        order=jw.get("joint_cycle_ranking",[]) if jw else []
                        prediction=jw["cycles"][order[0]]["period_s"] if order else None
                        mark(f"v191a_{source_class}_joint_cycle_coverage",int(prediction is not None))
                        mark(f"v191a_{source_class}_joint_cycle_top1_within_5pct",
                             int(prediction is not None and abs(prediction/target-1)<=.05))

                phase_times=[t for w in windows for t in (w.get("phase") or {}).get("candidate_times_s",[])
                             if number(t) and a<=t<b and w["start_s"]<=t<w["end_s"]]
                hits,n,p=event_counts(s["sam_s"],phase_times,EVENTS["sam_s"])
                mark("sam_phase_hypothesis_recall",hits,n)
                mark("sam_phase_hypothesis_precision",hits,p)
            # Current engine does not make confirmed event/meter/taal selections.
            # Never promote inferred phase candidates to verified predictions.
            if "taal" in s:
                mark("confirmed_taal_accuracy",0)
            if "meter" in s:
                mark("confirmed_meter_accuracy",0)
            for field in s.get("complete_events",[]):
                # Confirmed event output absent in V18.1; count misses, not perfect precision.
                hits,n,p=event_counts(s[field],[],REVIEW_EVENTS[field])
                mark(field+"_recall",hits,n);mark(field+"_precision",hits,p)
        rows.append(row)
    return dict(split=split,reviewed=len(rows),pending=pending,by_domain={d:{k:dict(correct=n,annotated=m,fraction=n/m if m else None) for k,(n,m) in v.items()} for d,v in counts.items()},recordings=rows,
                limitation="No score until reviewed. V18.1 confirmed taal/meter/event predictions are unavailable; exploratory pulse/cycle hypotheses reported separately. Diagnostic and blind results are never pooled.")


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="command",required=True)
    for name in ("inventory","evaluate","export"):
        a=sub.add_parser(name);a.add_argument("manifest",type=Path)
        if name=="evaluate":a.add_argument("--split",choices=sorted(SPLITS),default="blind_test")
        if name=="export":
            for flag in ("audio-dir","reviews","selection","output"):a.add_argument("--"+flag,required=True,type=Path)
    args=p.parse_args()
    try:
        if args.command=="inventory":
            data=inventory(read(args.manifest));print(json.dumps([{"id":e["id"],"split":e["split"],"status":e.get("status"),"domain":e["domain"]} for e in data["songs"]],indent=2))
        elif args.command=="evaluate":print(json.dumps(evaluate(args.manifest,args.split),indent=2,allow_nan=False))
        else:print(export_consensus(ReviewStore(args.manifest,args.audio_dir,args.reviews),read(args.selection),args.output))
    except (ValueError,OSError,KeyError,TypeError) as ex:p.error(str(ex))

if __name__=="__main__":main()
